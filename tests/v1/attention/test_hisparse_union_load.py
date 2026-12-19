# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Union-only HiSparse prefill staging on the sharded component (AIA-4785)."""

from __future__ import annotations

import pytest
import torch

from vllm.v1.hisparse.sharded_staging import owner_of_host_rows
from vllm.v1.hisparse.union_load import (
    UNION_STAT_NAMES,
    remap_to_union_slots,
    union_mask_of,
)

BLOCK = 64


def _plan(num_blocks: int, host_blocks: int, host_share: float, seed: int):
    """A staging plan as build_hisparse_prefill_staging_plan makes it."""
    gen = torch.Generator().manual_seed(seed)
    blocks = torch.randperm(host_blocks, generator=gen)[:num_blocks]
    offsets = torch.arange(BLOCK)
    row_ids = (blocks[:, None] * BLOCK + offsets).reshape(1, -1).to(torch.int32)
    from_host = torch.rand(num_blocks, generator=gen) < host_share
    miss_mask = from_host[:, None].expand(-1, BLOCK).reshape(1, -1).to(torch.int32)
    device_rows = torch.where(
        miss_mask.reshape(-1) != 0,
        0,
        torch.randint(1, 4 * num_blocks * BLOCK, (row_ids.shape[1],), generator=gen),
    ).to(torch.int64)
    return row_ids, miss_mask, device_rows


def _staged_topk(num_tokens: int, top_k: int, num_staged: int, seed: int):
    """A staged top-k: unique staged rows per token, -1 padding at the end."""
    gen = torch.Generator().manual_seed(seed)
    out = torch.full((num_tokens, top_k), -1, dtype=torch.int32)
    for t in range(num_tokens):
        n = int(torch.randint(0, top_k + 1, (1,), generator=gen))
        out[t, :n] = torch.randperm(num_staged, generator=gen)[:n].to(torch.int32)
    return out


def _full_staging(host, row_ids, miss_mask, device_source, device_rows):
    out = device_source[device_rows.long()].clone()
    mask = miss_mask.reshape(-1) != 0
    out[mask] = host[row_ids.reshape(-1)[mask].long()]
    return out


def _union_compact(host, row_ids, miss_mask, device_source, device_rows, union, cap):
    """Reference compact buffer: union row i at slot(i) - 1."""
    slots = torch.cumsum(union.to(torch.int32), 0, dtype=torch.int32)
    full = _full_staging(host, row_ids, miss_mask, device_source, device_rows)
    compact = torch.zeros(cap, host.shape[1], dtype=host.dtype)
    rows = torch.nonzero(union).flatten()
    compact[slots[rows].long() - 1] = full[rows]
    return compact, slots


def test_union_mask_marks_every_selected_staged_row():
    topk = torch.tensor([[3, 0, -1], [3, 5, -1]], dtype=torch.int32)
    assert union_mask_of(topk, 7).tolist() == [1, 0, 0, 1, 0, 1, 0]


def test_remap_keeps_padding_and_numbers_union_rows():
    union = torch.tensor([1, 0, 0, 1, 0, 1, 0], dtype=torch.uint8)
    slots = torch.cumsum(union, 0, dtype=torch.int32)
    topk = torch.tensor([[3, 0, -1], [5, 3, -1]], dtype=torch.int32)
    assert remap_to_union_slots(topk, slots).tolist() == [[1, 0, -1], [2, 1, -1]]


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_remapped_topk_reads_the_rows_of_full_staging(world, seed):
    """Every rank (with its own tokens' top-k, as under ShardQ) reads through
    the OR-combined union exactly the rows full staging gives it."""
    num_blocks, host_blocks, width = 20, 400, 7
    host = torch.randn(host_blocks * BLOCK, width)
    device_source = torch.randn(4 * num_blocks * BLOCK, width)
    row_ids, miss_mask, device_rows = _plan(num_blocks, host_blocks, 0.6, seed)
    num_staged = row_ids.shape[1]
    topks = [_staged_topk(9, 32, num_staged, 10 * seed + r) for r in range(world)]
    union = torch.zeros(num_staged, dtype=torch.uint8)
    for t in topks:
        union |= union_mask_of(t, num_staged)
    compact, slots = _union_compact(
        host, row_ids, miss_mask, device_source, device_rows, union, num_staged
    )
    full = _full_staging(host, row_ids, miss_mask, device_source, device_rows)
    for t in topks:
        remapped = remap_to_union_slots(t, slots)
        valid = t >= 0
        assert torch.equal(remapped >= 0, valid)
        assert torch.equal(compact[remapped[valid].long()], full[t[valid].long()])
    # The compact buffer holds the union rows only.
    assert int(slots[-1]) == int(union.sum()) <= num_staged


def test_union_stat_names():
    assert UNION_STAT_NAMES[:3] == ("calls", "owned_rows", "device_rows")
    assert UNION_STAT_NAMES[4:] == ("fallback_rows", "plan_mismatches", "timeouts")


def test_union_switch(monkeypatch):
    import vllm.envs as envs
    from vllm.v1.hisparse.union_load import union_load_enabled

    monkeypatch.delenv("VLLM_HISPARSE_UNION_LOAD", raising=False)
    assert not union_load_enabled()
    for value, on in (("0", False), ("1", True), ("check", True)):
        monkeypatch.setenv("VLLM_HISPARSE_UNION_LOAD", value)
        assert union_load_enabled() is on
    monkeypatch.setenv("VLLM_HISPARSE_UNION_LOAD", "yes")
    with pytest.raises(ValueError):
        envs.VLLM_HISPARSE_UNION_LOAD  # noqa: B018


def test_gather_library_routes_union_ops():
    from vllm.v1.hisparse import backend

    class Lib:
        def __getattr__(self, name):
            if name in backend._GATHER_OPS + backend.SHARD_OPS + backend.UNION_OPS:
                return name
            raise AttributeError(name)

    ops = backend._GatherOpsOverride(Lib())
    for name in backend.UNION_OPS:
        assert getattr(ops, name) == name


# --------------------------------------------------------------------------
# GPU: the Triton kernels and the union CUDA ops (one process, peer access).


def _gpu_ops():
    from vllm.v1.hisparse import backend

    ops = backend._cuda_cache_ops()
    if not all(hasattr(ops, n) for n in backend.UNION_OPS):
        pytest.skip("the HiSparse ops library has no union ops")
    return ops


def test_triton_mark_and_remap_match_the_references():
    if torch.accelerator.device_count() < 1:
        pytest.skip("needs a GPU")
    from vllm.triton_utils import triton

    from vllm.v1.hisparse.union_load import (
        _BLOCK,
        _union_mark_kernel,
        _union_remap_kernel,
    )

    num_staged = 5000
    topk = _staged_topk(40, 256, num_staged, 3).cuda()
    mask = torch.zeros(num_staged, dtype=torch.uint8, device="cuda")
    total = topk.numel()
    _union_mark_kernel[(triton.cdiv(total, _BLOCK),)](topk, total, mask, BLOCK=_BLOCK)
    assert torch.equal(mask.cpu(), union_mask_of(topk.cpu(), num_staged))
    slots = torch.cumsum(mask, 0, dtype=torch.int32)
    out = torch.empty_like(topk)
    _union_remap_kernel[(triton.cdiv(total, _BLOCK),)](
        topk, slots, out, total, BLOCK=_BLOCK
    )
    assert torch.equal(out.cpu(), remap_to_union_slots(topk.cpu(), slots.cpu()))


def _enable_peers(devices):
    from cuda.bindings import runtime as rt

    for d in devices:
        for p in devices:
            if p == d:
                continue
            torch.accelerator.set_device_index(d)
            (err,) = rt.cudaDeviceEnablePeerAccess(p, 0)
            if err not in (
                rt.cudaError_t.cudaSuccess,
                rt.cudaError_t.cudaErrorPeerAccessAlreadyEnabled,
            ):
                pytest.skip(f"no peer access {d}->{p}: {err}")


def _run_union(ops, devices, host, plans, sources, union, slots, cap, timeout_ns):
    world = len(devices)
    width = host.shape[1]
    row_bytes = width * host.element_size()
    compact = {
        d: torch.full((cap * row_bytes,), 7, dtype=torch.uint8, device=d)
        for d in devices
    }
    pads = {d: torch.zeros(world, dtype=torch.int64, device=d) for d in devices}
    state = {d: torch.zeros(8, dtype=torch.int64, device=d) for d in devices}
    stats = {d: torch.zeros(8, dtype=torch.int64, device=d) for d in devices}
    for r, d in enumerate(devices):
        peers = [p for p in range(world) if p != r]
        peer_compact = torch.tensor(
            [compact[devices[p]].data_ptr() for p in peers], dtype=torch.int64, device=d
        )
        peer_pads = torch.tensor(
            [pads[devices[p]].data_ptr() for p in peers], dtype=torch.int64, device=d
        )
        row_ids, miss_mask, _ = plans[d]
        with torch.accelerator.device_index(d):
            ops.hisparse_union_push(
                host,
                compact[d],
                row_ids.reshape(-1),
                miss_mask.reshape(-1),
                union[d],
                slots[d],
                peer_compact,
                peer_pads,
                r,
                world,
                BLOCK,
                cap,
                state[d],
                stats[d],
                timeout_ns,
            )
    for r, d in enumerate(devices):
        peers = torch.tensor(
            [p for p in range(world) if p != r], dtype=torch.int32, device=d
        )
        row_ids, miss_mask, device_rows = plans[d]
        with torch.accelerator.device_index(d):
            ops.hisparse_union_wait_copy(
                host,
                compact[d],
                sources[d],
                device_rows,
                row_ids.reshape(-1),
                miss_mask.reshape(-1),
                union[d],
                slots[d],
                pads[d],
                peers,
                r,
                world,
                BLOCK,
                cap,
                state[d],
                stats[d],
                timeout_ns,
            )
    for d in devices:
        torch.accelerator.synchronize(d)
    return compact, stats, pads


@pytest.mark.parametrize("world", [2, 4])
def test_union_kernels_fill_the_compact_buffer_on_every_rank(world):
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    ops = _gpu_ops()
    devices = list(range(world))
    _enable_peers(devices)
    num_blocks, host_blocks, width = 30, 2000, 576
    host = torch.randint(-30000, 30000, (host_blocks * BLOCK, width), dtype=torch.int16)
    host = host.view(torch.bfloat16).pin_memory()
    row_ids, miss_mask, device_rows = _plan(num_blocks, host_blocks, 0.6, 5)
    num_staged = row_ids.shape[1]
    source = torch.randint(
        -30000, 30000, (4 * num_blocks * BLOCK, width), dtype=torch.int16
    )
    source = source.view(torch.bfloat16)
    union_cpu = torch.zeros(num_staged, dtype=torch.uint8)
    for r in range(world):
        union_cpu |= union_mask_of(_staged_topk(16, 128, num_staged, r), num_staged)
    cap = num_staged
    expected, slots_cpu = _union_compact(
        host.view(torch.int16),
        row_ids,
        miss_mask,
        source.view(torch.int16),
        device_rows,
        union_cpu,
        cap,
    )
    plans = {
        d: tuple(t.to(d) for t in (row_ids, miss_mask, device_rows)) for d in devices
    }
    sources = {d: source.to(d).view(-1, BLOCK, width) for d in devices}
    union = {d: union_cpu.to(d) for d in devices}
    slots = {d: slots_cpu.to(d) for d in devices}
    for _ in range(2):  # pads and counters reset themselves between calls
        compact, stats, pads = _run_union(
            ops, devices, host, plans, sources, union, slots, cap, 10**10
        )
        n_union = int(union_cpu.sum())
        for d in devices:
            got = compact[d].view(torch.int16).view(cap, width).cpu()
            assert torch.equal(got[:n_union], expected[:n_union]), d
            assert pads[d].tolist() == [0] * world
    owned = owner_of_host_rows(row_ids.reshape(-1).long(), BLOCK, world)
    host_union = (union_cpu != 0) & (miss_mask.reshape(-1) != 0)
    for r, d in enumerate(devices):
        s = dict(zip(UNION_STAT_NAMES, stats[d].tolist()))
        assert s["owned_rows"] == int((host_union & (owned == r)).sum()), s
        assert s["device_rows"] == int(((union_cpu != 0) & ~host_union).sum()), s
        assert s["fallback_rows"] == 0 and s["plan_mismatches"] == 0, s


def test_union_kernels_reload_from_host_on_a_plan_mismatch():
    world = 2
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    ops = _gpu_ops()
    devices = list(range(world))
    _enable_peers(devices)
    num_blocks, host_blocks, width = 20, 2000, 576
    host = torch.randint(-30000, 30000, (host_blocks * BLOCK, width), dtype=torch.int16)
    host = host.view(torch.bfloat16).pin_memory()
    row_ids, miss_mask, device_rows = _plan(num_blocks, host_blocks, 0.6, 9)
    num_staged = row_ids.shape[1]
    source = torch.randint(
        -30000, 30000, (4 * num_blocks * BLOCK, width), dtype=torch.int16
    )
    source = source.view(torch.bfloat16)
    union0 = union_mask_of(_staged_topk(16, 128, num_staged, 1), num_staged)
    union1 = union0.clone()
    union1[int(torch.nonzero(union0 == 0)[0])] = 1  # rank 1 has one more union row
    cap = num_staged
    plans = {
        d: tuple(t.to(d) for t in (row_ids, miss_mask, device_rows)) for d in devices
    }
    sources = {d: source.to(d).view(-1, BLOCK, width) for d in devices}
    unions = {0: union0, 1: union1}
    union = {d: unions[d].to(d) for d in devices}
    slots = {d: torch.cumsum(unions[d], 0, dtype=torch.int32).to(d) for d in devices}
    compact, stats, _ = _run_union(
        ops, devices, host, plans, sources, union, slots, cap, 10**10
    )
    for d in devices:
        expected, _ = _union_compact(
            host.view(torch.int16),
            row_ids,
            miss_mask,
            source.view(torch.int16),
            device_rows,
            unions[d],
            cap,
        )
        n_union = int(unions[d].sum())
        got = compact[d].view(torch.int16).view(cap, width).cpu()
        assert torch.equal(got[:n_union], expected[:n_union]), d
        s = dict(zip(UNION_STAT_NAMES, stats[d].tolist()))
        assert s["plan_mismatches"] == 1 and s["fallback_rows"] > 0, s
