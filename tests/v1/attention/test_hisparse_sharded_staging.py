# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded HiSparse prefill staging (experiment, AIA-4490)."""

from __future__ import annotations

import pytest
import torch

from vllm.v1.hisparse import sharded_staging
from vllm.v1.hisparse.sharded_staging import (
    STAT_NAMES,
    host_slots_of,
    owner_of_host_rows,
    reference_sharded_stage,
)

BLOCK = 64


def _plan(num_blocks: int, host_blocks: int, host_share: float, seed: int):
    """A staging plan as build_hisparse_prefill_staging_plan makes it: unique
    host blocks, dst_rows = arange, miss_mask per block, device rows for the
    other blocks."""
    gen = torch.Generator().manual_seed(seed)
    blocks = torch.randperm(host_blocks, generator=gen)[:num_blocks]
    offsets = torch.arange(BLOCK)
    row_ids = (blocks[:, None] * BLOCK + offsets).reshape(1, -1).to(torch.int32)
    from_host = torch.rand(num_blocks, generator=gen) < host_share
    miss_mask = from_host[:, None].expand(-1, BLOCK).reshape(1, -1).to(torch.int32)
    dst_rows = torch.arange(row_ids.shape[1], dtype=torch.int32).view(1, -1)
    device_rows = torch.where(
        miss_mask.reshape(-1) != 0,
        0,
        torch.randint(1, 4 * num_blocks * BLOCK, (row_ids.shape[1],), generator=gen),
    ).to(torch.int64)
    return row_ids, dst_rows, miss_mask, device_rows


def _unsharded(host, row_ids, dst_rows, miss_mask, device_source, device_rows):
    out = device_source[device_rows.long()].clone()
    mask = miss_mask.reshape(-1) != 0
    out[dst_rows.reshape(-1)[mask].long()] = host[row_ids.reshape(-1)[mask].long()]
    return out


def test_owner_is_host_block_modulo_tp():
    rows = torch.tensor([0, 63, 64, 127, 128, 191, 192, 256, 64 * 7 + 5])
    assert owner_of_host_rows(rows, BLOCK, 4).tolist() == [0, 0, 1, 1, 2, 2, 3, 0, 3]
    # A block's rows share one owner, so a 64-row host block is read by one rank.
    assert owner_of_host_rows(
        torch.arange(BLOCK) + 5 * BLOCK, BLOCK, 4
    ).unique().tolist() == [1]


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("landing_fraction", [1.0, 0.5])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reference_protocol_matches_unsharded_staging(world, landing_fraction, seed):
    num_blocks, host_blocks, width = 24, 200, 9
    host = torch.randn(host_blocks * BLOCK, width)
    device_source = torch.randn(4 * num_blocks * BLOCK, width)
    row_ids, dst_rows, miss_mask, device_rows = _plan(
        num_blocks, host_blocks, 0.6, seed
    )
    staged_rows = row_ids.shape[1]
    landing_rows = int(staged_rows * landing_fraction)
    expected = _unsharded(
        host, row_ids, dst_rows, miss_mask, device_source, device_rows
    )
    got = reference_sharded_stage(
        host,
        row_ids,
        dst_rows,
        miss_mask,
        device_source,
        device_rows,
        world,
        BLOCK,
        landing_rows,
        staged_rows,
    )
    for rank in range(world):
        assert torch.equal(got[rank], expected), rank


def test_reference_protocol_splits_host_rows_by_owner():
    world, num_blocks, host_blocks = 4, 64, 4000
    row_ids, _, miss_mask, _ = _plan(num_blocks, host_blocks, 1.0, 3)
    owners = owner_of_host_rows(row_ids.reshape(-1).long(), BLOCK, world)
    counts = torch.bincount(owners[miss_mask.reshape(-1) != 0], minlength=world)
    # Every host row has exactly one owner, and every rank owns some.
    assert int(counts.sum()) == int(miss_mask.sum())
    assert bool((counts > 0).all())


def test_host_slots_number_the_host_rows_in_plan_order():
    mask = torch.tensor([[0, 1, 1, 0, 1, 0, 0, 1]], dtype=torch.int32)
    slots = host_slots_of(mask)
    assert slots.dtype == torch.int32
    host = mask.reshape(-1) != 0
    assert (slots[host] - 1).tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("world", [2, 4])
def test_reference_landing_holds_only_host_rows(world):
    """A landing buffer with room for the host rows only (fewer than the staged
    rows) sends every host row through landing: no overflow."""
    num_blocks, host_blocks, width = 32, 300, 5
    host = torch.randn(host_blocks * BLOCK, width)
    device_source = torch.randn(4 * num_blocks * BLOCK, width)
    row_ids, dst_rows, miss_mask, device_rows = _plan(num_blocks, host_blocks, 0.5, 7)
    num_host = int(miss_mask.sum())
    assert num_host < row_ids.shape[1]
    expected = _unsharded(
        host, row_ids, dst_rows, miss_mask, device_source, device_rows
    )
    got = reference_sharded_stage(
        host,
        row_ids,
        dst_rows,
        miss_mask,
        device_source,
        device_rows,
        world,
        BLOCK,
        num_host,
        row_ids.shape[1],
    )
    for rank in range(world):
        assert torch.equal(got[rank], expected), rank


def test_sharded_staging_is_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_HISPARSE_SHARDED_STAGING", raising=False)
    monkeypatch.setattr(sharded_staging, "_decided", False)
    monkeypatch.setattr(sharded_staging, "_sharded", None)
    assert (
        sharded_staging.get_sharded_staging(object(), torch.empty(1, 64, 576)) is None
    )
    assert sharded_staging._decided


def test_sharded_staging_env_rejects_unknown_values(monkeypatch):
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_HISPARSE_SHARDED_STAGING", "yes")
    with pytest.raises(ValueError):
        envs.VLLM_HISPARSE_SHARDED_STAGING  # noqa: B018
    for value in ("0", "1", "check"):
        monkeypatch.setenv("VLLM_HISPARSE_SHARDED_STAGING", value)
        assert value == envs.VLLM_HISPARSE_SHARDED_STAGING


def test_gather_library_routes_shard_ops(monkeypatch):
    from vllm.v1.hisparse import backend

    class Lib:
        def __getattr__(self, name):
            if name in backend._GATHER_OPS + backend.SHARD_OPS:
                return name
            raise AttributeError(name)

    ops = backend._GatherOpsOverride(Lib())
    for name in backend.SHARD_OPS + backend._GATHER_OPS:
        assert getattr(ops, name) == name

    class GatherOnly:
        def __getattr__(self, name):
            if name in backend._GATHER_OPS:
                return name
            raise AttributeError(name)

    ops = backend._GatherOpsOverride(GatherOnly())
    # A library without the shard ops leaves sharded staging off.
    assert not any(hasattr(ops, name) for name in backend.SHARD_OPS)


def test_no_revive_switch_follows_its_flag_file(monkeypatch, tmp_path):
    from vllm.v1.hisparse import coordinator

    flag = tmp_path / "no_revive"
    monkeypatch.delenv("VLLM_HISPARSE_TEST_NO_REVIVE", raising=False)
    assert not coordinator._no_revive()
    monkeypatch.setenv("VLLM_HISPARSE_TEST_NO_REVIVE", str(flag))
    assert not coordinator._no_revive()
    flag.touch()
    assert coordinator._no_revive()
    flag.unlink()
    assert not coordinator._no_revive()


def test_stat_names_match_kernel_slots():
    assert STAT_NAMES == (
        "calls",
        "owned_rows",
        "overflow_rows",
        "landing_rows",
        "fallback_rows",
        "plan_mismatches",
        "timeouts",
    )


# --------------------------------------------------------------------------
# GPU: the real kernels, one process driving every visible GPU with peer access.


def _shard_ops():
    from vllm.v1.hisparse import backend

    ops = backend._cuda_cache_ops()
    if not all(hasattr(ops, name) for name in backend.SHARD_OPS):
        pytest.skip("the HiSparse ops library has no sharded staging ops")
    return ops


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


class _Group:
    """Per-device buffers of one sharded staging group in one process."""

    def __init__(self, devices, landing_rows, row_width, dtype):
        self.devices = devices
        world = len(devices)
        self.landing_rows = landing_rows
        self.landing = {
            d: torch.zeros(landing_rows, row_width, dtype=dtype, device=d)
            for d in devices
        }
        self.pads = {
            d: torch.zeros(world, dtype=torch.int64, device=d) for d in devices
        }
        self.state = {d: torch.zeros(8, dtype=torch.int64, device=d) for d in devices}
        self.stats = {d: torch.zeros(8, dtype=torch.int64, device=d) for d in devices}
        self.peers = {}
        self.peer_landing = {}
        self.peer_pads = {}
        for r, d in enumerate(devices):
            peers = [p for p in range(world) if p != r]
            self.peers[d] = torch.tensor(peers, dtype=torch.int32, device=d)
            self.peer_landing[d] = torch.tensor(
                [self.landing[devices[p]].data_ptr() for p in peers],
                dtype=torch.int64,
                device=d,
            )
            self.peer_pads[d] = torch.tensor(
                [self.pads[devices[p]].data_ptr() for p in peers],
                dtype=torch.int64,
                device=d,
            )


def _run_group(ops, group, host, plans, device_sources, staged, timeout_ns, skip=()):
    world = len(group.devices)
    host2d = host
    for r, d in enumerate(group.devices):
        if d in skip:
            continue
        row_ids, dst_rows, miss_mask, device_rows = plans[d]
        with torch.accelerator.device_index(d):
            ops.hisparse_shard_push(
                host2d,
                staged[d],
                row_ids.reshape(-1),
                dst_rows.reshape(-1),
                miss_mask.reshape(-1),
                host_slots_of(miss_mask),
                group.peer_landing[d],
                group.peer_pads[d],
                r,
                world,
                BLOCK,
                group.landing_rows,
                group.state[d],
                group.stats[d],
                timeout_ns,
            )
    for r, d in enumerate(group.devices):
        if d in skip:
            continue
        row_ids, dst_rows, miss_mask, device_rows = plans[d]
        with torch.accelerator.device_index(d):
            ops.hisparse_shard_wait_copy(
                host2d,
                group.landing[d],
                staged[d],
                device_sources[d],
                device_rows,
                row_ids.reshape(-1),
                dst_rows.reshape(-1),
                miss_mask.reshape(-1),
                host_slots_of(miss_mask),
                group.pads[d],
                group.peers[d],
                r,
                world,
                BLOCK,
                group.landing_rows,
                group.state[d],
                group.stats[d],
                timeout_ns,
            )
    for d in group.devices:
        torch.accelerator.synchronize(d)


def _setup(
    world, num_blocks=40, host_blocks=3000, width=576, landing_fraction=1.0, seed=0
):
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    ops = _shard_ops()
    devices = list(range(world))
    _enable_peers(devices)
    dtype = torch.bfloat16
    host = torch.randint(
        -30000, 30000, (host_blocks * BLOCK, width), dtype=torch.int16
    ).view(dtype)
    host = host.pin_memory()
    row_ids, dst_rows, miss_mask, device_rows = _plan(
        num_blocks, host_blocks, 0.6, seed
    )
    staged_rows = row_ids.shape[1]
    device_source_cpu = torch.randint(
        -30000, 30000, (4 * num_blocks * BLOCK, width), dtype=torch.int16
    ).view(dtype)
    # The kernels read device rows from a paged cache: a [blocks, 64, width] view.
    device_sources = {
        d: device_source_cpu.to(d).view(-1, BLOCK, width) for d in devices
    }
    plans = {
        d: tuple(t.to(d) for t in (row_ids, dst_rows, miss_mask, device_rows))
        for d in devices
    }
    staged = {
        d: torch.full((num_blocks, BLOCK, width), 7, dtype=torch.int16, device=d).view(
            dtype
        )
        for d in devices
    }
    group = _Group(devices, int(staged_rows * landing_fraction), width, dtype)
    expected = _unsharded(
        host.view(torch.int16),
        row_ids,
        dst_rows,
        miss_mask,
        device_source_cpu.view(torch.int16),
        device_rows,
    )
    return ops, devices, host, plans, device_sources, staged, group, expected


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("landing_fraction", [1.0, 0.4])
def test_kernels_match_unsharded_staging(world, landing_fraction):
    ops, devices, host, plans, sources, staged, group, expected = _setup(
        world, landing_fraction=landing_fraction
    )
    for _ in range(3):  # pads and counters reset themselves between calls
        _run_group(ops, group, host, plans, sources, staged, 10**10)
        for d in devices:
            got = staged[d].view(torch.int16).view(-1, staged[d].shape[-1]).cpu()
            assert torch.equal(got, expected), d
    for d in devices:
        stats = dict(zip(STAT_NAMES, group.stats[d].tolist()))
        assert (
            stats["calls"] == 3
            and stats["plan_mismatches"] == 0
            and stats["timeouts"] == 0
        ), stats
        assert stats["fallback_rows"] == 0, stats
        assert group.pads[d].tolist() == [0] * world


@pytest.mark.parametrize("world", [2, 4])
def test_kernels_land_every_host_row_when_landing_fits_the_host_rows(world):
    ops, devices, host, plans, sources, staged, group, expected = _setup(world)
    num_host = int(plans[devices[0]][2].sum())
    group.landing_rows = num_host  # fewer than the staged rows
    _run_group(ops, group, host, plans, sources, staged, 10**10)
    for d in devices:
        got = staged[d].view(torch.int16).view(-1, staged[d].shape[-1]).cpu()
        assert torch.equal(got, expected), d
        stats = dict(zip(STAT_NAMES, group.stats[d].tolist()))
        assert stats["overflow_rows"] == 0 and stats["fallback_rows"] == 0, stats
        assert stats["owned_rows"] + stats["landing_rows"] == num_host, stats


def test_kernels_fall_back_to_host_on_a_plan_mismatch():
    world = 2
    ops, devices, host, plans, sources, staged, group, expected = _setup(world)
    # Rank 1 plans one more host block than rank 0: their fingerprints differ.
    row_ids, dst_rows, miss_mask, device_rows = (t.clone() for t in plans[1])
    first_device_block = int((miss_mask.reshape(-1) == 0).nonzero()[0]) // BLOCK
    miss_mask.view(-1)[
        first_device_block * BLOCK : (first_device_block + 1) * BLOCK
    ] = 1
    plans[1] = (row_ids, dst_rows, miss_mask, device_rows)
    _run_group(ops, group, host, plans, sources, staged, 10**10)
    for d in devices:
        r_ids, r_dst, r_mask, r_dev = (t.cpu() for t in plans[d])
        want = _unsharded(
            host.view(torch.int16),
            r_ids,
            r_dst,
            r_mask,
            sources[d].cpu().view(torch.int16).view(-1, host.shape[-1]),
            r_dev,
        )
        got = staged[d].view(torch.int16).view(-1, host.shape[-1]).cpu()
        assert torch.equal(got, want), d
        stats = dict(zip(STAT_NAMES, group.stats[d].tolist()))
        assert stats["plan_mismatches"] == 1 and stats["fallback_rows"] > 0, stats


def test_kernels_fall_back_to_host_when_a_peer_never_signals():
    world = 2
    ops, devices, host, plans, sources, staged, group, expected = _setup(world)
    _run_group(ops, group, host, plans, sources, staged, 50_000_000, skip=(1,))
    got = staged[0].view(torch.int16).view(-1, host.shape[-1]).cpu()
    assert torch.equal(got, expected)
    stats = dict(zip(STAT_NAMES, group.stats[0].tolist()))
    assert stats["timeouts"] >= 1 and stats["fallback_rows"] > 0, stats
