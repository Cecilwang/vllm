# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Union-only prefill staging on the sharded component (experiment, AIA-4785).

With ``VLLM_HISPARSE_UNION_LOAD=1`` (it needs sharded staging,
``VLLM_HISPARSE_SHARDED_STAGING=1``), a staged prefill layer copies only the
rows of the step's top-k union, not every row of the step's contexts:

- Per index group and step: the top-k, already converted to staged rows,
  marks a local union mask. Each rank pushes its mask to every rank
  (symmetric memory), and after one barrier the ranks OR the masks, so every
  rank has the same union also under ShardQ (each rank then has the top-k of
  its own tokens only). The prefix sum of the union gives each union row its
  slot, and the top-k is remapped to the slots.
- Per layer: the owner of a union host row writes it into the compact buffer
  of every rank at its slot. Each rank waits for its peers and then copies its
  own union device rows. The compact buffer is the sharded landing buffer; it
  is the attention's KV source, so no row is copied twice.

A step whose staged rows exceed the compact buffer uses sharded full staging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparsePrefillStagingPlan
    from vllm.v1.hisparse.sharded_staging import ShardedStaging

_BLOCK = 1024
UNION_STAT_NAMES = (
    "calls",
    "owned_rows",
    "device_rows",
    "unused",
    "fallback_rows",
    "plan_mismatches",
    "timeouts",
)


def union_load_enabled() -> bool:
    return envs.VLLM_HISPARSE_UNION_LOAD != "0"


@triton.jit
def _union_mark_kernel(topk_ptr, total, mask_ptr, BLOCK: tl.constexpr):
    """mask[row] = 1 for every valid (>= 0) staged row of the top-k."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < total
    rows = tl.load(topk_ptr + offs, mask=valid, other=-1)
    ones = tl.full([BLOCK], 1, tl.uint8)
    tl.store(mask_ptr + rows, ones, mask=valid & (rows >= 0))


@triton.jit
def _union_push_kernel(src_ptr, words, dst_ptrs, dst_offset, BLOCK: tl.constexpr):
    """Copy `words` int32 words of the local mask to word `dst_offset` of rank
    program_id(1)'s receive buffer."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < words
    vals = tl.load(src_ptr + offs, mask=valid)
    dst = tl.load(dst_ptrs + tl.program_id(1)).to(tl.pointer_type(tl.int32))
    tl.store(dst + dst_offset + offs, vals, mask=valid)


@triton.jit
def _union_remap_kernel(topk_ptr, slots_ptr, out_ptr, total, BLOCK: tl.constexpr):
    """Out = slot of each staged row of the top-k (slots is the inclusive
    prefix sum of the union mask), -1 where the top-k is -1."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < total
    rows = tl.load(topk_ptr + offs, mask=valid, other=-1)
    has = valid & (rows >= 0)
    slots = tl.load(slots_ptr + rows, mask=has, other=0) - 1
    tl.store(out_ptr + offs, tl.where(has, slots, -1), mask=valid)


def union_mask_of(staged_topk: torch.Tensor, num_staged: int) -> torch.Tensor:
    """Reference: the local union mask [num_staged] (uint8) of a staged top-k."""
    mask = torch.zeros(num_staged, dtype=torch.uint8, device=staged_topk.device)
    rows = staged_topk.reshape(-1)
    mask[rows[rows >= 0].long()] = 1
    return mask


def remap_to_union_slots(
    staged_topk: torch.Tensor, slots: torch.Tensor
) -> torch.Tensor:
    """Reference of the remap: slot of each staged row, -1 stays -1."""
    rows = staged_topk.long()
    return torch.where(rows >= 0, slots[rows.clamp(min=0)] - 1, -1).to(torch.int32)


@dataclass(slots=True)
class PrefillUnion:
    """One index group's union for one step, the same on every TP rank."""

    num_staged: int
    union_mask: torch.Tensor  # [num_staged] uint8
    union_slots: torch.Tensor  # [num_staged] int32, inclusive prefix sum
    compact_topk: torch.Tensor  # the staged top-k remapped to union slots


class UnionBuffers:
    """The mask exchange buffers (symmetric memory) of one TP group."""

    def __init__(self, workspace: Any, world: int, rank: int, capacity_rows: int):
        self.world = world
        self.rank = rank
        # Whole int32 words per rank's mask.
        self.words = -(-capacity_rows // 4)
        recv, recv_ptrs = workspace._allocate((1, world, self.words * 4), torch.uint8)
        self.recv = recv[0]
        self.recv_ptrs = recv_ptrs[0].contiguous()
        self.handle = workspace._allocations[-1][1]
        self.local = torch.zeros(
            self.words * 4, dtype=torch.uint8, device=self.recv.device
        )

    def build(self, staged_topk: torch.Tensor, num_staged: int) -> PrefillUnion:
        """Mark, exchange and OR the masks, then the slots and the remap."""
        words = -(-num_staged // 4)
        local = self.local[: words * 4]
        local.zero_()
        total = staged_topk.numel()
        _union_mark_kernel[(triton.cdiv(total, _BLOCK),)](
            staged_topk, total, local, BLOCK=_BLOCK
        )
        _union_push_kernel[(triton.cdiv(words, _BLOCK), self.world)](
            local.view(torch.int32),
            words,
            self.recv_ptrs,
            self.rank * self.words,
            BLOCK=_BLOCK,
        )
        # Every rank's mask is in every rank's receive buffer after it.
        self.handle.barrier(channel=0)
        union = self.recv[:, :num_staged].amax(dim=0)
        slots = torch.cumsum(union, 0, dtype=torch.int32)
        compact_topk = torch.empty_like(staged_topk)
        _union_remap_kernel[(triton.cdiv(total, _BLOCK),)](
            staged_topk, slots, compact_topk, total, BLOCK=_BLOCK
        )
        return PrefillUnion(num_staged, union, slots, compact_topk)


def stage_union_rows(
    sharded: ShardedStaging,
    cache_ops: Any,
    host_cache: torch.Tensor,
    plan: HiSparsePrefillStagingPlan,
    device_cache: torch.Tensor | None,
    union: PrefillUnion,
    kv_dtype: torch.dtype,
) -> torch.Tensor:
    """Copy one layer's union rows into the compact buffer; return it as a
    paged cache [blocks, block_size, row_width] for the attention."""
    row_width = host_cache.shape[-1]
    row_bytes = row_width * host_cache.element_size()
    compact_rows = sharded.landing_rows(row_bytes)
    device_rows = plan.device_rows if device_cache is not None else None
    row_ids = plan.row_ids.reshape(-1)
    miss_mask = plan.miss_mask.reshape(-1)
    cache_ops.hisparse_union_push(
        host_cache,
        sharded.landing,
        row_ids,
        miss_mask,
        union.union_mask,
        union.union_slots,
        sharded.peer_landing,
        sharded.peer_pads,
        sharded.rank,
        sharded.world,
        plan.block_size,
        compact_rows,
        sharded.state,
        sharded.union_stats,
        sharded.timeout_ns,
    )
    cache_ops.hisparse_union_wait_copy(
        host_cache,
        sharded.landing,
        device_cache if device_rows is not None else None,
        device_rows,
        row_ids,
        miss_mask,
        union.union_mask,
        union.union_slots,
        sharded.pads,
        sharded.peers,
        sharded.rank,
        sharded.world,
        plan.block_size,
        compact_rows,
        sharded.state,
        sharded.union_stats,
        sharded.timeout_ns,
    )
    blocks = compact_rows // plan.block_size
    return (
        sharded.landing[: blocks * plan.block_size * row_bytes]
        .view(kv_dtype)
        .view(blocks, plan.block_size, row_width)
    )


# --------------------------------------------------------------------------
# Debug only (AIA-4785): the check mode and the union counter log.

_LOG_EVERY_BUILDS = 500


class UnionCheck:
    """VLLM_HISPARSE_UNION_LOAD=check: per layer, compare the union path with
    full staging. The attention reads the same rows in the same top-k order in
    both paths, so the rows, the remap and the attention output are compared
    for equality; the output's largest absolute difference is also logged."""

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.layers = 0
        self.bad_rows = 0
        self.bad_remap = 0
        self.out_diff_layers = 0
        self.out_max_abs = 0.0
        self.union_rows = 0
        self.staged_rows = 0

    def check(
        self,
        impl: Any,
        cache: Any,
        host_cache: torch.Tensor,
        plan: HiSparsePrefillStagingPlan,
        union: PrefillUnion,
        compact_cache: torch.Tensor,
        staged_topk: torch.Tensor,
        valid_counts: torch.Tensor,
        q_prefill: Any,
        prefill_out: torch.Tensor,
        layer: Any,
        block_size: int,
    ) -> None:
        from vllm.logger import init_logger

        logger = init_logger(__name__)
        runtime = cache.runtime
        row_width = host_cache.shape[-1]
        num_blocks = plan.row_ids.shape[1] // plan.block_size
        ref = torch.empty(
            (max(num_blocks, 4), plan.block_size, row_width),
            dtype=host_cache.dtype,
            device=compact_cache.device,
        )[:num_blocks]
        if plan.device_rows is not None and cache.view is not None:
            runtime.backend.gather_device_rows(
                cache.view.cache, ref.view(-1, row_width), plan.device_rows
            )
        runtime.cache_ops.hisparse_gather_plan(
            host_cache.view(-1, row_width),
            ref,
            plan.row_ids,
            plan.dst_rows,
            plan.miss_mask,
        )
        rows = torch.nonzero(union.union_mask).flatten()
        width16 = row_width * host_cache.element_size() // 2
        got = compact_cache.view(-1, row_width)[union.union_slots[rows].long() - 1]
        want = ref.view(-1, row_width)[rows]
        bad_rows = int(
            (
                got.view(torch.int16).view(-1, width16)
                != want.view(torch.int16).view(-1, width16)
            )
            .any(dim=1)
            .sum()
            .item()
        )
        bad_remap = int(
            (remap_to_union_slots(staged_topk, union.union_slots) != union.compact_topk)
            .sum()
            .item()
        )
        ref_out, _ = impl._forward_mqa_kernel(
            q_prefill,
            ref,
            staged_topk,
            valid_counts,
            layer=layer,
            block_size=block_size,
            is_decode=False,
        )
        diff = (prefill_out.float() - ref_out.float()).abs()
        max_abs = float(diff.max().item()) if diff.numel() else 0.0
        self.layers += 1
        self.bad_rows += bad_rows
        self.bad_remap += bad_remap
        self.out_diff_layers += int(max_abs > 0)
        self.out_max_abs = max(self.out_max_abs, max_abs)
        self.union_rows += int(rows.numel())
        self.staged_rows += union.num_staged
        if bad_rows or bad_remap or self.layers % 200 == 1:
            logger.info(
                "HiSparse union check: TP rank %d, %d layers checked; rows that "
                "differ %d, remap entries that differ %d, layers whose attention "
                "output differs %d, largest abs difference %g; union rows %.1f%% "
                "of staged rows.",
                self.rank,
                self.layers,
                self.bad_rows,
                self.bad_remap,
                self.out_diff_layers,
                self.out_max_abs,
                100.0 * self.union_rows / max(self.staged_rows, 1),
            )


_check: UnionCheck | None = None
_builds = 0
_union_host = torch.zeros(1)


def union_check_enabled() -> bool:
    return envs.VLLM_HISPARSE_UNION_LOAD == "check"


def union_checker(rank: int) -> UnionCheck:
    global _check
    if _check is None:
        _check = UnionCheck(rank)
    return _check


def log_union_build(sharded: ShardedStaging, union: PrefillUnion) -> None:
    """Every _LOG_EVERY_BUILDS builds: the union counters and the union share
    of a recent build (copied without a sync, so one interval late)."""
    global _builds, _union_host
    from vllm.logger import init_logger

    _builds += 1
    if _builds % _LOG_EVERY_BUILDS != 1:
        return
    if _union_host.device.type != "cpu" or not _union_host.is_pinned():
        _union_host = torch.zeros(10, dtype=torch.int64, pin_memory=True)
    previous = _union_host.tolist()
    _union_host[:8].copy_(sharded.union_stats, non_blocking=True)
    _union_host[8:9].copy_(union.union_slots[-1:].to(torch.int64), non_blocking=True)
    _union_host[9] = union.num_staged
    init_logger(__name__).info(
        "HiSparse union stats: TP rank %d, %d builds so far; snapshot of an "
        "earlier build: %s; union rows %d of %d staged rows.",
        sharded.rank,
        _builds,
        dict(zip(UNION_STAT_NAMES, previous[:7])),
        previous[8],
        previous[9],
    )
