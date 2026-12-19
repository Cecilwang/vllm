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
