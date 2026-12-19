# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded HiSparse prefill staging across TP ranks.

Each host row of a staged prefill is read from host memory by one TP rank
instead of by every rank:

- Every rank builds the same staging plan from scheduler data, and every rank
  can read the same host rows: MLA KV is replicated across TP ranks. Sparse GQA
  KV is not, so its layers stage unsharded.
- The owner of a host row, ``(host row // block_size) % tp_size`` (its host
  block id modulo the TP size), copies it into its own staging buffer and into
  the landing buffer of every peer, at the row's host slot: its index among
  the plan's host rows (a prefix sum of the plan's host-row mask, the same on
  every rank). So the landing buffer holds host rows only; device rows use no
  landing space. The landing buffers are symmetric memory; the stores go over
  NVLink. Host rows past the landing capacity are read by every rank.
- The owner then signals the peers with its plan fingerprint. Each rank copies
  its device rows, waits for every peer, and copies the other ranks' rows from
  its landing buffer. If a fingerprint differs or a peer does not signal in
  time, the rank reads those rows from host memory itself.

The two kernels replace the device-row ``index_select`` and
``hisparse_gather_plan`` of the unsharded path, so a layer still launches two
kernels.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.worker.ubatching import dbo_current_ubatch_context

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparsePrefillStagingPlan

logger = init_logger(__name__)

_MAX_WORLD = 8
_TIMEOUT_NS = 60_000_000_000
# Host rows of a staged layer that have a landing slot in every rank's landing
# buffer (symmetric memory, rows x KV row bytes). Host rows past it are read
# from the host by every rank.
_LANDING_ROWS = 262144


def host_slots_of(miss_mask: torch.Tensor) -> torch.Tensor:
    """Inclusive prefix sum of the host-row mask: a host row's landing slot is
    its value minus one. The kernels read it; every rank computes the same."""
    return torch.cumsum(miss_mask.reshape(-1), 0, dtype=torch.int32)


class ShardedStaging:
    """Landing buffers and pads of one TP group (one per process)."""

    def __init__(self, landing_rows: int, row_bytes: int) -> None:
        from vllm.distributed import get_tp_group
        from vllm.v1.attention.ops.cp_common import DirectCPWorkspace

        group = get_tp_group()
        self.rank = group.rank_in_group
        self.world = group.world_size
        self.device = torch.device("cuda", torch.accelerator.current_device_index())
        self.landing_bytes = landing_rows * row_bytes
        workspace = DirectCPWorkspace(group.device_group, self.device, 1)
        self.landing, landing_ptrs = workspace._allocate(
            (1, self.landing_bytes), torch.uint8
        )
        self.pads, pad_ptrs = workspace._allocate((1, self.world), torch.int64)
        self._workspace = workspace  # keeps the peer views and handles alive
        peers = [r for r in range(self.world) if r != self.rank]
        self.peers = torch.tensor(peers, dtype=torch.int32, device=self.device)
        self.peer_landing = landing_ptrs[0, peers].contiguous()
        self.peer_pads = pad_ptrs[0, peers].contiguous()
        self.landing = self.landing[0]
        self.pads = self.pads[0]
        self.state = torch.zeros(8, dtype=torch.int64, device=self.device)
        # The host slots of the current plan, per host-row mask.
        self._slots_plan: weakref.ref | None = None
        self._slots: dict[int, torch.Tensor] = {}
        logger.info(
            "HiSparse sharded staging: TP rank %d of %d, landing %.1f MiB "
            "(%d rows of %d B).",
            self.rank,
            self.world,
            self.landing_bytes / 2**20,
            landing_rows,
            row_bytes,
        )

    def landing_rows(self, row_bytes: int) -> int:
        return self.landing_bytes // row_bytes

    def host_slots(self, plan: HiSparsePrefillStagingPlan) -> torch.Tensor:
        """The plan's host slots, computed once per plan and host-row mask (one
        per device group per step)."""
        if self._slots_plan is None or self._slots_plan() is not plan:
            self._slots_plan = weakref.ref(plan)
            self._slots = {}
        key = plan.miss_mask.data_ptr()
        slots = self._slots.get(key)
        if slots is None:
            slots = self._slots[key] = host_slots_of(plan.miss_mask)
        return slots

    def stage(
        self,
        cache_ops: Any,
        host_cache: torch.Tensor,
        staged: torch.Tensor,
        plan: HiSparsePrefillStagingPlan,
        device_cache: torch.Tensor | None,
    ) -> None:
        """Fill `staged` as the unsharded path does (device rows + host rows)."""
        row_width = staged.shape[-1]
        row_bytes = row_width * staged.element_size()
        landing_rows = self.landing_rows(row_bytes)
        device_rows = plan.device_rows if device_cache is not None else None
        row_ids = plan.row_ids.reshape(-1)
        dst_rows = plan.dst_rows.reshape(-1)
        miss_mask = plan.miss_mask.reshape(-1)
        host_slots = self.host_slots(plan)
        cache_ops.hisparse_shard_push(
            host_cache,
            staged,
            row_ids,
            dst_rows,
            miss_mask,
            host_slots,
            self.peer_landing,
            self.peer_pads,
            self.rank,
            self.world,
            plan.block_size,
            landing_rows,
            self.state,
            _TIMEOUT_NS,
        )
        cache_ops.hisparse_shard_wait_copy(
            host_cache,
            self.landing,
            staged,
            device_cache if device_rows is not None else None,
            device_rows,
            row_ids,
            dst_rows,
            miss_mask,
            host_slots,
            self.pads,
            self.peers,
            self.rank,
            self.world,
            plan.block_size,
            landing_rows,
            self.state,
            _TIMEOUT_NS,
        )


_sharded: ShardedStaging | None = None
_decided = False


def get_sharded_staging(staged: torch.Tensor) -> ShardedStaging | None:
    """The process's sharded staging, or None when there is no TP group or it
    cannot use it.

    The first call with a TP group decides, on every TP rank at the same point
    (the first staged prefill), and allocates the symmetric buffers
    collectively. DBO microbatches stage unsharded: they interleave layer by
    layer, and the TP ranks must run the sharded calls in one order.
    """
    global _sharded, _decided
    if not current_platform.is_cuda() or dbo_current_ubatch_context() is not None:
        return None
    if _decided:
        return _sharded
    from vllm.distributed.parallel_state import model_parallel_is_initialized

    if torch.cuda.is_current_stream_capturing() or not model_parallel_is_initialized():
        return None
    _decided = True
    from vllm.distributed import get_tp_group
    from vllm.v1.attention.ops.cp_common import direct_cp_enabled

    group = get_tp_group()
    reason = None
    if group.world_size < 2 or group.world_size > _MAX_WORLD:
        reason = f"TP size {group.world_size} is not in 2..{_MAX_WORLD}"
    elif not direct_cp_enabled(group, torch.bfloat16, None):
        reason = "the TP group has no symmetric memory"
    if reason is not None:
        logger.info("HiSparse sharded staging is off: %s.", reason)
        return None
    row_bytes = staged.shape[-1] * staged.element_size()
    _sharded = ShardedStaging(_LANDING_ROWS, row_bytes)
    return _sharded
