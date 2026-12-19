# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded HiSparse prefill staging across TP ranks (experiment, AIA-4490).

With ``VLLM_HISPARSE_SHARDED_STAGING=1``, each host row of a staged prefill is
read from host memory by one TP rank instead of by every rank:

- Every rank builds the same staging plan from scheduler data, and every rank
  can read the same host rows (MLA KV is replicated across TP ranks).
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
kernels. ``VLLM_HISPARSE_SHARDED_STAGING=check`` also stages without sharding
and compares the bytes of every staged row (slow: it synchronizes). With
``VLLM_HISPARSE_SHARDED_STAGING=1``, the same check runs while the file named by
``VLLM_HISPARSE_SHARDED_STAGING_CHECK_FILE`` exists. The check is local to each
rank, so ranks may switch it at different times.
"""

from __future__ import annotations

import os
import time
import weakref
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.hisparse.backend import HiSparseBackend
    from vllm.v1.hisparse.runtime import HiSparsePrefillStagingPlan

logger = init_logger(__name__)

# Kernel stats slots (csrc/hisparse_kernels.cu).
STAT_NAMES = (
    "calls",
    "owned_rows",
    "overflow_rows",
    "landing_rows",
    "fallback_rows",
    "plan_mismatches",
    "timeouts",
)
_MAX_WORLD = 8
_TIMEOUT_NS = 60_000_000_000
_LOG_EVERY_CALLS = 1000
_CHECK_FILE_POLL_S = 0.5


def owner_of_host_rows(
    row_ids: torch.Tensor, block_size: int, world: int
) -> torch.Tensor:
    """The TP rank that reads each host row: its host block id modulo the TP size.

    The kernels use the same rule; this function is the reference for tests.
    """
    return torch.div(row_ids, block_size, rounding_mode="floor").remainder(world)


def host_slots_of(miss_mask: torch.Tensor) -> torch.Tensor:
    """Inclusive prefix sum of the host-row mask: a host row's landing slot is
    its value minus one. The kernels read it; every rank computes the same."""
    return torch.cumsum(miss_mask.reshape(-1), 0, dtype=torch.int32)


def reference_sharded_stage(
    host_rows: torch.Tensor,
    plan_row_ids: torch.Tensor,
    plan_dst_rows: torch.Tensor,
    plan_miss_mask: torch.Tensor,
    device_source: torch.Tensor | None,
    device_rows: torch.Tensor | None,
    world: int,
    block_size: int,
    landing_rows: int,
    staged_rows: int,
) -> list[torch.Tensor]:
    """Pure-torch model of the two kernels on `world` ranks (for tests).

    Returns every rank's staged rows `[staged_rows, row_width]`. Rank r writes
    its device rows, its own host rows, and the overflow rows; it receives the
    other host rows from their owners' pushes into its landing buffer.
    """
    row_width = host_rows.shape[1]
    row_ids = plan_row_ids.reshape(-1).long()
    dst = plan_dst_rows.reshape(-1).long()
    mask = plan_miss_mask.reshape(-1) != 0
    owners = owner_of_host_rows(row_ids, block_size, world)
    slots = host_slots_of(plan_miss_mask.reshape(-1).int()).long() - 1
    landing = [
        torch.zeros(landing_rows, row_width, dtype=host_rows.dtype)
        for _ in range(world)
    ]
    staged = []
    for _ in range(world):
        out = torch.zeros(staged_rows, row_width, dtype=host_rows.dtype)
        if device_source is not None and device_rows is not None:
            keep = ~mask
            cols = torch.nonzero(keep).flatten()
            out[cols] = device_source[device_rows.reshape(-1)[cols].long()]
        staged.append(out)
    for col in torch.nonzero(mask).flatten().tolist():
        g, d, owner = int(row_ids[col]), int(dst[col]), int(owners[col])
        slot = int(slots[col])
        if g < 0 or d < 0 or d >= staged_rows:
            continue
        if slot >= landing_rows:
            for rank in range(world):
                staged[rank][d] = host_rows[g]
            continue
        staged[owner][d] = host_rows[g]
        for rank in range(world):
            if rank != owner:
                landing[rank][slot] = host_rows[g]
    for rank in range(world):
        for col in torch.nonzero(mask).flatten().tolist():
            g, d, owner = int(row_ids[col]), int(dst[col]), int(owners[col])
            slot = int(slots[col])
            if g < 0 or d < 0 or d >= staged_rows or slot >= landing_rows:
                continue
            if owner == rank:
                continue
            staged[rank][d] = landing[rank][slot]
    return staged


class ShardedStaging:
    """Landing buffers, pads and counters of one TP group (one per process)."""

    def __init__(self, landing_rows: int, row_bytes: int, union_rows: int = 0) -> None:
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
        self.stats = torch.zeros(8, dtype=torch.int64, device=self.device)
        self.timeout_ns = _TIMEOUT_NS
        # Union-only staging (AIA-4785): the landing buffer is its compact
        # buffer; the mask exchange has its own symmetric buffers.
        self.union = None
        self.union_stats = torch.zeros(8, dtype=torch.int64, device=self.device)
        if union_rows:
            from vllm.v1.hisparse.union_load import UnionBuffers

            self.union = UnionBuffers(workspace, self.world, self.rank, union_rows)
        self._stats_host = torch.zeros(8, dtype=torch.int64, pin_memory=True)
        self._calls = 0
        self._check_always = envs.VLLM_HISPARSE_SHARDED_STAGING == "check"
        self._check_file = envs.VLLM_HISPARSE_SHARDED_STAGING_CHECK_FILE
        self._check = self._check_always
        self._check_polled = 0.0
        self._check_calls = 0
        self._check_bad_calls = 0
        # The host slots of the current plan, per host-row mask.
        self._slots_plan: weakref.ref | None = None
        self._slots: dict[int, torch.Tensor] = {}
        logger.info(
            "HiSparse sharded staging: TP rank %d of %d, landing %.1f MiB "
            "(%d rows of %d B), check=%s, check file=%r.",
            self.rank,
            self.world,
            self.landing_bytes / 2**20,
            landing_rows,
            row_bytes,
            self._check_always,
            self._check_file,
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

    def _checking(self) -> bool:
        if self._check_always or not self._check_file:
            return self._check_always
        now = time.monotonic()
        if now - self._check_polled > _CHECK_FILE_POLL_S:
            self._check_polled = now
            self._check = os.path.exists(self._check_file)
        return self._check

    def stage(
        self,
        cache_ops: Any,
        backend: HiSparseBackend,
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
            self.stats,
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
            self.stats,
            _TIMEOUT_NS,
        )
        self._calls += 1
        if self._checking():
            self._compare(cache_ops, backend, host_cache, staged, plan, device_cache)
        if self._calls % _LOG_EVERY_CALLS == 1:
            self._log_stats()

    def _compare(
        self,
        cache_ops: Any,
        backend: HiSparseBackend,
        host_cache: torch.Tensor,
        staged: torch.Tensor,
        plan: HiSparsePrefillStagingPlan,
        device_cache: torch.Tensor | None,
    ) -> None:
        row_width = staged.shape[-1]
        expected = torch.empty_like(staged)
        rows = staged.view(-1, row_width)
        expected_rows = expected.view(-1, row_width)
        if plan.device_rows is not None and device_cache is not None:
            backend.gather_device_rows(device_cache, expected_rows, plan.device_rows)
            compared = torch.ones(rows.shape[0], dtype=torch.bool, device=rows.device)
        else:
            compared = torch.zeros(rows.shape[0], dtype=torch.bool, device=rows.device)
            dst = plan.dst_rows.reshape(-1)[plan.miss_mask.reshape(-1) != 0]
            compared[dst.long()] = True
        cache_ops.hisparse_gather_plan(
            host_cache, expected, plan.row_ids, plan.dst_rows, plan.miss_mask
        )
        width16 = row_width * staged.element_size() // 2
        differ = (
            rows.view(torch.int16).view(-1, width16)
            != expected_rows.view(torch.int16).view(-1, width16)
        ).any(dim=1)
        bad = int((differ & compared).sum().item())
        self._check_calls += 1
        if bad:
            self._check_bad_calls += 1
            logger.warning(
                "HiSparse sharded staging check: TP rank %d call %d: %d of %d "
                "compared rows differ (stats %s).",
                self.rank,
                self._calls,
                bad,
                int(compared.sum().item()),
                dict(zip(STAT_NAMES, self.stats.tolist())),
            )
        if self._check_calls % 200 == 1 or bad:
            logger.info(
                "HiSparse sharded staging check: TP rank %d, %d calls checked, "
                "%d with differing rows; stats %s.",
                self.rank,
                self._check_calls,
                self._check_bad_calls,
                dict(zip(STAT_NAMES, self.stats.tolist())),
            )

    def _log_stats(self) -> None:
        # The previous snapshot: this call's copy lands asynchronously.
        previous = dict(zip(STAT_NAMES, self._stats_host.tolist()))
        self._stats_host.copy_(self.stats, non_blocking=True)
        logger.info(
            "HiSparse sharded staging stats: TP rank %d, %d calls so far; "
            "snapshot of an earlier call: %s.",
            self.rank,
            self._calls,
            previous,
        )


_sharded: ShardedStaging | None = None
_decided = False


def get_sharded_staging(cache_ops: Any, staged: torch.Tensor) -> ShardedStaging | None:
    """The process's sharded staging, or None when it is off or unsupported.

    The first call decides, on every TP rank at the same point (the first
    staged prefill), and allocates the symmetric buffers collectively.
    """
    global _sharded, _decided
    if _decided:
        return _sharded
    if envs.VLLM_HISPARSE_SHARDED_STAGING == "0":
        _decided = True
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    _decided = True
    from vllm.distributed import get_tp_group
    from vllm.v1.attention.ops.cp_common import direct_cp_enabled
    from vllm.v1.hisparse.backend import SHARD_OPS, UNION_OPS
    from vllm.v1.hisparse.union_load import union_load_enabled

    group = get_tp_group()
    reason = None
    if group.world_size < 2 or group.world_size > _MAX_WORLD:
        reason = f"TP size {group.world_size} is not in 2..{_MAX_WORLD}"
    elif not all(hasattr(cache_ops, name) for name in SHARD_OPS):
        reason = f"the HiSparse ops library has no {SHARD_OPS}"
    elif not direct_cp_enabled(group, torch.bfloat16, None):
        reason = "the TP group has no symmetric memory"
    if reason is not None:
        logger.warning("HiSparse sharded staging is off: %s.", reason)
        return None
    row_bytes = staged.shape[-1] * staged.element_size()
    landing_rows = envs.VLLM_HISPARSE_SHARDED_STAGING_ROWS
    union_rows = 0
    if union_load_enabled():
        if all(hasattr(cache_ops, name) for name in UNION_OPS):
            union_rows = landing_rows
        else:
            logger.warning(
                "HiSparse union loading is off: the ops library has no %s.",
                UNION_OPS,
            )
    _sharded = ShardedStaging(landing_rows, row_bytes, union_rows)
    return _sharded
