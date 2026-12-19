# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental SSD tier under the HiSparse host pool.

A sealed, host-synced host page can be written to an SSD file. Once the write
is done, decode reads the page's rows from the file instead of host memory:
after the residency resolver, the group leader splits each step's swap plan
into rows that stay on the host and rows on SSD, packs the SSD rows into
aligned O_DIRECT reads into a pinned staging buffer, and the gather copies
them from there into the hot buffer. The reads are submitted by the GPU
through `SSDIOEngine`, so a decode step stays CUDA-graph capturable.

This first version is a shadow tier: the host copy of a page on SSD is kept,
so host capacity does not change. It measures the cost of SSD reads on the
decode path and keeps every other reader (prefill staging, KV-sharing layers,
plan overflow) correct. Freeing host pages is the next step.

File layout: extents of ``num_layers`` pages of ``block_size`` rows each, so
one page of one layer is contiguous and a page write is one sequential write.
The host writer gives each page it writes a free extent and reports it with
the page; every rank maps host blocks to extents (`extent_of`). An extent is
used again after its host block is given out again (`HiSparseSSDSpace`).

The read side is built when the HiSparse caches are bound, before CUDA graph
capture (`attach_hisparse_ssd_tier`), so full decode graphs read SSD.
"""

from __future__ import annotations

import contextlib
import fcntl
import glob
import heapq
import math
import os
import queue
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.hisparse.types import ACTIVE_TAIL_PAGES

if TYPE_CHECKING:
    from vllm.v1.hisparse.coordinator import HiSparseCoordinator
    from vllm.v1.hisparse.runtime import HiSparseRuntime
    from vllm.v1.hisparse.ssd_io import SSDIOEngine

logger = init_logger(__name__)

# Sorts after every host row.
_NOT_ON_SSD = 1 << 62
# HiSparseSSDReadPlan.stats entries.
SSD_STAT_NAMES = (
    "ssd_entries",  # swap entries whose page is on SSD
    "ssd_served_entries",  # of those, read from SSD this step
    "ssd_unique_rows",
    "ssd_runs",  # packed reads before the staging limit
    "ssd_reads",  # packed reads submitted, per layer
    "ssd_read_bytes",  # bytes per layer
    "ssd_overflow_entries",  # entries left to the host copy: staging full
    "ssd_plans",
    # Order-free hash of every swap entry (request row, host row). TP ranks
    # with the same swap plans report the same value.
    "swap_entry_hash",
    "swap_entries",  # every host-to-GPU swap entry, host and SSD (same unit)
    "verify_checked",  # SSD-served entries compared with the host copy
    "verify_mismatch",  # of those, rows that differ from the host copy
    # Order-free hash of every swap entry (host row, hot row): the slot plan.
    "swap_slot_hash",
    # Hashes of the step's logical top-k (request row, token), the resolver's
    # input: order-free, and weighted by each entry's top-k position.
    "topk_set_hash",
    "topk_order_hash",
)
_STAT = {name: i for i, name in enumerate(SSD_STAT_NAMES)}
# Odd 64-bit multiplier for swap_entry_hash (wraps in int64).
_HASH_MULTIPLIER = -7046029254386353131  # 0x9E3779B97F4A7C15


@dataclass(frozen=True)
class HiSparseSSDConfig:
    """The ``ssd`` entry of the HiSparseConnector ``kv_connector_extra_config``.

    Example::

        {
            "kv_connector": "HiSparseConnector",
            "kv_connector_extra_config": {
                "host_pool_gib": 160,
                "ssd": {
                    "path": "/data/hisparse-ssd",
                    "io_library": "/tmp/libhisparse_ssd_io.so",
                },
            },
        }
    """

    path: str
    """Directory for the tier's file, on a filesystem with O_DIRECT (not
    tmpfs). The file is created sparse, and its name is removed once every
    rank has it open, so its space comes back however the processes end. At
    start the writer removes tier files here that no live writer holds."""
    io_library: str
    """Library built from csrc/hisparse_ssd_io.cu."""
    io_mode: str = "threads"
    """How the engine serves reads: "threads" (a poller hands the reads to
    `io_threads` pread threads), "aio" (one thread submits Linux AIO and
    sleeps in io_getevents while reads are in flight), or "aio_spin" (aio
    that spins instead; experiments only). On om1-h200-004 (G1 r2, GPU
    submit) "threads" was the fastest from 8 to 512 reads per batch."""
    io_threads: int = 32
    """pread threads of io_mode "threads"."""
    poll_spin_us: int = 50_000
    """The serving thread spins this long after its last read before it
    sleeps in 20 us steps (one CPU core while decode reads)."""
    trace_entries: int = 0
    """Requests the engine keeps timestamps for (tests and profiling)."""
    read_alignment: int = 4096
    """O_DIRECT alignment of file offsets, lengths and host addresses. 512 is
    enough on most devices with 512 B logical blocks and reads fewer bytes."""
    read_window_rows: int = 16
    """A packed read covers the needed rows of one page of one layer inside
    one aligned window of this many rows."""
    staging_rows: int = 32768
    """Rows per layer for one step's SSD reads. Rows past it are read from
    the host copy (counted as overflow)."""
    keep_first_pages: int = 1
    """Placement: the first pages of a request (attention sinks) stay on the
    host only."""
    keep_recent_pages: int = 4
    """Placement: pages this close to the active tail stay on the host only."""
    max_demotions_per_step: int = 64
    """Placement: pages sent to SSD per scheduler step."""
    demote_every_pages: int = 1
    """Placement: send one in this many qualifying pages (by page index) to
    SSD, to set the share of decode reads that go to SSD."""
    write_mb_per_s: float = 256.0
    """Page writes are paced to this rate, so they take less read IOPS."""
    max_file_gib: float = 64.0
    """Pages on SSD at one time: the file has this many GiB of page extents,
    an extent is used again when its host block is given out again, and
    pages past it stay on the host."""
    min_free_gib: float = 200.0
    """Free space the tier leaves on the file's filesystem: it does not
    start, and stops taking new extents, below it."""
    verify: bool = False
    """After each SSD gather, compare every row read from SSD with its host
    copy (the shadow copy) and count the rows that differ (verify_mismatch
    in the stats line). Costs one more read of those rows from host memory."""
    stats_interval_s: float = 2.0
    """The stats line is logged at most this often, with the totals at its
    `at=` time (wall clock, seconds)."""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> HiSparseSSDConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown HiSparse SSD options: {sorted(unknown)}")
        for name in ("path", "io_library"):
            if not raw.get(name):
                raise ValueError(f"HiSparse SSD tier requires '{name}'")
        config = cls(**raw)
        if config.io_mode not in ("threads", "aio", "aio_spin"):
            raise ValueError(
                "HiSparse SSD io_mode must be 'threads', 'aio' or 'aio_spin'"
            )
        if config.io_threads <= 0:
            raise ValueError("HiSparse SSD io_threads must be positive")
        if config.poll_spin_us < 0 or config.trace_entries < 0:
            raise ValueError(
                "HiSparse SSD poll_spin_us and trace_entries must not be negative"
            )
        if config.max_file_gib <= 0 or config.min_free_gib < 0:
            raise ValueError(
                "HiSparse SSD max_file_gib must be positive and min_free_gib "
                "not negative"
            )
        alignment = config.read_alignment
        if alignment < 512 or alignment & (alignment - 1):
            raise ValueError(
                "HiSparse SSD read_alignment must be a power of two >= 512"
            )
        for name in (
            "read_window_rows",
            "staging_rows",
            "max_demotions_per_step",
            "demote_every_pages",
        ):
            if getattr(config, name) <= 0:
                raise ValueError(f"HiSparse SSD {name} must be positive")
        for name in ("keep_first_pages", "keep_recent_pages"):
            if getattr(config, name) < 0:
                raise ValueError(f"HiSparse SSD {name} must not be negative")
        if config.write_mb_per_s <= 0:
            raise ValueError("HiSparse SSD write_mb_per_s must be positive")
        if config.stats_interval_s <= 0:
            raise ValueError("HiSparse SSD stats_interval_s must be positive")
        if not isinstance(config.verify, bool):
            raise ValueError("HiSparse SSD verify must be true or false")
        return config


@dataclass(frozen=True)
class SSDReadGeometry:
    """Where host rows live in the tier's file, and how reads of them align.

    A read of rows that start ``delta`` bytes past an aligned offset lands so
    that its first row is a whole staging row: staging is a run of slots of
    ``slot_rows`` rows (``lcm(row_bytes, alignment)`` bytes), and the first
    row goes to row ``j`` of its first slot, the one row index in a slot whose
    byte offset is ``delta`` modulo the alignment.
    """

    row_bytes: int
    block_size: int
    num_layers: int
    alignment: int

    def __post_init__(self) -> None:
        if self.page_bytes % self.alignment:
            raise ValueError(
                f"HiSparse SSD pages ({self.block_size} rows of "
                f"{self.row_bytes} B) are not {self.alignment}-byte aligned; "
                "lower read_alignment."
            )

    @property
    def page_bytes(self) -> int:
        return self.block_size * self.row_bytes

    @property
    def extent_bytes(self) -> int:
        return self.num_layers * self.page_bytes

    @property
    def unit(self) -> int:
        return math.gcd(self.row_bytes, self.alignment)

    @property
    def slot_rows(self) -> int:
        return self.alignment // self.unit

    @property
    def slot_bytes(self) -> int:
        return self.slot_rows * self.row_bytes

    @property
    def row_inverse(self) -> int:
        """(row_bytes / unit)^-1 modulo slot_rows."""
        if self.slot_rows == 1:
            return 0
        return pow(self.row_bytes // self.unit, -1, self.slot_rows)

    def file_offset(self, host_block: int, layer: int, token: int) -> int:
        return (
            host_block * self.extent_bytes
            + layer * self.page_bytes
            + token * self.row_bytes
        )


class HiSparseSSDReadPlan:
    """Split one step's swap plan into host rows and packed SSD reads.

    Every operation has a fixed shape and reads no device value on the host,
    so `plan` can run inside a captured decode graph. Index groups run on
    their own copy streams, so each group owns one plan.
    """

    def __init__(
        self,
        geometry: SSDReadGeometry,
        *,
        max_rows: int,
        top_k: int,
        staging_slots: int,
        read_window_rows: int,
        device: torch.device | str,
    ) -> None:
        self.geometry = geometry
        self.max_rows = max_rows
        self.top_k = top_k
        self.staging_slots = staging_slots
        self.read_window_rows = read_window_rows
        n_max = max_rows * top_k
        self.n_max = n_max
        i32 = dict(dtype=torch.int32, device=device)
        i64 = dict(dtype=torch.int64, device=device)
        # Compact per-row SSD plan for the gather from staging. The trailing
        # element of each flat buffer is a sink for masked scatters.
        self._ssd_rows_flat = torch.zeros(n_max + 1, **i32)
        self._ssd_device_rows_flat = torch.zeros(n_max + 1, **i32)
        # The host row of each SSD entry (the shadow copy verify compares).
        self._ssd_host_rows_flat = torch.zeros(n_max + 1, **i32)
        self.ssd_counts = torch.zeros(max_rows, **i32)
        self._keep_rows_flat = torch.zeros(n_max + 1, **i32)
        self._keep_device_rows_flat = torch.zeros(n_max + 1, **i32)
        # One packed read per run; the layer's page offset and staging address
        # are added by `build_requests`.
        self.run_file_offset = torch.zeros(staging_slots + 1, **i64)
        self.run_staging_offset = torch.zeros(staging_slots + 1, **i64)
        self.run_bytes = torch.zeros(staging_slots + 1, **i64)
        self.io_count = torch.zeros(1, **i32)
        self.requests = torch.zeros(staging_slots + 1, 3, **i64)
        self.stats = torch.zeros(len(SSD_STAT_NAMES), **i64)
        self._columns = torch.arange(top_k, **i64)
        # Top-k hash keys: row + 1 per row, and top-k position + 1.
        self._row_key = torch.arange(1, max_rows + 1, **i32)
        self._column_weight = self._columns + 1
        self._run_index = torch.arange(staging_slots + 1, **i64)
        self._row_index = torch.arange(max_rows, **i64)
        self._row_base = self._row_index[:, None] * top_k
        self._sink = torch.full((1,), -1, **i64)
        # Rows of the step the plan was last made for (one per decode step).
        self.planned_rows: slice | None = None

    def ssd_rows(self, num_rows: int) -> torch.Tensor:
        return self._ssd_rows_flat[: num_rows * self.top_k].view(num_rows, self.top_k)

    def ssd_device_rows(self, num_rows: int) -> torch.Tensor:
        return self._ssd_device_rows_flat[: num_rows * self.top_k].view(
            num_rows, self.top_k
        )

    def ssd_host_rows(self, num_rows: int) -> torch.Tensor:
        return self._ssd_host_rows_flat[: num_rows * self.top_k].view(
            num_rows, self.top_k
        )

    def plan(
        self,
        host_rows: torch.Tensor,
        device_rows: torch.Tensor,
        counts: torch.Tensor,
        extent_of: torch.Tensor,
        topk_indices: torch.Tensor | None = None,
        num_valid_rows: torch.Tensor | None = None,
    ) -> None:
        """Move rows of SSD-resident pages from the swap plan to the SSD plan.

        Args:
            host_rows: [R, top_k] int32 host rows to swap in, compacted per
                row; rewritten in place to the rows that stay on the host.
            device_rows: [R, top_k] int32 hot rows they go to; rewritten with
                `host_rows`.
            counts: [R] int32 valid entries per row; rewritten.
            extent_of: [num_host_blocks] int32, the file extent of each page on
                SSD, -1 for pages only on the host.
            topk_indices: [R, top_k] int32 logical top-k the swap plan was
                resolved from (-1: none), for the top-k hashes only.
            num_valid_rows: [1] int32, rows of the step past padding.

        """
        geometry = self.geometry
        num_rows, top_k = host_rows.shape
        assert top_k == self.top_k and num_rows <= self.max_rows
        n = num_rows * top_k
        block_size = geometry.block_size
        row_bytes = geometry.row_bytes
        alignment = geometry.alignment
        slot_rows = geometry.slot_rows
        slots = self.staging_slots

        valid = self._columns[None, :] < counts[:, None]
        rows = host_rows.long()
        entry_hash = torch.where(
            valid,
            (rows * self.max_rows + self._row_index[:num_rows, None])
            * _HASH_MULTIPLIER,
            0,
        ).sum()
        slot_hash = torch.where(valid, (rows + 1) * (device_rows + 1), 0).sum()
        topk_set_hash = topk_order_hash = torch.zeros_like(entry_hash)
        if topk_indices is not None:
            assert topk_indices.shape == host_rows.shape
            in_step = topk_indices >= 0
            if num_valid_rows is not None:
                in_step &= self._row_index[:num_rows, None] < num_valid_rows
            # Below 2**31: tokens per request times rows per step.
            key = topk_indices * self.max_rows + self._row_key[:num_rows, None]
            key = torch.where(in_step, key, 0)
            topk_set_hash = key.sum()
            topk_order_hash = (key * self._column_weight).sum()
        blocks = torch.where(valid, rows // block_size, 0).clamp_(
            0, extent_of.numel() - 1
        )
        on_ssd = valid & (extent_of[blocks] >= 0)

        # Sorted SSD rows: duplicates and neighbours become adjacent.
        keys, order = torch.sort(
            torch.where(on_ssd, rows, _NOT_ON_SSD).flatten(), stable=True
        )
        sorted_on_ssd = keys < _NOT_ON_SSD
        previous = torch.cat((self._sink, keys[:-1]))
        new_row = sorted_on_ssd & (keys != previous)
        window = (keys % block_size) // self.read_window_rows
        same_run = (
            (previous >= 0)
            & (keys // block_size == previous // block_size)
            & (window == (previous % block_size) // self.read_window_rows)
        )
        new_run = new_row & ~same_run
        run_id = torch.cumsum(new_run, 0) - 1
        num_runs = new_run.sum()
        # A run takes at least one slot, so runs past `slots` cannot fit.
        run = torch.where(sorted_on_ssd & (run_id < slots), run_id, slots)
        first = torch.full_like(self.run_file_offset, _NOT_ON_SSD).scatter_reduce_(
            0, run, keys, "amin"
        )
        last = torch.full_like(self.run_file_offset, -1).scatter_reduce_(
            0, run, keys, "amax"
        )
        in_range = self._run_index < num_runs.clamp(max=slots)
        first = torch.where(in_range, first, 0)
        last = torch.where(in_range, last, 0)
        token = first % block_size
        run_rows = last - first + 1
        delta = (token * row_bytes) % alignment
        lead = ((delta // geometry.unit) * geometry.row_inverse) % slot_rows
        run_slots = torch.where(in_range, cdiv_tensor(lead + run_rows, slot_rows), 0)
        slot_end = torch.cumsum(run_slots, 0)
        slot_start = slot_end - run_slots
        fits = in_range & (slot_end <= slots)
        num_reads = fits.sum()

        # Rows of one run share a page; out-of-range runs read page 0's entry.
        run_extent = extent_of[(first // block_size).clamp_(0, extent_of.numel() - 1)]
        self.run_file_offset.copy_(
            run_extent.long() * geometry.extent_bytes + token * row_bytes - delta
        )
        self.run_staging_offset.copy_(
            slot_start * geometry.slot_bytes + lead * row_bytes - delta
        )
        read_bytes = round_up_tensor(delta + run_rows * row_bytes, alignment)
        self.run_bytes.copy_(torch.where(fits, read_bytes, 0))
        self.io_count.copy_(num_reads)

        # Each served entry reads its staging row.
        served_sorted = sorted_on_ssd & fits[run]
        staging_sorted = slot_start[run] * slot_rows + lead[run] + (keys - first[run])
        served = torch.zeros_like(served_sorted).scatter_(0, order, served_sorted)
        staging = torch.zeros_like(staging_sorted).scatter_(0, order, staging_sorted)
        served = served.view(num_rows, top_k)
        staging = staging.view(num_rows, top_k)

        row_base = self._row_base[:num_rows]
        sink = self.n_max
        position = torch.cumsum(served, 1) - 1
        target = torch.where(served, row_base + position, sink).flatten()
        self._ssd_rows_flat.scatter_(0, target, staging.to(torch.int32).flatten())
        self._ssd_device_rows_flat.scatter_(0, target, device_rows.flatten())
        self._ssd_host_rows_flat.scatter_(0, target, host_rows.flatten())
        self.ssd_counts[:num_rows].copy_(served.sum(1))

        keep = valid & ~served
        position = torch.cumsum(keep, 1) - 1
        target = torch.where(keep, row_base + position, sink).flatten()
        self._keep_rows_flat.scatter_(0, target, host_rows.flatten())
        self._keep_device_rows_flat.scatter_(0, target, device_rows.flatten())
        host_rows.copy_(self._keep_rows_flat[:n].view(num_rows, top_k))
        device_rows.copy_(self._keep_device_rows_flat[:n].view(num_rows, top_k))
        counts.copy_(keep.sum(1))

        self.stats.add_(
            torch.stack(
                (
                    on_ssd.sum(),
                    served_sorted.sum(),
                    new_row.sum(),
                    num_runs,
                    num_reads,
                    self.run_bytes.sum(),
                    (on_ssd & ~served).sum(),
                    torch.ones_like(num_runs),
                    entry_hash,
                    valid.sum(),
                    torch.zeros_like(num_runs),
                    torch.zeros_like(num_runs),
                    slot_hash,
                    topk_set_hash,
                    topk_order_hash,
                )
            )
        )

    def build_requests(self, layer: int, staging_address: int) -> torch.Tensor:
        """Request rows of the planned reads for one layer's page and staging."""
        page_offset = layer * self.geometry.page_bytes
        torch.add(self.run_file_offset, page_offset, out=self.requests[:, 0])
        torch.add(self.run_staging_offset, staging_address, out=self.requests[:, 1])
        self.requests[:, 2].copy_(self.run_bytes)
        return self.requests


def cdiv_tensor(x: torch.Tensor, y: int) -> torch.Tensor:
    return (x + y - 1) // y


def round_up_tensor(x: torch.Tensor, y: int) -> torch.Tensor:
    return cdiv_tensor(x, y) * y


def execute_requests(
    requests: torch.Tensor, count: int, fd: int, memory: memoryview, base: int
) -> None:
    """Serve read requests on the CPU (tests and debugging).

    `memory` covers host addresses from `base`.
    """
    for file_offset, address, word in requests[:count].tolist():
        length = word & 0xFFFFFFFF
        start = address - base
        view = memory[start : start + length]
        done = os.preadv(fd, [view], file_offset)
        if done != length:
            raise OSError(f"short SSD read: {done} of {length} B at {file_offset}")


class HiSparseSSDSpace:
    """File space of the tier (host writer only).

    The file has `max_bytes // extent_bytes` extents of one page each. A page
    sent to SSD takes the lowest free extent. When its host block is given out
    again, the extent comes back, but only after `after` (a device event
    recorded behind the steps that may still read the old page) completes. So
    the file holds at most `max_bytes` of pages at any time, whatever block
    ids they had. An extent past every extent written before takes new disk
    space, and is taken only while the filesystem keeps `min_free_bytes` free.
    A refused page stays on the host only.
    """

    def __init__(
        self,
        path: str,
        *,
        extent_bytes: int,
        max_bytes: int,
        min_free_bytes: int,
        statvfs: Any = os.statvfs,
    ) -> None:
        self.path = path
        self.extent_bytes = extent_bytes
        self.num_extents = max_bytes // extent_bytes
        self.min_free_bytes = min_free_bytes
        self._statvfs = statvfs
        self._lock = threading.Lock()
        # Free extents below high_water (a heap); extents from high_water up
        # were never written.
        self._free: list[int] = []
        self.high_water = 0
        self._owner: dict[int, int] = {}
        self._pending: list[tuple[Any, list[int]]] = []
        self.refused = 0
        # Pages written to an extent that an earlier page used.
        self.reused = 0
        free = self.free_bytes()
        if free - max_bytes < min_free_bytes:
            raise ValueError(
                f"HiSparse SSD tier: {path} has {free / 2**30:.1f} GiB free; "
                f"max_file_gib={max_bytes / 2**30:.1f} would leave less than "
                f"min_free_gib={min_free_bytes / 2**30:.1f}."
            )

    def free_bytes(self) -> int:
        st = self._statvfs(self.path)
        return st.f_bavail * st.f_frsize

    def allocate(self, block: int) -> int | None:
        """The extent for `block`'s page, or None when the file is full."""
        with self._lock:
            self._reclaim_locked()
            extent = self._owner.get(block)
            if extent is not None:
                return extent
            if self._free:
                extent = heapq.heappop(self._free)
                self.reused += 1
            elif (
                self.high_water < self.num_extents
                and self.free_bytes() - self.extent_bytes >= self.min_free_bytes
            ):
                extent = self.high_water
                self.high_water += 1
            else:
                if not self.refused:
                    logger.warning(
                        "HiSparse SSD tier: file full (%d pages on SSD, %.1f GiB "
                        "free); more pages stay on the host only.",
                        len(self._owner),
                        self.free_bytes() / 2**30,
                    )
                self.refused += 1
                return None
            self._owner[block] = extent
            return extent

    def release(self, blocks: Iterable[int], after: Any = None) -> None:
        """Give back the extents of `blocks`; with `after`, once it completes."""
        with self._lock:
            extents = [self._owner.pop(b) for b in blocks if b in self._owner]
            if not extents:
                return
            if after is None:
                for extent in extents:
                    heapq.heappush(self._free, extent)
            else:
                self._pending.append((after, extents))

    def _reclaim_locked(self) -> None:
        waiting = []
        for event, extents in self._pending:
            if event.query():
                for extent in extents:
                    heapq.heappush(self._free, extent)
            else:
                waiting.append((event, extents))
        self._pending = waiting

    @property
    def used_bytes(self) -> int:
        """Bytes of the pages that hold an extent now."""
        return len(self._owner) * self.extent_bytes

    @property
    def file_bytes(self) -> int:
        """Disk space the file takes: every extent written at least once."""
        return self.high_water * self.extent_bytes


class HiSparseSSDLayer:
    """One runtime's view of the tier: its file page and staging rows."""

    def __init__(self, tier: HiSparseSSDTier, layer: int) -> None:
        self.tier = tier
        self.layer = layer
        self.staging = tier.staging_view(layer)
        self.staging_address = self.staging.data_ptr()

    def submit(self, plan: HiSparseSSDReadPlan) -> None:
        requests = plan.build_requests(self.layer, self.staging_address)
        tier = self.tier
        tier.engine.submit(
            requests, plan.io_count, tier.reserve, tier.expected, self.layer
        )

    def wait(self) -> None:
        self.tier.engine.wait(self.tier.expected, self.layer)

    def gather(
        self,
        runtime: HiSparseRuntime,
        plan: HiSparseSSDReadPlan,
        num_rows: int,
    ) -> None:
        runtime.cache_ops.hisparse_gather_compact(
            self.staging,
            runtime.hot.cache,
            plan.ssd_rows(num_rows),
            plan.ssd_device_rows(num_rows),
            plan.ssd_counts[:num_rows],
        )

    def verify(
        self,
        runtime: HiSparseRuntime,
        plan: HiSparseSSDReadPlan,
        num_rows: int,
    ) -> None:
        """Count SSD-served hot rows that differ from their host copy."""
        self.tier.engine.verify(
            runtime.host_cache,
            runtime.hot.cache,
            plan.ssd_host_rows(num_rows),
            plan.ssd_device_rows(num_rows),
            plan.ssd_counts[:num_rows],
            plan.stats,
            _STAT["verify_checked"],
            _STAT["verify_mismatch"],
        )


class HiSparseSSDTier:
    """Worker side of the tier: the file, staging, reads and page writes.

    The read side (plans, staging, engine, extent table) is built when the
    HiSparse caches are bound, before CUDA graph capture, so captured decode
    graphs read SSD (`attach_hisparse_ssd_tier`). Every TP rank reads with
    its own engine; only the host writer writes pages. The scheduler decides
    which pages go to SSD (`HiSparseSSDPlacement`) and tells every rank when
    one is readable, at which extent.
    """

    def __init__(
        self,
        config: HiSparseSSDConfig,
        *,
        host_caches: Sequence[torch.Tensor],
        block_size: int,
        num_host_blocks: int,
        device: torch.device,
        file_name: str,
        is_writer: bool,
        barrier: Any = None,
        rank: int = 0,
    ) -> None:
        from vllm.v1.hisparse.runtime import allocate_pinned_host_pool
        from vllm.v1.hisparse.ssd_io import SSDIOEngine

        self.config = config
        self.rank = rank
        first = host_caches[0]
        row_bytes = first.shape[-1] * first.element_size()
        self.geometry = SSDReadGeometry(
            row_bytes=row_bytes,
            block_size=block_size,
            num_layers=len(host_caches),
            alignment=config.read_alignment,
        )
        geometry = self.geometry
        for host_cache in host_caches:
            if host_cache.shape[-1] * host_cache.element_size() != row_bytes:
                raise ValueError("HiSparse SSD tier needs one row size.")
            if host_cache.data_ptr() % config.read_alignment:
                raise ValueError(
                    "HiSparse SSD tier needs host pages aligned to "
                    f"read_alignment={config.read_alignment}."
                )
        self.host_caches = list(host_caches)
        self.num_host_blocks = num_host_blocks
        self.device = device
        self.is_writer = is_writer
        os.makedirs(config.path, exist_ok=True)
        self.path = os.path.join(config.path, file_name)
        self.space: HiSparseSSDSpace | None = None
        if is_writer:
            remove_stale_hisparse_ssd_files(config.path)
            self.space = HiSparseSSDSpace(
                config.path,
                extent_bytes=geometry.extent_bytes,
                max_bytes=int(config.max_file_gib * 2**30),
                min_free_bytes=int(config.min_free_gib * 2**30),
            )
            # The file grows as extents are written; it starts empty.
            self._write_fd = create_hisparse_ssd_file(
                self.path, self.space.num_extents * geometry.extent_bytes
            )
        if barrier is not None:
            barrier()

        self.staging_slots = cdiv(config.staging_rows, geometry.slot_rows)
        self.layer_staging_bytes = self.staging_slots * geometry.slot_bytes
        total = self.layer_staging_bytes * len(host_caches)
        self._staging, self._staging_registered = allocate_pinned_host_pool(total)
        self.engine: SSDIOEngine = SSDIOEngine(
            config.io_library,
            [self.path],
            num_threads=config.io_threads,
            io_mode=config.io_mode,
            poll_spin_us=config.poll_spin_us,
            trace_entries=config.trace_entries,
        )
        # Every rank has the file open: without its name, the kernel frees its
        # space when the last rank exits, also on SIGKILL or a crash.
        if barrier is not None:
            barrier()
        if is_writer:
            os.unlink(self.path)
        self.engine.add_region(self._staging_registered)
        num_slots = self.engine.num_slots
        if len(host_caches) > num_slots:
            raise ValueError(
                f"HiSparse SSD tier supports {num_slots} layers, got "
                f"{len(host_caches)}."
            )
        self.reserve = torch.zeros(1, dtype=torch.int64, device=device)
        self.expected = torch.zeros(num_slots, dtype=torch.int64, device=device)
        # Extent in the file of every host block's page on SSD; -1: host only.
        self.extent_of = torch.full(
            (num_host_blocks,), -1, dtype=torch.int32, device=device
        )
        self.plans: list[HiSparseSSDReadPlan] = []
        # Plans recorded into CUDA graphs since the last attach, and plans run
        # outside graphs. The device counter ssd_plans counts every plan that
        # ran, so ssd_plans - eager_plans ran in graph replays.
        self.captured_plans = 0
        self.eager_plans = 0

        # Scheduler-visible state: written pages wait here for the report.
        self._lock = threading.Lock()
        self._generation: dict[int, int] = {}
        self._written: list[tuple[int, int]] = []
        self._resident: dict[int, int] = {}
        self._writes: queue.Queue[tuple[int, int] | None] | None = None
        self._writer: threading.Thread | None = None
        if is_writer:
            self._host_bytes = [
                cache.view(torch.uint8).view(-1).numpy() for cache in host_caches
            ]
            self._writes = queue.Queue()
            self._writer = threading.Thread(
                target=self._write_loop, name="hisparse-ssd-writer", daemon=True
            )
            self._writer.start()
        self._stats_host = torch.zeros(
            len(SSD_STAT_NAMES), dtype=torch.int64, pin_memory=True
        )
        self._stats_event: torch.Event | None = None
        self._stats_meta = self._meta()
        self._last_copy = 0.0
        logger.info(
            "HiSparse SSD tier: rank=%d file=%s layers=%d io_mode=%s "
            "alignment=%d staging_mib=%.1f staging_reads_per_layer=%d "
            "writer=%s max_file_gib=%.1f verify=%s",
            rank,
            self.path,
            len(host_caches),
            config.io_mode,
            config.read_alignment,
            total / 2**20,
            self.staging_slots,
            is_writer,
            config.max_file_gib,
            config.verify,
        )

    def staging_view(self, layer: int) -> torch.Tensor:
        first = self.host_caches[0]
        start = layer * self.layer_staging_bytes
        flat = self._staging[start : start + self.layer_staging_bytes]
        return flat.view(first.dtype).view(-1, first.shape[-1])

    def create_plan(self, *, max_rows: int, top_k: int) -> HiSparseSSDReadPlan:
        plan = HiSparseSSDReadPlan(
            self.geometry,
            max_rows=max_rows,
            top_k=top_k,
            staging_slots=self.staging_slots,
            read_window_rows=self.config.read_window_rows,
            device=self.device,
        )
        self.plans.append(plan)
        return plan

    def matches(self, owners: Sequence[Any]) -> bool:
        """True when `owners` bind the host caches and swap plans of this tier."""
        caches = [handle.runtime.host_cache for handle in owners]
        if len(caches) != len(self.host_caches) or any(
            a.data_ptr() != b.data_ptr() or a.shape != b.shape
            for a, b in zip(caches, self.host_caches)
        ):
            return False
        shapes = _swap_plan_shapes(owners)
        return not self.plans or shapes == [
            (plan.max_rows, plan.top_k) for plan in self.plans
        ]

    def attach(self, owners: Sequence[Any]) -> None:
        """Give every bound runtime its SSD layer and every index group its plan.

        `owners` are the cache handles that own a host cache, in binding order.
        Binding again (the real KV cache after the profiling one) reuses the
        same plans, so graphs captured after it address the same buffers.
        """
        assert self.matches(owners)
        for layer, handle in enumerate(owners):
            handle.runtime.ssd = HiSparseSSDLayer(self, layer)
        if not self.plans:
            for max_rows, top_k in _swap_plan_shapes(owners):
                self.create_plan(max_rows=max_rows, top_k=top_k)
        leaders = [h.runtime for h in owners if h.runtime.is_group_leader]
        for runtime, plan in zip(leaders, self.plans, strict=True):
            runtime.index_group.ssd_plan = plan
        self.captured_plans = 0

    def check_capture(self, vllm_config: Any) -> None:
        """Fail if full decode graphs exist but were captured without SSD reads."""
        from vllm.config import CUDAGraphMode

        mode = vllm_config.compilation_config.cudagraph_mode
        full_decode = (
            not vllm_config.model_config.enforce_eager
            and mode is not None
            and mode.decode_mode() == CUDAGraphMode.FULL
        )
        if full_decode and self.captured_plans == 0:
            raise RuntimeError(
                "HiSparse SSD tier: the full decode CUDA graphs were captured "
                "without SSD reads; decode would read host memory only. The "
                "tier must exist before graph capture."
            )

    # ===== Page residency (driven by the scheduler's metadata) =====
    def start_step(
        self,
        drops: Iterable[int],
        activations: Iterable[tuple[int, int]],
        demotions: Iterable[int],
    ) -> None:
        """Apply this step's residency changes before its forward.

        Args:
            drops: host blocks handed out again; their SSD copies are stale.
            activations: (block, extent) pairs that decode now reads from SSD.
            demotions: blocks to write (host writer only).

        """
        error = self.engine.error()
        if error:
            from vllm.v1.hisparse.ssd_io import SSD_IO_ERRORS

            raise RuntimeError(
                f"HiSparse SSD read failed: {SSD_IO_ERRORS.get(error, error)}"
            )
        drops = list(drops)
        activations = [(int(block), int(extent)) for block, extent in activations]
        with self._lock:
            # A dropped block's old page is gone: drop its SSD copy and any
            # write still queued for it.
            for block in drops:
                self._generation[block] = self._generation.get(block, 0) + 1
            if drops and self._written:
                dropped = set(drops)
                self._written = [w for w in self._written if w[0] not in dropped]
        for block in drops:
            self._resident.pop(block, None)
        self._resident.update(activations)
        self._set_extents(drops, [-1] * len(drops))
        self._set_extents(
            [block for block, _ in activations], [extent for _, extent in activations]
        )
        if self.space is not None and drops:
            # The old pages' extents are free once the device has passed every
            # step queued so far (earlier forwards may still read them).
            event = torch.Event()
            event.record()
            self.space.release(drops, after=event)
        if self._writes is not None:
            for block in demotions:
                with self._lock:
                    generation = self._generation.get(block, 0)
                self._writes.put((block, generation))
        self._maybe_log()

    def _set_extents(self, blocks: list[int], extents: list[int]) -> None:
        if not blocks:
            return
        index = torch.tensor(blocks, dtype=torch.int64, pin_memory=True)
        values = torch.tensor(extents, dtype=torch.int32, pin_memory=True)
        self.extent_of.index_copy_(
            0,
            index.to(self.device, non_blocking=True),
            values.to(self.device, non_blocking=True),
        )

    def take_written(self) -> list[tuple[int, int]]:
        with self._lock:
            written, self._written = self._written, []
        return written

    def _write_loop(self) -> None:
        assert self._writes is not None and self.space is not None
        geometry = self.geometry
        page = geometry.page_bytes
        bytes_per_s = self.config.write_mb_per_s * 1e6
        while True:
            item = self._writes.get()
            if item is None:
                return
            block, generation = item
            with self._lock:
                if self._generation.get(block, 0) != generation:
                    continue
            extent = self.space.allocate(block)
            if extent is None:
                continue
            start = time.monotonic()
            views = [
                layer[block * page : (block + 1) * page] for layer in self._host_bytes
            ]
            try:
                done = os.pwritev(self._write_fd, views, extent * geometry.extent_bytes)
            except OSError:
                logger.exception("HiSparse SSD page write failed (block %d).", block)
                self.space.release([block])
                continue
            if done != geometry.extent_bytes:
                logger.error("HiSparse SSD short page write (block %d).", block)
                self.space.release([block])
                continue
            with self._lock:
                current = self._generation.get(block, 0) == generation
                if current:
                    self._written.append((block, extent))
            if not current:
                # Dropped while it was written: no reader ever saw it.
                self.space.release([block])
            pause = done / bytes_per_s - (time.monotonic() - start)
            if pause > 0:
                time.sleep(pause)

    def _maybe_log(self) -> None:
        if not self.plans:
            return
        # Log the totals copied before, once the copy is done, then start a
        # new copy every stats_interval_s; logging never waits for the device.
        if self._stats_event is not None:
            if not self._stats_event.query():
                return
            self._log_stats(self._stats_host.tolist(), self._stats_meta)
            self._stats_event = None
        now = time.monotonic()
        if now - self._last_copy < self.config.stats_interval_s:
            return
        self._last_copy = now
        self._stats_host.copy_(
            torch.stack([plan.stats for plan in self.plans]).sum(0),
            non_blocking=True,
        )
        self._stats_meta = self._meta()
        self._stats_event = torch.Event()
        self._stats_event.record()

    def _meta(self) -> tuple[float, int, float, float, int, int, int]:
        space = self.space
        return (
            time.time(),
            len(self._resident),
            space.used_bytes / 2**30 if space is not None else 0.0,
            space.file_bytes / 2**30 if space is not None else 0.0,
            space.refused if space is not None else 0,
            space.reused if space is not None else 0,
            self.eager_plans,
        )

    def _log_stats(
        self, totals: list[int], meta: tuple[float, int, float, float, int, int, int]
    ) -> None:
        at, resident, ssd_gib, file_gib, refused, reused, eager_plans = meta
        logger.info(
            "HiSparse SSD stats: rank=%d at=%.3f resident_pages=%d ssd_gib=%.2f "
            "file_gib=%.2f refused_pages=%d reused_extents=%d captured_plans=%d "
            "eager_plans=%d %s",
            self.rank,
            at,
            resident,
            ssd_gib,
            file_gib,
            refused,
            reused,
            self.captured_plans,
            eager_plans,
            " ".join(f"{n}={v}" for n, v in zip(SSD_STAT_NAMES, totals)),
        )

    def shutdown(self) -> None:
        from vllm.v1.hisparse.runtime import release_pinned_state

        if self.plans:
            torch.accelerator.synchronize()
            self._log_stats(
                torch.stack([p.stats for p in self.plans]).sum(0).tolist(),
                self._meta(),
            )
        if self._writes is not None and self._writer is not None:
            self._writes.put(None)
            self._writer.join()
            os.close(self._write_fd)
            self._writes = None
        self.engine.close()
        release_pinned_state([self._staging_registered])
        if self.is_writer:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self.path)


_tiers: dict[str, HiSparseSSDTier] = {}


def attach_hisparse_ssd_tier(
    vllm_config: Any,
    kv_cache_config: Any,
    forward_context: dict[str, Any],
    cache_handles: Sequence[Any],
    host_pool: Any,
) -> HiSparseSSDTier | None:
    """Build (first bind) or reattach (later binds) the SSD tier's read side.

    Runs right after the HiSparse caches are bound, which is before CUDA graph
    capture, so captured decode graphs contain the SSD reads. None when the
    HiSparseConnector has no `ssd` option.
    """
    from vllm.config.kv_transfer import hisparse_ssd_config

    raw = hisparse_ssd_config(getattr(vllm_config, "kv_transfer_config", None))
    if raw is None:
        return None
    from vllm.distributed import (
        get_pcp_group,
        get_pp_group,
        get_tensor_model_parallel_rank,
        get_tp_group,
    )
    from vllm.v1.hisparse.binding import get_kv_sharing_readers
    from vllm.v1.hisparse.runtime import get_hisparse_host_leader_rank

    # KV-sharing readers read their target's host cache through the host path.
    readers = {
        id(handle)
        for handles in get_kv_sharing_readers(forward_context).values()
        for handle in handles
    }
    owners = [handle for handle in cache_handles if id(handle) not in readers]
    tier = _tiers.get(vllm_config.instance_id)
    if tier is not None and not tier.matches(owners):
        drop_hisparse_ssd_tier(vllm_config)
        tier = None
    if tier is None:
        config = HiSparseSSDConfig.from_dict(raw)
        tp_group = get_tp_group()
        shared = host_pool.shared_region is not None
        if tp_group.world_size > 1 and not shared:
            raise ValueError(
                "The HiSparse SSD tier needs one host pool per node (MLA with "
                "a shared host pool) or a single TP rank."
            )
        leader = get_hisparse_host_leader_rank(vllm_config)
        rank = get_tensor_model_parallel_rank()
        view = owners[0].view
        assert view is not None
        parallel = vllm_config.parallel_config
        tier = HiSparseSSDTier(
            config,
            host_caches=[handle.runtime.host_cache for handle in owners],
            block_size=view.block_size,
            num_host_blocks=kv_cache_config.hisparse_host_num_blocks,
            device=view.cache.device,
            file_name=hisparse_ssd_file_name(
                vllm_config.instance_id,
                parallel.data_parallel_index,
                get_pp_group().rank_in_group,
                get_pcp_group().rank_in_group,
                leader,
            ),
            is_writer=not shared or rank == leader,
            barrier=tp_group.barrier if tp_group.world_size > 1 else None,
            rank=rank,
        )
        _tiers[vllm_config.instance_id] = tier
    tier.attach(owners)
    return tier


def _swap_plan_shapes(owners: Sequence[Any]) -> list[tuple[int, int]]:
    shapes = []
    for handle in owners:
        if handle.runtime.is_group_leader:
            shared = handle.runtime.index_group.shared_topk
            max_rows, top_k = shared.swap_host_physical_rows.shape
            shapes.append((int(max_rows), int(top_k)))
    return shapes


def get_hisparse_ssd_tier(vllm_config: Any) -> HiSparseSSDTier | None:
    return _tiers.get(vllm_config.instance_id)


def drop_hisparse_ssd_tier(vllm_config: Any) -> None:
    tier = _tiers.pop(getattr(vllm_config, "instance_id", None), None)
    if tier is not None:
        tier.shutdown()


@dataclass
class _PlacementCursor:
    # Pages below this index were considered.
    next_page: int = 0


class HiSparseSSDPlacement:
    """Scheduler side: which host pages go to SSD, and when they are readable.

    A page qualifies once it is in the request's contiguous host-synced prefix,
    is at least `keep_first_pages` from the start and at least
    `ACTIVE_TAIL_PAGES + keep_recent_pages` from the end of its host block
    table, so no step writes it again. The worker reports written pages; they
    become readable on every rank in the next step. A host block allocated
    again for new KV loses its SSD copy in the step that allocates it; a
    prefix hit keeps it.
    """

    def __init__(self, config: HiSparseSSDConfig) -> None:
        self.config = config
        self._cursors: dict[str, _PlacementCursor] = {}
        self._pending: set[int] = set()
        # Written pages (block -> extent) that become readable next step.
        self._written: dict[int, int] = {}
        self.resident: dict[int, int] = {}

    def take_step(
        self,
        coordinator: HiSparseCoordinator,
        request_ids: Iterable[str],
        allocated: Iterable[int],
    ) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...], tuple[int, ...]]:
        """Return (demotions, activations, drops) for this step's metadata.

        `allocated` are the host blocks this step allocates for new KV (not
        prefix hits). Activations are (block, extent) pairs.
        """
        drops: list[int] = []
        for block in allocated:
            if (
                block in self._pending
                or block in self._written
                or block in self.resident
            ):
                drops.append(block)
                self._pending.discard(block)
                self._written.pop(block, None)
                self.resident.pop(block, None)
        activations = tuple(sorted(self._written.items()))
        self.resident.update(self._written)
        self._written.clear()

        host_manager = coordinator.host_manager
        assert host_manager is not None
        config = self.config
        demotions: list[int] = []
        budget = config.max_demotions_per_step
        for request_id in request_ids:
            if budget <= 0:
                break
            state = coordinator.request_states.get(request_id)
            host_blocks = host_manager.req_to_blocks.get(request_id)
            if state is None or not host_blocks:
                continue
            cursor = self._cursors.setdefault(request_id, _PlacementCursor())
            if cursor.next_page > len(host_blocks):
                # Preempted and scheduled again with new blocks.
                cursor.next_page = 0
            sealed_end = len(host_blocks) - ACTIVE_TAIL_PAGES - config.keep_recent_pages
            end = min(state.num_host_synced_prefix_pages, sealed_end)
            page = max(cursor.next_page, config.keep_first_pages)
            while page < end and budget > 0:
                block_id = host_blocks[page].block_id
                if (
                    page % config.demote_every_pages == 0
                    and block_id > 0
                    and block_id not in self._pending
                    and block_id not in self.resident
                ):
                    self._pending.add(block_id)
                    demotions.append(block_id)
                    budget -= 1
                page += 1
            cursor.next_page = max(cursor.next_page, page)
        return tuple(demotions), activations, tuple(drops)

    def on_written(self, written: Iterable[tuple[int, int]]) -> None:
        """Record (block, extent) pairs the writer reports."""
        for block, extent in written:
            if block in self._pending:
                self._pending.discard(block)
                self._written[block] = extent

    def forget_request(self, request_id: str) -> None:
        self._cursors.pop(request_id, None)


def hisparse_ssd_file_name(
    instance_id: str, dp_index: int, pp_rank: int, pcp_rank: int, leader_rank: int
) -> str:
    """One name per writer: with TP=1 every PP and PCP rank writes a file."""
    return (
        f"hisparse-ssd-{instance_id}-dp{dp_index}-pp{pp_rank}-pcp{pcp_rank}"
        f"-tp{leader_rank}.bin"
    )


def create_hisparse_ssd_file(path: str, size: int) -> int:
    """Create the tier file (sparse) and open it for O_DIRECT writes.

    The descriptor holds LOCK_EX until it is closed or the process ends, so
    `remove_stale_hisparse_ssd_files` leaves the file alone until then.
    """
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_DIRECT, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        with contextlib.suppress(FileNotFoundError):
            if os.path.samestat(os.fstat(fd), os.stat(path)):
                os.ftruncate(fd, size)
                return fd
        # Another writer's scan removed the file before it was locked.
        os.close(fd)


def remove_stale_hisparse_ssd_files(directory: str) -> None:
    """Remove the tier files in `directory` that no live writer holds."""
    pattern = os.path.join(glob.escape(directory), "hisparse-ssd-*.bin")
    for path in glob.glob(pattern):
        try:
            fd = os.open(path, os.O_RDONLY)
        except (FileNotFoundError, PermissionError):
            continue
        try:
            with contextlib.suppress(BlockingIOError, FileNotFoundError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                disk_bytes = os.fstat(fd).st_blocks * 512
                os.unlink(path)
                logger.info(
                    "HiSparse SSD tier: removed stale %s (%.2f GiB on disk).",
                    path,
                    disk_bytes / 2**30,
                )
        finally:
            os.close(fd)
