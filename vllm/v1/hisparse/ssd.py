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

File layout: one extent per host block, ``num_layers`` pages of
``block_size`` rows each, so one page of one layer is contiguous and a page
write is one sequential write.
"""

from __future__ import annotations

import contextlib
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
)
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
    tmpfs). The file is created sparse and removed at shutdown."""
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
    """Disk space the tier's file may take: pages past it stay on the host."""
    min_free_gib: float = 200.0
    """Free space the tier leaves on the file's filesystem: it does not
    start, and stops writing pages, below it."""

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

    def plan(
        self,
        host_rows: torch.Tensor,
        device_rows: torch.Tensor,
        counts: torch.Tensor,
        resident: torch.Tensor,
    ) -> None:
        """Move rows of SSD-resident pages from the swap plan to the SSD plan.

        Args:
            host_rows: [R, top_k] int32 host rows to swap in, compacted per
                row; rewritten in place to the rows that stay on the host.
            device_rows: [R, top_k] int32 hot rows they go to; rewritten with
                `host_rows`.
            counts: [R] int32 valid entries per row; rewritten.
            resident: [num_host_blocks] uint8, nonzero for pages on SSD.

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
        blocks = torch.where(valid, rows // block_size, 0).clamp_(
            0, resident.numel() - 1
        )
        on_ssd = valid & (resident[blocks] != 0)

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

        self.run_file_offset.copy_(
            (first // block_size) * geometry.extent_bytes + token * row_bytes - delta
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
    """Disk space guard of the tier's file (host writer only).

    Each host block has a fixed extent in the sparse file, so the file takes
    at most (distinct blocks written) x extent bytes. A block is admitted only
    while that stays within `max_bytes` and the filesystem keeps
    `min_free_bytes` free; a refused page stays on the host only.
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
        self.max_extents = max_bytes // extent_bytes
        self.min_free_bytes = min_free_bytes
        self._statvfs = statvfs
        self._extents: set[int] = set()
        self.refused = 0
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

    def admit(self, block: int) -> bool:
        if block in self._extents:
            return True
        if (
            len(self._extents) >= self.max_extents
            or self.free_bytes() - self.extent_bytes < self.min_free_bytes
        ):
            if not self.refused:
                logger.warning(
                    "HiSparse SSD tier: disk budget reached (%d pages, %.1f GiB "
                    "free); more pages stay on the host only.",
                    len(self._extents),
                    self.free_bytes() / 2**30,
                )
            self.refused += 1
            return False
        self._extents.add(block)
        return True

    @property
    def used_bytes(self) -> int:
        return len(self._extents) * self.extent_bytes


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


class HiSparseSSDTier:
    """Worker side of the tier: the file, staging, reads and page writes.

    Every TP rank reads with its own engine; only the host writer writes
    pages. The scheduler decides which pages go to SSD (`HiSparseSSDPlacement`)
    and tells every rank when one is readable.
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
            self.space = HiSparseSSDSpace(
                config.path,
                extent_bytes=geometry.extent_bytes,
                max_bytes=int(config.max_file_gib * 2**30),
                min_free_bytes=int(config.min_free_gib * 2**30),
            )
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.ftruncate(fd, num_host_blocks * geometry.extent_bytes)
            finally:
                os.close(fd)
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
        self.engine.add_region(self._staging_registered)
        num_slots = self.engine.num_slots
        if len(host_caches) > num_slots:
            raise ValueError(
                f"HiSparse SSD tier supports {num_slots} layers, got "
                f"{len(host_caches)}."
            )
        self.reserve = torch.zeros(1, dtype=torch.int64, device=device)
        self.expected = torch.zeros(num_slots, dtype=torch.int64, device=device)
        self.resident = torch.zeros(num_host_blocks, dtype=torch.uint8, device=device)
        self.plans: list[HiSparseSSDReadPlan] = []

        # Scheduler-visible state: written pages wait here for the report.
        self._lock = threading.Lock()
        self._generation: dict[int, int] = {}
        self._written: list[int] = []
        self._resident_blocks: set[int] = set()
        self._writes: queue.Queue[tuple[int, int] | None] | None = None
        self._writer: threading.Thread | None = None
        if is_writer:
            self._write_fd = os.open(self.path, os.O_WRONLY | os.O_DIRECT)
            self._host_bytes = [
                cache.view(torch.uint8).view(-1).numpy() for cache in host_caches
            ]
            self._writes = queue.Queue()
            self._writer = threading.Thread(
                target=self._write_loop, name="hisparse-ssd-writer", daemon=True
            )
            self._writer.start()
        self._last_log = time.monotonic()
        self._stats_host = torch.zeros(
            len(SSD_STAT_NAMES), dtype=torch.int64, pin_memory=True
        )
        self._stats_copied: torch.Event | None = None
        logger.info(
            "HiSparse SSD tier: rank=%d file=%s layers=%d io_mode=%s "
            "alignment=%d staging_mib=%.1f staging_reads_per_layer=%d "
            "writer=%s max_file_gib=%.1f",
            rank,
            self.path,
            len(host_caches),
            config.io_mode,
            config.read_alignment,
            total / 2**20,
            self.staging_slots,
            is_writer,
            config.max_file_gib,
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

    # ===== Page residency (driven by the scheduler's metadata) =====
    def start_step(
        self,
        drops: Iterable[int],
        activations: Iterable[int],
        demotions: Iterable[int],
    ) -> None:
        """Apply this step's residency changes before its forward.

        Args:
            drops: host blocks handed out again; their SSD copies are stale.
            activations: written blocks that decode now reads from SSD.
            demotions: blocks to write (host writer only).

        """
        error = self.engine.error()
        if error:
            from vllm.v1.hisparse.ssd_io import SSD_IO_ERRORS

            raise RuntimeError(
                f"HiSparse SSD read failed: {SSD_IO_ERRORS.get(error, error)}"
            )
        drops = list(drops)
        activations = list(activations)
        with self._lock:
            # A dropped block's old page is gone: drop its SSD copy and any
            # write still queued for it.
            for block in drops:
                self._generation[block] = self._generation.get(block, 0) + 1
        self._set_resident(drops, 0)
        self._set_resident(activations, 1)
        self._resident_blocks.difference_update(drops)
        self._resident_blocks.update(activations)
        if self._writes is not None:
            for block in demotions:
                with self._lock:
                    generation = self._generation.get(block, 0)
                self._writes.put((block, generation))
        self._maybe_log()

    def _set_resident(self, blocks: list[int], value: int) -> None:
        if not blocks:
            return
        index = torch.tensor(blocks, dtype=torch.int64, pin_memory=True)
        self.resident.index_fill_(0, index.to(self.device, non_blocking=True), value)

    def take_written(self) -> list[int]:
        with self._lock:
            written, self._written = self._written, []
        return written

    def _write_loop(self) -> None:
        assert self._writes is not None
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
            assert self.space is not None
            if not self.space.admit(block):
                continue
            start = time.monotonic()
            views = [
                layer[block * page : (block + 1) * page] for layer in self._host_bytes
            ]
            try:
                done = os.pwritev(self._write_fd, views, block * geometry.extent_bytes)
            except OSError:
                logger.exception("HiSparse SSD page write failed (block %d).", block)
                continue
            if done != geometry.extent_bytes:
                logger.error("HiSparse SSD short page write (block %d).", block)
                continue
            with self._lock:
                if self._generation.get(block, 0) == generation:
                    self._written.append(block)
            pause = done / bytes_per_s - (time.monotonic() - start)
            if pause > 0:
                time.sleep(pause)

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last_log < 30 or not self.plans:
            return
        self._last_log = now
        # Log the totals copied last time and start a new copy, so logging
        # never waits for the device.
        if self._stats_copied is not None:
            if not self._stats_copied.query():
                return
            self._log_stats(self._stats_host.tolist())
        self._stats_host.copy_(
            torch.stack([plan.stats for plan in self.plans]).sum(0),
            non_blocking=True,
        )
        if self._stats_copied is None:
            self._stats_copied = torch.Event()
        self._stats_copied.record()

    def _log_stats(self, totals: list[int]) -> None:
        logger.info(
            "HiSparse SSD stats: rank=%d resident_pages=%d file_gib=%.2f "
            "refused_pages=%d %s",
            self.rank,
            len(self._resident_blocks),
            self.space.used_bytes / 2**30 if self.space is not None else 0.0,
            self.space.refused if self.space is not None else 0,
            " ".join(f"{n}={v}" for n, v in zip(SSD_STAT_NAMES, totals)),
        )

    def shutdown(self) -> None:
        from vllm.v1.hisparse.runtime import release_pinned_state

        if self.plans:
            torch.accelerator.synchronize()
            self._log_stats(torch.stack([p.stats for p in self.plans]).sum(0).tolist())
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
        self._written: set[int] = set()
        self.resident: set[int] = set()

    def take_step(
        self,
        coordinator: HiSparseCoordinator,
        request_ids: Iterable[str],
        allocated: Iterable[int],
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """Return (demotions, activations, drops) for this step's metadata.

        `allocated` are the host blocks this step allocates for new KV (not
        prefix hits).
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
                self._written.discard(block)
                self.resident.discard(block)
        activations = tuple(sorted(self._written))
        self.resident.update(activations)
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

    def on_written(self, blocks: Iterable[int]) -> None:
        for block in blocks:
            if block in self._pending:
                self._pending.discard(block)
                self._written.add(block)

    def forget_request(self, request_id: str) -> None:
        self._cursors.pop(request_id, None)


def hisparse_ssd_file_name(instance_id: str, dp_index: int, leader_rank: int) -> str:
    return f"hisparse-ssd-{instance_id}-dp{dp_index}-tp{leader_rank}.bin"
