# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Python side of csrc/hisparse_ssd_io.cu: the GPU-submitted O_DIRECT reader.

The library (the SSD tier's ``io_library``, built from that file) exposes
CUDA ops ``torch.ops._hisparse_ssd.hisparse_ssd_submit``,
``hisparse_ssd_wait``, ``hisparse_ssd_clock`` and ``hisparse_ssd_verify``,
and a small C ABI
(``hsd_*``) for the engine that owns the request ring and serves it.
"""

from __future__ import annotations

import ctypes
from functools import cache
from typing import Any

import numpy as np
import torch

# Sticky engine error codes; mirrors ErrorCode in csrc/hisparse_ssd_io.cu.
SSD_IO_ERRORS = {
    1: "a read or write failed",
    2: "a request addressed host memory outside the registered regions",
    3: "a request named a file index out of range",
    4: "no request completed for 5 s",
    5: "the request ring stayed full for 5 s",
}
# The third request word: len | op << 48 | file index << 56.
IO_OP_READ = 0
IO_OP_WRITE = 1
IO_OP_SHIFT = 48
IO_FILE_SHIFT = 56
# io_mode values of the engine. "aio_spin" spins while reads are in flight
# (experiments only: slow in a VM, G1 r2).
IO_MODES = {"threads": 0, "aio": 1, "aio_spin": 2}
# Columns of `SSDIOEngine.trace` (TraceRecord in csrc/hisparse_ssd_io.cu):
# ring position; stamp time (GPU globaltimer, or host clock for submit_host);
# host times taken off the ring, submitted and completed (CLOCK_REALTIME, ns);
# completion slot; bytes; error code.
TRACE_COLUMNS = ("pos", "stamp", "take", "start", "end", "slot", "len", "result")
_OPS_NAMESPACE = "_hisparse_ssd"


class _Library:
    def __init__(self, path: str) -> None:
        self.cdll = ctypes.CDLL(path)
        if torch.cuda.is_available():
            torch.ops.load_library(path)
            self.ops: Any = getattr(torch.ops, _OPS_NAMESPACE)
        else:
            # CPU-only tests drive the ring from the host.
            self.ops = None
        lib = self.cdll
        lib.hsd_create.restype = ctypes.c_void_p
        lib.hsd_create.argtypes = [
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        lib.hsd_destroy.argtypes = [ctypes.c_void_p]
        lib.hsd_add_region.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        lib.hsd_ring_device_ptr.restype = ctypes.c_uint64
        lib.hsd_ring_device_ptr.argtypes = [ctypes.c_void_p]
        lib.hsd_error.restype = ctypes.c_uint32
        lib.hsd_error.argtypes = [ctypes.c_void_p]
        lib.hsd_done.restype = ctypes.c_uint64
        lib.hsd_done.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.hsd_submit_host.restype = ctypes.c_uint32
        lib.hsd_submit_host.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int,
        ]
        lib.hsd_wait_host.restype = ctypes.c_uint32
        lib.hsd_wait_host.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64]
        lib.hsd_trace.restype = ctypes.c_int64
        lib.hsd_trace.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        lib.hsd_wait_time.restype = ctypes.c_uint64
        lib.hsd_wait_time.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.hsd_clock_watch.restype = ctypes.c_int
        lib.hsd_clock_watch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.hsd_now_ns.restype = ctypes.c_uint64
        lib.hsd_num_slots.restype = ctypes.c_int
        lib.hsd_ring_capacity.restype = ctypes.c_int
        self.num_slots = int(lib.hsd_num_slots())
        self.ring_capacity = int(lib.hsd_ring_capacity())


@cache
def load_ssd_io_library(path: str) -> _Library:
    return _Library(path)


class SSDIOEngine:
    """A request ring and the thread(s) that serve it from files (O_DIRECT).

    Requests are int64 rows ``[file offset, host address, len | op << 48 |
    file index << 56]``. Offsets, lengths and host addresses must suit
    O_DIRECT on the files' filesystem; host addresses must lie in a region
    added with `add_region`. With io_mode "threads" (default) a poller hands
    the requests to `num_threads` pread threads; with "aio" one thread takes,
    submits and reaps every request with Linux AIO, and sleeps in io_getevents
    while reads are in flight. The poller spins for `poll_spin_us` after its
    last request before it sleeps in 20 us steps.
    """

    def __init__(
        self,
        library: str,
        paths: list[str],
        *,
        num_threads: int,
        writable: bool = False,
        cuda_mapped: bool = True,
        io_mode: str = "threads",
        poll_spin_us: int = 50_000,
        trace_entries: int = 0,
    ) -> None:
        if io_mode not in IO_MODES:
            raise ValueError(f"Unknown SSD io_mode {io_mode!r}")
        self._lib = load_ssd_io_library(library)
        encoded = [path.encode() for path in paths]
        c_paths = (ctypes.c_char_p * len(encoded))(*encoded)
        error = ctypes.create_string_buffer(512)
        handle = self._lib.cdll.hsd_create(
            c_paths,
            len(encoded),
            int(writable),
            num_threads,
            int(cuda_mapped),
            IO_MODES[io_mode],
            poll_spin_us,
            trace_entries,
            error,
            len(error),
        )
        if not handle:
            raise RuntimeError(
                f"HiSparse SSD engine failed to start: {error.value.decode()}"
            )
        self._handle: int | None = handle
        self.io_mode = io_mode
        self.trace_entries = trace_entries
        self.num_slots = self._lib.num_slots
        self.ring_ptr = int(self._lib.cdll.hsd_ring_device_ptr(handle))
        self._regions: list[torch.Tensor] = []

    def add_region(self, tensor: torch.Tensor) -> None:
        """Allow requests to address `tensor`'s bytes (kept alive here)."""
        self._regions.append(tensor)
        self._lib.cdll.hsd_add_region(
            self._handle, tensor.data_ptr(), tensor.numel() * tensor.element_size()
        )

    def error(self) -> int:
        assert self._handle is not None
        return int(self._lib.cdll.hsd_error(self._handle))

    def done(self, slot: int) -> int:
        assert self._handle is not None
        return int(self._lib.cdll.hsd_done(self._handle, slot))

    def submit(
        self,
        reqs: torch.Tensor,
        count: torch.Tensor,
        reserve: torch.Tensor,
        expected: torch.Tensor,
        slot: int,
    ) -> None:
        """Queue reqs[:count] for `slot` on the current stream (one launch)."""
        self._lib.ops.hisparse_ssd_submit(
            reqs, count, reserve, expected, self.ring_ptr, slot
        )

    def wait(self, expected: torch.Tensor, slot: int) -> None:
        """Make the current stream wait for every read submitted to `slot`."""
        self._lib.ops.hisparse_ssd_wait(expected, self.ring_ptr, slot)

    def verify(
        self,
        host_cache: torch.Tensor,
        hot_cache: torch.Tensor,
        host_rows: torch.Tensor,
        dst_rows: torch.Tensor,
        counts: torch.Tensor,
        stats: torch.Tensor,
        checked_index: int,
        mismatch_index: int,
    ) -> None:
        """Count compact entries whose hot row differs from the host row."""
        self._lib.ops.hisparse_ssd_verify(
            host_cache,
            hot_cache,
            host_rows,
            dst_rows,
            counts,
            stats,
            checked_index,
            mismatch_index,
        )

    def submit_host(self, reqs: np.ndarray, slot: int) -> int:
        """CPU-side submit with the kernel's protocol; returns an error code."""
        assert self._handle is not None
        words = np.ascontiguousarray(reqs, dtype=np.int64)
        return int(
            self._lib.cdll.hsd_submit_host(
                self._handle, words.ctypes.data, words.shape[0], slot
            )
        )

    def wait_host(self, slot: int, timeout_ms: int = 10_000) -> int:
        assert self._handle is not None
        return int(self._lib.cdll.hsd_wait_host(self._handle, slot, timeout_ms))

    def trace(self, max_records: int) -> np.ndarray:
        """The last `max_records` traced requests, oldest first, as int64 rows
        with `TRACE_COLUMNS` (empty without trace_entries)."""
        assert self._handle is not None
        out = np.zeros((max(max_records, 0), len(TRACE_COLUMNS)), dtype=np.int64)
        n = self._lib.cdll.hsd_trace(self._handle, out.ctypes.data, max_records)
        return out[:n]

    def slot_times(self, slot: int) -> dict[str, int]:
        """GPU globaltimer (ns) of the last submit to `slot` (start) and of
        the last wait on it (start, and when it saw the slot complete)."""
        assert self._handle is not None
        cdll = self._lib.cdll
        return {
            "submit_begin": int(cdll.hsd_wait_time(self._handle, slot, 2)),
            "wait_begin": int(cdll.hsd_wait_time(self._handle, slot, 0)),
            "wait_end": int(cdll.hsd_wait_time(self._handle, slot, 1)),
        }

    def clock_offset_ns(self, device_tensor: torch.Tensor, samples: int = 32) -> int:
        """Host CLOCK_REALTIME minus GPU globaltimer, in ns (upper bound).

        The GPU writes its clock to host memory and the host notes when it
        sees it, so each sample is late by the write's travel time; the
        smallest sample is kept.
        """
        assert self._handle is not None
        best = None
        gpu_ns, host_ns = ctypes.c_uint64(), ctypes.c_uint64()
        for _ in range(samples):
            self._lib.ops.hisparse_ssd_clock(device_tensor, self.ring_ptr)
            if self._lib.cdll.hsd_clock_watch(
                self._handle, 1000, ctypes.byref(gpu_ns), ctypes.byref(host_ns)
            ):
                raise RuntimeError("HiSparse SSD clock probe timed out")
            offset = int(host_ns.value) - int(gpu_ns.value)
            best = offset if best is None else min(best, offset)
        torch.accelerator.synchronize()
        assert best is not None
        return best

    def host_now_ns(self) -> int:
        return int(self._lib.cdll.hsd_now_ns())

    def close(self) -> None:
        if self._handle is not None:
            self._lib.cdll.hsd_destroy(self._handle)
            self._handle = None
            self._regions.clear()

    def __del__(self) -> None:
        self.close()
