# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device operations used by the common HiSparse runtime and connector."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.import_utils import resolve_obj_by_qualname

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseRuntime
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


class HiSparseBackend:
    supports_shared_host_pool = False
    stats_dtype = torch.uint64

    def check_available(self) -> None:
        raise NotImplementedError

    def pin_tensor(self, tensor: torch.Tensor) -> None:
        raise NotImplementedError

    def unpin_tensor(self, tensor: torch.Tensor) -> None:
        raise NotImplementedError

    def create_cache_ops(self, runtime: HiSparseRuntime) -> Any:
        raise NotImplementedError

    def validate_kv_cache_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Validate device cache formats before allocating or pinning storage."""

    def prepare_kv_cache_views(
        self,
        kv_cache_config: KVCacheConfig,
        kv_caches: dict[str, Any],
        forward_context: dict[str, Any],
    ) -> None:
        """Adapt device views before runtime binding; retain allocation ownership.

        Called once per cache initialization, inside the common rollback scope.
        Backends must not put per-step metadata or transfers in this hook.
        """

    def create_ipc_event(self) -> Any:
        """Create an event that can be exported to another process."""
        raise NotImplementedError

    def export_event(self, event: Any) -> Any:
        raise NotImplementedError

    def import_event(self, device: torch.device, handle: Any) -> Any:
        raise NotImplementedError

    def gather_device_rows(
        self, source: torch.Tensor, destination: torch.Tensor, rows: torch.Tensor
    ) -> None:
        """Copy device rows into staging without changing their payload format.

        `source` is a paged `[blocks, block_size, row_width]` cache with
        contiguous rows, and `rows` index its rows in memory order: blocks
        start `source.stride(0) // source.stride(1)` rows apart.
        """
        num_blocks, block_size, row_width = source.shape
        block_stride = source.stride(0) // source.stride(1)
        source_rows = source.as_strided(
            ((num_blocks - 1) * block_stride + block_size, row_width), (row_width, 1)
        )
        torch.index_select(
            source_rows, 0, rows, out=destination.view(source_rows.dtype)
        )

    def is_current_stream_capturing(self) -> bool:
        raise NotImplementedError

    def swap_blocks_batch(
        self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor
    ) -> None:
        """Enqueue device-to-host copies on the current stream."""
        raise NotImplementedError


class CUDAHiSparseBackend(HiSparseBackend):
    supports_shared_host_pool = True

    def check_available(self) -> None:
        names = (
            "hisparse_resolve_residency",
            "hisparse_invalidate_written_slots",
            "hisparse_gather_plan",
            "hisparse_gather_compact",
        )
        if not all(hasattr(torch.ops._C_cache_ops, name) for name in names):
            raise RuntimeError(
                "HiSparse requires its compiled _C_cache_ops CUDA kernels. "
                "Rebuild vLLM from source with csrc/hisparse_kernels.cu."
            )

    def pin_tensor(self, tensor: torch.Tensor) -> None:
        from vllm.utils.host_memory import pin_tensor

        pin_tensor(tensor)

    def unpin_tensor(self, tensor: torch.Tensor) -> None:
        from vllm.utils.host_memory import unpin_tensor

        unpin_tensor(tensor)

    def create_cache_ops(self, runtime: HiSparseRuntime) -> Any:
        return _cuda_cache_ops()

    def create_ipc_event(self) -> Any:
        return torch.cuda.Event(interprocess=True)

    def export_event(self, event: Any) -> Any:
        return event.ipc_handle()

    def import_event(self, device: torch.device, handle: Any) -> Any:
        return torch.cuda.Event.from_ipc_handle(device, handle)

    def is_current_stream_capturing(self) -> bool:
        return torch.cuda.is_current_stream_capturing()

    def swap_blocks_batch(
        self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor
    ) -> None:
        from vllm import _custom_ops as ops

        ops.swap_blocks_batch(src, dst, sizes)


class ROCmHiSparseBackend(CUDAHiSparseBackend):  # unref: ignore[unused-class]
    """The CUDA backend through HIP, with one private host pool per rank.

    Local TP ranks do not share one host pool: on ROCm 10 (HIP 7.15) a wait
    on an interprocess event returns before an earlier async device-to-host
    copy on the recording stream completes, so readers could see partial
    mirror writes. Each rank registers its own contiguous pool instead.
    """

    supports_shared_host_pool = False


_GATHER_OPS = ("hisparse_gather_plan", "hisparse_gather_compact")
# Experiment only (AIA-4490): the sharded staging ops, from the library when it
# has them (a library without them leaves sharded staging off).
SHARD_OPS = ("hisparse_shard_push", "hisparse_shard_wait_copy")
# Experiment only (AIA-4785): the union-only staging ops.
UNION_OPS = ("hisparse_union_push", "hisparse_union_wait_copy")


class _GatherOpsOverride:
    """The gather ops of VLLM_HISPARSE_GATHER_LIB; every other op from
    torch.ops._C_cache_ops."""

    def __init__(self, gather_ops: Any) -> None:
        self._gather_ops = gather_ops

    def __getattr__(self, name: str) -> Any:
        if name in _GATHER_OPS or name in SHARD_OPS or name in UNION_OPS:
            return getattr(self._gather_ops, name)
        return getattr(torch.ops._C_cache_ops, name)


@cache
def _cuda_cache_ops() -> Any:
    """Experiment only (AIA-4483, not for upstream): with
    VLLM_HISPARSE_GATHER_LIB and VLLM_HISPARSE_GATHER_NS set, run
    hisparse_gather_plan and hisparse_gather_compact from that library (built
    from this branch's csrc/hisparse_kernels.cu for a prebuilt image whose _C
    has other kernels)."""
    lib, ns = envs.VLLM_HISPARSE_GATHER_LIB, envs.VLLM_HISPARSE_GATHER_NS
    if lib is None and ns is None:
        return torch.ops._C_cache_ops
    if lib is None or ns is None:
        raise RuntimeError(
            "VLLM_HISPARSE_GATHER_LIB and VLLM_HISPARSE_GATHER_NS must be set together."
        )
    torch.ops.load_library(lib)
    gather_ops = getattr(torch.ops, ns)
    for name in _GATHER_OPS:
        getattr(gather_ops, name)
    logger.info("HiSparse: %s from torch.ops.%s (%s).", _GATHER_OPS, ns, lib)
    return _GatherOpsOverride(gather_ops)


def get_hisparse_backend() -> HiSparseBackend:
    backend_cls = current_platform.get_hisparse_backend_cls()
    if backend_cls is None:
        raise RuntimeError("The current platform does not support HiSparse.")
    return _get_hisparse_backend(backend_cls)


@cache
def _get_hisparse_backend(backend_cls: str) -> HiSparseBackend:
    return resolve_obj_by_qualname(backend_cls)()
