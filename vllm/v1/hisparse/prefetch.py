# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental predictive prefetch for HiSparse decode (prototype).

Design
------
Without prefetch, a HiSparse sparse-attention layer copies the host rows of
its top-k into its GPU hot buffer only after its own indexer has run, and its
attention waits for that copy. With prefetch, each sparse-attention layer `l`
gets a predicted top-k earlier in the same forward, from the attention input
of layer `l - d`:

1. Predictor (compute stream, model code). Layer `l`'s own indexer query path
   (q-LoRA projection and norm, `wq_b`, head weights, RoPE, Hadamard rotation,
   FP8 quantization) runs on the hidden state that the attention (or linear
   attention) sublayer of layer `l - d` receives. The query scores layer
   `l`'s existing indexer K cache with the same paged MQA-logits kernel and
   metadata as the real decode path, writes no cache, and keeps the top
   `K'` pools (`K'` is `multiple` x the model's top-k pools) of the first
   decode row of every request, or of every decode row with `:all`. The
   pools expand to request-relative token positions, with the incomplete tail
   pool appended, which is the logical layout that the HiSparse resolver
   takes.
2. Prefetch (layer `l`'s HiSparse copy stream). An event after the predictor
   starts `hisparse_resolve_residency` and `hisparse_gather_compact` for layer
   `l` on the predicted rows, with scratch outputs. This changes only layer
   `l`'s hot-buffer LRU state and hot rows. Layer `l`'s own resolve later runs
   on the same stream, unchanged: it sees the prefetched rows as hits and
   copies the remaining misses. Attention reads only the rows that its exact
   top-k selects, so greedy outputs must not change.
3. Ordering. The prefetch for `l` starts after every earlier sparse layer's
   attention, because the predictor runs before the sublayer of a linear
   attention source and after the sublayer of a sparse-attention source
   (before the target's own sublayer for `d = 0`). Thus prefetches never
   overlap each other or an exact copy of an earlier layer, and all targets
   share one scratch.

CUDA graphs: the prefetch runs only for pure decode batches in FULL graphs or
eager mode, with static shapes per captured batch size, no host syncs, and
event fork/join on the layer's copy stream as HiSparse already does. It skips
prefill, mixed, padded (non-uniform) and piecewise-graph batches.

Enable
------
`VLLM_HISPARSE_PREFETCH=A<d>:<multiple>[:all][:diag]`, e.g. `A4:2.0` or
`A1:1.25`. The model logs the mode and the target layers once at startup.

- `A0:<multiple>` is a validation mode: each target predicts from its own
  attention input, just before its own sublayer. At `A0:1.0:all` the
  predicted rows are the exact top-k (except a pool that this step completes),
  so the exact resolve should copy almost nothing.
- `:all` predicts every decode row of a request (all speculative rows), not
  only the first. It needs `rows x (K' + tail) <= device_buffer_size`.
- `:diag` adds GPU-only recall counters, computed after each target's
  attention (see `accumulate_prefetch_diagnostics`). They cost time.

Counters: the HiSparse connector stats add "prefetch copied rows" (predicted
rows that the prefetch copied) and "prefetch resident rows" (predicted rows
already resident); "hot-buffer misses" are the exact rows that the real
resolve still copied. `:diag` adds the "diag" fields.

Limits
------
- GLM-5.3 (kpool indexer, `Glm5NextModel`) on CUDA only, without DCP.
- A request's predicted positions (rows x (`K'` + tail)) must fit
  `device_buffer_size`, because the resolver bounds a request's positions and
  its union by the hot-buffer size. Raise `hisparse_config.device_buffer_size`
  for large multiples or `:all`. Predicted rows share the LRU with the exact
  rows, so a large `K'` can evict rows that the real resolve would hit and
  then must copy again.
- Only targets with no sparse-attention layer strictly between the source
  and the target (`d <= 4` for GLM-5.3-Flash).
- The predictor runs on the compute stream and adds its kernels to the decode
  step. It reads the K cache before layer `l` writes this step's new pool.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import regex as re
import torch

from vllm.config import VllmConfig
from vllm.v1.hisparse.runtime import (
    ResolvedHiSparseConfig,
    _check_residency_shared_memory,
)

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparseRuntime

_DISTANCE_PATTERN = re.compile(r"^[Aa](\d+)$")
_MULTIPLE_PATTERN = re.compile(r"^(\d+(?:\.\d*)?|\.\d+)$")
_FLAGS = frozenset({"all", "diag"})

# Fields of HiSparseIndexGroup.prefetch_diag, in order.
PREFETCH_DIAG_FIELDS = (
    "prefetch_diag_exact_first_rows",
    "prefetch_diag_predicted_first_rows",
    "prefetch_diag_exact_misses",
    "prefetch_diag_predicted_misses",
    "prefetch_diag_first_row_misses",
)


@dataclass(frozen=True, slots=True)
class HiSparsePrefetchSpec:
    distance: int
    multiple: float
    all_rows: bool = False
    diagnostics: bool = False

    def num_pools(self, top_k_pools: int) -> int:
        return math.ceil(self.multiple * top_k_pools)


def parse_hisparse_prefetch_spec(value: str | None) -> HiSparsePrefetchSpec | None:
    """Parse `A<d>:<multiple>[:all][:diag]`; None or empty disables prefetch."""
    if value is None or not value.strip():
        return None
    parts = value.strip().split(":")
    distance = _DISTANCE_PATTERN.match(parts[0])
    multiple = _MULTIPLE_PATTERN.match(parts[1]) if len(parts) > 1 else None
    flags = {part.lower() for part in parts[2:]}
    if distance is None or multiple is None or not flags <= _FLAGS:
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH={value!r}: expected "
            "'A<d>:<multiple>[:all][:diag]', e.g. 'A4:2.0' or 'A0:1.0:all:diag'."
        )
    if float(multiple.group(1)) <= 0:
        raise ValueError(f"VLLM_HISPARSE_PREFETCH={value!r}: need multiple > 0.")
    return HiSparsePrefetchSpec(
        int(distance.group(1)),
        float(multiple.group(1)),
        all_rows="all" in flags,
        diagnostics="diag" in flags,
    )


@dataclass(slots=True)
class HiSparsePrefetchScratch:
    """Persistent prefetch buffers, one row per predicted row, shared by all
    targets.

    The copy stream reads them after the compute stream wrote them, so they
    must not come from the caching allocator per call.
    """

    predicted: torch.Tensor
    request_ids: torch.Tensor
    hot_rows: torch.Tensor
    swap_host_physical_rows: torch.Tensor
    swap_device_physical_rows: torch.Tensor
    swap_counts: torch.Tensor

    @classmethod
    def allocate(
        cls, max_rows: int, width: int, device: torch.device | str
    ) -> HiSparsePrefetchScratch:
        def rows() -> torch.Tensor:
            return torch.full((max_rows, width), -1, dtype=torch.int32, device=device)

        return cls(
            predicted=rows(),
            request_ids=torch.arange(max_rows, dtype=torch.int32, device=device),
            hot_rows=rows(),
            swap_host_physical_rows=rows(),
            swap_device_physical_rows=rows(),
            swap_counts=torch.zeros(max_rows, dtype=torch.int32, device=device),
        )


def check_hisparse_prefetch_width(
    vllm_config: VllmConfig,
    model_top_k: int,
    width: int,
    rows_per_request: int,
    device: torch.device,
) -> ResolvedHiSparseConfig:
    """Reject predicted rows that the residency resolver cannot take.

    `model_top_k` is the logical top-k row width that HiSparse was configured
    with; `width` is the predicted row width (pools x kpool + tail). One
    request's positions, `rows_per_request x width`, bound its union.
    """
    config = ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k)
    if config is None:
        raise ValueError("VLLM_HISPARSE_PREFETCH requires attention hisparse_config.")
    positions = rows_per_request * width
    if positions > config.device_buffer_size:
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH predicts {rows_per_request} x {width} = "
            f"{positions} positions per request, more than HiSparse "
            f"device_buffer_size={config.device_buffer_size}. Lower the "
            "multiple, drop ':all' or raise hisparse_config.device_buffer_size."
        )
    if device.type == "cuda":
        _check_residency_shared_memory(
            device, replace(config, max_union_rows=positions)
        )
    return config


def _host_rows(
    logical: torch.Tensor,
    batch_rows: torch.Tensor,
    host_block_table: torch.Tensor,
    device_block_table: torch.Tensor | None,
    request_state_indices: torch.Tensor,
    block_size: int,
    num_host_rows: int,
) -> torch.Tensor:
    """Host rows that the resolver would load for request-relative positions.

    Mirrors `translate_topk_entry`: -1 for invalid positions, for requests
    without state and for pages that the device holds.
    """
    positions = logical.long()
    blocks = torch.div(positions, block_size, rounding_mode="floor")
    offsets = positions - blocks * block_size
    num_blocks = host_block_table.shape[1]
    valid = (positions >= 0) & (blocks < num_blocks)
    physical = (
        host_block_table[batch_rows].long().gather(1, blocks.clamp(0, num_blocks - 1))
    )
    rows = torch.where(valid & (physical > 0), physical * block_size + offsets, -1)
    rows = torch.where(rows < num_host_rows, rows, -1)
    states = request_state_indices[batch_rows].long()
    rows = torch.where((states >= 0)[:, None], rows, -1)
    if device_block_table is not None:
        num_pages = device_block_table.shape[1]
        device_blocks = (
            device_block_table[states.clamp(min=0)]
            .long()
            .gather(1, blocks.clamp(0, num_pages - 1))
        )
        on_device = (device_blocks > 0) & (blocks < num_pages)
        rows = torch.where(on_device, -1, rows)
    return rows


def _count_members(reference: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Number of valid (>= 0) entries of each row of `queries` that its row
    of `reference` holds."""
    ordered = reference.sort(dim=1).values.contiguous()
    index = torch.searchsorted(ordered, queries.contiguous())
    index = index.clamp_(max=ordered.shape[1] - 1)
    found = (ordered.gather(1, index) == queries) & (queries >= 0)
    return found.sum()


def accumulate_prefetch_diagnostics(
    runtime: HiSparseRuntime,
    device_handle: HiSparseCacheHandle,
    *,
    exact_first_rows: torch.Tensor,
    predicted_first_rows: torch.Tensor,
    predicted_requests: torch.Tensor,
    rows_per_request: int,
    block_size: int,
) -> None:
    """Add one step's prefetch recall to `runtime.index_group.prefetch_diag`.

    Run on the compute stream after the layer's attention, so that the exact
    resolve's swap plan is final. Inputs are request-relative positions with
    one row per request: the exact top-k of its first decode row, the
    prediction for that row, and all predicted rows of the request. Counted
    in host rows (device pages excluded), as `PREFETCH_DIAG_FIELDS`:

    0. exact rows of the first decode rows,
    1. of those, rows that the first-row prediction holds,
    2. rows that the exact resolve copied (all decode rows),
    3. of those, rows that the request's prediction holds,
    4. of those, rows that the first decode row's exact top-k holds.

    GPU only, static shapes, no host sync.
    """
    group = runtime.index_group
    diag = group.prefetch_diag
    host_block_table = device_handle.host_block_table
    request_state_indices = runtime.request_state_indices
    assert diag is not None and host_block_table is not None
    assert request_state_indices is not None
    num_requests = exact_first_rows.shape[0]
    device = diag.device
    batch_rows = torch.arange(num_requests, device=device)

    def host_rows(logical: torch.Tensor) -> torch.Tensor:
        return _host_rows(
            logical,
            batch_rows,
            host_block_table,
            device_handle.block_table,
            request_state_indices,
            block_size,
            runtime.host_cache.shape[0],
        )

    exact = host_rows(exact_first_rows)
    predicted_first = host_rows(predicted_first_rows)
    predicted = host_rows(predicted_requests)
    shared = group.shared_topk
    num_rows = num_requests * rows_per_request
    plan_width = rows_per_request * shared.swap_host_physical_rows.shape[1]
    misses = shared.swap_host_physical_rows[:num_rows].reshape(num_requests, -1)
    loaded = shared.swap_device_physical_rows[:num_rows].reshape(num_requests, -1)
    counts = shared.swap_counts[:num_rows].reshape(num_requests, -1).sum(dim=1)
    listed = torch.arange(plan_width, device=device)[None, :] < counts[:, None]
    misses = torch.where(listed & (loaded >= 0), misses.long(), -1)
    diag.add_(
        torch.stack(
            (
                (exact >= 0).sum(),
                _count_members(predicted_first, exact),
                (misses >= 0).sum(),
                _count_members(predicted, misses),
                _count_members(exact, misses),
            )
        )
    )
