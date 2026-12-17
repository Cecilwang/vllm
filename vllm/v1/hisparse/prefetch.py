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
   copies the remaining misses (the corrective transfer). Attention reads
   only the rows that its exact top-k selects, so greedy outputs must not
   change.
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
`VLLM_HISPARSE_PREFETCH=A<d>|S<d>|B<d>:<multiple>[:all|:union][:diag][:nomark][:pgrows<r>][:wait|:early[:ordered|:ordered_exact]]`
(e.g. `A4:2.0`, `A4:2.0:union`, `S4:2.0`, `A4:1.25:all:early`,
`A4:1.25:all:early:ordered`) or `off:diag`. The model logs the mode and the
layers once.

- `B<d>` (DeepSeek-V3.2 family only, with `:early` and multiple 1) takes
  the source selector's exact top-k as the target's prediction: no
  predictor kernels run, and the prefetch starts at the source's top-k.
- `S<d>` (DeepSeek-V3.2 family only) predicts from
  `input_layernorm_l(A_{l-d} / w_{l-d})`: layer l's norm of the residual
  that enters layer l - d, instead of layer l - d's attention input.
- In models whose sparse layers share a selector's top-k (GLM-5.3: one
  selector and its followers form one HiSparse index group), each selector
  is a target and its prefetch fills the hot buffers of the whole group with
  one resolve, like the exact path's staged group swap.
- `:wait` starts a prefetch only after the source layer's own exact copies
  (in GLM-5.3 the staged copies of the source's followers); the default
  starts it right after the predictor.
- `:early` (DeepSeek-V3.2 family; every source must be a selector, e.g. A4
  or S4 on GLM-5.3) starts the predictor right after the source selector's
  exact top-k, on a predictor stream, instead of after the source's
  attention on the compute stream. The compute stream joins it just before
  the target's attention sublayer. Same predictions and counters; only the
  timing changes (one exception: where the compute stream would take
  persistent_topk, K' of 512/1024/2048 above 64 rows, the predictor stream
  takes the per-row top-k, so ties can resolve differently). Not with
  `:wait` (the source's exact copies are not queued yet at that point) or
  `A0`.
- `:ordered` (only with `:early`) puts the HiSparse copies in one order by
  layer: a target's prefetch resolve and gathers start only after all copies
  of its source's index group in this forward (the source selector's exact
  resolve and gathers and its followers' staged gathers), and the target's
  own exact copies follow its prefetch. `:ordered_exact` waits only for the
  source selector's own exact gathers. The predictor timing, the
  predictions and the counters do not change.
- `:pgrows<r>` (r = 1, 2, 4 or 8) splits each prefetch gather into launches
  of at most r rows of the swap plan, run one after the other on the copy
  stream, so that one launch takes fewer SMs (`hisparse_gather_compact`
  uses min(rows, 64) x min(8, max(1, 64 / rows)) blocks of 512 threads).
  The exact gathers do not change, and the copied rows are the same.

- `A0:<multiple>` is a validation mode: each target predicts from its own
  attention input, just before its own sublayer. At `A0:1.0:all` the
  predicted rows are the exact top-k (except a pool that this step completes),
  so the exact resolve should copy almost nothing.
- `:all` predicts every decode row of a request (all speculative rows), not
  only the first. It needs `rows x (K' + tail) <= device_buffer_size`.
- `:union` (DeepSeek-V3.2 family only) merges the scores of all decode rows
  of a request (element-wise max of the per-row logits, each row masked to
  its own length) and keeps one top-K' set per request for all its rows. It
  needs only `K' <= device_buffer_size`, like the first-row default.
- `:diag` adds per-layer counters (`PREFETCH_DIAG_FIELDS`) for every layer
  with a HiSparse cache and the MTP layer, computed on the compute stream
  after each selector's attention (see `layer_diagnostics`); a selector's
  followers get its counts. They cost compute time: time TPOT without
  `:diag`.
- `off:diag` runs the counters only: no predictor, prefetch or marker kernel
  apart from the counters' own.
- Marker kernels (`hisparse_prefetch_marker_kernel`, off with `:nomark`)
  delimit the added work in profiler traces. Grid x is the layer id + 1,
  grid y the phase: 1/2 predictor start/end (compute stream; predictor
  stream with `:early`), 3/4 counters start/end (compute stream), 5/6
  prefetch resolve+gather start/end (the layer's copy stream).

`VLLM_HISPARSE_STREAM_PRIO=copy=high,pred=low` (either part alone, also
with the prefetch off) creates the index groups' copy streams and the
`:early` predictor stream with CUDA stream priorities (see
`parse_hisparse_stream_priorities` in `vllm/v1/hisparse/runtime.py`).

Counters: the HiSparse connector stats add "prefetch copied rows" and
"prefetch resident rows"; "hot-buffer misses" are the exact rows that the
real resolve still copied. With `:diag`, the stats line adds the "diag"
totals, and `VLLM_HISPARSE_DIAG_OUT=<dir>` makes TP rank 0 write cumulative
per-layer counters to `<dir>/hisparse_layer_stats.jsonl` every
`VLLM_HISPARSE_DIAG_EVERY` engine steps and at shutdown
(`HiSparseLayerStatsWriter`).

Limits
------
- GLM-5.3-Flash (kpool indexer, `Glm5NextModel`) and the DeepSeek-V3.2 family
  (GLM-5.3, `DeepseekV32Model`) on CUDA only, without DCP.
- A request's predicted positions (rows x (`K'` + tail)) must fit
  `device_buffer_size`, because the resolver bounds a request's positions and
  its union by the hot-buffer size. Raise `hisparse_config.device_buffer_size`
  for large multiples or `:all`. Predicted rows share the LRU with the exact
  rows, so a large `K'` can evict rows that the real resolve would hit and
  then must copy again.
- Only targets with no selector (indexer layer) strictly between the source
  and the target (`d <= 4` for GLM-5.3-Flash and GLM-5.3).
- The predictor runs on the compute stream and adds its kernels to the decode
  step (with `:early` it shares the SMs with the compute and copy streams
  instead). It reads the K cache before layer `l` writes this step's new
  pool.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import regex as re
import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.hisparse.runtime import (
    ResolvedHiSparseConfig,
    _check_residency_shared_memory,
)

if TYPE_CHECKING:
    from torch import nn

    from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparseRuntime

logger = init_logger(__name__)

_DISTANCE_PATTERN = re.compile(r"^([AaSsBb])(\d+)$")
_MULTIPLE_PATTERN = re.compile(r"^(\d+(?:\.\d*)?|\.\d+)$")
_GATHER_ROWS_PATTERN = re.compile(r"^pgrows(\d+)$")
_GATHER_ROWS = (1, 2, 4, 8)
_FLAGS = frozenset(
    {"all", "diag", "nomark", "wait", "union", "early", "ordered", "ordered_exact"}
)

# Per-layer counters in HiSparseRuntime.prefetch_diag, in order. Rows are
# host-backed KV rows (device pages excluded), counted once per request and
# layer forward; see layer_diagnostics.
PREFETCH_DIAG_FIELDS = (
    "forwards",
    "exact_rows",
    "exact_rows_covered",
    "exact_first_rows",
    "exact_first_rows_covered",
    "corrective_rows",
    "prefetch_evicted_needed_rows",
    "predicted_misses",
    "predicted_rows",
    "prefetch_copied_rows",
)

# Marker phases (grid y of hisparse_prefetch_marker_kernel).
MARK_PREDICTOR_START = 1
MARK_PREDICTOR_END = 2
MARK_DIAG_START = 3
MARK_DIAG_END = 4
MARK_PREFETCH_START = 5
MARK_PREFETCH_END = 6


@dataclass(frozen=True, slots=True)
class HiSparsePrefetchSpec:
    """`distance` is None for `off` (counters only)."""

    distance: int | None
    multiple: float
    all_rows: bool = False
    diagnostics: bool = False
    markers: bool = True
    # S<d>: renormalize the source's attention input with the target's norm.
    renorm: bool = False
    # B<d>: the source selector's exact top-k is the prediction.
    reuse_source: bool = False
    # Start the prefetch after the source layer's own exact copies.
    wait_source: bool = False
    # One predicted set per request from the max of its decode rows' scores.
    union_rows: bool = False
    # Predict right after the source selector's top-k, on a predictor stream.
    early: bool = False
    # `:early` only: start a prefetch after all copies of the source's index
    # group, or only after the source selector's own exact gathers.
    ordered: bool = False
    ordered_exact: bool = False
    # `:pgrows<r>`: rows of the swap plan per prefetch gather launch.
    gather_rows: int | None = None

    @property
    def name(self) -> str:
        if self.distance is None:
            return "off"
        kind = "B" if self.reuse_source else "S" if self.renorm else "A"
        return f"{kind}{self.distance}"

    @property
    def predict(self) -> bool:
        return self.distance is not None

    def num_pools(self, top_k_pools: int) -> int:
        return math.ceil(self.multiple * top_k_pools)


def parse_hisparse_prefetch_spec(value: str | None) -> HiSparsePrefetchSpec | None:
    """Parse `A<d>|S<d>|B<d>:<multiple>[:all|:union][:diag][:nomark][:pgrows<r>]`
    followed by `[:wait|:early[:ordered|:ordered_exact]]`, or `off[:diag]`.

    None, an empty value and a plain `off` disable everything.
    """
    if value is None or not value.strip():
        return None
    parts = value.strip().split(":")
    if parts[0].lower() == "off":
        flags = {part.lower() for part in parts[1:]}
        if not flags <= {"diag"}:
            raise ValueError(
                f"VLLM_HISPARSE_PREFETCH={value!r}: 'off' takes only ':diag'."
            )
        if "diag" not in flags:
            return None
        return HiSparsePrefetchSpec(None, 0.0, diagnostics=True)
    distance = _DISTANCE_PATTERN.match(parts[0])
    multiple = _MULTIPLE_PATTERN.match(parts[1]) if len(parts) > 1 else None
    flags = {part.lower() for part in parts[2:]}
    gather_rows = [
        int(match.group(1))
        for match in map(_GATHER_ROWS_PATTERN.match, flags)
        if match is not None
    ]
    flags = {flag for flag in flags if _GATHER_ROWS_PATTERN.match(flag) is None}
    if len(gather_rows) > 1 or not set(gather_rows) <= set(_GATHER_ROWS):
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH={value!r}: at most one ':pgrows<r>', with "
            f"r in {_GATHER_ROWS}."
        )
    if distance is None or multiple is None or not flags <= _FLAGS:
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH={value!r}: expected "
            "'A<d>|S<d>|B<d>:<multiple>[:all|:union][:diag][:nomark][:pgrows<r>]"
            "[:wait|:early[:ordered|:ordered_exact]]' or 'off:diag', e.g. "
            "'A4:2.0' or 'A4:1.25:all:early:pgrows2'."
        )
    if float(multiple.group(1)) <= 0:
        raise ValueError(f"VLLM_HISPARSE_PREFETCH={value!r}: need multiple > 0.")
    if {"all", "union"} <= flags:
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH={value!r}: ':all' and ':union' exclude each other."
        )
    if {"early", "wait"} <= flags:
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH={value!r}: ':early' and ':wait' exclude "
            "each other: at the source's top-k its own copies are not queued yet."
        )
    if {"ordered", "ordered_exact"} <= flags:
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH={value!r}: ':ordered' and ':ordered_exact' "
            "exclude each other."
        )
    if flags & {"ordered", "ordered_exact"} and "early" not in flags:
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH={value!r}: ':ordered' and ':ordered_exact' "
            "need ':early'."
        )
    if "early" in flags and int(distance.group(2)) == 0:
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH={value!r}: ':early' needs a source layer "
            "before the target (d >= 1)."
        )
    renorm = distance.group(1) in "Ss"
    if renorm and int(distance.group(2)) == 0:
        raise ValueError(f"VLLM_HISPARSE_PREFETCH={value!r}: S needs d >= 1.")
    reuse_source = distance.group(1) in "Bb"
    if reuse_source and (
        "early" not in flags or "union" in flags or float(multiple.group(1)) != 1.0
    ):
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH={value!r}: B<d> takes the source selector's "
            "top-k at its top-k point: it needs ':early' and multiple 1, and "
            "not ':union'."
        )
    return HiSparsePrefetchSpec(
        int(distance.group(2)),
        float(multiple.group(1)),
        all_rows="all" in flags,
        diagnostics="diag" in flags,
        markers="nomark" not in flags,
        renorm=renorm,
        reuse_source=reuse_source,
        wait_source="wait" in flags,
        union_rows="union" in flags,
        early="early" in flags,
        ordered="ordered" in flags,
        ordered_exact="ordered_exact" in flags,
        gather_rows=gather_rows[0] if gather_rows else None,
    )


# The engine's prefetch (one model per worker process), and layers that a
# second model (the MTP drafter) registered before it was built.
_ACTIVE_PREFETCH: Any = None
_PENDING_COUNTED: list[nn.Module] = []


def set_active_hisparse_prefetch(prefetch: Any) -> None:
    """Make `prefetch` (with `add_counted_layer(layer)`) take the layers that
    `register_hisparse_counted_layer` got."""
    global _ACTIVE_PREFETCH
    _ACTIVE_PREFETCH = prefetch
    while _PENDING_COUNTED:
        prefetch.add_counted_layer(_PENDING_COUNTED.pop())


def register_hisparse_counted_layer(layer: nn.Module) -> None:
    """Add a layer outside the target model (the MTP layer) to the per-layer
    counters of `VLLM_HISPARSE_PREFETCH=...:diag`."""
    if _ACTIVE_PREFETCH is not None:
        _ACTIVE_PREFETCH.add_counted_layer(layer)
    else:
        _PENDING_COUNTED.append(layer)


@triton.jit
def hisparse_prefetch_marker_kernel(out_ptr):
    # Does no work: its name and grid (layer + 1, phase) mark a trace.
    tl.store(out_ptr + tl.program_id(1), tl.program_id(0))


def launch_marker(buffer: torch.Tensor, layer_idx: int, phase: int) -> None:
    """Launch the marker kernel on the current stream; `buffer` holds >= 8
    int32."""
    hisparse_prefetch_marker_kernel[(layer_idx + 1, phase)](buffer, num_warps=1)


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
    without state and for pages that the device holds. `batch_rows` must be
    valid batch rows.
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


@dataclass(slots=True)
class _KeyContext:
    """Turns positions into (request, host row) keys: request x rows + row."""

    runtime: HiSparseRuntime
    device_handle: HiSparseCacheHandle
    block_size: int

    @property
    def num_host_rows(self) -> int:
        return self.runtime.host_cache.shape[0]

    def keys(self, logical: torch.Tensor, request_rows: torch.Tensor) -> torch.Tensor:
        """[rows, width] keys of request-relative positions, -1 when the row
        has no request or the position is not host-backed."""
        host_block_table = self.device_handle.host_block_table
        request_state_indices = self.runtime.request_state_indices
        assert host_block_table is not None and request_state_indices is not None
        rows = _host_rows(
            logical,
            request_rows.clamp(min=0),
            host_block_table,
            self.device_handle.block_table,
            request_state_indices,
            self.block_size,
            self.num_host_rows,
        )
        valid = (rows >= 0) & (request_rows >= 0)[:, None]
        return torch.where(valid, request_rows[:, None] * self.num_host_rows + rows, -1)

    def plan_keys(
        self,
        host_rows: torch.Tensor,
        device_rows: torch.Tensor,
        counts: torch.Tensor,
        request_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Flat keys of the rows that a resolver's compact swap plan copies.

        A request's entries start at its first row and stay in its rows, so
        each entry's row gives its request.
        """
        width = host_rows.shape[1]
        listed = torch.arange(width, device=host_rows.device)[None, :] < counts[:, None]
        valid = listed & (device_rows >= 0) & (host_rows >= 0)
        valid &= (request_rows >= 0)[:, None]
        keys = request_rows[:, None] * self.num_host_rows + host_rows.long()
        return torch.where(valid, keys, -1).reshape(-1)


def _first_of_run(keys: torch.Tensor) -> torch.Tensor:
    """Sorted flat `keys` with repeats and invalid (< 0) entries set to -1."""
    ordered = keys.reshape(-1).sort().values
    previous = torch.cat((ordered.new_full((1,), -1), ordered[:-1]))
    return torch.where((ordered >= 0) & (ordered != previous), ordered, -1)


def _count_in(sorted_reference: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Number of valid (>= 0) `queries` that the sorted 1-D reference holds."""
    queries = queries.reshape(-1)
    index = torch.searchsorted(sorted_reference, queries)
    index = index.clamp_(max=sorted_reference.numel() - 1)
    return ((sorted_reference[index] == queries) & (queries >= 0)).sum()


def first_rows_of_requests(request_rows: torch.Tensor) -> torch.Tensor:
    """Rows that start a request's run of decode rows (rows are grouped)."""
    previous = torch.cat((request_rows.new_full((1,), -1), request_rows[:-1]))
    return (request_rows >= 0) & (request_rows != previous)


@dataclass(slots=True)
class PredictedRows:
    """A layer's prediction in this forward, as its prefetch resolved it."""

    logical: torch.Tensor  # [P, W] request-relative positions
    request_rows: torch.Tensor  # [P] batch row of each row, -1 for none
    first_rows: torch.Tensor  # [P] whether the row predicts a first row
    scratch: HiSparsePrefetchScratch  # holds the prefetch's swap plan
    # [R, hot slots] host row of every hot slot of batch rows 0..R-1 just
    # before the prefetch resolve (see snapshot_resident_rows), or None.
    resident_before: torch.Tensor | None = None


def snapshot_resident_rows(
    runtime: HiSparseRuntime, out: torch.Tensor, num_requests: int
) -> torch.Tensor:
    """Copy the hot-buffer slot map (host row per slot, -1 for empty) of batch
    rows 0..num_requests-1 into `out[:num_requests]`.

    Enqueue it on the group's copy stream just before the prefetch resolve:
    the counters then find which needed rows that resolve evicted. Rows
    without request state read state 0 and are masked by the counters.
    """
    request_state_indices = runtime.request_state_indices
    assert request_state_indices is not None
    states = request_state_indices[:num_requests].long().clamp(min=0)
    snapshot = out[:num_requests]
    torch.index_select(
        runtime.index_group.device_global_indices, 0, states, out=snapshot
    )
    return snapshot


def layer_diagnostics(
    runtime: HiSparseRuntime,
    device_handle: HiSparseCacheHandle,
    *,
    exact_logical: torch.Tensor,
    request_rows: torch.Tensor,
    block_size: int,
    predicted: PredictedRows | None,
) -> torch.Tensor:
    """One layer forward's counters ([len(PREFETCH_DIAG_FIELDS)] int64), to
    add to `HiSparseRuntime.prefetch_diag` of the layer (and of the selector's
    followers, which use the same top-k and swap plans).

    Run on the compute stream after the layer's attention, when its exact
    top-k (`exact_logical`, one row per decode token), its group's resolve
    swap plan and the prefetch's swap plan are final. `runtime` is the group
    leader (the selector). `request_rows` maps each
    decode row to its batch row (-1 for padding). Rows are host-backed KV
    rows, counted once per request (distinct across its decode rows), as
    `PREFETCH_DIAG_FIELDS`:

    - forwards: layer forwards counted (the MTP layer runs once per draft
      step);
    - exact_rows: rows of the exact top-k of all decode rows;
    - exact_rows_covered: of those, rows in the request's predicted set;
    - exact_first_rows / exact_first_rows_covered: the same for the first
      decode row of each request against the first-row prediction;
    - corrective_rows: rows that the exact resolve copied;
    - prefetch_evicted_needed_rows: of those, rows that the hot buffer held
      just before the prefetch resolve (`PredictedRows.resident_before`):
      the prefetch evicted them and the exact resolve copied them again;
    - predicted_misses: of corrective rows, rows in the request's predicted set
      (about 0 when the prefetch works);
    - predicted_rows: rows of the predicted set;
    - prefetch_copied_rows: rows that the prefetch copied (the others in the
      predicted set were already resident).

    GPU only, static shapes, no host sync.
    """
    group = runtime.index_group
    context = _KeyContext(runtime, device_handle, block_size)
    request_rows = request_rows.long()
    num_rows = exact_logical.shape[0]
    exact = context.keys(exact_logical, request_rows)
    exact_distinct = _first_of_run(exact)
    first = first_rows_of_requests(request_rows)
    # A row's positions are distinct, so its keys are too.
    exact_first = torch.where(first[:, None], exact, -1).reshape(-1)
    shared = group.shared_topk
    corrective = context.plan_keys(
        shared.swap_host_physical_rows[:num_rows],
        shared.swap_device_physical_rows[:num_rows],
        shared.swap_counts[:num_rows],
        request_rows,
    )
    zero = exact.new_zeros(())
    counts = dict.fromkeys(PREFETCH_DIAG_FIELDS, zero)
    counts["forwards"] = exact.new_ones(())
    counts["exact_rows"] = (exact_distinct >= 0).sum()
    counts["exact_first_rows"] = (exact_first >= 0).sum()
    counts["corrective_rows"] = (corrective >= 0).sum()
    if predicted is not None:
        predicted_rows = predicted.request_rows.long()
        keys = context.keys(predicted.logical, predicted_rows)
        ordered = keys.reshape(-1).sort().values
        first_ordered = (
            torch.where(predicted.first_rows[:, None], keys, -1)
            .reshape(-1)
            .sort()
            .values
        )
        num_predicted = predicted.logical.shape[0]
        scratch = predicted.scratch
        copied = context.plan_keys(
            scratch.swap_host_physical_rows[:num_predicted],
            scratch.swap_device_physical_rows[:num_predicted],
            scratch.swap_counts[:num_predicted],
            predicted_rows,
        )
        counts["exact_rows_covered"] = _count_in(ordered, exact_distinct)
        counts["exact_first_rows_covered"] = _count_in(first_ordered, exact_first)
        counts["predicted_misses"] = _count_in(ordered, corrective)
        counts["predicted_rows"] = (_first_of_run(ordered) >= 0).sum()
        counts["prefetch_copied_rows"] = (copied >= 0).sum()
        resident = predicted.resident_before
        if resident is not None:
            # Keys of the rows each request's hot buffer held before the
            # prefetch; rows without request state hold nothing.
            request_state_indices = runtime.request_state_indices
            assert request_state_indices is not None
            batch_rows = torch.arange(resident.shape[0], device=resident.device)
            has_state = request_state_indices[: resident.shape[0]] >= 0
            held = torch.where(
                (resident >= 0) & has_state[:, None],
                batch_rows[:, None] * context.num_host_rows + resident.long(),
                -1,
            )
            counts["prefetch_evicted_needed_rows"] = _count_in(
                held.reshape(-1).sort().values, corrective
            )
    return torch.stack([counts[name] for name in PREFETCH_DIAG_FIELDS])


class HiSparseLayerStatsWriter:
    """Writes cumulative per-layer counters as JSON lines (TP rank 0).

    Every `every` engine steps it copies each layer's `prefetch_diag` to
    pinned memory without blocking and writes the line once the copy is done
    (a later step). `close()` syncs once and writes the final line.
    """

    FILE_NAME = "hisparse_layer_stats.jsonl"

    def __init__(
        self,
        layers: list[tuple[str, str, HiSparseRuntime]],
        out_dir: str,
        every: int,
        prefetch: str | None,
    ) -> None:
        self.layers = layers
        self.every = max(1, every)
        self.prefetch = prefetch
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, self.FILE_NAME)
        self.host = torch.empty(
            (len(layers), len(PREFETCH_DIAG_FIELDS)),
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self.event = torch.Event()
        self.steps = 0
        self.pending_step: int | None = None
        logger.info(
            "HiSparse per-layer counters for layers %s go to %s every %d steps.",
            [layer_id for layer_id, _, _ in layers],
            self.path,
            self.every,
        )

    def step(self, capturing: bool) -> None:
        self.steps += 1
        if self.pending_step is not None and self.event.query():
            self._write(self.pending_step, final=False)
            self.pending_step = None
        if self.pending_step is None and not capturing and self.steps % self.every == 0:
            self._snapshot(blocking=False)
            self.pending_step = self.steps

    def close(self) -> None:
        try:
            torch.accelerator.synchronize()
            if self.pending_step is not None:
                self._write(self.pending_step, final=False)
                self.pending_step = None
            self._snapshot(blocking=True)
            self._write(self.steps, final=True)
        except RuntimeError as error:
            logger.warning("HiSparse per-layer counters not written: %s", error)

    def _snapshot(self, blocking: bool) -> None:
        for index, (_, _, runtime) in enumerate(self.layers):
            assert runtime.prefetch_diag is not None
            self.host[index].copy_(runtime.prefetch_diag, non_blocking=not blocking)
        if not blocking:
            self.event.record()

    def _write(self, step: int, final: bool) -> None:
        layers = {}
        for (layer_id, name, runtime), values in zip(
            self.layers, self.host.tolist(), strict=True
        ):
            counters = dict(zip(PREFETCH_DIAG_FIELDS, values, strict=True))
            counters["exact_rows_not_covered"] = (
                counters["exact_rows"] - counters["exact_rows_covered"]
            )
            counters["prefetch_resident_rows"] = (
                counters["predicted_rows"] - counters["prefetch_copied_rows"]
            )
            counters["row_bytes"] = runtime.row_bytes
            counters["name"] = name
            layers[layer_id] = counters
        line = {
            "step": step,
            "time": time.time(),
            "final": final,
            "prefetch": self.prefetch,
            "layers": layers,
        }
        with open(self.path, "a") as file:
            file.write(json.dumps(line) + "\n")
