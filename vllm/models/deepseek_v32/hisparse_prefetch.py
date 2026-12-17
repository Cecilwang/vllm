# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse predictive prefetch for the DeepSeek-V3.2 family (GLM-5.3).

The design, the switch and the limits are in `vllm/v1/hisparse/prefetch.py`.
Here a selector (a layer with its own indexer) and the layers after it that
reuse its top-k form one HiSparse index group: one slot map and LRU, one
copy stream, one hot buffer per layer. A target is a selector; its predictor
is the selector's own indexer query path (the kernels and the call order of
`DeepseekV32Attention.forward`, as in `janus_probe._index_query`) on the
attention input of layer l - d, scored like the decode path of
`sparse_attn_indexer` without a cache write. Its prefetch resolves once and
gathers into the hot buffer of every layer of the group.

With `:early` the source selector's attention calls the predictor right after
its exact top-k (`DeepseekV32Attention.hisparse_topk_hook`), and the predictor
runs on a predictor stream; the compute stream joins it just before the
target's attention sublayer. With `:ordered`/`:ordered_exact` the target's
copies are queued later, in after_sublayer(source), behind the source group's
copies (an event on that group's copy stream).
"""

from __future__ import annotations

import functools
import math
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.sparse_attn_indexer import (
    as_fp32_logits,
    kv_cache_as_quant_view,
)
from vllm.models.deepseek_v32.attention import DeepseekV32Attention
from vllm.models.deepseek_v32.common.kernels import fused_norm_rope, fused_q
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits, mqa_logits_mx_inputs
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
from vllm.v1.attention.ops.common import pack_seq_triton
from vllm.v1.hisparse.prefetch import (
    MARK_DIAG_END,
    MARK_DIAG_START,
    MARK_PREDICTOR_END,
    MARK_PREDICTOR_START,
    MARK_PREFETCH_END,
    MARK_PREFETCH_START,
    HiSparsePrefetchScratch,
    HiSparsePrefetchSpec,
    PredictedRows,
    check_hisparse_prefetch_width,
    first_rows_of_requests,
    launch_marker,
    layer_diagnostics,
    parse_hisparse_prefetch_spec,
    set_active_hisparse_prefetch,
    snapshot_resident_rows,
)
from vllm.v1.hisparse.runtime import (
    is_hisparse_group_prefetch_batch,
    new_hisparse_stream,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

logger = init_logger(__name__)


@dataclass(slots=True)
class _Group:
    """A selector and the layers that reuse its top-k (one index group)."""

    selector_idx: int
    attn: DeepseekV32Attention
    # The group's cache handles, the selector's (the leader) first.
    members: tuple[HiSparseCacheHandle, ...]

    @property
    def leader(self) -> HiSparseCacheHandle:
        return self.members[0]


def _selector_group(layer: nn.Module) -> _Group | None:
    """The index group that `layer` leads, or None for other layers."""
    attn = getattr(layer, "self_attn", None)
    if not isinstance(attn, DeepseekV32Attention) or attn.indexer is None:
        return None
    cache = attn.hisparse_cache
    if (
        cache is None
        or not cache.runtime.is_group_leader
        or attn.topk_indices_buffer is None
    ):
        return None
    layer_idx = getattr(layer, "layer_idx", None)
    assert isinstance(layer_idx, int)
    members = tuple(cache.index_group_caches)
    assert members[0] is cache
    return _Group(layer_idx, attn, members)


@dataclass(slots=True)
class _Target:
    group: _Group
    source_idx: int
    # d > 0 predicts after the source's attention; d = 0 before the target's.
    after_source: bool
    # S<d>: layer l's input norm and the source's input norm weight.
    target_norm: RMSNorm | None
    source_norm_weight: torch.Tensor | None
    # The copy stream of the source's index group, for `:wait`.
    source_stream: torch.Stream | None
    # Recorded after the predictor; the target's copy stream waits for it.
    ready_event: torch.Event
    # Recorded on the target's copy stream right after its prefetch gathers:
    # from there its scratch set and snapshot buffer are free again.
    done_event: torch.Event
    # `:early`: the scratch set (targets alternate between two), and the
    # source's top-k point on the compute stream, where the predictor forks.
    slot: int = 0
    fork_event: torch.Event | None = None
    # The source's index group if the source is a selector, and for
    # `:ordered` the event after its copies in this forward.
    source_group: _Group | None = None
    order_event: torch.Event | None = None


_PREDICTOR_STREAMS: dict[torch.device, torch.Stream] = {}


def _predictor_stream(device: torch.device) -> torch.Stream:
    """The `:early` predictor stream of `device`, created once. Never a pool
    stream: a pool stream can be the compute stream or another side stream.
    `VLLM_HISPARSE_STREAM_PRIO=pred=...` sets its priority."""
    stream = _PREDICTOR_STREAMS.get(device)
    if stream is None:
        stream = _PREDICTOR_STREAMS[device] = new_hisparse_stream("pred", device)
    return stream


def _run_topk(
    topk: SparseIndexerTopk,
    workspace: torch.Tensor | None,
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    next_n: int,
    out: torch.Tensor,
    num_topk: int,
    max_seq_len: int,
) -> None:
    """`topk(...)`; with `workspace` (the `:early` predictor stream) the same
    kernel choice without the engine's shared top-k workspace, which a kernel
    on the compute stream can use at the same time. There persistent_topk
    becomes the per-row kernel: its inter-CTA spin barrier needs all its CTAs
    resident, and kernels on the other streams can hold SMs."""
    if workspace is None:
        topk(logits, seq_lens, next_n, out, num_topk, max_seq_len)
        return
    num_rows = logits.shape[0]
    backend = topk.resolve_backend(logits, num_topk, num_rows)
    if backend == "cooperative":
        torch.ops._C.cooperative_topk(
            logits,
            type(topk)._row_ends(seq_lens, next_n, num_rows),
            out,
            workspace,
            num_topk,
            max_seq_len,
        )
        return
    assert backend in ("persistent", "per_row"), backend
    type(topk)._per_row(logits, seq_lens, next_n, out, num_topk)


def _predict_decode_topk(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    metadata: DeepseekV32IndexerMetadata,
    kv_cache: torch.Tensor,
    out: torch.Tensor,
    *,
    head_dim: int,
    max_model_len: int,
    num_topk: int,
    topk: SparseIndexerTopk,
    logits_dtype: torch.dtype,
    rows: str,
    topk_workspace: torch.Tensor | None = None,
) -> tuple[int, int]:
    """Score the indexer K cache with another query, without a cache write.

    The decode branch of `sparse_attn_indexer` (logits kernel and metadata)
    for a pure decode step, with `num_topk` entries per predicted row:

    - "first": the first decode row of each request, into `out[:requests]`;
    - "all": every decode row, into `out[:rows]`;
    - "union": per request, the element-wise max over its decode rows of the
      logits (each row masked to its own length; padding rows and rows past
      a request's decode length masked out), into `out[:requests]`.

    "first" and "all" need a uniform step (every request has the same number
    of decode rows); "union" also takes the padded layout of
    `sparse_attn_indexer`. `topk_workspace`: see `_run_topk`. Returns
    (requests, decode rows per request).
    """
    decode = metadata.decode
    assert decode is not None
    num_decode_tokens = metadata.num_decode_tokens
    decode_lens = decode.decode_lens
    num_requests = decode_lens.shape[0]
    padded = decode.requires_padding or num_decode_tokens % num_requests != 0
    assert rows == "union" or not padded
    kv_cache = kv_cache_as_quant_view(kv_cache, head_dim, use_fp4_cache=False)
    if padded:
        q = pack_seq_triton(q_fp8[:num_decode_tokens], decode_lens)
        weights = pack_seq_triton(
            weights[:num_decode_tokens], decode_lens, pad_value=0
        ).reshape(-1, *weights.shape[1:])
    else:
        q = q_fp8[:num_decode_tokens].reshape(num_requests, -1, *q_fp8.shape[1:])
    next_n = q.shape[1]
    num_rows = num_requests * next_n
    seq_lens = decode.seq_lens[:num_requests]
    q_scale, decode_weights = mqa_logits_mx_inputs(
        q, None, weights[:num_rows], logits_dtype
    )
    logits = as_fp32_logits(
        fp8_fp4_paged_mqa_logits(
            (q, q_scale),
            kv_cache,
            decode_weights,
            seq_lens,
            decode.block_table,
            decode.schedule_metadata,
            max_model_len=max_model_len,
            logits_dtype=logits_dtype,
            indices=decode.indices,
        ),
        seq_lens.view(-1),
    )
    if rows == "all":
        _run_topk(
            topk,
            topk_workspace,
            logits,
            seq_lens,
            next_n,
            out[:num_rows],
            num_topk,
            metadata.max_seq_len,
        )
        return num_requests, next_n
    row_ends = type(topk)._row_ends(seq_lens, next_n, num_rows)
    # Keep the real logits' row stride: the top-k kernels size their work by it.
    request_logits = torch.empty_strided(
        (num_requests, logits.shape[1]),
        (logits.stride(0), 1),
        dtype=logits.dtype,
        device=logits.device,
    )
    if rows == "first":
        request_logits.copy_(logits.unflatten(0, (num_requests, next_n))[:, 0])
        request_ends = row_ends.view(num_requests, next_n)[:, :1].contiguous()
    else:
        assert rows == "union"
        # A row past its request's decode length is padding: no positions.
        row_in_request = (
            torch.arange(next_n, device=decode_lens.device)[None, :]
            < decode_lens[:, None]
        )
        row_ends = torch.where(row_in_request.reshape(-1), row_ends, 0)
        columns = torch.arange(logits.shape[1], device=logits.device)
        logits.masked_fill_(columns[None, :] >= row_ends[:, None], float("-inf"))
        torch.amax(
            logits.unflatten(0, (num_requests, next_n)), dim=1, out=request_logits
        )
        # Below the longest row's end every column is a valid position of
        # that row, so no -inf is left there.
        request_ends = row_ends.view(num_requests, next_n).amax(dim=1, keepdim=True)
    _run_topk(
        topk,
        topk_workspace,
        request_logits,
        request_ends,
        1,
        out[:num_requests],
        num_topk,
        metadata.max_seq_len,
    )
    return num_requests, next_n


class DeepseekV32HiSparsePrefetch:
    """Predicts each selector's top-k from an earlier layer and prefetches its
    index group, and with `:diag` counts every layer's rows."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        spec: HiSparsePrefetchSpec,
        targets: list[_Target],
        groups: list[_Group],
        num_topk: int,
        device: torch.device,
    ) -> None:
        self.spec = spec
        self.targets_by_source = {target.source_idx: target for target in targets}
        self.counted: dict[int, _Group] = {}
        self.markers = (
            torch.zeros(8, dtype=torch.int32, device=device) if spec.markers else None
        )
        self._pending: tuple[_Target, torch.Tensor, torch.Tensor] | None = None
        self._launched: list[torch.Stream] = []
        # `:early`, per target selector: the predictor's end event and the
        # compute-stream tensors that the predictor reads, kept until the
        # compute stream waits for that event.
        self._early_joins: dict[int, tuple[torch.Event, tuple[torch.Tensor, ...]]] = {}
        # Per scratch set, the `done_event` of this forward's last prefetch
        # from it.
        self._slot_done: list[torch.Event | None] = [None, None]
        # `:ordered`: the copies of the predicted target, queued in
        # after_sublayer(source).
        self._deferred_copies: (
            tuple[_Target, Any, int, int, HiSparsePrefetchScratch] | None
        ) = None
        # Predictions of this forward, for the counters of their selectors.
        self._predicted: dict[int, PredictedRows] = {}
        self.num_topk = num_topk
        # One scratch set; two with `:early`, where a target's predictor can
        # start before the previous target's prefetch and counters are done
        # (targets alternate, see `_Target.slot`).
        self.scratches: list[HiSparsePrefetchScratch] = []
        # Hot-buffer slot maps before each prefetch, for the eviction counter;
        # one per scratch set.
        self.resident_scratches: list[torch.Tensor] = []
        self.predictor_stream: torch.Stream | None = None
        # `:early`: the predictor's own top-k workspace (see `_run_topk`).
        self.topk_workspace: torch.Tensor | None = None
        self._rows = "all" if spec.all_rows else "union" if spec.union_rows else "first"
        rows_per_request = 1
        if spec.predict:
            from vllm.model_executor.layers.indexer_topk import get_indexer_topk

            model_top_k = vllm_config.model_config.hf_text_config.index_topk
            rows_per_request = max_decode_query_len(vllm_config) if spec.all_rows else 1
            check_hisparse_prefetch_width(
                vllm_config, model_top_k, num_topk, rows_per_request, device
            )
            self.max_union_rows = rows_per_request * num_topk
            scheduler_config = vllm_config.scheduler_config
            max_rows = scheduler_config.max_num_seqs
            if spec.all_rows:
                max_rows = min(
                    scheduler_config.max_num_batched_tokens,
                    max_rows * rows_per_request,
                )
            num_sets = 2 if spec.early else 1
            self.scratches = [
                HiSparsePrefetchScratch.allocate(max_rows, num_topk, device)
                for _ in range(num_sets)
            ]
            if spec.diagnostics:
                self.resident_scratches = [
                    torch.empty(
                        (
                            scheduler_config.max_num_seqs,
                            targets[0].group.leader.runtime.hot_buffer_stride,
                        ),
                        dtype=torch.int32,
                        device=device,
                    )
                    for _ in range(num_sets)
                ]
            if spec.early:
                from vllm.model_executor.layers.indexer_topk import (
                    RADIX_TOPK_WORKSPACE_SIZE,
                )

                self.predictor_stream = _predictor_stream(device)
                self.topk_workspace = torch.empty(
                    RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device=device
                )
            # fused_norm_rope's top-k argument; it fills nothing without an
            # indexer.
            self._dummy_topk = torch.empty(
                (1, model_top_k), dtype=torch.int32, device=device
            )
            # "auto" takes the fast kernels for 512/1024/2048 entries and the
            # per-row kernel (up to 8192) for other sizes.
            self.topk: SparseIndexerTopk = get_indexer_topk("auto")
            for target in targets:
                target.group.leader.runtime.index_group.enable_prefetch_stats()
        if spec.diagnostics:
            for group in groups:
                self._add_counted(group)
        logger.info_once(
            "HiSparse prefetch %s: %s, %d top-k entries per predicted row, "
            "predicting %s %s, prefetching %s with gather launches of %s "
            "swap-plan rows; target selectors %s from source layers %s (each "
            "prefetch fills its selector's index group); counters on for "
            "selectors %s, trace markers %s.",
            "on" if spec.predict else "off",
            spec.name,
            num_topk,
            {
                "all": "every decode row",
                "union": "the union (max score) of each request's decode rows",
                "first": "the first decode row",
            }[self._rows],
            "on a predictor stream right after the source selector's top-k"
            if spec.early
            else "on the compute stream after the source's attention",
            "after the predictor and all copies of the source's index group"
            if spec.ordered
            else "after the predictor and the source selector's exact copies"
            if spec.ordered_exact
            else "after the source's exact copies"
            if spec.wait_source
            else "right after the predictor",
            "all" if spec.gather_rows is None else f"at most {spec.gather_rows}",
            tuple(t.group.selector_idx for t in targets),
            tuple(t.source_idx for t in targets),
            tuple(self.counted),
            "on" if spec.markers else "off",
        )

    @classmethod
    def create(
        cls,
        vllm_config: VllmConfig,
        layers: nn.ModuleList,
        start_layer: int,
        end_layer: int,
    ) -> DeepseekV32HiSparsePrefetch | None:
        spec = parse_hisparse_prefetch_spec(envs.VLLM_HISPARSE_PREFETCH)
        if spec is None:
            return None
        parallel_config = vllm_config.parallel_config
        top_k = getattr(vllm_config.model_config.hf_text_config, "index_topk", None)
        reason = None
        if vllm_config.attention_config.hisparse_config is None:
            reason = "HiSparse is off"
        elif not current_platform.is_cuda():
            reason = "it needs CUDA"
        elif (
            parallel_config.decode_context_parallel_size > 1
            or parallel_config.prefill_context_parallel_size > 1
        ):
            reason = "it does not support context parallelism"
        elif top_k is None:
            reason = "it needs a sparse indexer"
        if reason is not None:
            logger.warning(
                "VLLM_HISPARSE_PREFETCH=%s is ignored: %s.",
                envs.VLLM_HISPARSE_PREFETCH,
                reason,
            )
            return None

        groups: dict[int, _Group] = {}
        for idx in range(start_layer, end_layer):
            group = _selector_group(layers[idx])
            if group is not None:
                groups[idx] = group
        targets: list[_Target] = []
        for idx, group in groups.items() if spec.distance is not None else ():
            assert spec.distance is not None
            source = idx - spec.distance
            if source < start_layer:
                continue
            if any(source < other < idx for other in groups):
                logger.warning_once(
                    "HiSparse prefetch skips selector %d: a selector lies "
                    "between it and its source layer %d.",
                    idx,
                    source,
                )
                continue
            source_layer: Any = layers[source]
            target_layer: Any = layers[idx]
            source_attn = getattr(source_layer, "self_attn", None)
            source_cache = getattr(source_attn, "hisparse_cache", None)
            source_stream = None
            if source_cache is not None:
                stream = source_cache.runtime.index_group.copy_stream
                if stream is not group.leader.runtime.index_group.copy_stream:
                    source_stream = stream
            targets.append(
                _Target(
                    group=group,
                    source_idx=source,
                    after_source=spec.distance > 0,
                    target_norm=target_layer.input_layernorm if spec.renorm else None,
                    source_norm_weight=(
                        source_layer.input_layernorm.weight if spec.renorm else None
                    ),
                    source_stream=source_stream,
                    ready_event=torch.Event(),
                    done_event=torch.Event(),
                    slot=len(targets) % 2 if spec.early else 0,
                    fork_event=torch.Event() if spec.early else None,
                    source_group=groups.get(source),
                    order_event=torch.Event() if spec.ordered else None,
                )
            )
        if spec.predict and not targets:
            logger.warning(
                "VLLM_HISPARSE_PREFETCH=%s found no target selector.",
                envs.VLLM_HISPARSE_PREFETCH,
            )
            return None
        if not targets and not spec.diagnostics:
            return None
        if spec.early:
            no_topk = [
                target.source_idx
                for target in targets
                if target.source_idx not in groups
                or groups[target.source_idx].attn.skip_topk
            ]
            if no_topk:
                raise ValueError(
                    f"VLLM_HISPARSE_PREFETCH={envs.VLLM_HISPARSE_PREFETCH}: "
                    "':early' starts each predictor at its source selector's "
                    f"top-k, but source layers {no_topk} have no top-k of "
                    "their own. Use a distance whose sources are selectors "
                    "(A4 or S4 on GLM-5.3)."
                )
        num_topk = 0
        if targets:
            num_topk = math.ceil(spec.multiple * top_k)
            if num_topk > 8192:
                raise ValueError(
                    f"VLLM_HISPARSE_PREFETCH selects {num_topk} entries; the "
                    "per-row top-k kernel takes at most 8192."
                )
        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
        prefetch = cls(
            vllm_config, spec, targets, list(groups.values()), num_topk, device
        )
        if spec.early:
            for target in targets:
                groups[target.source_idx].attn.hisparse_topk_hook = functools.partial(
                    prefetch._predict_early, target.source_idx
                )
        set_active_hisparse_prefetch(prefetch)
        return prefetch

    def add_counted_layer(self, layer: nn.Module) -> None:
        """Count a layer that the target model does not run (the MTP layer)."""
        if not self.spec.diagnostics:
            return
        group = _selector_group(layer)
        if group is None:
            return
        self._add_counted(group)
        # Its decoder layer then calls the sublayer hooks.
        layer.hisparse_prefetch = self
        logger.info(
            "HiSparse per-layer counters also count layer %d.", group.selector_idx
        )

    def _add_counted(self, group: _Group) -> None:
        self.counted[group.selector_idx] = group
        for member in group.members:
            member.runtime.enable_layer_diagnostics()

    def begin_forward(self) -> None:
        self._pending = None
        self._launched.clear()
        self._predicted.clear()
        self._early_joins.clear()
        self._slot_done = [None, None]
        self._deferred_copies = None

    def before_sublayer(
        self, layer_idx: int, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> None:
        """Called with the hidden state that layer `layer_idx`'s attention is
        about to receive."""
        join = self._early_joins.pop(layer_idx, None)
        if join is not None:
            # `:early`: this attention writes the indexer K cache that the
            # predictor read. After this wait the compute stream can also
            # reuse the predictor's inputs (the references drop here).
            torch.accelerator.current_stream().wait_event(join[0])
        target = self.targets_by_source.get(layer_idx)
        if target is None:
            return
        if target.after_source:
            self._pending = (target, hidden_states, positions)
        else:
            self._prefetch(target, hidden_states, positions)

    def _predict_early(self, source_idx: int) -> None:
        """`:early`: called by the source selector's attention right after
        its exact top-k, before its own copies and attention."""
        pending = self._pending
        if pending is None or pending[0].source_idx != source_idx:
            return
        self._pending = None
        self._prefetch(*pending)

    def after_sublayer(self, layer_idx: int) -> None:
        # Count this layer first: a pending prediction for a later selector
        # reuses the scratch.
        group = self.counted.get(layer_idx)
        if group is not None:
            self._count(group, self._predicted.pop(layer_idx, None))
        deferred = self._deferred_copies
        if deferred is not None and deferred[0].source_idx == layer_idx:
            self._deferred_copies = None
            self._launch_copies(
                *deferred, order_event=self._source_copies_event(deferred[0])
            )
        pending = self._pending
        if pending is None or pending[0].source_idx != layer_idx:
            return
        self._pending = None
        # `:early` predicts from the source's top-k hook only; if that hook
        # did not run, this forward has no prediction for the target.
        if not self.spec.early:
            self._prefetch(*pending)

    def finish_forward(self) -> None:
        """Join the predictor stream and every copy stream a prefetch used
        in this forward.

        Each target's attention already joins its predictor and each
        selector's own resolve joins its copy stream; this keeps a CUDA-graph
        capture valid even if those did not run.
        """
        self._pending = None
        self._predicted.clear()
        self._deferred_copies = None
        compute_stream = torch.accelerator.current_stream()
        for event, _ in self._early_joins.values():
            compute_stream.wait_event(event)
        self._early_joins.clear()
        for copy_stream in self._launched:
            compute_stream.wait_stream(copy_stream)
        self._launched.clear()

    def _mark(self, layer_idx: int, phase: int) -> None:
        if self.markers is not None:
            launch_marker(self.markers, layer_idx, phase)

    @staticmethod
    def _decode_metadata(group: _Group) -> Any:
        """The selector's attention metadata if this forward is a pure decode
        step that the group resolves through HiSparse, else None."""
        if not is_forward_context_available():
            return None
        forward_context = get_forward_context()
        # Piecewise graph segments cannot fork the copy stream across the
        # eager attention breaks.
        if forward_context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            return None
        mla_metadata: Any = attn_metadata.get(group.attn.layer_name)
        cache = group.leader
        runtime = cache.runtime
        if (
            mla_metadata is None
            or getattr(mla_metadata, "topk_start", 0) != 0
            or getattr(mla_metadata, "shardq", None) is not None
            or not is_hisparse_group_prefetch_batch(mla_metadata, runtime.max_swap_rows)
            or cache.view is None
            or cache.host_block_table is None
            or runtime.cache_ops is None
            or runtime.request_state_indices is None
        ):
            return None
        return mla_metadata

    @staticmethod
    def _request_rows(mla_metadata: Any, num_rows: int) -> torch.Tensor:
        """Batch row of each of the first `num_rows` decode rows; -1 past the
        step's tokens (CUDA-graph padding)."""
        rows = mla_metadata.req_id_per_token[:num_rows].long()
        valid = (
            torch.arange(num_rows, device=rows.device)
            < mla_metadata.query_start_loc[-1:]
        )
        return torch.where(valid, rows, -1)

    def _index_query(
        self,
        attn: DeepseekV32Attention,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        mla_metadata: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The selector's FP8 indexer query and head weights for another
        hidden state: the kernels and arguments of
        `DeepseekV32Attention.forward`, no cache write."""
        indexer = attn.indexer
        assert indexer is not None
        qkv_lora = attn.fused_qkv_a_proj(hidden_states)[0]
        q_c, kv_c, k_pe = qkv_lora.split(
            [attn.q_lora_rank, attn.kv_lora_rank, attn.qk_rope_head_dim], dim=-1
        )
        index_weights = indexer.wk_weights_proj(hidden_states)[0][:, indexer.head_dim :]
        # has_indexer=False with no cache: only the Q RMSNorm program runs.
        q_c = fused_norm_rope(
            positions,
            q_c,
            attn.q_a_layernorm.weight,
            attn.q_a_layernorm.variance_epsilon,
            kv_c,
            attn.kv_a_layernorm.weight,
            attn.kv_a_layernorm.variance_epsilon,
            k_pe,
            attn.rotary_emb.cos_sin_cache,
            None,
            None,
            None,
            1e-6,
            None,
            self._dummy_topk,
            has_indexer=False,
            index_rope_interleave=attn._index_rope_interleave,
        )
        index_q = indexer.wq_b(q_c)[0].view(-1, indexer.n_head, indexer.head_dim)
        # fused_q's MQA part takes inputs shaped like the layer's own (so it
        # picks the same kernel) and its output is dropped; the indexer part
        # does not read them.
        prepare_mqa_query = attn._should_prepare_mqa_query(
            mla_metadata, get_forward_context().cudagraph_runtime_mode
        )
        num_tokens = hidden_states.shape[0]
        q_pe = hidden_states.new_empty(
            num_tokens, attn.num_local_heads, attn.qk_rope_head_dim
        )
        ql_nope = hidden_states.new_empty(
            num_tokens,
            attn.num_local_heads,
            attn.kv_lora_rank if prepare_mqa_query else attn.qk_nope_head_dim,
        )
        index_q_fp8, index_weights_out, _ = fused_q(
            positions,
            q_pe,
            attn.rotary_emb.cos_sin_cache,
            index_q,
            attn.indexer_rope_emb.cos_sin_cache,
            ql_nope,
            attn._q_scale,
            index_weights,
            indexer.softmax_scale,
            indexer.n_head**-0.5,
            has_indexer=True,
            index_rope_interleave=attn._index_rope_interleave,
            quantize_mqa=attn._fp8_query and prepare_mqa_query,
        )
        return index_q_fp8, index_weights_out

    def _prefetch(
        self, target: _Target, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> None:
        group = target.group
        mla_metadata = self._decode_metadata(group)
        if mla_metadata is None:
            return
        attn = group.attn
        indexer = attn.indexer
        assert indexer is not None
        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        index_metadata = attn_metadata.get(indexer.k_cache.prefix)
        if not isinstance(index_metadata, DeepseekV32IndexerMetadata):
            return
        decode = index_metadata.decode
        if index_metadata.num_prefills or decode is None:
            return
        num_tokens = index_metadata.num_decode_tokens
        num_requests = decode.decode_lens.shape[0]
        if num_requests == 0:
            return
        # Requests with different numbers of decode rows take the padded
        # layout, which only the union prediction handles.
        if (
            decode.requires_padding or num_tokens % num_requests
        ) and self._rows != "union":
            return
        scratch = self.scratches[target.slot]
        width = scratch.predicted.shape[1]
        if self._rows == "all":
            # One request's positions bound its union in the resolver.
            predicted_rows = num_tokens
            positions_per_request = num_tokens // num_requests * width
        else:
            predicted_rows = num_requests
            positions_per_request = width
        if (
            positions_per_request > self.max_union_rows
            or predicted_rows > scratch.predicted.shape[0]
            # A token shard (sequence parallelism) has no full rows.
            or hidden_states.shape[0] < positions.shape[0]
            or num_tokens > hidden_states.shape[0]
        ):
            return

        compute_stream = torch.accelerator.current_stream()
        predictor_stream = self.predictor_stream
        stream = compute_stream if predictor_stream is None else predictor_stream
        stream_context: AbstractContextManager[Any] = nullcontext()
        if predictor_stream is not None:
            # `:early`: fork at the source selector's top-k.
            fork_event = target.fork_event
            assert fork_event is not None
            fork_event.record(compute_stream)
            predictor_stream.wait_event(fork_event)
            stream_context = predictor_stream
        # The predictor overwrites this scratch set. Wait only for the gathers
        # of the last prefetch from it (the previous target; two targets back
        # with `:early`), not for its group's exact and staged copies, queued
        # after them on the same copy stream. That target's counters ran
        # earlier on the compute stream.
        done_event = self._slot_done[target.slot]
        if done_event is not None:
            stream.wait_event(done_event)
        inputs = (hidden_states, positions)
        if self.spec.reuse_source:
            # B<d>: the source selector's exact top-k (in the shared top-k
            # buffer until the target's indexer, which runs after the join in
            # before_sublayer) is the prediction.
            source = target.source_group
            assert source is not None and source.attn.topk_indices_buffer is not None
            source_topk = source.attn.topk_indices_buffer[:num_tokens]
            with stream_context:
                self._mark(group.selector_idx, MARK_PREDICTOR_START)
                predicted = scratch.predicted
                if self._rows == "all":
                    predicted[:num_tokens].copy_(source_topk)
                else:
                    predicted[:num_requests].copy_(
                        source_topk.unflatten(0, (num_requests, -1))[:, 0]
                    )
                self._mark(group.selector_idx, MARK_PREDICTOR_END)
                target.ready_event.record(stream)
            if predictor_stream is not None:
                self._early_joins[group.selector_idx] = (target.ready_event, inputs)
            launch = (target, mla_metadata, num_tokens, num_requests, scratch)
            if self.spec.ordered or self.spec.ordered_exact:
                self._deferred_copies = launch
                return
            self._launch_copies(*launch, order_event=None)
            return
        with stream_context:
            self._mark(group.selector_idx, MARK_PREDICTOR_START)
            hidden_states = hidden_states[:num_tokens]
            positions = positions[:num_tokens]
            if target.target_norm is not None:
                assert target.source_norm_weight is not None
                hidden_states = target.target_norm(
                    hidden_states / target.source_norm_weight
                )
            q_fp8, weights = self._index_query(
                attn, hidden_states, positions, mla_metadata
            )
            predicted = scratch.predicted
            num_requests, _ = _predict_decode_topk(
                q_fp8,
                weights,
                index_metadata,
                indexer.k_cache.kv_cache,
                predicted,
                head_dim=indexer.head_dim,
                max_model_len=indexer.max_model_len,
                num_topk=self.num_topk,
                topk=self.topk,
                logits_dtype=indexer.indexer_op.logits_dtype,
                rows=self._rows,
                topk_workspace=self.topk_workspace,
            )
            self._mark(group.selector_idx, MARK_PREDICTOR_END)
            target.ready_event.record(stream)
        if predictor_stream is not None:
            # The target's attention waits for the predictor (before_sublayer)
            # and the compute stream keeps the inputs allocated until then.
            self._early_joins[group.selector_idx] = (target.ready_event, inputs)
        launch = (target, mla_metadata, num_tokens, num_requests, scratch)
        if self.spec.ordered or self.spec.ordered_exact:
            # The copies wait for the source group's copies, which the
            # source's attention has not queued yet: queue them in
            # after_sublayer(source).
            self._deferred_copies = launch
            return
        self._launch_copies(*launch, order_event=None)

    def _source_copies_event(self, target: _Target) -> torch.Event | None:
        """`:ordered`/`:ordered_exact`: the event on the source group's copy
        stream that the target's prefetch waits for. Call it in
        after_sublayer(source): the source's attention has queued its group's
        copies (`_resolve_and_stage_group`) by then."""
        source = target.source_group
        assert source is not None
        runtime = source.leader.runtime
        if self.spec.ordered_exact:
            # After the source selector's own exact resolve and gather.
            return runtime.layer_ready_event
        event = target.order_event
        assert event is not None
        # After all that stream holds in this forward: the source selector's
        # exact resolve and gather and its followers' staged gathers.
        event.record(runtime.index_group.copy_stream)
        return event

    def _launch_copies(
        self,
        target: _Target,
        mla_metadata: Any,
        num_tokens: int,
        num_requests: int,
        scratch: HiSparsePrefetchScratch,
        *,
        order_event: torch.Event | None,
    ) -> None:
        """Queue the prefetch on the target group's copy stream, after the
        predictor and, if given, after `order_event`."""
        group = target.group
        cache = group.leader
        runtime = cache.runtime
        predicted = scratch.predicted
        copy_stream = runtime.index_group.copy_stream
        copy_stream.wait_event(target.ready_event)
        if order_event is not None:
            copy_stream.wait_event(order_event)
        if self.spec.wait_source and target.source_stream is not None:
            copy_stream.wait_stream(target.source_stream)
        resident = None
        if self.resident_scratches and group.selector_idx in self.counted:
            # The slot maps just before the prefetch resolve, for the
            # eviction counter (same stream, so nothing runs in between).
            with copy_stream:
                resident = snapshot_resident_rows(
                    runtime, self.resident_scratches[target.slot], num_requests
                )
        if self.markers is not None:
            with copy_stream:
                self._mark(group.selector_idx, MARK_PREFETCH_START)
        if self._rows == "all":
            # The group's own resolve layout: rows grouped by request, padded
            # rows past the batch's tokens masked.
            runtime.prefetch_predicted_rows(
                device_handle=cache,
                predicted_indices=predicted[:num_tokens],
                request_ids=mla_metadata.req_id_per_token,
                block_table=cache.host_block_table,
                block_size=mla_metadata.block_size,
                scratch=scratch,
                ready_event=target.ready_event,
                max_union_rows=self.max_union_rows,
                gather_rows=self.spec.gather_rows,
                num_valid_rows=mla_metadata.query_start_loc[-1:],
            )
        else:
            runtime.prefetch_predicted_rows(
                device_handle=cache,
                predicted_indices=predicted[:num_requests],
                request_ids=scratch.request_ids,
                block_table=cache.host_block_table,
                block_size=mla_metadata.block_size,
                scratch=scratch,
                ready_event=target.ready_event,
                max_union_rows=self.max_union_rows,
                gather_rows=self.spec.gather_rows,
            )
        target.done_event.record(copy_stream)
        self._slot_done[target.slot] = target.done_event
        if self.markers is not None:
            with copy_stream:
                self._mark(group.selector_idx, MARK_PREFETCH_END)
        self._launched.append(copy_stream)
        if target.source_stream is not None and self.spec.wait_source:
            self._launched.append(target.source_stream)
        if self.spec.diagnostics and group.selector_idx in self.counted:
            if self._rows == "all":
                request_rows = self._request_rows(mla_metadata, num_tokens)
                self._predicted[group.selector_idx] = PredictedRows(
                    predicted[:num_tokens],
                    request_rows,
                    first_rows_of_requests(request_rows),
                    scratch,
                    resident,
                )
            else:
                # One predicted row per request (first row or union); it
                # also stands for the request's first decode row.
                request_rows = scratch.request_ids[:num_requests].long()
                self._predicted[group.selector_idx] = PredictedRows(
                    predicted[:num_requests],
                    request_rows,
                    torch.ones_like(request_rows, dtype=torch.bool),
                    scratch,
                    resident,
                )

    def _count(self, group: _Group, predicted: PredictedRows | None) -> None:
        """Add this forward to the counters of the group's layers (compute
        stream, after the selector's attention: its top-k, the group's swap
        plan and the prefetch's swap plan are final)."""
        mla_metadata = self._decode_metadata(group)
        if mla_metadata is None:
            return
        leader = group.leader
        num_rows = mla_metadata.num_decode_tokens
        if num_rows == 0 or num_rows > leader.runtime.max_swap_rows:
            return
        exact = group.attn.topk_indices_buffer
        assert exact is not None
        request_rows = self._request_rows(mla_metadata, num_rows)
        self._mark(group.selector_idx, MARK_DIAG_START)

        def count(handle: HiSparseCacheHandle) -> torch.Tensor:
            return layer_diagnostics(
                leader.runtime,
                handle,
                exact_logical=exact[:num_rows],
                request_rows=request_rows,
                block_size=mla_metadata.block_size,
                predicted=predicted,
            )

        values = count(leader)
        for member in group.members:
            diag = member.runtime.prefetch_diag
            assert diag is not None
            same_tables = (
                member.block_table is leader.block_table
                and member.host_block_table is leader.host_block_table
            )
            # Followers use the selector's top-k and swap plans; only their
            # own residency tables could change what is host-backed.
            diag.add_(values if same_tables else count(member))
        self._mark(group.selector_idx, MARK_DIAG_END)
