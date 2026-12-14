# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse predictive prefetch for GLM-5.3 decoder layers.

The design, the switch and the limits are in `vllm/v1/hisparse/prefetch.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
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
from vllm.v1.hisparse.runtime import is_hisparse_group_prefetch_batch

from .attention import Glm5NextMLAAttention, Indexer

if TYPE_CHECKING:
    from transformers import Glm5NextTextConfig

    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
    from vllm.model_executor.layers.mla import MultiHeadLatentAttentionWrapper
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

logger = init_logger(__name__)


@dataclass(slots=True)
class _Counted:
    layer_idx: int
    indexer: Indexer
    mla_layer_name: str
    cache: HiSparseCacheHandle


def _counted_layer(layer: nn.Module) -> _Counted | None:
    """The sparse-attention layer's HiSparse state, or None."""
    attention = getattr(layer, "self_attn", None)
    if not isinstance(attention, Glm5NextMLAAttention) or attention.indexer is None:
        return None
    mla = attention.mla_attn.mla_attn
    cache = mla.hisparse_cache
    if (
        cache is None
        or not cache.runtime.is_group_leader
        or cache.runtime.index_group.followers
        or attention.indexer.topk_indices_buffer is None
    ):
        return None
    layer_idx = getattr(layer, "layer_idx", None)
    assert isinstance(layer_idx, int)
    return _Counted(layer_idx, attention.indexer, mla.layer_name, cache)


@dataclass(slots=True)
class _Target:
    layer_idx: int
    source_idx: int
    # A sparse-attention source (d > 0) predicts after its own attention, so
    # that the prefetch never competes with that layer's exact copy.
    after_source: bool
    wrapper: MultiHeadLatentAttentionWrapper
    indexer: Indexer
    rotary_emb: RotaryEmbedding
    mla_layer_name: str
    cache: HiSparseCacheHandle
    ready_event: torch.Event


class Glm5NextHiSparsePrefetch:
    """Predicts each sparse layer's top-k from an earlier layer and prefetches,
    and with `:diag` counts each sparse layer's rows."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        spec: HiSparsePrefetchSpec,
        targets: list[_Target],
        counted: list[_Counted],
        num_pools: int,
        model_top_k: int,
        device: torch.device,
    ) -> None:
        self.spec = spec
        self.targets_by_source = {target.source_idx: target for target in targets}
        self.counted: dict[int, _Counted] = {}
        self.markers = (
            torch.zeros(8, dtype=torch.int32, device=device) if spec.markers else None
        )
        self._pending: tuple[_Target, torch.Tensor, torch.Tensor] | None = None
        self._launched: list[torch.Stream] = []
        # Predictions of this forward, for the counters of their targets.
        self._predicted: dict[int, PredictedRows] = {}
        self.num_pools = num_pools
        self.scratch: HiSparsePrefetchScratch | None = None
        self.resident_scratch: torch.Tensor | None = None
        width = 0
        if spec.predict:
            from vllm.model_executor.layers.indexer_topk import get_indexer_topk
            from vllm.models.glm5next.nvidia.sparse_indexer import (
                predict_kpool_decode_topk,
            )

            self._predict_topk = predict_kpool_decode_topk
            index_kpool = targets[0].indexer.index_kpool
            width = num_pools * index_kpool + index_kpool - 1
            # Most decode rows that one request predicts.
            rows_per_request = max_decode_query_len(vllm_config) if spec.all_rows else 1
            check_hisparse_prefetch_width(
                vllm_config, model_top_k, width, rows_per_request, device
            )
            self.max_union_rows = rows_per_request * width
            scheduler_config = vllm_config.scheduler_config
            max_rows = scheduler_config.max_num_seqs
            if spec.all_rows:
                max_rows = min(
                    scheduler_config.max_num_batched_tokens,
                    max_rows * rows_per_request,
                )
            self.scratch = HiSparsePrefetchScratch.allocate(max_rows, width, device)
            if spec.diagnostics:
                # Hot-buffer slot maps before each prefetch (eviction counter).
                self.resident_scratch = torch.empty(
                    (
                        scheduler_config.max_num_seqs,
                        targets[0].cache.runtime.hot_buffer_stride,
                    ),
                    dtype=torch.int32,
                    device=device,
                )
            # "auto" takes the fast kernels for 512/1024/2048 pools and the
            # per-row kernel (up to 8192) for other sizes.
            self.topk: SparseIndexerTopk = get_indexer_topk("auto")
            for target in targets:
                target.cache.runtime.index_group.enable_prefetch_stats()
        for layer in counted:
            self._add_counted(layer)
        if spec.predict:
            logger.info_once(
                "HiSparse prefetch on: A%d, %.2fx top-k = %d pools (%d logical "
                "rows per predicted row), predicting %s, target layers %s from "
                "source layers %s; counters %s, trace markers %s.",
                spec.distance,
                spec.multiple,
                num_pools,
                width,
                "every decode row" if spec.all_rows else "the first decode row",
                tuple(target.layer_idx for target in targets),
                tuple(target.source_idx for target in targets),
                "on" if spec.diagnostics else "off",
                "on" if spec.markers else "off",
            )
        else:
            logger.info_once(
                "HiSparse prefetch off; per-layer counters on for layers %s.",
                tuple(self.counted),
            )

    @classmethod
    def create(
        cls,
        vllm_config: VllmConfig,
        config: Glm5NextTextConfig,
        layers: nn.ModuleList,
        start_layer: int,
        end_layer: int,
        model_top_k: int,
    ) -> Glm5NextHiSparsePrefetch | None:
        spec = parse_hisparse_prefetch_spec(envs.VLLM_HISPARSE_PREFETCH)
        if spec is None:
            return None
        parallel_config = vllm_config.parallel_config
        reason = None
        if spec.renorm or spec.union_rows or spec.early:
            reason = "S<d>, :union and :early are only for the DeepSeek-V3.2 family"
        elif vllm_config.attention_config.hisparse_config is None:
            reason = "HiSparse is off"
        elif not current_platform.is_cuda():
            reason = "it needs CUDA"
        elif (
            parallel_config.decode_context_parallel_size > 1
            or parallel_config.prefill_context_parallel_size > 1
        ):
            reason = "it does not support context parallelism"
        elif config.index_topk is None or (config.index_kpool or 1) <= 1:
            reason = "it needs the kpool sparse indexer"
        if reason is not None:
            logger.warning(
                "VLLM_HISPARSE_PREFETCH=%s is ignored: %s.",
                envs.VLLM_HISPARSE_PREFETCH,
                reason,
            )
            return None

        sparse: dict[int, _Counted] = {}
        for idx in range(start_layer, end_layer):
            layer = _counted_layer(layers[idx])
            if layer is not None:
                sparse[idx] = layer
        targets: list[_Target] = []
        for idx in sparse if spec.distance is not None else ():
            assert spec.distance is not None
            source = idx - spec.distance
            if source < start_layer:
                continue
            if any(source < other < idx for other in sparse):
                logger.warning_once(
                    "HiSparse prefetch skips layer %d: a sparse layer lies "
                    "between it and its source layer %d.",
                    idx,
                    source,
                )
                continue
            attention = layers[idx].self_attn
            assert isinstance(attention, Glm5NextMLAAttention)
            wrapper = attention.mla_attn
            rotary_emb = attention.indexer_rope_emb
            if (
                rotary_emb is None
                or wrapper.q_lora_rank is None
                or wrapper.fused_qkv_a_proj is None
                or wrapper.q_a_layernorm is None
            ):
                continue
            targets.append(
                _Target(
                    layer_idx=idx,
                    source_idx=source,
                    # d = 0 predicts before the target's own sublayer.
                    after_source=spec.distance > 0 and source in sparse,
                    wrapper=wrapper,
                    indexer=sparse[idx].indexer,
                    rotary_emb=rotary_emb,
                    mla_layer_name=sparse[idx].mla_layer_name,
                    cache=sparse[idx].cache,
                    ready_event=torch.Event(),
                )
            )
        if spec.predict and not targets:
            logger.warning(
                "VLLM_HISPARSE_PREFETCH=%s found no target layer.",
                envs.VLLM_HISPARSE_PREFETCH,
            )
            return None
        counted = list(sparse.values()) if spec.diagnostics else []
        if not targets and not counted:
            return None
        num_pools = 0
        if targets:
            indexer = targets[0].indexer
            top_k_pools = indexer.topk_tokens // indexer.index_kpool
            num_pools = min(spec.num_pools(top_k_pools), indexer.max_pool_len)
            if num_pools > 8192:
                raise ValueError(
                    f"VLLM_HISPARSE_PREFETCH selects {num_pools} pools; the "
                    "per-row top-k kernel takes at most 8192."
                )
        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
        prefetch = cls(
            vllm_config, spec, targets, counted, num_pools, model_top_k, device
        )
        set_active_hisparse_prefetch(prefetch)
        return prefetch

    def add_counted_layer(self, layer: nn.Module) -> None:
        """Count a layer that `Glm5NextModel` does not run (the MTP layer)."""
        if not self.spec.diagnostics:
            return
        counted = _counted_layer(layer)
        if counted is None:
            return
        self._add_counted(counted)
        # Its decoder layer then calls the sublayer hooks.
        layer.hisparse_prefetch = self
        logger.info(
            "HiSparse per-layer counters also count layer %d.", counted.layer_idx
        )

    def _add_counted(self, counted: _Counted) -> None:
        self.counted[counted.layer_idx] = counted
        counted.cache.runtime.enable_layer_diagnostics()

    def begin_forward(self) -> None:
        self._pending = None
        self._launched.clear()
        self._predicted.clear()

    def before_sublayer(
        self, layer_idx: int, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> None:
        """Called with the hidden state that layer `layer_idx`'s attention or
        linear-attention sublayer is about to receive."""
        target = self.targets_by_source.get(layer_idx)
        if target is None:
            return
        if target.after_source:
            self._pending = (target, hidden_states, positions)
        else:
            self._prefetch(target, hidden_states, positions)

    def after_sublayer(self, layer_idx: int) -> None:
        # Count this layer first: a pending prediction for a later layer
        # reuses the scratch.
        counted = self.counted.get(layer_idx)
        if counted is not None:
            self._count(counted, self._predicted.pop(layer_idx, None))
        pending = self._pending
        if pending is None or pending[0].source_idx != layer_idx:
            return
        self._pending = None
        self._prefetch(*pending)

    def finish_forward(self) -> None:
        """Join every copy stream a prefetch forked in this forward.

        Each target's own resolve already joins its stream; this keeps a
        CUDA-graph capture valid even if that resolve did not run.
        """
        self._pending = None
        self._predicted.clear()
        if not self._launched:
            return
        compute_stream = torch.accelerator.current_stream()
        for copy_stream in self._launched:
            compute_stream.wait_stream(copy_stream)
        self._launched.clear()

    def _mark(self, layer_idx: int, phase: int) -> None:
        if self.markers is not None:
            launch_marker(self.markers, layer_idx, phase)

    @staticmethod
    def _decode_metadata(mla_layer_name: str, cache: HiSparseCacheHandle) -> Any:
        """The layer's attention metadata if this forward is a pure decode step
        that the layer resolves through HiSparse, else None."""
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
        mla_metadata: Any = attn_metadata.get(mla_layer_name)
        runtime = cache.runtime
        if (
            mla_metadata is None
            or getattr(mla_metadata, "topk_start", 0) != 0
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

    def _prefetch(
        self, target: _Target, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> None:
        cache = target.cache
        runtime = cache.runtime
        mla_metadata = self._decode_metadata(target.mla_layer_name, cache)
        if mla_metadata is None:
            return
        indexer = target.indexer
        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        index_metadata = attn_metadata.get(indexer.k_cache.prefix)
        if not isinstance(index_metadata, DeepseekV32IndexerMetadata):
            return
        decode = index_metadata.decode
        if index_metadata.num_prefills or decode is None or decode.requires_padding:
            return
        num_tokens = index_metadata.num_decode_tokens
        num_requests = decode.decode_lens.shape[0]
        if num_requests == 0 or num_tokens % num_requests:
            return
        scratch = self.scratch
        assert scratch is not None
        width = scratch.predicted.shape[1]
        if self.spec.all_rows:
            # One request's positions bound its union in the resolver.
            predicted_rows = num_tokens
            positions_per_request = num_tokens // num_requests * width
        else:
            predicted_rows = num_requests
            positions_per_request = width
        if (
            positions_per_request > self.max_union_rows
            or predicted_rows > scratch.predicted.shape[0]
            or num_tokens > hidden_states.shape[0]
        ):
            return

        compute_stream = torch.accelerator.current_stream()
        if self._launched:
            # The targets share the scratch. The previous target's attention
            # has already waited for its stream, so this wait costs no time;
            # it guards the scratch if that target's own resolve did not run.
            compute_stream.wait_stream(self._launched[-1])
        self._mark(target.layer_idx, MARK_PREDICTOR_START)
        wrapper = target.wrapper
        assert wrapper.fused_qkv_a_proj is not None
        assert wrapper.q_a_layernorm is not None
        assert wrapper.q_lora_rank is not None
        hidden_states = hidden_states[:num_tokens]
        positions = positions[:num_tokens]
        q_c = wrapper.fused_qkv_a_proj(hidden_states)[0][:, : wrapper.q_lora_rank]
        q_c = wrapper.q_a_layernorm(q_c.contiguous())
        q_fp8, weights = indexer.prefetch_query(
            hidden_states, q_c, positions, target.rotary_emb
        )
        predicted = scratch.predicted
        num_requests, _ = self._predict_topk(
            q_fp8,
            weights,
            positions,
            index_metadata,
            indexer.k_cache.kv_cache,
            predicted,
            head_dim=indexer.head_dim,
            max_pool_len=indexer.max_pool_len,
            index_kpool=indexer.index_kpool,
            num_pools=self.num_pools,
            topk=self.topk,
            logits_dtype=indexer.indexer_op.logits_dtype,
            first_row_only=not self.spec.all_rows,
        )
        self._mark(target.layer_idx, MARK_PREDICTOR_END)
        target.ready_event.record(compute_stream)
        copy_stream = runtime.index_group.copy_stream
        copy_stream.wait_event(target.ready_event)
        resident = None
        if self.resident_scratch is not None and target.layer_idx in self.counted:
            # The slot map just before the prefetch resolve, for the eviction
            # counter (same stream, so nothing runs in between).
            with copy_stream:
                resident = snapshot_resident_rows(
                    runtime, self.resident_scratch, num_requests
                )
        if self.markers is not None:
            with copy_stream:
                self._mark(target.layer_idx, MARK_PREFETCH_START)
        if self.spec.all_rows:
            # The layer's own resolve layout: rows grouped by request, padded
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
        if self.markers is not None:
            with copy_stream:
                self._mark(target.layer_idx, MARK_PREFETCH_END)
        self._launched.append(copy_stream)
        if self.spec.diagnostics and target.layer_idx in self.counted:
            if self.spec.all_rows:
                request_rows = self._request_rows(mla_metadata, num_tokens)
                self._predicted[target.layer_idx] = PredictedRows(
                    predicted[:num_tokens],
                    request_rows,
                    first_rows_of_requests(request_rows),
                    scratch,
                    resident,
                )
            else:
                request_rows = scratch.request_ids[:num_requests].long()
                self._predicted[target.layer_idx] = PredictedRows(
                    predicted[:num_requests],
                    request_rows,
                    torch.ones_like(request_rows, dtype=torch.bool),
                    scratch,
                    resident,
                )

    def _count(self, counted: _Counted, predicted: PredictedRows | None) -> None:
        """Add this layer forward to the layer's counters (compute stream,
        after its attention)."""
        cache = counted.cache
        mla_metadata = self._decode_metadata(counted.mla_layer_name, cache)
        if mla_metadata is None:
            return
        num_rows = mla_metadata.num_decode_tokens
        if num_rows == 0 or num_rows > cache.runtime.max_swap_rows:
            return
        exact = counted.indexer.topk_indices_buffer
        assert exact is not None
        self._mark(counted.layer_idx, MARK_DIAG_START)
        values = layer_diagnostics(
            cache.runtime,
            cache,
            exact_logical=exact[:num_rows],
            request_rows=self._request_rows(mla_metadata, num_rows),
            block_size=mla_metadata.block_size,
            predicted=predicted,
        )
        assert cache.runtime.prefetch_diag is not None
        cache.runtime.prefetch_diag.add_(values)
        self._mark(counted.layer_idx, MARK_DIAG_END)
