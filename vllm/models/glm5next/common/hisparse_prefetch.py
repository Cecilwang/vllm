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
    HiSparsePrefetchScratch,
    HiSparsePrefetchSpec,
    accumulate_prefetch_diagnostics,
    check_hisparse_prefetch_width,
    parse_hisparse_prefetch_spec,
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


def _is_sparse_layer(layer: nn.Module) -> bool:
    attention = getattr(layer, "self_attn", None)
    return isinstance(attention, Glm5NextMLAAttention) and attention.indexer is not None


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


@dataclass(slots=True)
class _Launch:
    """A prefetch of this forward whose recall `:diag` counts later."""

    target: _Target
    num_requests: int
    rows_per_request: int
    block_size: int


class Glm5NextHiSparsePrefetch:
    """Predicts each sparse layer's top-k from an earlier layer and prefetches."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        spec: HiSparsePrefetchSpec,
        targets: list[_Target],
        num_pools: int,
        model_top_k: int,
        device: torch.device,
    ) -> None:
        from vllm.model_executor.layers.indexer_topk import get_indexer_topk
        from vllm.models.glm5next.nvidia.sparse_indexer import (
            predict_kpool_decode_topk,
        )

        self._predict_topk = predict_kpool_decode_topk
        self.spec = spec
        self.num_pools = num_pools
        indexer = targets[0].indexer
        self.index_kpool = indexer.index_kpool
        width = num_pools * self.index_kpool + self.index_kpool - 1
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
                scheduler_config.max_num_batched_tokens, max_rows * rows_per_request
            )
        self.scratch = HiSparsePrefetchScratch.allocate(max_rows, width, device)
        # "auto" takes the fast kernels for 512/1024/2048 pools and the
        # per-row kernel (up to 8192) for other sizes.
        self.topk: SparseIndexerTopk = get_indexer_topk("auto")
        self.targets_by_source = {target.source_idx: target for target in targets}
        for target in targets:
            target.cache.runtime.index_group.enable_prefetch_stats(spec.diagnostics)
        self._pending: tuple[_Target, torch.Tensor, torch.Tensor] | None = None
        self._launched: list[torch.Stream] = []
        self._diagnose: dict[int, _Launch] = {}
        logger.info_once(
            "HiSparse prefetch on: A%d, %.2fx top-k = %d pools (%d logical rows "
            "per predicted row), predicting %s, diagnostics %s, target layers "
            "%s from source layers %s.",
            spec.distance,
            spec.multiple,
            num_pools,
            width,
            "every decode row" if spec.all_rows else "the first decode row",
            "on" if spec.diagnostics else "off",
            tuple(target.layer_idx for target in targets),
            tuple(target.source_idx for target in targets),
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
        if vllm_config.attention_config.hisparse_config is None:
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

        sparse_layers = [
            idx
            for idx in range(start_layer, end_layer)
            if _is_sparse_layer(layers[idx])
        ]
        targets: list[_Target] = []
        for idx in sparse_layers:
            source = idx - spec.distance
            if source < start_layer:
                continue
            if any(source < other < idx for other in sparse_layers):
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
            mla = wrapper.mla_attn
            cache = mla.hisparse_cache
            indexer = attention.indexer
            rotary_emb = attention.indexer_rope_emb
            if (
                cache is None
                or not cache.runtime.is_group_leader
                or cache.runtime.index_group.followers
                or indexer is None
                or indexer.topk_indices_buffer is None
                or rotary_emb is None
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
                    after_source=spec.distance > 0 and source in sparse_layers,
                    wrapper=wrapper,
                    indexer=indexer,
                    rotary_emb=rotary_emb,
                    mla_layer_name=mla.layer_name,
                    cache=cache,
                    ready_event=torch.Event(),
                )
            )
        if not targets:
            logger.warning(
                "VLLM_HISPARSE_PREFETCH=%s found no target layer.",
                envs.VLLM_HISPARSE_PREFETCH,
            )
            return None
        indexer = targets[0].indexer
        top_k_pools = indexer.topk_tokens // indexer.index_kpool
        num_pools = min(spec.num_pools(top_k_pools), indexer.max_pool_len)
        if num_pools > 8192:
            raise ValueError(
                f"VLLM_HISPARSE_PREFETCH selects {num_pools} pools; the per-row "
                "top-k kernel takes at most 8192."
            )
        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
        return cls(vllm_config, spec, targets, num_pools, model_top_k, device)

    def begin_forward(self) -> None:
        self._pending = None
        self._launched.clear()
        self._diagnose.clear()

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
        # The recall of this layer's prefetch first: a pending prediction for
        # a later layer reuses the scratch.
        launch = self._diagnose.pop(layer_idx, None)
        if launch is not None:
            self._record_diagnostics(launch)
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
        self._diagnose.clear()
        if not self._launched:
            return
        compute_stream = torch.accelerator.current_stream()
        for copy_stream in self._launched:
            compute_stream.wait_stream(copy_stream)
        self._launched.clear()

    def _prefetch(
        self, target: _Target, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> None:
        if not is_forward_context_available():
            return
        forward_context = get_forward_context()
        # Piecewise graph segments cannot fork the copy stream across the
        # eager attention breaks.
        if forward_context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            return
        indexer = target.indexer
        mla_metadata: Any = attn_metadata.get(target.mla_layer_name)
        index_metadata = attn_metadata.get(indexer.k_cache.prefix)
        cache = target.cache
        runtime = cache.runtime
        if (
            mla_metadata is None
            or not isinstance(index_metadata, DeepseekV32IndexerMetadata)
            or getattr(mla_metadata, "topk_start", 0) != 0
            or not is_hisparse_group_prefetch_batch(mla_metadata, runtime.max_swap_rows)
        ):
            return
        decode = index_metadata.decode
        if index_metadata.num_prefills or decode is None or decode.requires_padding:
            return
        num_tokens = index_metadata.num_decode_tokens
        num_requests = decode.decode_lens.shape[0]
        if num_requests == 0 or num_tokens % num_requests:
            return
        width = self.scratch.predicted.shape[1]
        if self.spec.all_rows:
            # One request's positions bound its union in the resolver.
            predicted_rows = num_tokens
            positions_per_request = num_tokens // num_requests * width
        else:
            predicted_rows = num_requests
            positions_per_request = width
        if (
            positions_per_request > self.max_union_rows
            or predicted_rows > self.scratch.predicted.shape[0]
            or num_tokens > hidden_states.shape[0]
            or cache.view is None
            or cache.host_block_table is None
            or runtime.cache_ops is None
            or runtime.request_state_indices is None
        ):
            return

        compute_stream = torch.accelerator.current_stream()
        if self._launched:
            # The targets share the scratch. The previous target's attention
            # has already waited for its stream, so this wait costs no time;
            # it guards the scratch if that target's own resolve did not run.
            compute_stream.wait_stream(self._launched[-1])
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
        predicted = self.scratch.predicted
        num_requests, rows_per_request = self._predict_topk(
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
        target.ready_event.record(compute_stream)
        if self.spec.all_rows:
            # The layer's own resolve layout: rows grouped by request, padded
            # rows past the batch's tokens masked.
            runtime.prefetch_predicted_rows(
                device_handle=cache,
                predicted_indices=predicted[:num_tokens],
                request_ids=mla_metadata.req_id_per_token,
                block_table=cache.host_block_table,
                block_size=mla_metadata.block_size,
                scratch=self.scratch,
                ready_event=target.ready_event,
                max_union_rows=self.max_union_rows,
                num_valid_rows=mla_metadata.query_start_loc[-1:],
            )
        else:
            runtime.prefetch_predicted_rows(
                device_handle=cache,
                predicted_indices=predicted[:num_requests],
                request_ids=self.scratch.request_ids,
                block_table=cache.host_block_table,
                block_size=mla_metadata.block_size,
                scratch=self.scratch,
                ready_event=target.ready_event,
                max_union_rows=self.max_union_rows,
            )
        self._launched.append(runtime.index_group.copy_stream)
        if self.spec.diagnostics:
            self._diagnose[target.layer_idx] = _Launch(
                target, num_requests, rows_per_request, mla_metadata.block_size
            )

    def _record_diagnostics(self, launch: _Launch) -> None:
        """Count this step's recall after the target's attention (compute
        stream): its exact top-k and swap plan are final, and the scratch
        still holds its prediction."""
        target = launch.target
        num_requests = launch.num_requests
        rows_per_request = launch.rows_per_request
        num_rows = num_requests * rows_per_request
        exact = target.indexer.topk_indices_buffer
        assert exact is not None
        predicted = self.scratch.predicted
        if self.spec.all_rows:
            rows = predicted[:num_rows]
            predicted_first = rows[::rows_per_request]
            predicted_requests = rows.reshape(num_requests, -1)
        else:
            predicted_first = predicted[:num_requests]
            predicted_requests = predicted_first
        accumulate_prefetch_diagnostics(
            target.cache.runtime,
            target.cache,
            exact_first_rows=exact[:num_rows:rows_per_request],
            predicted_first_rows=predicted_first,
            predicted_requests=predicted_requests,
            rows_per_request=rows_per_request,
            block_size=launch.block_size,
        )
