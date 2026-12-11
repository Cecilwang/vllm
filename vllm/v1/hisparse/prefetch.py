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
   `K'` pools of the first query row of every request (`K'` is `multiple` x
   the model's top-k pools). The pools expand to request-relative token
   positions, with the incomplete tail pool appended, which is the logical
   layout that the HiSparse resolver takes.
2. Prefetch (layer `l`'s HiSparse copy stream). An event after the predictor
   starts `hisparse_resolve_residency` and `hisparse_gather_compact` for layer
   `l` on the predicted rows, with scratch outputs. This changes only layer
   `l`'s hot-buffer LRU state and hot rows. Layer `l`'s own resolve later runs
   on the same stream, unchanged: it sees the prefetched rows as hits and
   copies the remaining misses. Attention reads only the rows that its exact
   top-k selects, so greedy outputs must not change.
3. Ordering. The prefetch for `l` starts after every earlier sparse layer's
   attention, because the predictor runs before the sublayer of a linear
   attention source and after the sublayer of a sparse-attention source.
   Thus prefetches never overlap each other or an exact copy of an earlier
   layer, and all targets share one scratch.

CUDA graphs: the prefetch runs only for pure decode batches in FULL graphs or
eager mode, with static shapes per captured batch size, no host syncs, and
event fork/join on the layer's copy stream as HiSparse already does. It skips
prefill, mixed, padded (non-uniform) and piecewise-graph batches.

Enable
------
`VLLM_HISPARSE_PREFETCH=A<d>:<multiple>`, e.g. `A4:2.0` or `A1:1.25`. The
model logs the distance, the multiple and the target layers once at startup.
Counters: the HiSparse connector stats add "prefetch copied rows" (predicted
rows that the prefetch copied) and "prefetch resident rows" (predicted rows
already resident); "hot-buffer misses" are the exact rows that the real
resolve still copied.

Limits
------
- GLM-5.3 (kpool indexer, `Glm5NextModel`) on CUDA only, without DCP.
- One predicted row per request (its first decode row) because the resolver
  bounds a request's positions by the hot-buffer size. Speculative rows 2..n
  get no prediction of their own.
- `K'` in tokens plus the tail must fit `device_buffer_size`; raise
  `hisparse_config.device_buffer_size` for large multiples. Predicted rows
  share the LRU with the exact rows, so a large `K'` can evict rows that the
  real resolve would hit and then must copy again.
- Only targets with no sparse-attention layer strictly between the source
  and the target (`d <= 4` for GLM-5.3-Flash).
- The predictor runs on the compute stream and adds its kernels to the decode
  step. It reads the K cache before layer `l` writes this step's new pool.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import regex as re
import torch

from vllm.config import VllmConfig
from vllm.v1.hisparse.runtime import (
    ResolvedHiSparseConfig,
    _check_residency_shared_memory,
)

_SPEC_PATTERN = re.compile(r"^[Aa](\d+):(\d+(?:\.\d*)?|\.\d+)$")


@dataclass(frozen=True, slots=True)
class HiSparsePrefetchSpec:
    distance: int
    multiple: float

    def num_pools(self, top_k_pools: int) -> int:
        return math.ceil(self.multiple * top_k_pools)


def parse_hisparse_prefetch_spec(value: str | None) -> HiSparsePrefetchSpec | None:
    """Parse `A<d>:<multiple>`; None or an empty value disables prefetch."""
    if value is None or not value.strip():
        return None
    match = _SPEC_PATTERN.match(value.strip())
    if match is None:
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH={value!r}: expected 'A<d>:<multiple>', "
            "e.g. 'A4:2.0' or 'A1:1.25'."
        )
    distance, multiple = int(match.group(1)), float(match.group(2))
    if distance < 1 or multiple <= 0:
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH={value!r}: need d >= 1 and multiple > 0."
        )
    return HiSparsePrefetchSpec(distance, multiple)


@dataclass(slots=True)
class HiSparsePrefetchScratch:
    """Persistent prefetch buffers, one row per request, shared by all targets.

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
    device: torch.device,
) -> ResolvedHiSparseConfig:
    """Reject a predicted row that the residency resolver cannot take.

    `model_top_k` is the logical top-k row width that HiSparse was configured
    with; `width` is the predicted row width (pools x kpool + tail).
    """
    config = ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k)
    if config is None:
        raise ValueError("VLLM_HISPARSE_PREFETCH requires attention hisparse_config.")
    if width > config.device_buffer_size:
        raise ValueError(
            f"VLLM_HISPARSE_PREFETCH predicts {width} rows per request, more "
            f"than HiSparse device_buffer_size={config.device_buffer_size}. "
            "Lower the multiple or raise hisparse_config.device_buffer_size."
        )
    if device.type == "cuda":
        _check_residency_shared_memory(device, replace(config, max_union_rows=width))
    return config
