# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Janus probe: how well earlier hidden states predict the DSA indexer top-k.

Measurement only. It does not change the model output and writes no KV or
indexer cache.

Enable
    Set ``VLLM_JANUS_PROBE_OUT=<dir>`` in the environment of the engine and
    its workers. Unset, the model only tests the module constant ``ENABLED``.
    Set, ``attach`` refuses to start unless the engine runs with
    ``enforce_eager=True``, ``enable_prefix_caching=False``,
    ``max_num_seqs=1``, no speculative decoding, pipeline and context
    parallel size 1, ``attention_config.sparse_mla_shard_q=False`` and
    ``VLLM_RESIDUAL_SP_MIN_TOKENS=0``. The last two make every TP rank run the
    indexer for every token and give self_attn the hidden states of every
    token. Only TP rank 0 measures. It needs no collectives:
    ``fused_qkv_a_proj`` and ``indexer.wk_weights_proj`` are ``disable_tp``,
    ``indexer.wq_b`` is a ``ReplicatedLinear`` and every rank writes the whole
    indexer K cache.

Input
    One prompt at a time (teacher forcing: context plus the model's own
    answer as one prompt, ``max_tokens=1``; prefill gives every position the
    causal top-k that decode would select there). Before each prompt the
    driver writes ``<dir>/request.npz`` with ``name`` (str), ``length`` (int,
    prompt tokens), ``score_pos`` (int64, ascending positions to score),
    ``seg_id`` (int, segment of each scored position; a segment is one
    contiguous run of positions, numbered 0, 1, ... in order) and optionally
    ``min_seg`` (segments with fewer positions do not count in the union
    numbers; default 1), ``predictors`` (str, comma list of A/S predictors;
    default all), ``split`` (str, comma list of split variants out of
    R1,R2,C1,C2,C3,IMB; default all; empty: M0 only), ``split_n`` (ints, rank
    counts N; default 4, 8) and ``split_i`` (ints, KV interleave sizes I;
    default 1, 64). Rank 0 loads and deletes the file in the first step of the
    next prompt (the step that starts at position 0).

Output
    ``<dir>/janus_probe.jsonl``, one line per prompt, written by rank 0 in
    the step that holds the last prompt token. Keys: ``name``, ``length``,
    ``complete``, ``error``, ``scored``, ``rows_measured``,
    ``rows_skipped_decode``, ``rows_skipped_dense``, ``segments``,
    ``segments_partial``, ``steps``, ``probe_seconds``, ``split_seconds``
    (the part of probe_seconds spent on the split variants),
    ``wall_seconds``, ``selectors``, ``budgets``, ``split_config``,
    ``a0q_recall_min`` and ``a0_recall_min`` (the checks: minimum over layers
    of the recall at the first budget, 1.0 expected) and ``layers``.
    ``layers[str(l)]`` holds ``rows``, ``n_true``, ``cons_rows``,
    ``n_true_cons``, ``n_new``, ``new_rate``, ``union_segments``,
    ``union_true``, ``pred[name][str(budget)]`` with the counters ``hits``,
    ``n_pred``, ``recall_row_sum``, ``newhit``, ``union_pred``,
    ``union_inter`` and the ratios ``recall``, ``precision``,
    ``recall_row_mean``, ``new_recall``, ``union_recall``,
    ``union_precision``, and
    ``split[variant][str(N)][str(I)][set][str(budget)]`` (see below; "-" for
    a level that does not apply).

What is measured (M0, no split)
    For each selector layer l (a layer with its own indexer) and each scored
    position p, T is the true top-k of layer l at p (``index_topk`` entries,
    -1 padded) as read from ``topk_indices_buffer`` after layer l's indexer.
    The predictors score layer l's indexer K cache with layer l's own indexer
    weights (``fused_qkv_a_proj``, ``q_a_layernorm``, ``wq_b``,
    ``wk_weights_proj``, indexer RoPE and FP8 quantization, the same kernels
    as ``DeepseekV32Attention.forward``) on another hidden state:

    - ``A<d>`` (d = 0..4): the attention input (input_layernorm output) of
      layer l - d. ``A0`` must give T again: the check of the whole path.
    - ``A0q``: the layer's own FP8 indexer query and head weights (the
      outputs of its fused_q call) through the probe's logits and top-k. It
      checks the probe's scoring alone and must give exactly T.
    - ``S<d>`` (d = 1..4): ``input_layernorm_l(A_{l-d} / w_{l-d})``. RMSNorm
      ignores scale, so this is layer l's norm of the residual that enters
      layer l - d.
    - ``B0``: T of the previous selector layer at p.
    - ``B1``: T of layer l at p - 1.

    ``A``/``S``/``A0q`` predictions are ranked by score, so one ranked top-k
    gives every budget: P_K is its first K entries, for K in
    ``index_topk * (1, 1.25, 1.5, 2)``. ``B0``/``B1`` are sets of
    ``index_topk`` entries and have only the first budget.

    Per (l, predictor, K): step recall sum|P_K & T| / sum|T|, step precision
    sum|P_K & T| / sum|P_K|; per segment, the union of P_K and the union of T
    over the segment's positions (Janus union), summed over segments; the new
    entries N = T(p) - T(p-1) (positions whose T(p-1) is known) and
    ``newhit`` = sum|P_K & N|.

Split and merge variants (simulated on rank 0, for the A/S predictors)
    N ranks; the sets are T and the A/S predictions P_K.

    - ``R1``/``R2``: split by query token, as residual SP
      (``sequence_parallel_split``) and ShardQ (``zigzag_split``) split each
      step. Recall is M0's. Per segment, U_r is the union over rank r's rows
      and U the union over all rows: ``dup`` = sum_seg sum_r|U_r| / sum_seg|U|
      (duplicated transfer), ``load`` = sum_seg max_r|U_r| / sum_seg|U|, and
      the means and max of the per-segment ratios. Set ``T`` has one budget.
      I is "-".
    - KV split (DCP): position p is on rank (p // I) % N.
    - ``C1``: each rank takes its own top-K, the merge takes the top-K of the
      N*K candidates. ``mismatch`` counts entries of M0's P_K that the merge
      does not give (ties only, in theory). ``comm_pairs_per_row`` = N*K.
      One local top-``2 * index_topk`` per rank and one merge serve all K;
      this equals a separate run per K except for ties.
    - ``C2``: threshold merge at the global K-th score. Its selection is M0's
      P_K plus the positions that tie with the K-th score: under N "-", I "-"
      are ``tie_extras``, ``tie_rows`` and the rounds of an exact radix
      select with 256-bin histogram all-reduces on the FP32 score bits. A
      round ends the search when the number of scores whose leading bytes are
      at least those of the K-th score is exactly K, so rounds = 1 + the
      number of leading bytes that the K-th and (K+1)-th scores share, at
      most 4 (a tie needs all 4). Under each N, I: ``load`` = max_r
      |P_K on r| / (|P_K| / N) (mean over rows and max).
    - ``C3``: local quota, no merge: each rank takes its own top-ceil(K/N).
      Same counters as M0. C3 on A0 is the loss of the quota alone.
    - ``IMB``: per row, max_r |T on r| / (|T| / N) under the KV split; mean,
      p95 and max per layer (set ``T``).

How the larger budgets are computed
    The vLLM top-k kernels are not used for the predictions. They return a
    set, not a ranking, so nested budgets would need one indexer pass per
    budget. Several also limit k: fused_mqa_topk, cooperative, persistent and
    gvr_2 take 512, 1024 or 2048; DeepSelect takes at most 4096;
    top_k_per_row_prefill (the SM90 prefill path) takes any k but writes rows
    of exactly k entries back to back. For the scored rows only, the probe
    gathers layer l's FP8 indexer K once per layer
    (``cp_gather_indexer_k_quant_cache``), computes the logits with the
    DeepGEMM kernel of the prefill path (``fp8_fp4_mqa_logits``, rows split
    by ``dense_logits_rows``, so at most VLLM_SPARSE_INDEXER_MAX_LOGITS_MB of
    FP32 logits at a time), masks each row past its causal end and takes
    ``torch.topk(2 * index_topk + 1)``. The query projections run on all rows
    of the step, with the same shapes as the model's own call. The KV-split
    variants use the same masked logits, in row blocks of at most 64 MiB.
"""

import contextlib
import json
import math
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

OUT_DIR: str | None = envs.VLLM_JANUS_PROBE_OUT or None
ENABLED: bool = OUT_DIR is not None

REQUEST_FILE = "request.npz"
RESULT_FILE = "janus_probe.jsonl"
MAX_DISTANCE = 4
BUDGET_FACTORS = (1.0, 1.25, 1.5, 2.0)
ALL_PREDICTORS = tuple(f"A{d}" for d in range(MAX_DISTANCE + 1)) + tuple(
    f"S{d}" for d in range(1, MAX_DISTANCE + 1)
)
ALL_SPLITS = ("R1", "R2", "C1", "C2", "C3", "IMB")
DEFAULT_SPLIT_N = (4, 8)
DEFAULT_SPLIT_I = (1, 64)
# Scored rows per metric block (bounds the [rows, budgets, topk] temporaries).
_ROW_BLOCK = 2048
# Bytes of FP32 logits per KV-split block (bounds the permuted copy).
_SPLIT_BLOCK_BYTES = 64 << 20
# Rank stored for "not in P" in the union masks.
_NOT_IN_P = 1 << 30
_NEG_INF = float("-inf")
_INT32_MIN = -(1 << 31)
# Rows of the M0 / C3 accumulator, shape [6, n_budgets].
_HITS, _NPRED, _RSUM, _NEWHIT, _UPRED, _UINTER = range(6)
# Entries of the per-layer accumulator, shape [7].
_ROWS, _NTRUE, _CONS, _NTRUE_CONS, _NNEW, _USEG, _UTRUE = range(7)
# Rows of the R1/R2 accumulator, shape [7, n_budgets].
_D_SEG, _D_U, _D_SUM, _D_MAX, _D_DUPR, _D_LOADR, _D_LOADMAX = range(7)
# Rows of the C1 accumulator, shape [4, n_budgets].
_C1_MISS, _C1_VALID, _C1_ROWS_MISS, _C1_ROWS = range(4)
# Rows of the C2 tie / radix accumulator, shape [9, n_budgets]; 5..8 are the
# histogram of rounds 1..4.
_C2_EXTRA, _C2_TIEROWS, _C2_ROWS, _C2_RSUM, _C2_RMAX, _C2_HIST = range(6)
# Rows of the C2 per-rank load accumulator, shape [3, n_budgets].
_L_SUM, _L_MAX, _L_ROWS = range(3)

_STATE: "_Probe | None" = None


@dataclass(frozen=True)
class _SplitConfig:
    predictors: tuple[str, ...] = ALL_PREDICTORS
    variants: frozenset[str] = frozenset(ALL_SPLITS)
    ns: tuple[int, ...] = DEFAULT_SPLIT_N
    intervals: tuple[int, ...] = DEFAULT_SPLIT_I


@dataclass
class _Request:
    name: str
    length: int
    seg_of_pos: np.ndarray
    seg_start: np.ndarray
    seg_end: np.ndarray
    seg_union: np.ndarray
    n_scored: int
    cfg: _SplitConfig
    next_pos: int = 0
    steps: int = 0
    rows_measured: int = 0
    rows_skipped_decode: int = 0
    rows_skipped_dense: int = 0
    segments_partial: int = 0
    probe_seconds: float = 0.0
    split_seconds: float = 0.0
    t_start: float = field(default_factory=time.perf_counter)
    base: dict[int, torch.Tensor] = field(default_factory=dict)
    acc: dict[tuple, torch.Tensor] = field(default_factory=dict)
    split_acc: dict[tuple, torch.Tensor] = field(default_factory=dict)
    imb: dict[tuple, list[torch.Tensor]] = field(default_factory=dict)
    # Union masks (budget buckets, uint8) of the segment that continues in the
    # next step.
    carry_seg: int = -1
    carry: dict[tuple, torch.Tensor] = field(default_factory=dict)
    carry_true: dict[int, torch.Tensor] = field(default_factory=dict)


@dataclass
class _Step:
    n: int
    p0: int
    p_last: int
    rows_np: np.ndarray
    rows: torch.Tensor
    seg_local: torch.Tensor
    n_groups: int
    first_cont: bool
    union_end: torch.Tensor
    last_seg: int
    last_carry: bool
    cons: torch.Tensor
    first_row_prev: bool
    owners: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict)
    dense: bool = False
    attn_in: dict[int, torch.Tensor] = field(default_factory=dict)
    prev_sel_true: torch.Tensor | None = None


def attach(model: Any, vllm_config: "VllmConfig") -> None:
    """Check the engine setup; on TP rank 0, start the probe for `model`
    (a DeepseekV32Model)."""
    global _STATE
    from vllm.distributed import get_tensor_model_parallel_rank

    pc = vllm_config.parallel_config
    problems = []
    if not vllm_config.model_config.enforce_eager:
        problems.append("enforce_eager=True")
    if vllm_config.cache_config.enable_prefix_caching:
        problems.append("enable_prefix_caching=False")
    if vllm_config.scheduler_config.max_num_seqs != 1:
        problems.append("max_num_seqs=1")
    if vllm_config.speculative_config is not None:
        problems.append("no speculative decoding")
    if (
        pc.pipeline_parallel_size != 1
        or pc.prefill_context_parallel_size != 1
        or pc.decode_context_parallel_size != 1
    ):
        problems.append("pipeline and context parallel size 1")
    if model.use_sequence_parallel or model.use_residual_sequence_parallel:
        problems.append("VLLM_RESIDUAL_SP_MIN_TOKENS=0 and no sequence-parallel MoE")
    if any(
        getattr(getattr(layer, "self_attn", None), "use_shardq", False)
        for layer in model.layers
    ):
        problems.append("attention_config sparse_mla_shard_q=False")
    if problems:
        raise ValueError(
            "VLLM_JANUS_PROBE_OUT is set; the Janus probe needs: " + ", ".join(problems)
        )
    for i, layer in enumerate(model.layers):
        layer.self_attn._janus_layer = i
    if get_tensor_model_parallel_rank() != 0:
        return
    assert OUT_DIR is not None
    os.makedirs(OUT_DIR, exist_ok=True)
    _STATE = _Probe(model, OUT_DIR)
    logger.info(
        "Janus probe on: %d selector layers %s, budgets %s, output %s",
        len(_STATE.selectors),
        _STATE.selectors,
        _STATE.budgets,
        os.path.join(OUT_DIR, RESULT_FILE),
    )


def begin_step(positions: torch.Tensor) -> None:
    """Called at the start of DeepseekV32Model.forward."""
    if _STATE is not None:
        _STATE.begin_step(positions)


def capture(attn: Any, positions: torch.Tensor, hidden_states: torch.Tensor) -> None:
    """Called at the start of DeepseekV32Attention.forward: keep the attention
    input of the last MAX_DISTANCE + 1 layers in steps with scored rows."""
    st = _STATE
    if st is None or st.step is None or st.step.rows_np.size == 0:
        return
    layer = getattr(attn, "_janus_layer", None)
    if layer is None:
        return
    if hidden_states.shape[0] != positions.shape[0]:
        raise RuntimeError(
            "Janus probe: self_attn got a token shard "
            f"({hidden_states.shape[0]} of {positions.shape[0]} rows); "
            "set VLLM_RESIDUAL_SP_MIN_TOKENS=0"
        )
    st.step.attn_in[layer] = hidden_states.clone()
    st.step.attn_in.pop(layer - MAX_DISTANCE - 1, None)


def after_selector(
    attn: Any,
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    ql_nope: torch.Tensor,
    quantize_mqa: bool,
    index_q_fp8: torch.Tensor,
    index_weights: torch.Tensor,
) -> None:
    """Called in DeepseekV32Attention.forward of an indexer layer after its
    top-k is in topk_indices_buffer. q_pe, ql_nope and quantize_mqa are the
    layer's own fused_q arguments (they pick the same fused_q kernel);
    index_q_fp8 and index_weights are that call's indexer outputs (A0q)."""
    st = _STATE
    if st is None or st.step is None or attn.skip_topk:
        return
    layer = getattr(attn, "_janus_layer", None)
    if layer is None:
        return
    st.after_selector(
        attn,
        layer,
        positions,
        (q_pe, ql_nope, quantize_mqa),
        (index_q_fp8, index_weights),
    )


def _ranked_topk(
    logits: torch.Tensor, row_len: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask compressed logits past each row's causal end (in place, FP32) and
    rank them. Returns (masked logits, values of the top k + 1, indices of
    the top k with -1 past the row end)."""
    if logits.dtype != torch.float32:
        logits = logits.float()
    width = logits.shape[1]
    cols = torch.arange(width, device=logits.device, dtype=row_len.dtype)
    logits.masked_fill_(cols.unsqueeze(0) >= row_len.unsqueeze(1), _NEG_INF)
    vals, idx = logits.topk(min(k + 1, width), dim=1)
    idx = idx[:, :k].to(torch.int32).masked_fill_(vals[:, :k] == _NEG_INF, -1)
    if idx.shape[1] < k:
        idx = F.pad(idx, (0, k - idx.shape[1]), value=-1)
    return logits, vals, idx


def _f32_key(v: torch.Tensor) -> torch.Tensor:
    """FP32 values as int32 bit patterns whose unsigned order is the value
    order (the radix-select key)."""
    bits = v.contiguous().view(torch.int32)
    return torch.where(bits >= 0, bits ^ _INT32_MIN, ~bits)


def _div(a: float, b: float) -> float | None:
    return a / b if b else None


def _m0_entry(
    col: list[float], rows: float, n_true: float, n_new: float, u_true: float
) -> dict[str, Any]:
    hits, n_pred, rsum, newhit, upred, uinter = col
    return {
        "hits": hits,
        "n_pred": n_pred,
        "recall_row_sum": rsum,
        "newhit": newhit,
        "union_pred": upred,
        "union_inter": uinter,
        "recall": _div(hits, n_true),
        "precision": _div(hits, n_pred),
        "recall_row_mean": _div(rsum, rows),
        "new_recall": _div(newhit, n_new),
        "union_recall": _div(uinter, u_true),
        "union_precision": _div(uinter, upred),
    }


def _split_entry(
    variant: str, world: Any, budget: int, col: list[float], base: list[float]
) -> dict[str, Any]:
    if variant == "C3":
        rows, n_true, _, _, n_new, _, u_true = base
        return _m0_entry(col, rows, n_true, n_new, u_true)
    if variant in ("R1", "R2"):
        seg, u, sum_r, max_r, dupr, loadr, loadmax = col
        return {
            "segments": seg,
            "u": u,
            "sum_ur": sum_r,
            "max_ur": max_r,
            "dup": _div(sum_r, u),
            "load": _div(max_r, u),
            "dup_seg_mean": _div(dupr, seg),
            "load_seg_mean": _div(loadr, seg),
            "load_seg_max": loadmax,
        }
    if variant == "C1":
        miss, valid, rows_miss, rows = col
        return {
            "mismatch": miss,
            "valid": valid,
            "rows_mismatch": rows_miss,
            "rows": rows,
            "mismatch_rate": _div(miss, valid),
            "comm_pairs_per_row": int(world) * budget,
        }
    if variant == "C2" and world == "-":
        extra, tie_rows, rows, rsum, rmax = col[:5]
        return {
            "tie_extras": extra,
            "tie_rows": tie_rows,
            "rows": rows,
            "rounds_mean": _div(rsum, rows),
            "rounds_max": rmax,
            "rounds_hist": col[_C2_HIST : _C2_HIST + 4],
        }
    lsum, lmax, rows = col
    return {"load_mean": _div(lsum, rows), "load_max": lmax, "rows": rows}


class _Probe:
    def __init__(self, model: Any, out_dir: str):
        self.layers = model.layers
        self.selectors = [
            i
            for i, layer in enumerate(self.layers)
            if layer.self_attn.indexer is not None
        ]
        first = self.layers[self.selectors[0]].self_attn
        self.indexer_prefix = first.indexer.k_cache.prefix
        self.topk = int(model.config.index_topk)
        self.budgets = tuple(int(round(f * self.topk)) for f in BUDGET_FACTORS)
        self.kmax = max(self.budgets)
        self.out_dir = out_dir
        self.req: _Request | None = None
        self.step: _Step | None = None
        self.prev_last: dict[int, torch.Tensor] = {}
        self.prev_last_pos = -2
        self._dev: torch.device | None = None
        self._dummy_topk: torch.Tensor | None = None
        self._rank_m0: torch.Tensor | None = None
        self._rank_c3: dict[int, torch.Tensor] = {}

    # ---- request and step bookkeeping (host side) ----

    def _start_request(self) -> None:
        if self.req is not None:
            self._finalize("next prompt started before the last token")
        self.prev_last.clear()
        self.prev_last_pos = -2
        path = os.path.join(self.out_dir, REQUEST_FILE)
        if not os.path.exists(path):
            return
        with np.load(path, allow_pickle=False) as z:
            name = str(z["name"])
            length = int(z["length"])
            score_pos = np.asarray(z["score_pos"], dtype=np.int64)
            seg_id = np.asarray(z["seg_id"], dtype=np.int64)
            min_seg = int(z["min_seg"]) if "min_seg" in z.files else 1
            cfg = _SplitConfig(
                predictors=self._names(z, "predictors", ALL_PREDICTORS),
                variants=frozenset(self._names(z, "split", ALL_SPLITS)),
                ns=self._ints(z, "split_n", DEFAULT_SPLIT_N),
                intervals=self._ints(z, "split_i", DEFAULT_SPLIT_I),
            )
        os.remove(path)
        if (
            score_pos.shape != seg_id.shape
            or (score_pos.size and (score_pos[0] < 0 or score_pos[-1] >= length))
            or np.any(np.diff(score_pos) <= 0)
            or (seg_id.size and seg_id[0] != 0)
            or np.any((np.diff(seg_id) != 0) & (np.diff(seg_id) != 1))
            or not set(cfg.predictors) <= set(ALL_PREDICTORS)
            or not cfg.variants <= set(ALL_SPLITS)
            or min(cfg.ns + cfg.intervals, default=1) < 1
        ):
            raise ValueError(f"Janus probe: bad {path} for {name}")
        n_seg = int(seg_id[-1]) + 1 if seg_id.size else 0
        seg_of_pos = np.full(length, -1, dtype=np.int64)
        seg_of_pos[score_pos] = seg_id
        seg_start = np.full(n_seg, length, dtype=np.int64)
        np.minimum.at(seg_start, seg_id, score_pos)
        seg_end = np.full(n_seg, -1, dtype=np.int64)
        np.maximum.at(seg_end, seg_id, score_pos)
        seg_len = np.bincount(seg_id, minlength=n_seg)
        self.req = _Request(
            name=name,
            length=length,
            seg_of_pos=seg_of_pos,
            seg_start=seg_start,
            seg_end=seg_end,
            seg_union=seg_len >= min_seg,
            n_scored=int(score_pos.size),
            cfg=cfg,
        )

    @staticmethod
    def _names(z: Any, key: str, default: tuple[str, ...]) -> tuple[str, ...]:
        if key not in z.files:
            return default
        return tuple(x for x in str(z[key]).split(",") if x)

    @staticmethod
    def _ints(z: Any, key: str, default: tuple[int, ...]) -> tuple[int, ...]:
        if key not in z.files:
            return default
        return tuple(int(x) for x in np.atleast_1d(z[key]))

    def begin_step(self, positions: torch.Tensor) -> None:
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        self.step = None
        if not is_forward_context_available():
            return
        md_all = get_forward_context().attn_metadata
        if not isinstance(md_all, dict):
            return  # profile run or dummy batch
        md = md_all.get(self.indexer_prefix)
        if md is None:
            return
        n = int(md.num_decode_tokens + md.num_prefill_tokens)
        if n <= 0:
            return
        pos = positions[:n].cpu().numpy()
        p0 = int(pos[0])
        if p0 == 0:
            self._start_request()
        req = self.req
        if req is None:
            return
        if p0 != req.next_pos or np.any(np.diff(pos) != 1):
            self._finalize(f"step positions {p0}..{int(pos[-1])} not contiguous")
            return
        req.next_pos = int(pos[-1]) + 1
        dev = positions.device
        if self._dev is None:
            self._dev = dev
            self._rank_m0 = torch.arange(self.kmax, dtype=torch.int32, device=dev)

        sid = np.full(n, -1, dtype=np.int64)
        inside = pos < req.length
        sid[inside] = req.seg_of_pos[pos[inside]]
        num_decode = int(md.num_decode_tokens)
        if num_decode:
            # Decode rows have no prefill chunk; the probe scores prefill rows.
            req.rows_skipped_decode += int((sid[:num_decode] >= 0).sum())
            sid[:num_decode] = -1
        rows = np.nonzero(sid >= 0)[0]
        first_row_prev = self.prev_last_pos == p0 - 1
        groups: list[tuple[int, int, int]] = []
        if rows.size:
            g = sid[rows]
            cut = np.nonzero(np.diff(g) != 0)[0] + 1
            starts = np.concatenate(([0], cut))
            ends = np.concatenate((cut, [rows.size]))
            groups = [(int(g[a]), int(a), int(b)) for a, b in zip(starts, ends)]
            seg_local = np.repeat(np.arange(len(groups)), ends - starts)
        else:
            seg_local = np.zeros(0, dtype=np.int64)
        first_cont = False
        union_end = []
        last_seg, last_carry = -1, False
        if groups:
            seg0 = groups[0][0]
            if req.seg_start[seg0] < pos[rows[0]]:
                first_cont = req.carry_seg == seg0
                req.segments_partial += int(not first_cont and req.seg_union[seg0])
            union_end = [
                bool(req.seg_end[s] == pos[rows[b - 1]] and req.seg_union[s])
                for s, _, b in groups
            ]
            last_seg = groups[-1][0]
            last_carry = bool(
                req.seg_end[last_seg] > pos[rows[-1]] and req.seg_union[last_seg]
            )
        cons = np.ones(rows.size, dtype=bool)
        if rows.size and rows[0] == 0:
            cons[0] = first_row_prev
        cons &= pos[rows] > 0
        self.step = _Step(
            n=n,
            p0=p0,
            p_last=int(pos[-1]),
            rows_np=rows,
            rows=torch.from_numpy(rows).to(dev),
            seg_local=torch.from_numpy(seg_local).to(dev),
            n_groups=len(groups),
            first_cont=first_cont,
            union_end=torch.tensor(union_end, dtype=torch.bool, device=dev),
            last_seg=last_seg,
            last_carry=last_carry,
            cons=torch.from_numpy(cons).to(dev),
            first_row_prev=first_row_prev,
            owners=self._query_owners(req.cfg, n, num_decode, rows, dev),
        )

    @staticmethod
    def _query_owners(
        cfg: _SplitConfig, n: int, num_decode: int, rows: np.ndarray, dev: Any
    ) -> dict[tuple[str, int], torch.Tensor]:
        """Owning rank of each scored row under R1 (residual SP's contiguous
        split of the step) and R2 (ShardQ's zigzag split of the prefill
        tokens), with vLLM's own split functions."""
        owners: dict[tuple[str, int], torch.Tensor] = {}
        if not rows.size or not cfg.variants & {"R1", "R2"}:
            return owners
        from vllm.v1.attention.ops.shardq import sequence_parallel_split, zigzag_split

        for world in cfg.ns:
            if "R1" in cfg.variants:
                sp = sequence_parallel_split(n, world)
                owner = np.zeros(n, dtype=np.int64)
                counts = sp.num_tokens_per_rank
                owner[sp.token_ids] = np.repeat(np.arange(world), counts)
                owners[("R1", world)] = torch.from_numpy(owner[rows]).to(dev)
            if "R2" in cfg.variants:
                ids, counts = zigzag_split(np.array([n - num_decode]), world)
                owner = np.zeros(n, dtype=np.int64)
                owner[num_decode + ids] = np.repeat(np.arange(world), counts)
                owners[("R2", world)] = torch.from_numpy(owner[rows]).to(dev)
        return owners

    def after_selector(
        self,
        attn: Any,
        layer: int,
        positions: torch.Tensor,
        fused_q_args: tuple[torch.Tensor, torch.Tensor, bool],
        own_query: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.sparse_attn_indexer import (
            should_skip_indexer_scoring,
        )
        from vllm.utils.torch_utils import _resolve_layer_name

        step, req = self.step, self.req
        assert step is not None and req is not None
        fc = get_forward_context()
        md_all = fc.attn_metadata
        assert isinstance(md_all, dict)
        dense_name = _resolve_layer_name(attn._dense_mha_metadata_layer_name)
        if dense_name and should_skip_indexer_scoring(
            md_all.get(dense_name), fc.cudagraph_runtime_mode
        ):
            # Dense MHA prefill (every sequence fits in the top-k): the
            # indexer did not run and the buffer holds no top-k.
            step.dense = True
        elif step.rows_np.size:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            self._measure_layer(
                attn, layer, positions, fused_q_args, own_query, md_all
            )
            torch.cuda.synchronize()
            req.probe_seconds += time.perf_counter() - t0
        if not step.dense:
            self.prev_last[layer] = attn.topk_indices_buffer[step.n - 1].clone()
        if layer == self.selectors[-1]:
            self._finish_step()

    def _finish_step(self) -> None:
        step, req = self.step, self.req
        assert step is not None and req is not None
        self.step = None
        req.steps += 1
        if step.dense:
            req.rows_skipped_dense += int(step.rows_np.size)
            self.prev_last_pos = -2
        else:
            req.rows_measured += int(step.rows_np.size)
            self.prev_last_pos = step.p_last
        req.carry_seg = step.last_seg if step.last_carry and not step.dense else -1
        if req.carry_seg < 0:
            req.carry.clear()
            req.carry_true.clear()
        if step.p_last >= req.length - 1:
            self._finalize(None)

    @contextlib.contextmanager
    def _timed(self) -> Iterator[None]:
        """Add the GPU time of the block to the request's split_seconds."""
        req = self.req
        assert req is not None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            req.split_seconds += time.perf_counter() - t0

    # ---- GPU work: queries and logits ----

    def _index_query(
        self,
        attn: Any,
        h: torch.Tensor,
        positions: torch.Tensor,
        q_pe: torch.Tensor,
        ql_nope: torch.Tensor,
        quantize_mqa: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer `attn`'s indexer query (FP8) and head weights for hidden state
        `h`, with the kernels of DeepseekV32Attention.forward and no cache
        write."""
        from vllm.models.deepseek_v32.common.kernels import fused_norm_rope, fused_q

        ix = attn.indexer
        if self._dummy_topk is None:
            self._dummy_topk = torch.empty(
                (1, self.topk), dtype=torch.int32, device=h.device
            )
        qkv_lora = attn.fused_qkv_a_proj(h)[0]
        q_c, kv_c, k_pe = qkv_lora.split(
            [attn.q_lora_rank, attn.kv_lora_rank, attn.qk_rope_head_dim], dim=-1
        )
        index_weights = ix.wk_weights_proj(h)[0][:, ix.head_dim :]
        # has_indexer=False with no cache and no K outputs: only the Q RMSNorm
        # program runs (no top-k buffer clear, no cache write).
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
        index_q = ix.wq_b(q_c)[0].view(-1, ix.n_head, ix.head_dim)
        index_q_fp8, index_w, _ = fused_q(
            positions,
            q_pe,
            attn.rotary_emb.cos_sin_cache,
            index_q,
            attn.indexer_rope_emb.cos_sin_cache,
            ql_nope,
            attn._q_scale,
            index_weights,
            ix.softmax_scale,
            ix.n_head**-0.5,
            has_indexer=True,
            index_rope_interleave=attn._index_rope_interleave,
            quantize_mqa=quantize_mqa,
        )
        return index_q_fp8, index_w

    def _key_plan(self, attn: Any, md_all: dict) -> list[tuple]:
        """Gather layer `attn`'s FP8 indexer K per prefill chunk (as
        sparse_attn_indexer does) and map the scored rows to the chunks."""
        from vllm import _custom_ops as ops
        from vllm.platforms import current_platform
        from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

        step = self.step
        assert step is not None
        ix = attn.indexer
        md = md_all[ix.k_cache.prefix]
        prefill = md.prefill
        if prefill is None:
            return []
        if prefill.shardq_gather_indices is not None:
            raise RuntimeError("Janus probe: ShardQ step; set sparse_mla_shard_q=False")
        dev = step.rows.device
        scale_dtype = torch.int32 if mqa_logits_use_mx_scales() else torch.float32
        plan = []
        k_buf: torch.Tensor | None = None
        s_buf: torch.Tensor | None = None
        for c in prefill.chunks:
            if c.pcp_deinterleave_idx is not None:
                raise RuntimeError("Janus probe: PCP is not supported")
            if not c.skip_kv_gather or k_buf is None or s_buf is None:
                k_buf = torch.empty(
                    (c.max_local_total_seq_lens, ix.head_dim),
                    dtype=current_platform.fp8_dtype(),
                    device=dev,
                )
                s_buf = torch.empty(
                    (c.max_local_total_seq_lens, 4), dtype=torch.uint8, device=dev
                )
                if c.local_total_seq_lens > 0:
                    ops.cp_gather_indexer_k_quant_cache(
                        ix.k_cache.kv_cache,
                        k_buf,
                        s_buf,
                        c.block_table,
                        c.local_cu_seq_lens,
                    )
            assert k_buf.shape[0] >= c.max_local_total_seq_lens
            sel = np.nonzero(
                (step.rows_np >= c.token_start) & (step.rows_np < c.token_end)
            )[0]
            if sel.size == 0 or c.local_total_seq_lens == 0:
                continue  # no keys: the rows keep -1, as in sparse_attn_indexer
            sel_t = torch.from_numpy(sel).to(dev)
            tok = step.rows[sel_t]
            local = tok - c.token_start
            k_scale = s_buf[: c.max_local_total_seq_lens].view(scale_dtype)
            plan.append(
                (
                    sel_t,
                    tok,
                    c.cu_seqlen_ks[local],
                    c.cu_seqlen_ke[local],
                    k_buf[: c.max_local_total_seq_lens],
                    k_scale.squeeze(-1),
                    c.max_seqlen_k,
                )
            )
        return plan

    def _predict(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        plan: list[tuple],
        logits_dtype: torch.dtype,
        layer: int = -1,
        name: str | None = None,
    ) -> tuple[torch.Tensor, dict[tuple[int, int], torch.Tensor]]:
        """Ranked top-kmax of the scored rows ([R, kmax] int32, -1 padded).
        With `name`, also run the C1/C2/C3 variants on the same logits and
        return the C3 sets per (N, I)."""
        from vllm.utils.deep_gemm import fp8_fp4_mqa_logits, mqa_logits_mx_inputs
        from vllm.v1.attention.backends.mla.indexer import dense_logits_rows

        step, req = self.step, self.req
        assert step is not None and req is not None
        cfg = req.cfg
        dev = q_fp8.device
        n_rows = step.rows_np.size
        out = torch.full((n_rows, self.kmax), -1, dtype=torch.int32, device=dev)
        split = name is not None and bool(cfg.variants & {"C1", "C2", "C3"})
        c3: dict[tuple[int, int], torch.Tensor] = {}
        if split and "C3" in cfg.variants:
            for world in cfg.ns:
                width = world * math.ceil(self.kmax / world)
                for interval in cfg.intervals:
                    c3[(world, interval)] = torch.full(
                        (n_rows, width), -1, dtype=torch.int32, device=dev
                    )
        q_bytes = q_fp8.view(torch.uint8)
        for sel_t, tok, ks, ke, k_quant, k_scale, max_k in plan:
            block = dense_logits_rows(max_k)
            for b in range(0, tok.numel(), block):
                s = slice(b, b + block)
                q = q_bytes[tok[s]].view(q_fp8.dtype)
                w = weights[tok[s]]
                q_scale, w = mqa_logits_mx_inputs(q, None, w, logits_dtype)
                logits = fp8_fp4_mqa_logits(
                    (q, q_scale),
                    (k_quant, k_scale),
                    w,
                    ks[s],
                    ke[s],
                    max_k,
                    logits_dtype=logits_dtype,
                )
                logits, vals, idx = _ranked_topk(logits, ke[s] - ks[s], self.kmax)
                out[sel_t[s]] = idx
                if split:
                    assert name is not None
                    with self._timed():
                        self._kv_splits(layer, name, logits, vals, idx, sel_t[s], c3)
                del logits, vals, idx
        return out, c3

    # ---- GPU work: measurement ----

    def _measure_layer(
        self,
        attn: Any,
        layer: int,
        positions: torch.Tensor,
        fused_q_args: tuple[torch.Tensor, torch.Tensor, bool],
        own_query: tuple[torch.Tensor, torch.Tensor],
        md_all: dict,
    ) -> None:
        step, req = self.step, self.req
        assert step is not None and req is not None
        assert self._rank_m0 is not None
        cfg = req.cfg
        dev = positions.device
        buf = attn.topk_indices_buffer
        rows = step.rows
        true = buf[rows]
        valid = true >= 0
        n_true_row = valid.sum(1)
        prev = buf[(rows - 1).clamp_min(0)]
        if step.rows_np[0] == 0:
            if step.first_row_prev and layer in self.prev_last:
                prev[0] = self.prev_last[layer]
            else:
                prev[0] = -1
        prev[~step.cons] = -1

        base = req.base.get(layer)
        if base is None:
            base = req.base[layer] = torch.zeros(7, dtype=torch.float64, device=dev)
        cons = step.cons
        base[_ROWS] += rows.numel()
        base[_NTRUE] += n_true_row.sum()
        base[_CONS] += cons.sum()
        base[_NTRUE_CONS] += n_true_row[cons].sum()

        # Union of T per segment group of this step.
        n_groups, width = step.n_groups, req.length + 1
        union_true = torch.zeros((n_groups, width), dtype=torch.bool, device=dev)
        col = torch.where(valid, true, req.length).long()
        flat = step.seg_local.unsqueeze(1) * width + col
        union_true.view(-1)[flat.view(-1)] = True
        union_true[:, req.length] = False
        if step.first_cont and layer in req.carry_true:
            union_true[0] |= req.carry_true[layer]
        end = step.union_end
        base[_USEG] += end.sum()
        base[_UTRUE] += (union_true.sum(1) * end).sum()
        if step.last_carry:
            req.carry_true[layer] = union_true[-1].clone()

        sets = (true, valid, n_true_row, union_true)
        # B1 first: it also marks the new entries N = T(p) - T(p-1).
        new = torch.zeros_like(valid)
        self._score(req.acc, (layer, "B1"), prev, None, sets, new, fill_new=True)
        base[_NNEW] += new.sum()
        if step.prev_sel_true is not None:
            self._score(req.acc, (layer, "B0"), step.prev_sel_true, None, sets, new)
        if cfg.variants:
            with self._timed():
                self._split_true(layer, true)

        plan = self._key_plan(attn, md_all)
        logits_dtype = attn.indexer.indexer_op.logits_dtype
        pred, _ = self._predict(own_query[0], own_query[1], plan, logits_dtype)
        self._score(req.acc, (layer, "A0q"), pred, self._rank_m0, sets, new)
        del pred
        norm_l = self.layers[layer].input_layernorm
        for name in cfg.predictors:
            d = int(name[1:])
            if layer - d not in step.attn_in:
                continue
            h = step.attn_in[layer - d]
            if name[0] == "S":
                h = norm_l(h / self.layers[layer - d].input_layernorm.weight)
            q_fp8, weights = self._index_query(attn, h, positions, *fused_q_args)
            del h
            pred, c3 = self._predict(q_fp8, weights, plan, logits_dtype, layer, name)
            del q_fp8, weights
            self._score(req.acc, (layer, name), pred, self._rank_m0, sets, new)
            if cfg.variants:
                with self._timed():
                    self._split_pred(layer, name, pred, c3, sets, new)
            del pred, c3
        step.prev_sel_true = true

    def _score(
        self,
        store: dict[tuple, torch.Tensor],
        key: tuple,
        pred: torch.Tensor,
        rank: torch.Tensor | None,
        sets: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        new: torch.Tensor,
        fill_new: bool = False,
    ) -> None:
        """Add the M0-style counters of `pred` ([R, C] int32, -1 padded) to
        store[key]. rank[c] is the budget rank of column c (in P_K if
        rank < K); None: an unranked set with the first budget only. With
        fill_new (B1), also set `new` to the true entries absent from pred."""
        step, req = self.step, self.req
        assert step is not None and req is not None
        true, valid, n_true_row, union_true = sets
        dev = pred.device
        nb = len(self.budgets) if rank is not None else 1
        budgets = self.budgets[:nb]
        acc = store.get(key)
        if acc is None:
            acc = store[key] = torch.zeros((6, nb), dtype=torch.float64, device=dev)
        kv = torch.tensor(budgets, device=dev).view(nb, 1, 1)
        width = req.length + 1
        union_pred = torch.full(
            (step.n_groups, width), _NOT_IN_P, dtype=torch.int32, device=dev
        )
        for b in range(0, pred.shape[0], _ROW_BLOCK):
            s = slice(b, b + _ROW_BLOCK)
            p, t = pred[s], true[s]
            p_sorted, order = p.sort(dim=1)
            idx = torch.searchsorted(p_sorted, t).clamp_(max=p.shape[1] - 1)
            found = (p_sorted.gather(1, idx) == t) & valid[s]
            if fill_new:
                new[s] = valid[s] & ~found & step.cons[s].unsqueeze(1)
            if rank is not None:
                found_rank = rank[order.gather(1, idx)]
                in_k = found.unsqueeze(0) & (found_rank.unsqueeze(0) < kv)
            else:
                in_k = found.unsqueeze(0)
            hits_row = in_k.sum(2)
            acc[_HITS] += hits_row.sum(1)
            acc[_RSUM] += (hits_row / n_true_row[s].clamp_min(1)).sum(1)
            acc[_NEWHIT] += (in_k & new[s]).sum((1, 2))
            has = p >= 0
            if rank is None:
                acc[_NPRED] += has.sum()
                src = torch.zeros(p.numel(), dtype=torch.int32, device=dev)
            else:
                acc[_NPRED] += torch.stack([(has & (rank < k)).sum() for k in budgets])
                src = rank.unsqueeze(0).expand_as(p).reshape(-1)
            col = torch.where(has, p, req.length).long()
            flat = step.seg_local[s].unsqueeze(1) * width + col
            union_pred.view(-1).scatter_reduce_(0, flat.view(-1), src, reduce="amin")
        if step.first_cont and key in req.carry:
            union_pred[0] = torch.minimum(
                union_pred[0], self._from_bucket(req.carry[key], nb)
            )
        union_pred[:, req.length] = _NOT_IN_P
        in_u = union_pred.unsqueeze(0) < kv
        end = step.union_end
        acc[_UPRED] += (in_u.sum(2) * end).sum(1)
        acc[_UINTER] += ((in_u & union_true.unsqueeze(0)).sum(2) * end).sum(1)
        if step.last_carry:
            req.carry[key] = self._to_bucket(union_pred[-1], nb)

    # ---- split variants ----

    def _to_bucket(self, m: torch.Tensor, nb: int) -> torch.Tensor:
        """Min-rank mask -> uint8 index of the first budget that holds it
        (nb: none)."""
        out = torch.zeros(m.shape, dtype=torch.uint8, device=m.device)
        for k in self.budgets[:nb]:
            out += (m >= k).to(torch.uint8)
        return out

    def _from_bucket(self, b: torch.Tensor, nb: int) -> torch.Tensor:
        rep = [0, *self.budgets[: nb - 1], _NOT_IN_P]
        return torch.tensor(rep, dtype=torch.int32, device=b.device)[b.long()]

    def _split_acc(self, key: tuple, n: int, nb: int) -> torch.Tensor:
        req = self.req
        assert req is not None
        t = req.split_acc.get(key)
        if t is None:
            t = req.split_acc[key] = torch.zeros(
                (n, nb), dtype=torch.float64, device=self._dev
            )
        return t

    def _rank_pattern_c3(self, world: int) -> torch.Tensor:
        """Budget rank of each C3 column: the layout is [rank][local rank j]
        and entry j of a rank is in P_K if j < ceil(K / N), i.e. j * N < K."""
        t = self._rank_c3.get(world)
        if t is None:
            quota = math.ceil(self.kmax / world)
            col = torch.arange(world * quota, dtype=torch.int32, device=self._dev)
            t = self._rank_c3[world] = (col % quota) * world
        return t

    def _split_true(self, layer: int, true: torch.Tensor) -> None:
        """R1/R2 duplication and the KV-split imbalance of T."""
        step, req = self.step, self.req
        assert step is not None and req is not None
        cfg = req.cfg
        for world in cfg.ns:
            for variant in ("R1", "R2"):
                if variant in cfg.variants:
                    owner = step.owners[(variant, world)]
                    key = (layer, variant, world, "-", "T")
                    self._dup(key, true, None, owner, world)
            if "IMB" in cfg.variants:
                for interval in cfg.intervals:
                    ratio, ok = self._rank_load(true, None, world, interval)
                    lst = req.imb.setdefault((layer, world, interval), [])
                    lst.append(ratio[:, 0][ok[:, 0]])

    def _split_pred(
        self,
        layer: int,
        name: str,
        pred: torch.Tensor,
        c3: dict[tuple[int, int], torch.Tensor],
        sets: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        new: torch.Tensor,
    ) -> None:
        """R1/R2 duplication, C2 per-rank load and C3 counters of one A/S
        predictor (C1 and the C2 ties run in _kv_splits on the logits)."""
        step, req = self.step, self.req
        assert step is not None and req is not None
        cfg = req.cfg
        nb = len(self.budgets)
        for world in cfg.ns:
            for variant in ("R1", "R2"):
                if variant in cfg.variants:
                    owner = step.owners[(variant, world)]
                    key = (layer, variant, world, "-", name)
                    self._dup(key, pred, self._rank_m0, owner, world)
            for interval in cfg.intervals:
                if "C2" in cfg.variants:
                    ratio, ok = self._rank_load(pred, self._rank_m0, world, interval)
                    acc = self._split_acc((layer, "C2", world, interval, name), 3, nb)
                    ratio = ratio * ok
                    acc[_L_SUM] += ratio.sum(0)
                    acc[_L_MAX] = torch.maximum(acc[_L_MAX], ratio.amax(0))
                    acc[_L_ROWS] += ok.sum(0)
                if "C3" in cfg.variants:
                    key = (layer, "C3", world, interval, name)
                    rank = self._rank_pattern_c3(world)
                    self._score(
                        req.split_acc, key, c3[(world, interval)], rank, sets, new
                    )

    def _dup(
        self,
        key: tuple,
        pred: torch.Tensor,
        rank: torch.Tensor | None,
        owner: torch.Tensor,
        world: int,
    ) -> None:
        """Per-segment duplication of the per-rank unions under a split of the
        rows (owner[r] = rank of scored row r)."""
        step, req = self.step, self.req
        assert step is not None and req is not None
        dev = pred.device
        nb = len(self.budgets) if rank is not None else 1
        n_groups, width, length = step.n_groups, req.length + 1, req.length
        m = torch.full(
            (n_groups * world, width), _NOT_IN_P, dtype=torch.int32, device=dev
        )
        for b in range(0, pred.shape[0], _ROW_BLOCK):
            s = slice(b, b + _ROW_BLOCK)
            p = pred[s]
            has = p >= 0
            if rank is None:
                src = torch.zeros(p.numel(), dtype=torch.int32, device=dev)
            else:
                src = rank.unsqueeze(0).expand_as(p).reshape(-1)
            col = torch.where(has, p, length).long()
            group = step.seg_local[s] * world + owner[s]
            flat = group.unsqueeze(1) * width + col
            m.view(-1).scatter_reduce_(0, flat.view(-1), src, reduce="amin")
        m = m.view(n_groups, world, width)
        if step.first_cont and key in req.carry:
            m[0] = torch.minimum(m[0], self._from_bucket(req.carry[key], nb))
        m[:, :, length] = _NOT_IN_P
        u_all = m.amin(1)
        sizes = torch.stack([(m < k).sum(-1) for k in self.budgets[:nb]]).double()
        u = torch.stack([(u_all < k).sum(-1) for k in self.budgets[:nb]]).double()
        sum_r, max_r = sizes.sum(-1), sizes.amax(-1)
        endf = (step.union_end.unsqueeze(0) & (u > 0)).double()
        dup = sum_r / u.clamp_min(1) * endf
        load = max_r / u.clamp_min(1) * endf
        acc = self._split_acc(key, 7, nb)
        acc[_D_SEG] += endf.sum(1)
        acc[_D_U] += (u * endf).sum(1)
        acc[_D_SUM] += (sum_r * endf).sum(1)
        acc[_D_MAX] += (max_r * endf).sum(1)
        acc[_D_DUPR] += dup.sum(1)
        acc[_D_LOADR] += load.sum(1)
        acc[_D_LOADMAX] = torch.maximum(acc[_D_LOADMAX], load.amax(1))
        if step.last_carry:
            req.carry[key] = self._to_bucket(m[-1], nb)

    def _rank_load(
        self,
        pred: torch.Tensor,
        rank: torch.Tensor | None,
        world: int,
        interval: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per row and budget: max_r |P_K on rank r| / (|P_K| / N) under the
        KV split (position p on rank (p // I) % N), and whether |P_K| > 0."""
        nb = len(self.budgets) if rank is not None else 1
        kv = torch.tensor(self.budgets[:nb], device=pred.device)
        if rank is None:
            bucket = torch.zeros(pred.shape[1], dtype=torch.long, device=pred.device)
        else:
            bucket = (rank.unsqueeze(0) >= kv.unsqueeze(1)).sum(0)
        max_r = torch.empty(
            (pred.shape[0], nb), dtype=torch.float64, device=pred.device
        )
        total = torch.empty_like(max_r)
        for b in range(0, pred.shape[0], _ROW_BLOCK):
            s = slice(b, b + _ROW_BLOCK)
            p = pred[s]
            owner = torch.where(p >= 0, (p // interval) % world, world).long()
            owner = torch.where(bucket.unsqueeze(0) >= nb, world, owner)
            idx = owner * nb + bucket.clamp(max=nb - 1).unsqueeze(0)
            cnt = torch.zeros(
                (p.shape[0], (world + 1) * nb), dtype=torch.int32, device=p.device
            )
            cnt.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.int32))
            cnt = cnt.view(-1, world + 1, nb)[:, :world].cumsum(-1)
            max_r[s] = cnt.amax(1).double()
            total[s] = cnt.sum(1).double()
        ok = total > 0
        return max_r * world / total.clamp_min(1), ok

    def _kv_splits(
        self,
        layer: int,
        name: str,
        logits: torch.Tensor,
        vals: torch.Tensor,
        m0_idx: torch.Tensor,
        rows_out: torch.Tensor,
        c3: dict[tuple[int, int], torch.Tensor],
    ) -> None:
        """C1, C2 ties/rounds and the C3 sets of one logits block (masked FP32
        [r, W]; vals and m0_idx are its M0 top-k)."""
        req = self.req
        assert req is not None
        cfg = req.cfg
        if "C2" in cfg.variants:
            self._c2_ties((layer, "C2", "-", "-", name), logits, vals)
        if not cfg.variants & {"C1", "C3"}:
            return
        n_rows, width = logits.shape
        for world in cfg.ns:
            quota = math.ceil(self.kmax / world)
            want = self.kmax if "C1" in cfg.variants else quota
            ranks = torch.arange(world, device=logits.device).view(1, world, 1)
            for interval in cfg.intervals:
                ni = world * interval
                padded = -(-width // ni) * ni
                local = padded // world
                k_loc = min(want, local)
                # Bound the permuted logits and the local top-k (values and
                # int64 indices) of one block.
                sub = max(
                    1,
                    min(
                        n_rows,
                        _SPLIT_BLOCK_BYTES // (4 * padded),
                        _SPLIT_BLOCK_BYTES // (12 * world * k_loc),
                    ),
                )
                for b in range(0, n_rows, sub):
                    x = logits[b : b + sub]
                    if padded != width:
                        x = F.pad(x, (0, padded - width), value=_NEG_INF)
                    x = x.reshape(-1, padded // ni, world, interval)
                    x = x.permute(0, 2, 1, 3).reshape(-1, world, local)
                    lv, li = x.topk(k_loc, dim=-1)
                    del x
                    gpos = ((li // interval) * world + ranks) * interval
                    gpos = (gpos + li % interval).masked_fill_(lv == _NEG_INF, -1)
                    gpos = gpos.to(torch.int32)
                    if "C3" in cfg.variants:
                        part = gpos[:, :, :quota]
                        if part.shape[-1] < quota:
                            part = F.pad(part, (0, quota - part.shape[-1]), value=-1)
                        c3[(world, interval)][rows_out[b : b + sub]] = part.reshape(
                            part.shape[0], world * quota
                        )
                    if "C1" in cfg.variants:
                        cand_v = lv.reshape(lv.shape[0], -1)
                        cand_p = gpos.reshape(gpos.shape[0], -1)
                        mv, mi = cand_v.topk(min(self.kmax, cand_v.shape[1]), dim=1)
                        merged = cand_p.gather(1, mi).masked_fill_(mv == _NEG_INF, -1)
                        if merged.shape[1] < self.kmax:
                            merged = F.pad(
                                merged, (0, self.kmax - merged.shape[1]), value=-1
                            )
                        key = (layer, "C1", world, interval, name)
                        self._c1_compare(key, merged, m0_idx[b : b + sub])

    def _c1_compare(self, key: tuple, merged: torch.Tensor, m0: torch.Tensor) -> None:
        """Count the entries of M0's P_K that the C1 merge's top-K lacks."""
        nb = len(self.budgets)
        acc = self._split_acc(key, 4, nb)
        m_sorted, order = m0.sort(dim=1)
        idx = torch.searchsorted(m_sorted, merged).clamp_(max=m0.shape[1] - 1)
        found = (m_sorted.gather(1, idx) == merged) & (merged >= 0)
        m0_rank = order.gather(1, idx)
        col = torch.arange(merged.shape[1], device=merged.device).unsqueeze(0)
        m0_valid = m0 >= 0
        for j, k in enumerate(self.budgets):
            match = (found & (m0_rank < k) & (col < k)).sum(1)
            valid = m0_valid[:, :k].sum(1)
            miss = valid - match
            acc[_C1_MISS, j] += miss.sum()
            acc[_C1_VALID, j] += valid.sum()
            acc[_C1_ROWS_MISS, j] += (miss > 0).sum()
            acc[_C1_ROWS, j] += merged.shape[0]

    def _c2_ties(self, key: tuple, logits: torch.Tensor, vals: torch.Tensor) -> None:
        """Ties at the global K-th score and the rounds of a 256-bin radix
        select (see the module docstring)."""
        nb = len(self.budgets)
        acc = self._split_acc(key, _C2_HIST + 4, nb)
        n_rows, kk = vals.shape
        for j, k in enumerate(self.budgets):
            if k > kk:
                # No row has K candidates: everything is selected, one round.
                acc[_C2_ROWS, j] += n_rows
                acc[_C2_RSUM, j] += n_rows
                acc[_C2_RMAX, j] = torch.clamp_min(acc[_C2_RMAX, j], 1)
                acc[_C2_HIST, j] += n_rows
                continue
            theta = vals[:, k - 1].contiguous()
            if k < kk:
                nxt = vals[:, k].contiguous()
            else:
                nxt = torch.full_like(theta, _NEG_INF)
            has = theta > _NEG_INF
            count = (logits >= theta.unsqueeze(1)).sum(1)
            extra = torch.where(has, count - k, 0)
            x = _f32_key(theta) ^ _f32_key(nxt)
            run = torch.ones_like(x, dtype=torch.long)
            shared = torch.zeros_like(run)
            for shift in (24, 16, 8, 0):
                run = run * (((x >> shift) & 0xFF) == 0).long()
                shared += run
            rounds = torch.where(
                has & (nxt > _NEG_INF), (1 + shared).clamp_max(4), torch.ones_like(run)
            )
            acc[_C2_EXTRA, j] += extra.sum()
            acc[_C2_TIEROWS, j] += (extra > 0).sum()
            acc[_C2_ROWS, j] += n_rows
            acc[_C2_RSUM, j] += rounds.sum()
            acc[_C2_RMAX, j] = torch.maximum(
                acc[_C2_RMAX, j], rounds.max().to(acc.dtype)
            )
            hist = torch.bincount(rounds - 1, minlength=4)[:4]
            acc[_C2_HIST : _C2_HIST + 4, j] += hist

    # ---- output ----

    def _split_record(self, layer: int, base: list[float]) -> dict[str, Any]:
        req = self.req
        assert req is not None
        out: dict[str, Any] = {}
        for key, acc_t in req.split_acc.items():
            lay, variant, world, interval, name = key
            if lay != layer:
                continue
            acc = acc_t.tolist()
            per_budget = {}
            for j in range(len(acc[0])):
                k = self.budgets[j]
                col = [r[j] for r in acc]
                per_budget[str(k)] = _split_entry(variant, world, k, col, base)
            node = out.setdefault(variant, {}).setdefault(str(world), {})
            node.setdefault(str(interval), {})[name] = per_budget
        for (lay, world, interval), parts in req.imb.items():
            if lay != layer:
                continue
            x = torch.cat(parts).double() if parts else torch.zeros(0)
            entry = {
                "rows": int(x.numel()),
                "mean": float(x.mean()) if x.numel() else None,
                "p95": float(torch.quantile(x, 0.95)) if x.numel() else None,
                "max": float(x.max()) if x.numel() else None,
            }
            node = out.setdefault("IMB", {}).setdefault(str(world), {})
            node.setdefault(str(interval), {})["T"] = {str(self.topk): entry}
        return out

    def _finalize(self, error: str | None) -> None:
        req = self.req
        assert req is not None
        layers_out: dict[str, Any] = {}
        checks: dict[str, list[float]] = {"A0q": [], "A0": []}
        for layer in self.selectors:
            base_t = req.base.get(layer)
            if base_t is None:
                continue
            base = base_t.tolist()
            rows, n_true, n_cons, n_true_cons, n_new, n_seg, u_true = base
            preds: dict[str, Any] = {}
            for (lay, name), acc_t in req.acc.items():
                if lay != layer:
                    continue
                acc = acc_t.tolist()
                preds[name] = {
                    str(self.budgets[j]): _m0_entry(
                        [r[j] for r in acc], rows, n_true, n_new, u_true
                    )
                    for j in range(len(acc[0]))
                }
            for name, vals in checks.items():
                recall = preds.get(name, {}).get(str(self.budgets[0]), {}).get("recall")
                if recall is not None:
                    vals.append(recall)
            layers_out[str(layer)] = {
                "rows": rows,
                "n_true": n_true,
                "cons_rows": n_cons,
                "n_true_cons": n_true_cons,
                "n_new": n_new,
                "new_rate": _div(n_new, n_true_cons),
                "union_segments": n_seg,
                "union_true": u_true,
                "pred": preds,
                "split": self._split_record(layer, base),
            }
        self.req = None
        self.step = None
        cfg = req.cfg
        record = {
            "name": req.name,
            "length": req.length,
            "complete": error is None,
            "error": error,
            "scored": req.n_scored,
            "rows_measured": req.rows_measured,
            "rows_skipped_decode": req.rows_skipped_decode,
            "rows_skipped_dense": req.rows_skipped_dense,
            "segments": int(req.seg_start.size),
            "segments_partial": req.segments_partial,
            "steps": req.steps,
            "probe_seconds": req.probe_seconds,
            "split_seconds": req.split_seconds,
            "wall_seconds": time.perf_counter() - req.t_start,
            "selectors": self.selectors,
            "budgets": list(self.budgets),
            "split_config": {
                "predictors": list(cfg.predictors),
                "variants": [v for v in ALL_SPLITS if v in cfg.variants],
                "n": list(cfg.ns),
                "i": list(cfg.intervals),
            },
            "a0q_recall_min": min(checks["A0q"], default=None),
            "a0_recall_min": min(checks["A0"], default=None),
            "layers": layers_out,
        }
        with open(os.path.join(self.out_dir, RESULT_FILE), "a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(
            "Janus probe: %s done (complete=%s, %d rows, recall min A0q %s A0 %s, "
            "probe %.1fs, split %.1fs)",
            req.name,
            error is None,
            req.rows_measured,
            record["a0q_recall_min"],
            record["a0_recall_min"],
            req.probe_seconds,
            req.split_seconds,
        )
