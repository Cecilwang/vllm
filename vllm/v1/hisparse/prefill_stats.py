# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experiment only (AIA-4785, not for upstream): statistics of HiSparse prefill
staging against a load of the top-k union, one JSONL record per prefill step
and index group, written by TP rank 0 to VLLM_HISPARSE_PREFILL_STATS.

Records synchronize with the device and all-reduce over the TP group: do not
use the timing of a run that writes them.
"""

from __future__ import annotations

import json
from typing import Any

import torch

import vllm.envs as envs
from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group


def union_mask(
    req_ids: torch.Tensor, topk: torch.Tensor, num_reqs: int, row_len: int
) -> torch.Tensor:
    """`[num_reqs, row_len]` int32: 1 where a request's tokens select the row.

    `req_ids` holds each query token's request and `topk` its selected
    positions in the request's KV sequence, -1 for none.
    """
    valid = (topk >= 0) & (topk < row_len)
    flat = torch.where(
        valid,
        req_ids.long()[:, None] * row_len + topk.long(),
        num_reqs * row_len,
    ).view(-1)
    mask = torch.zeros(num_reqs * row_len + 1, dtype=torch.int32, device=topk.device)
    mask.scatter_(0, flat, 1)
    return mask[:-1].view(num_reqs, row_len)


def union_counts(
    mask: torch.Tensor,
    context_lens: torch.Tensor,
    host_rows: torch.Tensor,
    block_size: int,
) -> dict[str, list[int]]:
    """Per request: selected rows, of them in the context (before this step's
    tokens) and host-only, and selected `block_size`-row blocks."""
    num_reqs, row_len = mask.shape
    selected = mask.bool()
    positions = torch.arange(row_len, device=mask.device)
    return {
        "union_rows": selected.sum(1).tolist(),
        "union_ctx_rows": (selected & (positions < context_lens[:, None]))
        .sum(1)
        .tolist(),
        "union_blocks": selected.view(num_reqs, -1, block_size).any(-1).sum(1).tolist(),
        "union_host_rows": (selected & host_rows).sum(1).tolist(),
    }


class _PrefillStats:
    def __init__(self, path: str) -> None:
        self.file = (
            open(path, "a", buffering=1)  # noqa: SIM115
            if get_tensor_model_parallel_rank() == 0
            else None
        )
        self.group_ids: dict[int, int] = {}
        self.metadata: Any = None
        self.step = -1

    def _write(self, record: dict[str, Any]) -> None:
        if self.file is not None:
            self.file.write(json.dumps(record) + "\n")

    def _new_step(self, attn_metadata: Any) -> bool:
        # The metadata is held to compare by identity: one object per step
        # (and per draft or target model).
        if attn_metadata is self.metadata:
            return False
        self.metadata = attn_metadata
        self.step += 1
        return True

    def _group(self, index_group: Any) -> int:
        return self.group_ids.setdefault(id(index_group), len(self.group_ids))

    @staticmethod
    def _batch(attn_metadata: Any) -> dict[str, Any]:
        plan = attn_metadata.prefill.host_staging_plan
        first = plan.first_request
        seq_lens = attn_metadata.seq_lens.long()
        query_start_loc = attn_metadata.query_start_loc.long()
        num_reqs = seq_lens.shape[0] - first
        query_lens = (
            query_start_loc[first + 1 : first + 1 + num_reqs]
            - query_start_loc[first : first + num_reqs]
        )
        return {
            "plan": plan,
            "num_reqs": num_reqs,
            "seq_lens": seq_lens[first:],
            "query_lens": query_lens,
            "num_decodes": first,
        }

    def record_device(self, layer: Any, index_group: Any, attn_metadata: Any) -> None:
        if not self._new_step(attn_metadata):
            return
        batch = self._batch(attn_metadata)
        self._write(
            {
                "step": self.step,
                "kind": "step",
                "path": "device",
                "layer": getattr(layer, "layer_name", None),
                "num_decodes": batch["num_decodes"],
                "num_prefills": batch["num_reqs"],
                "seq_lens": batch["seq_lens"].tolist(),
                "query_lens": batch["query_lens"].tolist(),
            }
        )

    def record_stage(
        self,
        layer: Any,
        index_group: Any,
        attn_metadata: Any,
        req_ids: torch.Tensor,
        topk: torch.Tensor,
    ) -> None:
        batch = self._batch(attn_metadata)
        plan = batch["plan"]
        num_reqs, block_size = batch["num_reqs"], plan.block_size
        used_blocks = (batch["seq_lens"] + block_size - 1) // block_size
        num_cols = int(used_blocks.max()) if num_reqs else 0
        block_table = plan.block_table[:num_reqs, :num_cols].long()
        row_len = num_cols * block_size
        device = block_table.device
        # The staged row of each position, and the positions the plan stages.
        staged_rows = (
            block_table[:, :, None] * block_size
            + torch.arange(block_size, device=device)
        ).view(num_reqs, row_len)
        staged = torch.arange(row_len, device=device) < (
            used_blocks[:, None] * block_size
        )
        # Each device group's misses: the rows staging copies from the host.
        misses = plan.gpu_sources[2] if plan.gpu_sources is not None else plan.miss_mask

        def host_rows(group: int) -> torch.Tensor:
            return misses[group][staged_rows].bool() & staged

        mask = union_mask(req_ids, topk, num_reqs, row_len)
        torch.distributed.all_reduce(
            mask, op=torch.distributed.ReduceOp.MAX, group=get_tp_group().device_group
        )
        if self._new_step(attn_metadata):
            self._write(
                {
                    "step": self.step,
                    "kind": "step",
                    "path": "stage",
                    "layer": getattr(layer, "layer_name", None),
                    "num_decodes": batch["num_decodes"],
                    "num_prefills": num_reqs,
                    "seq_lens": batch["seq_lens"].tolist(),
                    "query_lens": batch["query_lens"].tolist(),
                    "staged_rows": (used_blocks * block_size).tolist(),
                    # [device groups][requests]
                    "staged_host_rows": [
                        host_rows(g).sum(1).tolist() for g in range(misses.shape[0])
                    ],
                    "plan_rows": int((plan.row_ids >= 0).sum()),
                    "plan_host_rows": misses.sum(1).tolist(),
                }
            )
        device_group = (
            index_group.cache(0).runtime.device_group_index
            if plan.gpu_sources is not None
            else 0
        )
        counts = union_counts(
            mask,
            batch["seq_lens"] - batch["query_lens"],
            host_rows(device_group),
            block_size,
        )
        self._write(
            {
                "step": self.step,
                "kind": "group",
                "layer": getattr(layer, "layer_name", None),
                "group": self._group(index_group),
                "num_layers": index_group.num_layers,
                "device_group": device_group,
                **counts,
            }
        )


_stats: _PrefillStats | None = None


def get_prefill_stats() -> _PrefillStats | None:
    global _stats
    if _stats is None and envs.VLLM_HISPARSE_PREFILL_STATS is not None:
        _stats = _PrefillStats(envs.VLLM_HISPARSE_PREFILL_STATS)
    return _stats
