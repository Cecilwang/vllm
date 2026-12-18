# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experiment only (AIA-4785): the top-k union counts of the HiSparse prefill
statistics."""

import pytest
import torch

from vllm.v1.hisparse.prefill_stats import union_counts, union_mask


@pytest.mark.parametrize("seed", range(8))
def test_hisparse_prefill_union_counts_match_sets(seed):
    """Per request, the union of its tokens' selected positions, its context
    and host-only parts, and its blocks, as Python sets count them."""
    gen = torch.Generator().manual_seed(seed)
    num_reqs, block_size, num_topk = 3, 4, 6
    seq_lens = torch.randint(1, 40, (num_reqs,), generator=gen)
    query_lens = torch.minimum(
        torch.randint(1, 6, (num_reqs,), generator=gen), seq_lens
    )
    row_len = int((seq_lens + block_size - 1).max()) // block_size * block_size
    req_ids = torch.repeat_interleave(torch.arange(num_reqs), query_lens)
    # Positions in each request's sequence, -1 for none.
    topk = (
        torch.rand((req_ids.shape[0], num_topk), generator=gen)
        * seq_lens[req_ids, None]
    ).long()
    topk[torch.rand(topk.shape, generator=gen) < 0.3] = -1
    host_rows = torch.rand((num_reqs, row_len), generator=gen) < 0.4

    mask = union_mask(req_ids.int(), topk.int(), num_reqs, row_len)
    counts = union_counts(mask, seq_lens - query_lens, host_rows, block_size)

    for r in range(num_reqs):
        selected = {int(p) for p in topk[req_ids == r].flatten() if p >= 0}
        context = int(seq_lens[r] - query_lens[r])
        assert counts["union_rows"][r] == len(selected)
        assert counts["union_ctx_rows"][r] == sum(p < context for p in selected)
        assert counts["union_blocks"][r] == len({p // block_size for p in selected})
        assert counts["union_host_rows"][r] == sum(
            bool(host_rows[r, p]) for p in selected
        )
