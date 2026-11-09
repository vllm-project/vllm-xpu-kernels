# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the DSA fused top-k transform ops (port of sglang CUDA):

topk_transform_ragged(scores, seq_lens, out_indices, out_offsets, row_starts)
topk_transform_paged(scores, seq_lens, page_table, out_indices, page_size,
                        out_raw_indices)
topk_transform_sparse(logits, valid_lens, blocks, out_indices, block_size)

The kernels select the top-k of a per-row window and transform the selected
columns on the way out. The output is an unordered index set, and ties at the
threshold value may pick any equal-valued element, so correctness is checked by
comparing the *selected values* (sorted) against a CPU top-k, exactly like the
persistent_topk / top_k_per_row tests.
"""

import pytest
import torch

from tests.register_ops import (topk_transform_paged, topk_transform_ragged,
                                topk_transform_sparse)
from tests.utils import REF_DEVICE

DEVICE = REF_DEVICE
KERNEL_DEVICE = "xpu"


def _check_row_values(values_row, n, selected_row, k):
    """Tie-tolerant per-row check: selected columns are valid, unique, the tail
    is -1, and the selected value multiset equals a CPU top-k.

    The reference top-k/sort run on the HOST: torch.topk / torch.sort on XPU
    can return a wrong (non-permutation) result on some stacks, so both the
    values and the selection must be compared on CPU."""
    values_row = values_row.cpu()
    selected_row = selected_row.cpu()
    count = min(k, n)
    idx = selected_row[:count]
    assert torch.all((idx >= 0) & (idx < n)), "bad index"
    assert idx.unique().numel() == count, "duplicate index"
    assert torch.all(selected_row[count:] == -1), "tail not -1"
    if count == 0:
        return
    got = values_row[:n][idx].sort(descending=True).values
    want = values_row[:n].topk(count).values
    torch.testing.assert_close(got, want, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# ragged
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n,k", [(8192, 512), (4000, 512), (300, 512),
                                 (16384, 2048), (2048, 2048)])
@torch.inference_mode()
def test_ragged_basic(n, k):
    torch.manual_seed(n * 7 + k)
    B, width = 4, n
    scores = torch.rand(B, width, device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    offsets = torch.arange(B, dtype=torch.int32, device=DEVICE) * 100
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    topk_transform_ragged(
        scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), out,
        offsets.to(KERNEL_DEVICE), None)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    off = offsets.cpu().long()
    for b in range(B):
        # undo the additive offset to recover the raw column
        col = sel[b].clone()
        valid = col >= 0
        col[valid] -= off[b]
        _check_row_values(scores[b], n, col, k)


# ---------------------------------------------------------------------------
# paged: three output modes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n,k", [(8192, 512), (16384, 2048), (500, 512)])
@torch.inference_mode()
def test_paged_raw_indices(n, k):
    """page_table=None -> raw selected indices."""
    torch.manual_seed(n + k)
    B = 4
    scores = torch.rand(B, n, device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    topk_transform_paged(
        scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), None, out, 1,
        None)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    for b in range(B):
        _check_row_values(scores[b], n, sel[b], k)


@pytest.mark.parametrize("page_size", [1, 8, 64])
@torch.inference_mode()
def test_paged_page_table(page_size):
    """page_table given -> page-table transform of the selected columns."""
    torch.manual_seed(page_size + 3)
    B, n, k = 4, 8192, 512
    num_pages = (n + page_size - 1) // page_size
    scores = torch.rand(B, n, device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    page_table = torch.stack([
        torch.randperm(num_pages, dtype=torch.int32, device=DEVICE)
        for _ in range(B)
    ])
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    topk_transform_paged(
        scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE),
        page_table.to(KERNEL_DEVICE), out, page_size, None)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    pt = page_table.cpu().long()
    for b in range(B):
        # invert i -> page_table[b, i//ps]*ps + i%ps back to raw column
        inv = torch.full((num_pages * page_size,), -1, dtype=torch.long)
        for p in range(num_pages):
            base = pt[b, p] * page_size
            for off in range(page_size):
                inv[base + off] = p * page_size + off
        col = sel[b].clone()
        valid = col >= 0
        col[valid] = inv[col[valid]]
        _check_row_values(scores[b], n, col, k)


@torch.inference_mode()
def test_paged_dual_output():
    """both outputs -> page index into out, raw index into raw_out."""
    torch.manual_seed(99)
    B, n, k, page_size = 4, 8192, 512, 8
    num_pages = n // page_size
    scores = torch.rand(B, n, device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    page_table = torch.stack([
        torch.randperm(num_pages, dtype=torch.int32, device=DEVICE)
        for _ in range(B)
    ])
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    raw = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    topk_transform_paged(
        scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE),
        page_table.to(KERNEL_DEVICE), out, page_size, raw)
    torch.xpu.synchronize()
    raw_sel = raw.cpu().long()
    out_sel = out.cpu().long()
    pt = page_table.cpu().long()
    for b in range(B):
        _check_row_values(scores[b], n, raw_sel[b], k)
        # out must be the page transform of raw
        valid = raw_sel[b] >= 0
        i = raw_sel[b][valid]
        want = pt[b, i // page_size] * page_size + (i % page_size)
        assert torch.equal(out_sel[b][valid], want)


# ---------------------------------------------------------------------------
# sparse (bf16)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n,k", [(16384, 512), (8192, 512), (400, 512),
                                 (16384, 2048)])
@torch.inference_mode()
def test_sparse_basic(n, k):
    torch.manual_seed(n ^ k)
    B, block_size = 4, 8
    num_blocks = (n + block_size - 1) // block_size
    logits = torch.rand(B, n, device=DEVICE, dtype=torch.bfloat16)
    valid_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    blocks = torch.stack([
        torch.randperm(num_blocks, dtype=torch.int32, device=DEVICE)
        for _ in range(B)
    ])
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    topk_transform_sparse(
        logits.to(KERNEL_DEVICE), valid_lens.to(KERNEL_DEVICE),
        blocks.to(KERNEL_DEVICE), out, block_size)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    blk = blocks.cpu().long()
    vals = logits.float()
    for b in range(B):
        # invert j -> blocks[b, j//8]*8 + j%8
        inv = {}
        for lb in range(num_blocks):
            base = blk[b, lb].item() * block_size
            for off in range(block_size):
                inv[base + off] = lb * block_size + off
        col = sel[b].clone()
        for s in range(k):
            v = col[s].item()
            if v >= 0:
                col[s] = inv[v]
        _check_row_values(vals[b], n, col, k)


# ---------------------------------------------------------------------------
# trivial / edge
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [0, 1, 200, 512])
@torch.inference_mode()
def test_ragged_trivial_short(n):
    B, k = 4, 512
    torch.manual_seed(n + 1)
    scores = torch.rand(B, max(n, 1), device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    offsets = torch.zeros(B, dtype=torch.int32, device=DEVICE)
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    topk_transform_ragged(
        scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), out,
        offsets.to(KERNEL_DEVICE), None)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    for b in range(B):
        count = min(k, n)
        assert torch.equal(sel[b, :count],
                           torch.arange(count, dtype=torch.long))
        assert torch.all(sel[b, count:] == -1)
