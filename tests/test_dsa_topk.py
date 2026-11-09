# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for dsa_topk_paged: the direct SYCL port of sglang's CUDA
topk_transform_paged_v2 (register-resident path, seq_len <= 16384).

Reference top-k runs on the HOST (XPU torch.topk can be wrong). Selection is an
unordered index set; ties at the threshold may pick any equal element, so the
*selected values* (sorted) are compared, not the indices.
"""

import pytest
import torch

from tests.register_ops import dsa_topk_paged, dsa_topk_ragged, dsa_topk_sparse
from tests.utils import REF_DEVICE

DEVICE = REF_DEVICE
KERNEL_DEVICE = "xpu"


def _check_row_values(values_row, n, selected_row, k):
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
# raw mode (page_table=None)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n,k", [(8192, 512), (4000, 512), (300, 512),
                                 (16384, 2048), (2048, 2048), (8192, 2048),
                                 (16384, 512)])
@torch.inference_mode()
def test_paged_raw(n, k):
    torch.manual_seed(n * 7 + k)
    B = 4
    scores = torch.rand(B, n, device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_paged(scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), None,
                   out, 1, None)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    for b in range(B):
        _check_row_values(scores[b], n, sel[b], k)


# ---------------------------------------------------------------------------
# page-table mode
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("page_size", [1, 8, 64])
@pytest.mark.parametrize("n,k", [(8192, 512), (16384, 2048)])
@torch.inference_mode()
def test_paged_page_table(page_size, n, k):
    torch.manual_seed(page_size * 100 + n + k)
    B = 4
    num_pages = (n + page_size - 1) // page_size
    scores = torch.rand(B, n, device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    page_table = torch.stack([
        torch.randperm(num_pages, dtype=torch.int32, device=DEVICE)
        for _ in range(B)
    ])
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_paged(scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE),
                   page_table.to(KERNEL_DEVICE), out, page_size, None)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    pt = page_table.cpu().long()
    for b in range(B):
        # invert i -> page_table[b, i//ps]*ps + i%ps back to the raw column
        inv = torch.full((num_pages * page_size,), -1, dtype=torch.long)
        for p in range(num_pages):
            base = pt[b, p] * page_size
            for off in range(page_size):
                inv[base + off] = p * page_size + off
        col = sel[b].clone()
        valid = col >= 0
        col[valid] = inv[col[valid]]
        _check_row_values(scores[b], n, col, k)


# ---------------------------------------------------------------------------
# trivial (n <= k)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [0, 1, 200, 512])
@torch.inference_mode()
def test_paged_trivial(n):
    B, k = 4, 512
    torch.manual_seed(n + 1)
    scores = torch.rand(B, max(n, 1), device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_paged(scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), None,
                   out, 1, None)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    for b in range(B):
        count = min(k, n)
        assert torch.equal(sel[b, :count],
                           torch.arange(count, dtype=torch.long))
        assert torch.all(sel[b, count:] == -1)


# ---------------------------------------------------------------------------
# streaming path (long rows > 16384): raw mode
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n,k", [(16385, 512), (32768, 512), (65536, 2048),
                                 (131072, 2048), (100000, 512)])
@torch.inference_mode()
def test_paged_streaming(n, k):
    torch.manual_seed(n + k)
    B = 2
    scores = torch.rand(B, n, device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_paged(scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), None,
                   out, 1, None)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    for b in range(B):
        _check_row_values(scores[b], n, sel[b], k)


# ---------------------------------------------------------------------------
# ragged (prefill): row b selects top-k of scores[b][ks : ks+seq_len],
# emits selected_pos + out_offset
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n,k", [(8192, 512), (16384, 2048), (4000, 512),
                                 (32768, 512), (300, 512)])
@torch.inference_mode()
def test_ragged(n, k):
    torch.manual_seed(n * 3 + k)
    B, width = 4, n
    scores = torch.rand(B, width, device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    offsets = (torch.arange(B, dtype=torch.int32, device=DEVICE) * 100)
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_ragged(scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), out,
                    offsets.to(KERNEL_DEVICE), None)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    off = offsets.cpu().long()
    for b in range(B):
        col = sel[b].clone()
        valid = col >= 0
        col[valid] -= off[b]
        _check_row_values(scores[b], n, col, k)


@torch.inference_mode()
def test_ragged_row_starts():
    """row_starts != 0: window is scores[b][ks : ks+seq_len]."""
    torch.manual_seed(555)
    B, k = 4, 512
    n = 6000
    width = 16384
    scores = torch.rand(B, width, device=DEVICE, dtype=torch.float32)
    row_starts = torch.full((B,), 4000, dtype=torch.int32, device=DEVICE)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    offsets = torch.zeros(B, dtype=torch.int32, device=DEVICE)
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_ragged(scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), out,
                    offsets.to(KERNEL_DEVICE), row_starts.to(KERNEL_DEVICE))
    torch.xpu.synchronize()
    sel = out.cpu().long()
    rs = row_starts.cpu().long()
    for b in range(B):
        window = scores[b][rs[b]:rs[b] + n]
        _check_row_values(window, n, sel[b], k)

@pytest.mark.parametrize("n,k", [(8192, 512), (16384, 2048)])
@pytest.mark.parametrize("fill", ["grid", "two_values", "zeros"])
@torch.inference_mode()
def test_paged_ties(n, k, fill):
    torch.manual_seed(97 + n + k)
    B = 4
    if fill == "grid":
        scores = torch.randn(B, n, device=DEVICE).mul_(2.0).round_().div_(2.0)
    elif fill == "two_values":
        scores = (torch.rand(B, n, device=DEVICE) < 0.05).float()
    else:
        keep = torch.rand(B, n, device=DEVICE) < 0.02
        scores = torch.rand(B, n, device=DEVICE) * keep.float()
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_paged(scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), None,
                   out, 1, None)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    for b in range(B):
        _check_row_values(scores[b], n, sel[b], k)


# ---------------------------------------------------------------------------
# sparse (cand): bf16 logits + block transform
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n,k", [(16384, 512), (8192, 512), (400, 512),
                                 (16384, 2048), (4000, 512)])
@torch.inference_mode()
def test_sparse(n, k):
    torch.manual_seed(n ^ (k * 3))
    B, block_size = 4, 8
    num_blocks = (n + block_size - 1) // block_size
    logits = torch.rand(B, n, device=DEVICE, dtype=torch.bfloat16)
    valid_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    blocks = torch.stack([
        torch.randperm(num_blocks, dtype=torch.int32, device=DEVICE)
        for _ in range(B)
    ])
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_sparse(logits.to(KERNEL_DEVICE), valid_lens.to(KERNEL_DEVICE),
                    blocks.to(KERNEL_DEVICE), out, block_size)
    torch.xpu.synchronize()
    sel = out.cpu().long()
    blk = blocks.cpu().long()
    vals = logits.float().cpu()
    for b in range(B):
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
