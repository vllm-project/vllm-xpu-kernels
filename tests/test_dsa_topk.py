# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for dsa_topk_paged: the direct SYCL port of sglang's CUDA
topk_transform_paged_v2 (register-resident path, seq_len <= 16384).

Reference top-k runs on the HOST (XPU torch.topk can be wrong). Selection is an
unordered index set; ties at the threshold may pick any equal element, so the
*selected values* (sorted) are compared, not the indices.
"""

import math

import pytest
import torch

from tests.register_ops import dsa_topk_paged, dsa_topk_ragged, dsa_topk_sparse
from tests.utils import REF_DEVICE

DEVICE = REF_DEVICE
KERNEL_DEVICE = "xpu"


def _fast_bin_tol(v):
    """Width of the coarse histogram bin around float v: the DSA kernels bin on
    the top 12 bits of the ordered fp16 key, i.e. 16 consecutive fp16 values,
    so 16 fp16 ulps at |v| (subnormal ulp floor 2^-24), plus one ulp of slack
    for the fp32 -> fp16 rounding at the bin edge."""
    a = abs(float(v))
    ulp = 2.0**-24 if a < 2.0**-14 else 2.0 ** (math.floor(math.log2(a)) - 10)
    return 17 * ulp


def _check_row_values(values_row, n, selected_row, k, fast_tie=False):
    """Selected indices are valid, unique, -1 past min(k, n), and their values
    equal a CPU top-k exactly. fast_tie relaxes only the values: under the
    FAST contract (DSA_TOPK_MODE=0) a threshold bin with more than kMaxNumTie
    members keeps an arbitrary subset of them, so the sorted selection may
    differ from the exact top-k only inside the threshold bin -- by at most one
    coarse bin width at the k-th value. Everything above that bin is still
    checked exactly by the sorted comparison."""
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
    if not fast_tie:
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        return
    tol = _fast_bin_tol(want[-1])
    diff = (got - want).abs()
    assert torch.all(diff <= tol), (
        f"FAST tie tolerance exceeded: max |diff| {diff.max().item():.3e} > "
        f"{tol:.3e} (k-th value {want[-1].item():.6g})"
    )
    # Nothing selected may lie below the k-th value's bin.
    assert got[-1] >= want[-1] - tol, "selection reaches below the k-th bin"


# ---------------------------------------------------------------------------
# raw mode (page_table=None)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "n,k",
    [
        (8192, 512),
        (4000, 512),
        (300, 512),
        (16384, 2048),
        (2048, 2048),
        (8192, 2048),
        (16384, 512),
    ],
)
@torch.inference_mode()
def test_paged_raw(n, k):
    torch.manual_seed(n * 7 + k)
    B = 4
    scores = torch.rand(B, n, device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_paged(
        scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), None, out, 1, None
    )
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
    page_table = torch.stack(
        [
            torch.randperm(num_pages, dtype=torch.int32, device=DEVICE)
            for _ in range(B)
        ]
    )
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_paged(
        scores.to(KERNEL_DEVICE),
        seq_lens.to(KERNEL_DEVICE),
        page_table.to(KERNEL_DEVICE),
        out,
        page_size,
        None,
    )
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
    dsa_topk_paged(
        scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), None, out, 1, None
    )
    torch.xpu.synchronize()
    sel = out.cpu().long()
    for b in range(B):
        count = min(k, n)
        assert torch.equal(
            sel[b, :count], torch.arange(count, dtype=torch.long)
        )
        assert torch.all(sel[b, count:] == -1)


# ---------------------------------------------------------------------------
# streaming path (long rows > 16384): raw mode
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "n,k",
    [(16385, 512), (32768, 512), (65536, 2048), (131072, 2048), (100000, 512)],
)
@torch.inference_mode()
def test_paged_streaming(n, k):
    torch.manual_seed(n + k)
    B = 2
    scores = torch.rand(B, n, device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_paged(
        scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), None, out, 1, None
    )
    torch.xpu.synchronize()
    sel = out.cpu().long()
    for b in range(B):
        _check_row_values(scores[b], n, sel[b], k)


# ---------------------------------------------------------------------------
# ragged (prefill): row b selects top-k of scores[b][ks : ks+seq_len],
# emits selected_pos + out_offset
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "n,k", [(8192, 512), (16384, 2048), (4000, 512), (32768, 512), (300, 512)]
)
@torch.inference_mode()
def test_ragged(n, k):
    torch.manual_seed(n * 3 + k)
    B, width = 4, n
    scores = torch.rand(B, width, device=DEVICE, dtype=torch.float32)
    seq_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    offsets = torch.arange(B, dtype=torch.int32, device=DEVICE) * 100
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_ragged(
        scores.to(KERNEL_DEVICE),
        seq_lens.to(KERNEL_DEVICE),
        out,
        offsets.to(KERNEL_DEVICE),
        None,
    )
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
    dsa_topk_ragged(
        scores.to(KERNEL_DEVICE),
        seq_lens.to(KERNEL_DEVICE),
        out,
        offsets.to(KERNEL_DEVICE),
        row_starts.to(KERNEL_DEVICE),
    )
    torch.xpu.synchronize()
    sel = out.cpu().long()
    rs = row_starts.cpu().long()
    for b in range(B):
        window = scores[b][rs[b] : rs[b] + n]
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
    dsa_topk_paged(
        scores.to(KERNEL_DEVICE), seq_lens.to(KERNEL_DEVICE), None, out, 1, None
    )
    torch.xpu.synchronize()
    sel = out.cpu().long()
    for b in range(B):
        _check_row_values(scores[b], n, sel[b], k)


# ---------------------------------------------------------------------------
# sparse (cand): bf16 logits + block transform
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "n,k", [(16384, 512), (8192, 512), (400, 512), (16384, 2048), (4000, 512)]
)
@torch.inference_mode()
def test_sparse(n, k):
    torch.manual_seed(n ^ (k * 3))
    B, block_size = 4, 8
    num_blocks = (n + block_size - 1) // block_size
    logits = torch.rand(B, n, device=DEVICE, dtype=torch.bfloat16)
    valid_lens = torch.full((B,), n, dtype=torch.int32, device=DEVICE)
    blocks = torch.stack(
        [
            torch.randperm(num_blocks, dtype=torch.int32, device=DEVICE)
            for _ in range(B)
        ]
    )
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_sparse(
        logits.to(KERNEL_DEVICE),
        valid_lens.to(KERNEL_DEVICE),
        blocks.to(KERNEL_DEVICE),
        out,
        block_size,
    )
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


def _sparse_columns(logits, valid_lens, k, block_size=8):
    """Run dsa_topk_sparse with a random block table; return the selected
    logical columns (-1 kept) per row, on the host."""
    B, width = logits.shape
    num_blocks = (width + block_size - 1) // block_size
    blocks = torch.stack(
        [torch.randperm(num_blocks, dtype=torch.int32) for _ in range(B)]
    )
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_sparse(
        logits,
        valid_lens.to(KERNEL_DEVICE),
        blocks.to(KERNEL_DEVICE),
        out,
        block_size,
    )
    torch.xpu.synchronize()
    sel = out.cpu().long()
    # slot = blocks[b, col // bs] * bs + col % bs  ->  col
    inv = torch.empty(B, num_blocks, dtype=torch.long)
    inv.scatter_(1, blocks.long(), torch.arange(num_blocks).expand(B, -1))
    # Keep negative outputs as they are (-1 padding, or -777 / garbage that
    # _check_row_values must reject); map only nonnegative slots.
    m = sel >= 0
    col = sel.clone()
    col[m] = (inv.gather(1, (sel.clamp(min=0) // block_size))[m] * block_size
              + sel[m] % block_size)
    return col


def _sparse_case_logits(fill, B, width):
    if fill == "randn":  # mixed signs
        return torch.randn(B, width).to(torch.bfloat16)
    if fill == "ties":  # few distinct values: big tie at the k-th value
        return (torch.randint(-4, 5, (B, width)).float() * 0.25).to(
            torch.bfloat16)
    if fill == "signed_zeros":  # -0 / +0 / small values around the pivot
        x = torch.randint(-1, 2, (B, width)).float() * 1e-3
        x[torch.rand(B, width) < 0.5] = 0.0
        x[torch.rand(B, width) < 0.25] = -0.0
        return x.to(torch.bfloat16)
    if fill == "bin0":  # k-th value in key bin 0: -inf / huge negatives,
        # one 0 per 32-element work-item slice so 0 is each sub-group's mode
        x = torch.full((B, width), float("-inf"))
        x[:, 1::4] = -3.0e38
        x[:, ::32] = 0.0
        return x.to(torch.bfloat16)
    if fill == "wide_range":  # many exponents, both signs
        e = torch.randint(-60, 60, (B, width)).float()
        s = torch.where(torch.rand(B, width) < 0.5, -1.0, 1.0)
        return (s * torch.exp2(e) * (1 + torch.rand(B, width))).to(
            torch.bfloat16)
    raise ValueError(fill)


@pytest.mark.parametrize(
    "fill", ["randn", "ties", "signed_zeros", "wide_range", "bin0"])
@pytest.mark.parametrize("k", [512, 2048])
@torch.inference_mode()
def test_sparse_bf16_rows(fill, k):
    """bf16-native cand kernel: value distributions that stress the ordered
    keys (signs, -0/+0, ties, wide exponent range) and per-row lengths that
    stress the padding (partial last vector, short rows, n <= k, full)."""
    fills = ["randn", "ties", "signed_zeros", "wide_range", "bin0"]
    torch.manual_seed(100 * fills.index(fill) + k)
    width = 16384
    lens = [16384, 16383, 9001, 3001, k + 1, k, k // 2, 0]
    B = len(lens)
    logits = _sparse_case_logits(fill, B, width)
    valid_lens = torch.tensor(lens, dtype=torch.int32)
    col = _sparse_columns(logits.to(KERNEL_DEVICE), valid_lens, k)
    vals = logits.float()
    for b in range(B):
        _check_row_values(vals[b], lens[b], col[b], k)


@torch.inference_mode()
def test_sparse_unaligned_fallback():
    """A row base that is not 16 B aligned takes the fp32 register path."""
    torch.manual_seed(7)
    B, width, k = 3, 8193, 512
    base = torch.randn(B, width + 1).to(torch.bfloat16).to(KERNEL_DEVICE)
    logits = base[:, 1:]  # 2 B offset, stride 8194 (not a multiple of 8)
    lens = torch.tensor([8193, 5000, 600], dtype=torch.int32)
    col = _sparse_columns(logits, lens, k)
    vals = logits.float().cpu()
    for b in range(B):
        _check_row_values(vals[b], int(lens[b]), col[b], k)


@torch.inference_mode()
def test_sparse_rejects_strided_columns():
    B, width, k = 2, 4096, 512
    storage = torch.randn(B, width * 2).to(torch.bfloat16).to(KERNEL_DEVICE)
    logits = storage[:, ::2]
    lens = torch.full((B, ), width, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="unit column stride"):
        _sparse_columns(logits, lens, k)


# ---------------------------------------------------------------------------
# ragged medium / long rows (4096 < width <= 65536): sampled-capture paths
# plus the exact fallback for rows they give up on. Mixed row lengths (short /
# unsampled / full), non-zero row_starts and out_offsets, and distributions
# that defeat the sampled plan (ties, clustered, hidden spikes, all equal).
# ---------------------------------------------------------------------------
def _ragged_case_scores(fill, B, width):
    g = torch.Generator(device="cpu").manual_seed(1234 + width)
    if fill == "uniform":
        s = torch.rand(B, width, generator=g)
    elif fill == "randn":
        s = torch.randn(B, width, generator=g)
    elif fill == "grid":  # many exact ties
        s = torch.randn(B, width, generator=g).mul_(2.0).round_().div_(2.0)
    elif fill == "two_values":
        s = (torch.rand(B, width, generator=g) < 0.05).float()
    elif fill == "equal":
        s = torch.full((B, width), 0.25)
    elif fill == "clustered":  # top-k crowded into one fp16 key
        s = 1.0 + torch.rand(B, width, generator=g) * 1e-4
    elif fill == "spike_hidden":  # spikes the planner's sample misses
        s = torch.rand(B, width, generator=g)
        s[:, 300 : 300 + 2048 : 3] += 10.0
    else:
        raise ValueError(fill)
    return s.to(DEVICE)


# 4097..16384: medium capture (topk <= 1024); 16385..65536: long segmented
# capture (topk <= 512; topk 1024 there keeps the streaming path).
@pytest.mark.parametrize(
    "width", [4097, 8192, 10240, 16384, 16385, 40960, 65536]
)
# "clustered": every value of the row lands in one fp16 key, the capture gives
# the row up, and the exact DSA path -- built FAST only (DSA_TOPK_MODE=0) --
# keeps an arbitrary kMaxNumTie (2048) subset of an over-full threshold bin
# (the sglang FAST contract; same with DSA_TOPK_NO_CAPTURE=1). Checked with the
# FAST tie tolerance; every other distribution must be exact.
@pytest.mark.parametrize(
    "fill",
    [
        "uniform",
        "randn",
        "grid",
        "two_values",
        "equal",
        "clustered",
        "spike_hidden",
    ],
)
@pytest.mark.parametrize("k", [512, 1024])
@torch.inference_mode()
def test_ragged_capture(width, fill, k):
    B = 8
    scores = _ragged_case_scores(fill, B, width)
    # lengths: trivial, too short to sample, mid, full; starts inside the row
    lens = [
        min(width, x)
        for x in (
            k // 2,
            300,
            width // 2 + 7,
            width - 5,
            width,
            width,
            2000,
            width - 1,
        )
    ]
    starts = [0, 3, 1, 5, 0, 0, 17, 1]
    lens = [min(n, width - st) for n, st in zip(lens, starts)]
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=DEVICE)
    row_starts = torch.tensor(starts, dtype=torch.int32, device=DEVICE)
    offsets = torch.arange(B, dtype=torch.int32, device=DEVICE) * 1000
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_ragged(
        scores.to(KERNEL_DEVICE).clone(),
        seq_lens.to(KERNEL_DEVICE),
        out,
        offsets.to(KERNEL_DEVICE),
        row_starts.to(KERNEL_DEVICE),
    )
    torch.xpu.synchronize()
    sel = out.cpu().long()
    off = offsets.cpu().long()
    sc = scores.cpu()
    for b in range(B):
        col = sel[b].clone()
        valid = col >= 0
        col[valid] -= off[b]
        window = sc[b][starts[b] : starts[b] + lens[b]]
        _check_row_values(
            window, lens[b], col, k, fast_tie=(fill == "clustered")
        )


# ---------------------------------------------------------------------------
# paged long rows (16384 < width <= 131072), raw and page-table mode, mixed
# row lengths, distributions with many ties / one fp16 key / all equal. With
# B = 6 on 32 Xe cores: widths > 65536 take the cooperative path (5 WGs a
# row), the others the decode streaming kernel (histogram copies, staggered
# row starts).
# ---------------------------------------------------------------------------
def _invert_page_table(sel_row, pt_row, page_size, num_pages):
    inv = torch.full((num_pages * page_size,), -1, dtype=torch.long)
    base = pt_row.long() * page_size
    for off in range(page_size):
        inv[base + off] = torch.arange(num_pages) * page_size + off
    col = sel_row.clone()
    valid = col >= 0
    col[valid] = inv[col[valid]]
    return col


@pytest.mark.parametrize("width", [16385, 40960, 65536, 100000, 131072])
@pytest.mark.parametrize(
    "fill",
    [
        "uniform",
        "randn",
        "grid",
        "two_values",
        "equal",
        "clustered",
        "spike_hidden",
    ],
)
@pytest.mark.parametrize("k", [512, 1024])
@pytest.mark.parametrize("page_size", [0, 64])
@torch.inference_mode()
def test_paged_long(width, fill, k, page_size):
    B = 6
    scores = _ragged_case_scores(fill, B, width)
    lens = [k // 2, 300, width // 2 + 7, width - 5, width, width - 1]
    lens = [min(width, n) for n in lens]
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=DEVICE)
    pt = None
    num_pages = 0
    if page_size:
        num_pages = (width + page_size - 1) // page_size
        g = torch.Generator(device="cpu").manual_seed(width + k)
        pt = torch.stack(
            [torch.randperm(num_pages, generator=g, dtype=torch.int32)
             for _ in range(B)]
        )
    out = torch.full((B, k), -777, dtype=torch.int32, device=KERNEL_DEVICE)
    dsa_topk_paged(
        scores.to(KERNEL_DEVICE),
        seq_lens.to(KERNEL_DEVICE),
        pt.to(KERNEL_DEVICE) if pt is not None else None,
        out,
        max(page_size, 1),
        None,
    )
    torch.xpu.synchronize()
    sel = out.cpu().long()
    sc = scores.cpu()
    for b in range(B):
        col = sel[b]
        if page_size:
            col = _invert_page_table(col, pt[b], page_size, num_pages)
        _check_row_values(
            sc[b], lens[b], col, k, fast_tie=(fill == "clustered")
        )
