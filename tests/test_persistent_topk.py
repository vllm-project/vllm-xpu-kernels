# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the ``_C::persistent_topk`` op.

``persistent_topk`` is a SYCL port of NV's persistent_topk with the **same op
signature**:

    persistent_topk(logits, lengths, output, workspace, k, max_seq_len)

The per-row window is NV's ``n = min(lengths[row], stride0)`` clamped to
``max_seq_len`` (no MTP/next_n staggering). The row length ``n`` selects the
kernel path:

    n <= k               trivial identity fill
    k < n <= 8192        2048-bin (11-bit FP16) decode path
    8192 < n <= 32768    4096-bin (12-bit FP16) FilteredTopK path (k <= 2048)
    n > 32768            256-bin (8-bit FP16) medium radix path, or the
                         cooperative multi-WG path when rows are few

``workspace`` is an int32 scratch buffer for the cooperative path's per-group
barrier/output state. ``k`` must be 512, 1024, or 2048 (matching NV).

The reference top-k is computed on the CPU: torch.topk / torch.sort on some
XPU stacks return a wrong (non-permutation) result, so the golden must stay on
the host. The kernel output is an unordered index set and ties at the
threshold may pick any equal-valued element, so correctness is checked by
comparing the *selected values* (sorted), not the indices.
"""

import pytest
import torch

from tests.register_ops import persistent_topk
from tests.utils import REF_DEVICE

DEVICE = REF_DEVICE
KERNEL_DEVICE = "xpu"

# Cooperative path needs numGroups * kStateInts int32; numGroups <= XeCores.
# kStateInts = 2 + 3*256 = 770. A generous fixed buffer covers any device.
_WORKSPACE_INTS = 256 * 770


def _workspace():
    return torch.zeros(_WORKSPACE_INTS, dtype=torch.int32, device=KERNEL_DEVICE)


def _assert_selected_values_match(logits, lengths, output, k, width):
    """Compare the kernel's selected values against a CPU top-k, tie tolerant.

    Per-row window is NV's n = min(lengths[row], width). Stays entirely on the
    host: a per-row loop with torch.topk on XPU has hit device-loss on some
    stacks, and the reference must run on CPU anyway.
    """
    values = logits.cpu()
    selected = output.cpu().long()
    lens = lengths.cpu()
    num_rows = values.shape[0]
    for row in range(num_rows):
        n = int(lens[row])
        if n > width:
            n = width
        if n < 0:
            n = 0
        count = min(k, n)
        idx = selected[row, :count]
        # Valid indices, no duplicates, and the padding tail is -1.
        assert torch.all((idx >= 0) & (idx < n)), f"row {row}: bad index"
        assert idx.unique().numel() == count, f"row {row}: duplicate index"
        assert torch.all(selected[row, count:] == -1), f"row {row}: tail"
        if count == 0:
            continue
        got = values[row, :n][idx].sort(descending=True).values
        want = values[row, :n].topk(count).values
        torch.testing.assert_close(got, want, rtol=0, atol=0,
                                   msg=f"row {row}: value mismatch")


def _run(logits, lengths, k):
    num_rows = logits.shape[0]
    width = logits.shape[1]
    xpu_logits = logits.to(KERNEL_DEVICE)
    output = torch.full((num_rows, k), -777, dtype=torch.int32,
                        device=KERNEL_DEVICE)
    persistent_topk(
        xpu_logits,
        lengths.to(KERNEL_DEVICE),
        output,
        _workspace(),
        k,
        width,
    )
    torch.xpu.synchronize()
    _assert_selected_values_match(logits, lengths, output, k, width)


# (width, n, k): width is the row stride; n is the clamped row length that
# selects the kernel path; the cases bracket every dispatch boundary.
PATH_CASES = [
    # decode 2048-bin path: k < n <= 8192
    (8192, 4097, 512),
    (8192, 6000, 512),
    (8192, 8192, 1024),
    (8192, 8192, 2048),
    # filtered 4096-bin path: 8192 < n <= 32768, k <= 2048
    (32768, 8193, 1024),
    (32768, 16384, 2048),
    (32768, 32768, 512),
    (32768, 32768, 2048),
    # medium 256-bin path: n > 32768
    (65536, 32769, 2048),
    (65536, 50000, 2048),
    (131072, 102400, 2048),
]


@pytest.mark.parametrize("width,n,k", PATH_CASES)
@pytest.mark.parametrize("dist", ["random", "clustered"])
@torch.inference_mode()
def test_persistent_topk_paths(width, n, k, dist):
    """Every dispatch path on continuous and lightly-clustered logits."""
    torch.manual_seed(n * 131 + k + (0 if dist == "random" else 1))
    num_rows = 4
    logits = torch.randn(num_rows, width, device=DEVICE)
    if dist == "clustered":
        # Spread the values over many fp16 bins while preserving the top-k set
        # (a monotone map keeps the order). This exercises the coarse->fine
        # radix path without crowding a single coarse bin past the candidate
        # buffer: that pathological case (one bin holding >>k near-equal
        # values) is outside these single-pass histogram paths' design
        # assumption and is covered by the tie tests instead.
        logits = logits.mul(0.3).exp()
    lengths = torch.full((num_rows, ), n, dtype=torch.int32, device=DEVICE)
    _run(logits, lengths, k)


TIE_CASES = [
    (8192, 6000, 2048),       # decode path, tie at threshold
    (32768, 20000, 2048),     # filtered path, tie at threshold
    (131072, 102400, 2048),   # medium path, the repro's worst-case shape
]


@pytest.mark.parametrize("width,n,k", TIE_CASES)
@pytest.mark.parametrize("fill", ["grid", "two_values", "zeros"])
@torch.inference_mode()
def test_persistent_topk_tie_at_threshold(width, n, k, fill):
    """The value-sensitive worst case: a large group of equal values competes
    for the last output slots. Any valid tie-break is accepted, so the check
    only requires the selected value multiset to match a CPU top-k."""
    torch.manual_seed(97 + n + k)
    num_rows = 4
    logits = torch.randn(num_rows, width, device=DEVICE)
    if fill == "grid":
        # Round to a coarse grid: ~thousands of exact ties at the threshold.
        logits.mul_(2.0).round_().div_(2.0)
    elif fill == "two_values":
        logits = (torch.rand(num_rows, width, device=DEVICE) < 0.05).float()
    else:  # zeros: most values exactly 0.0, the rest uniform in (0, 1)
        keep = torch.rand(num_rows, width, device=DEVICE) < 0.02
        logits = logits.uniform_(0.0, 1.0) * keep.float()
    lengths = torch.full((num_rows, ), n, dtype=torch.int32, device=DEVICE)
    _run(logits, lengths, k)


@torch.inference_mode()
def test_persistent_topk_all_equal():
    """Every logit identical: the entire row is one tie group."""
    torch.manual_seed(5)
    width, n, k = 32768, 20000, 2048
    num_rows = 4
    logits = torch.full((num_rows, width), 0.5, device=DEVICE)
    lengths = torch.full((num_rows, ), n, dtype=torch.int32, device=DEVICE)
    _run(logits, lengths, k)


@pytest.mark.parametrize("n", [0, 1, 500, 2048])
@torch.inference_mode()
def test_persistent_topk_trivial_short_rows(n):
    """n <= k: the whole window is the answer, padded with -1."""
    torch.manual_seed(11)
    width, k = 8192, 2048
    num_rows = 4
    logits = torch.randn(num_rows, width, device=DEVICE)
    lengths = torch.full((num_rows, ), n, dtype=torch.int32, device=DEVICE)
    _run(logits, lengths, k)


@torch.inference_mode()
def test_persistent_topk_ragged_lengths():
    """Per-row lengths differ (NV's ragged contract): each row is clamped to
    its own min(lengths[row], width) and dispatched independently."""
    torch.manual_seed(23)
    width, k = 131072, 2048
    lengths = torch.tensor([6000, 20000, 50000, 102400],
                           dtype=torch.int32, device=DEVICE)
    num_rows = lengths.numel()
    logits = torch.randn(num_rows, width, device=DEVICE)
    _run(logits, lengths, k)


@pytest.mark.parametrize("width,n,k", [
    (8192, 6000, 512),
    (32768, 20000, 2048),
    (65536, 50000, 2048),
])
@torch.inference_mode()
def test_persistent_topk_strided_rows(width, n, k):
    """A non-unit inner stride exercises the predicated scalar load path."""
    torch.manual_seed(41)
    num_rows, stride = 4, 2
    storage = torch.randn(num_rows, width * stride + 7, device=DEVICE)
    logits = storage[:, :width * stride:stride]
    assert logits.stride(1) == stride
    xpu_logits = storage.to(KERNEL_DEVICE)[:, :width * stride:stride]
    output = torch.full((num_rows, k), -777, dtype=torch.int32,
                        device=KERNEL_DEVICE)
    lengths = torch.full((num_rows, ), n, dtype=torch.int32, device=DEVICE)
    persistent_topk(xpu_logits, lengths.to(KERNEL_DEVICE), output,
                    _workspace(), k, width)
    torch.xpu.synchronize()
    _assert_selected_values_match(logits, lengths, output, k, width)


@torch.inference_mode()
def test_persistent_topk_wide_row_few_rows():
    """A row too wide for the cooperative path's co-resident WGs takes the
    single-WG path instead of an oversized cooperative launch."""
    torch.manual_seed(53)
    width, k = 1048576, 2048
    logits = torch.randn(1, width, device=DEVICE)
    lengths = torch.full((1, ), width, dtype=torch.int32, device=DEVICE)
    _run(logits, lengths, k)


@pytest.mark.parametrize("bad_k", [256, 768, 1536, 4096])
@torch.inference_mode()
def test_persistent_topk_rejects_invalid_k(bad_k):
    """NV only supports k in {512, 1024, 2048}; others must raise."""
    width = 8192
    num_rows = 2
    logits = torch.randn(num_rows, width, device=KERNEL_DEVICE)
    output = torch.full((num_rows, bad_k), -1, dtype=torch.int32,
                        device=KERNEL_DEVICE)
    lengths = torch.full((num_rows, ), 6000, dtype=torch.int32,
                         device=KERNEL_DEVICE)
    with pytest.raises((RuntimeError, ValueError)):
        persistent_topk(logits, lengths, output, _workspace(), bad_k, width)
        torch.xpu.synchronize()
