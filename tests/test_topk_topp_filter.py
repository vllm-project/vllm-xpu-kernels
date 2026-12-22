# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401

SAMPLER_TEST_SHAPES = [
    (rows, vocab) for rows in (1, 32, 1024) for vocab in (1024, 2048, 4096)
]
SAMPLER_UNALIGNED_SHAPES = [(4, vocab) for vocab in (33, 50, 513)]
BMG_BENCHMARK_SHAPES = [
    (rows, 131072) for rows in (1, 4, 16, 64, 128, 512, 1024, 2048)
]
MINI_PYTEST_PARAMS = {
    "test_topk_topp_filter_matches_sort_reference": {
        "shape": [(1, 131072), (4, 4099), (1024, 151936)],
    },
}


@pytest.mark.parametrize(
    "shape",
    [
        *SAMPLER_TEST_SHAPES,
        *SAMPLER_UNALIGNED_SHAPES,
        *BMG_BENCHMARK_SHAPES,
        (4, 4099),
        (1024, 151936),
    ],
)
@pytest.mark.parametrize(("k", "p"), [(40, None), (None, 0.9), (40, 0.9)])
def test_topk_topp_filter_matches_sort_reference(shape, k, p):
    logits = torch.randn(shape, generator=torch.Generator().manual_seed(1))
    if shape == (4, 4099):
        logits[1, 120:] = -torch.inf
        logits[2] = -torch.inf
    actual = logits.xpu()
    ks = (
        None
        if k is None
        else torch.full(
            (len(logits),), k, dtype=torch.int32, device=actual.device
        )
    )
    ps = (
        None
        if p is None
        else torch.full(
            (len(logits),), p, dtype=torch.float32, device=actual.device
        )
    )
    torch.ops._xpu_C.topk_topp_filter_(actual, ks, ps)

    for source, filtered in zip(
        logits.split(64), actual.split(64), strict=True
    ):
        sorted_logits, indices = source.sort(descending=True, stable=True)
        actual_sorted = filtered.cpu().gather(1, indices)
        if k is None and p is not None:
            # FP32 reductions can disagree at the top-p boundary.
            counts = actual_sorted.isfinite().sum(dim=-1, keepdim=True)
            nonempty = sorted_logits[:, 0].isfinite()
            torch.testing.assert_close(counts[:, 0] > 0, nonempty)
            kept = torch.arange(shape[1]) < counts
            torch.testing.assert_close(
                actual_sorted,
                sorted_logits.masked_fill(~kept, -torch.inf),
                rtol=0,
                atol=0,
            )
            counts = counts[nonempty]
            cumulative = sorted_logits[nonempty].double().softmax(-1).cumsum(-1)
            mass = cumulative.gather(1, counts - 1)
            previous_mass = cumulative.gather(1, (counts - 2).clamp_min(0))
            tolerance = 5e-7
            assert (mass >= p - tolerance).all()
            assert ((counts == 1) | (previous_mass <= p + tolerance)).all()
        else:
            if k is not None:
                sorted_logits[:, k:] = -torch.inf
            if p is not None:
                remove = sorted_logits.softmax(-1).cumsum(-1) >= p
                sorted_logits[:, 1:].masked_fill_(remove[:, :-1], -torch.inf)
            torch.testing.assert_close(
                actual_sorted, sorted_logits, rtol=0, atol=0
            )


def test_top_p_preserves_selected_radix_prefix():
    # Eight adjacent FP32 values starting at 1.0; the largest four reach 0.4.
    logits = torch.arange(0x3F800000, 0x3F800008, dtype=torch.int32)
    logits = logits.view(torch.float32).reshape(1, -1).xpu()
    expected = logits.clone()
    expected[:, :4] = -torch.inf

    p = torch.tensor([0.4], dtype=torch.float32, device=logits.device)
    torch.ops._xpu_C.topk_topp_filter_(logits, None, p)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("scores", "k", "p", "kept_indices"),
    [
        pytest.param(
            [4.0, 4.0, 4.0, 4.0], 2, None, [0, 1], id="top-k-all-tied"
        ),
        pytest.param(
            [4.0, 4.0, 4.0, 4.0], None, 0.6, [0, 1, 2], id="top-p-all-tied"
        ),
        pytest.param(
            [4.0, 4.0, 4.0, 4.0], 3, 0.6, [0, 1], id="top-k-then-top-p"
        ),
        pytest.param(
            [1.0, 4.0, 4.0, 5.0, 4.0], 2, None, [1, 3], id="ties-at-cutoff"
        ),
    ],
)
def test_topk_topp_filter_breaks_ties_by_token_index(
    scores, k, p, kept_indices
):
    logits = torch.tensor([scores], dtype=torch.float32, device="xpu")
    top_k = (
        None
        if k is None
        else torch.tensor([k], dtype=torch.int32, device="xpu")
    )
    top_p = (
        None
        if p is None
        else torch.tensor([p], dtype=torch.float32, device="xpu")
    )
    torch.ops._xpu_C.topk_topp_filter_(logits, top_k, top_p)
    assert (logits[0] != -torch.inf).nonzero(as_tuple=True)[
        0
    ].tolist() == kept_indices


@pytest.mark.parametrize("shape", [(8, 1024), (32, 2048)])
def test_topk_topp_filter_per_row_params(shape):
    rows, vocab = shape
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn(shape, generator=generator)
    # Mix top-k only, top-p only, both, and rows bypassing both filters.
    top_k = torch.tensor(
        [1, 32, 128, 1024, vocab, vocab, 8, vocab], dtype=torch.int32
    ).repeat(rows // 8)
    top_p = torch.tensor(
        [1.0, 0.1, 0.2, 0.4, 0.8, 1.0, 0.5, 1.0], dtype=torch.float32
    ).repeat(rows // 8)

    sorted_logits, indices = logits.sort(descending=True, stable=True)
    sorted_logits.masked_fill_(
        torch.arange(vocab) >= top_k[:, None], -torch.inf
    )
    cumulative = sorted_logits.double().softmax(-1).cumsum(-1)
    remove = (top_p[:, None] < 1.0) & (cumulative[:, :-1] >= top_p[:, None])
    sorted_logits[:, 1:].masked_fill_(remove, -torch.inf)
    expected = torch.empty_like(logits).scatter_(1, indices, sorted_logits)

    actual, top_k, top_p = logits.xpu(), top_k.xpu(), top_p.xpu()
    order = torch.randperm(rows, generator=generator).xpu()
    permuted = actual[order]
    torch.ops._xpu_C.topk_topp_filter_(actual, top_k, top_p)
    torch.ops._xpu_C.topk_topp_filter_(permuted, top_k[order], top_p[order])
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(permuted, actual[order], rtol=0, atol=0)


@pytest.mark.parametrize("top_k", [40, 100])
def test_topk_topp_filter_recovers_candidates_on_the_same_lane(top_k):
    stride = 4096  # One full tile of 512 threads x 8 logits.
    logits = torch.full((1, 128 * stride), -5.0, device="xpu")
    logits[0, ::stride] = torch.arange(
        128, device=logits.device, dtype=torch.float32
    )
    k = torch.tensor([top_k], dtype=torch.int32, device=logits.device)
    expected = logits.masked_fill(logits < 128 - top_k, -torch.inf)
    torch.ops._xpu_C.topk_topp_filter_(logits, k, None)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
