# SPDX-License-Identifier: Apache-2.0
from statistics import median

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401

DEVICE = "xpu"
SHAPES = [
    *((rows, vocab) for rows in (1, 32, 1024) for vocab in (1024, 2048, 4096)),
    *((4, vocab) for vocab in (33, 50, 257, 511, 512, 513)),
    *((rows, 131072) for rows in (1, 4, 16, 64, 128, 512, 1024, 2048)),
    (4, 4099),
    (1024, 151936),
]
MINI_PYTEST_PARAMS = {
    "test_topk_topp_filter_matches_sort_reference": {
        "shape": [(1, 131072), (4, 4099), (1024, 151936)],
    },
}


def _filter_uniform(
    logits: torch.Tensor, k: int | None, p: float | None
) -> None:
    size, device = (logits.size(0),), logits.device
    top_k = top_p = None
    if k is not None:
        top_k = torch.full(size, k, dtype=torch.int32, device=device)
    if p is not None:
        top_p = torch.full(size, p, dtype=torch.float32, device=device)
    torch.ops._xpu_C.topk_topp_filter_(logits, top_k, top_p)


def _assert_top_p_cutoff(
    xpu_sorted: torch.Tensor, ref_sorted: torch.Tensor, p: float
) -> None:
    counts = xpu_sorted.isfinite().sum(dim=-1, keepdim=True)
    nonempty = ref_sorted[:, 0].isfinite()
    torch.testing.assert_close(counts[:, 0] > 0, nonempty)

    remove = torch.arange(ref_sorted.size(1)) >= counts
    counts = counts[nonempty]
    cumulative = ref_sorted[nonempty].double().softmax(-1).cumsum(-1)
    cutoff_mass = cumulative.gather(1, counts - 1)
    prev_mass = cumulative.gather(1, (counts - 2).clamp_min(0))
    # The last kept token must cross p, allowing for FP32 rounding.
    tolerance = 5e-7
    assert (cutoff_mass >= p - tolerance).all(), "Insufficient top-p mass"
    assert ((counts == 1) | (prev_mass <= p + tolerance)).all(), "Extra tokens"
    ref_sorted.masked_fill_(remove, -torch.inf)
    torch.testing.assert_close(xpu_sorted, ref_sorted, rtol=0, atol=0)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("k", "p"), [(40, None), (None, 0.9), (40, 0.9)])
def test_topk_topp_filter_matches_sort_reference(shape, k, p):
    ref_logits = torch.randn(shape, generator=torch.Generator().manual_seed(1))
    if shape == (4, 4099):
        ref_logits[1, 120:] = -torch.inf
        ref_logits[2] = -torch.inf
    xpu_logits = ref_logits.to(DEVICE)
    _filter_uniform(xpu_logits, k, p)

    # Chunk the CPU reference only; the XPU call filters the full batch.
    for ref_chunk, xpu_chunk in zip(
        ref_logits.split(64), xpu_logits.split(64), strict=True
    ):
        ref_sorted, indices = ref_chunk.sort(descending=True, stable=True)
        xpu_sorted = xpu_chunk.cpu().gather(1, indices)
        if k is None and p is not None:
            _assert_top_p_cutoff(xpu_sorted, ref_sorted, p)
            continue

        if k is not None:
            ref_sorted[:, k:] = -torch.inf
        if p is not None:
            cumulative = ref_sorted.softmax(-1).cumsum(-1)
            ref_sorted[:, 1:].masked_fill_(cumulative[:, :-1] >= p, -torch.inf)
        torch.testing.assert_close(xpu_sorted, ref_sorted, rtol=0, atol=0)


def test_top_p_preserves_selected_radix_prefix():
    # Eight adjacent FP32 values starting at 1.0; the largest four reach 0.4.
    bits = torch.arange(0x3F800000, 0x3F800008, dtype=torch.int32)
    logits = bits.view(torch.float32)[None, :].to(DEVICE)
    expected = logits.clone()
    expected[:, :4] = -torch.inf

    _filter_uniform(logits, None, 0.4)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("scores", "k", "p", "kept"),
    [
        pytest.param([4.0] * 4, 2, None, [0, 1], id="top-k-all-tied"),
        pytest.param([4.0] * 4, None, 0.6, [0, 1, 2], id="top-p-all-tied"),
        pytest.param([4.0] * 4, 3, 0.6, [0, 1], id="top-k-then-top-p"),
        pytest.param(
            [1.0, 4.0, 4.0, 5.0, 4.0], 2, None, [1, 3], id="ties-at-cutoff"
        ),
    ],
)
def test_topk_topp_filter_breaks_ties_by_token_index(scores, k, p, kept):
    logits = torch.tensor([scores], dtype=torch.float32, device=DEVICE)
    _filter_uniform(logits, k, p)
    assert torch.where(logits[0] != -torch.inf)[0].tolist() == kept


@pytest.mark.parametrize("shape", [(8, 1024), (32, 2048)])
def test_topk_topp_filter_per_row_params(shape):
    batch_size, vocab_size = shape
    generator = torch.Generator().manual_seed(42)
    ref_logits = torch.randn(shape, generator=generator)
    # Mix top-k only, top-p only, both, and rows bypassing both filters.
    top_k = torch.tensor(
        [1, 32, 128, 1024, vocab_size, vocab_size, 8, vocab_size],
        dtype=torch.int32,
    ).repeat(batch_size // 8)
    top_p = torch.tensor(
        [1.0, 0.1, 0.2, 0.4, 0.8, 1.0, 0.5, 1.0], dtype=torch.float32
    ).repeat(batch_size // 8)

    ref_sorted, indices = ref_logits.sort(descending=True, stable=True)
    ref_sorted.masked_fill_(
        torch.arange(vocab_size) >= top_k[:, None], -torch.inf
    )
    cumulative = ref_sorted.double().softmax(-1).cumsum(-1)
    remove = (top_p[:, None] < 1.0) & (cumulative[:, :-1] >= top_p[:, None])
    ref_sorted[:, 1:].masked_fill_(remove, -torch.inf)

    xpu_logits = ref_logits.to(DEVICE)
    top_k, top_p = top_k.to(DEVICE), top_p.to(DEVICE)
    permutation = torch.randperm(batch_size, generator=generator).to(DEVICE)
    permuted_logits = xpu_logits[permutation]

    torch.ops._xpu_C.topk_topp_filter_(xpu_logits, top_k, top_p)
    xpu_sorted = xpu_logits.cpu().gather(1, indices)
    torch.testing.assert_close(xpu_sorted, ref_sorted, rtol=0, atol=0)

    torch.ops._xpu_C.topk_topp_filter_(
        permuted_logits, top_k[permutation], top_p[permutation]
    )
    torch.testing.assert_close(
        permuted_logits, xpu_logits[permutation], rtol=0, atol=0
    )


@pytest.mark.parametrize("top_k", [40, 100])
def test_topk_topp_filter_recovers_candidates_on_the_same_lane(top_k):
    stride = 8192  # One full tile of 512 threads x 16 logits.
    logits = torch.full((1, 128 * stride), -5.0, device=DEVICE)
    logits[0, ::stride] = torch.arange(
        128, device=logits.device, dtype=torch.float32
    )
    expected = logits.masked_fill(logits < 128 - top_k, -torch.inf)
    _filter_uniform(logits, top_k, None)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


def test_topk_topp_filter_retries_when_same_lane_candidates_are_exhausted():
    logits = torch.full((1, 4096), -torch.inf, device=DEVICE)
    scores = [1000, 1001, 1002, 1003, *range(1, 13)]
    logits[0, :256:16] = torch.tensor(scores, dtype=logits.dtype, device=DEVICE)
    expected = logits.masked_fill(logits < 9, -torch.inf)

    _filter_uniform(logits, 8, None)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


@pytest.mark.parametrize("top_ps", [(0.999995,), (0.999995, 0.9, 1.0)])
def test_top_p_preserves_small_weights_on_the_same_lane(top_ps):
    logits = torch.full((1, 131072), -torch.inf, dtype=torch.float32)
    logits.view(-1, 8192)[:, :256:16] = 3.0
    logits[0, 0] = 20.0
    logits[0, 1] = -100.0
    probs = logits.double().softmax(-1)
    p = torch.tensor(top_ps, dtype=torch.float32)
    target = p[0].item()
    cumulative = probs.sort(descending=True).values.cumsum(-1)
    expected = (cumulative < target).sum().item() + 1

    xpu_logits = logits.repeat(len(top_ps), 1).to(DEVICE)
    torch.ops._xpu_C.topk_topp_filter_(xpu_logits, None, p.to(DEVICE))

    kept = xpu_logits.cpu().isfinite()
    assert kept[0].sum().item() == expected
    assert probs[kept[:1]].sum().item() >= target - 5e-7
    if len(top_ps) > 1:
        assert kept[1].sum().item() == 1
        torch.testing.assert_close(kept[2], logits[0].isfinite())


def test_top_p_high_tail_has_no_latency_cliff(record_property):
    generator = torch.Generator().manual_seed(42)
    source = torch.randn((64, 131072), generator=generator).to(DEVICE)
    # At p=0.9 the four peaks suffice; at p=0.9995 the cutoff is in the tail.
    source[:, :4] = 18.0
    top_ps = torch.tensor([0.9, 0.9995], dtype=torch.float32, device=DEVICE)
    top_ps = top_ps[:, None].repeat(1, source.size(0))
    apply_filter = torch.ops._xpu_C.topk_topp_filter_
    start = torch.xpu.Event(enable_timing=True)
    end = torch.xpu.Event(enable_timing=True)
    times: tuple[list[float], list[float]] = ([], [])
    for trial in range(6):
        for i in (0, 1) if trial % 2 == 0 else (1, 0):
            logits = source.clone()
            start.record()
            apply_filter(logits, None, top_ps[i])
            end.record()
            end.synchronize()
            if trial:
                times[i].append(start.elapsed_time(end))

    base_ms, tail_ms = map(median, times)
    record_property("top_p_0.9_ms", base_ms)
    record_property("top_p_0.9995_ms", tail_ms)
    assert tail_ms < 10 * base_ms, f"High-p: {tail_ms:.3f} vs {base_ms:.3f} ms"
