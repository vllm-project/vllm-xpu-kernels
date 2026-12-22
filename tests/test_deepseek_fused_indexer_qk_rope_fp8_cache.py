# SPDX-License-Identifier: Apache-2.0
"""Correctness tests for deepseek_fused_indexer_qk_rope_fp8_cache.

The op fuses the sparse-attention indexer prep of DeepSeek-V3.2-style indexers
(e.g. HY V4, GLM-5): K LayerNorm + Q/K GPT-J RoPE + per-head Q FP8 quant +
weight fold + K FP8 quant + paged indexer-cache insert, with the RoPE dims last
(HY V4) or first (rope_first, GLM-5). It is checked against
  * a PyTorch reference mirroring the numerics of the unfused vLLM path
    (bit-exact, except for rare 1-ulp LayerNorm rounding differences), and
  * the unfused XPU kernels it replaces (rotary_embedding,
    per_token_group_fp8_quant, indexer_k_quant_and_cache).

Run:
    pytest tests/test_deepseek_fused_indexer_qk_rope_fp8_cache.py -v
"""
import math

import pytest
import torch
import torch.nn.functional as F

import vllm_xpu_kernels._C  # noqa: F401
import vllm_xpu_kernels._xpu_C  # noqa: F401

DEVICE = "xpu"
HEAD_DIM = 128
ROPE_DIM = 64
NOPE_DIM = HEAD_DIM - ROPE_DIM
CACHE_STRIDE = HEAD_DIM + 4  # fp8 values + one fp32 scale per token
FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
LN_EPS = 1e-6
MAX_POSITION = 4096
ROPE_THETA = 1e7

NUM_TOKENS = [1, 13, 256]
NUM_HEADS = [32, 64]
BLOCK_SIZES = [16, 64]
COS_SIN_DTYPES = [torch.bfloat16, torch.float32]
ROPE_FIRST = [False, True]

# override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "num_tokens": [13],
        "num_heads": [32],
        "block_size": [64],
        "cos_sin_dtype": [torch.bfloat16],
    },
}


def _rope_cols(rope_first: bool) -> slice:
    """Columns of a 128-wide row that RoPE rotates."""
    return slice(0, ROPE_DIM) if rope_first else slice(NOPE_DIM, HEAD_DIM)


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _rope_gptj_bf16(x, cos, sin):
    """GPT-J RoPE in fp32 with one bf16 rounding, as rotary_embedding does."""
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = _bf16(x_even * cos - x_odd * sin)
    out_odd = _bf16(x_odd * cos + x_even * sin)
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def _ceil_pow2(x: torch.Tensor) -> torch.Tensor:
    """Smallest power of two >= x (the ue8m0 scale rounding), exactly."""
    bits = x.view(torch.int32)
    rounded_up = (bits & 0x7F800000) + 0x00800000
    return torch.where((bits & 0x007FFFFF) != 0, rounded_up,
                       bits).view(torch.float32)


def _quant_fp8(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (x / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(FP8)


def _quant_k(k: torch.Tensor):
    """indexer_k_quant_and_cache quantization of bf16 K rows."""
    k = k.float().cpu()
    scale = _ceil_pow2(k.abs().amax(-1).clamp(min=1e-4) / FP8_MAX)
    return _quant_fp8(k, scale), scale


def _reference(inp, rope_first=False):
    """Unfused indexer prep on CPU -> (q_fp8, weights_out, k_bf16)."""
    cos_sin = inp["cos_sin_cache"].cpu().float()[inp["positions"].cpu()]
    cos, sin = cos_sin[:, :ROPE_DIM // 2], cos_sin[:, ROPE_DIM // 2:]
    rope = _rope_cols(rope_first)

    q = inp["q"].cpu().float()
    q[..., rope] = _rope_gptj_bf16(q[..., rope], cos[:, None], sin[:, None])
    q_scale = _ceil_pow2(
        (q.abs().amax(-1) / FP8_MAX).clamp(min=1.0 / (FP8_MAX * 512.0)))
    q_fp8 = _quant_fp8(q, q_scale)
    weights_out = (inp["weights"].cpu().float() * q_scale *
                   (inp["softmax_scale"] * inp["head_scale"]))

    k = _bf16(
        F.layer_norm(inp["k"].cpu().float(), (HEAD_DIM, ),
                     inp["k_norm_weight"].cpu(), inp["k_norm_bias"].cpu(),
                     LN_EPS))
    k[:, rope] = _rope_gptj_bf16(k[:, rope], cos, sin)
    return q_fp8, weights_out, k.to(torch.bfloat16)


def _read_cache(kv_cache: torch.Tensor, slots: torch.Tensor):
    """Gather (fp8 values, fp32 scales) of the given slots."""
    num_blocks, block_size, _ = kv_cache.shape
    flat = kv_cache.cpu().view(num_blocks, -1)
    values = flat[:, :block_size * HEAD_DIM].reshape(num_blocks, block_size,
                                                    HEAD_DIM)
    scales = flat[:, block_size * HEAD_DIM:].contiguous().view(torch.float32)
    slots = slots.cpu()
    blocks, offsets = slots // block_size, slots % block_size
    return values[blocks, offsets].view(FP8), scales[blocks, offsets]


def _written_mask(kv_cache: torch.Tensor, slots: torch.Tensor):
    """Byte mask of the cache entries (values + scale) owned by `slots`."""
    num_blocks, block_size, _ = kv_cache.shape
    mask = torch.zeros(num_blocks, block_size * CACHE_STRIDE, dtype=torch.bool)
    for slot in slots.cpu().tolist():
        block, offset = divmod(slot, block_size)
        mask[block, offset * HEAD_DIM:(offset + 1) * HEAD_DIM] = True
        scale_at = block_size * HEAD_DIM + offset * 4
        mask[block, scale_at:scale_at + 4] = True
    return mask.view(kv_cache.shape)


def _make_inputs(num_tokens,
                 num_heads,
                 block_size,
                 cos_sin_dtype=torch.bfloat16,
                 num_slots=None,
                 seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(num_tokens, num_heads, HEAD_DIM, generator=g) * 2.0
    # Edge cases: an all-zero head (minimum scale) and a head whose amax / 448
    # is exactly a power of two.
    q[0, 0] = 0.0
    q[-1, -1] = q[-1, -1].clamp(-1.0, 1.0)
    q[-1, -1, 3] = 7.0
    q = q.to(torch.bfloat16)

    # The fused wk + weights_proj GEMM output: k and weights are column
    # slices of one [T, 128 + H] buffer (non-contiguous rows), as in vLLM.
    kw = torch.randn(num_tokens, HEAD_DIM + num_heads, generator=g)
    kw[:, :HEAD_DIM] = kw[:, :HEAD_DIM] * 3.0 + 0.5
    kw[0, :HEAD_DIM] = 1.0  # zero variance row
    kw = kw.to(torch.bfloat16)

    inv_freq = 1.0 / (ROPE_THETA**(
        torch.arange(0, ROPE_DIM, 2, dtype=torch.float) / ROPE_DIM))
    freqs = torch.arange(MAX_POSITION, dtype=torch.float)[:, None] * inv_freq
    cos_sin_cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1)

    num_slots = num_tokens if num_slots is None else num_slots
    num_blocks = math.ceil(num_tokens / block_size) + 2
    slot_mapping = torch.randperm(num_blocks * block_size,
                                  generator=g)[:num_slots]
    slot_mapping[::5] = -1  # tokens that are not inserted

    kw = kw.to(DEVICE)
    return {
        "q": q.to(DEVICE),
        "positions": torch.randint(0, MAX_POSITION, (num_tokens, ),
                                   generator=g).to(DEVICE),
        "cos_sin_cache": cos_sin_cache.to(cos_sin_dtype).to(DEVICE),
        "weights": kw[:, HEAD_DIM:],
        "softmax_scale": HEAD_DIM**-0.5,
        "head_scale": num_heads**-0.5,
        "k": kw[:, :HEAD_DIM],
        "k_norm_weight": (1.0 + 0.2 * torch.randn(HEAD_DIM, generator=g)).to(
            DEVICE),
        "k_norm_bias": (0.1 * torch.randn(HEAD_DIM, generator=g)).to(DEVICE),
        # Random bytes, to catch writes outside the inserted slots.
        "kv_cache": torch.randint(0,
                                  256,
                                  (num_blocks, block_size, CACHE_STRIDE),
                                  dtype=torch.uint8,
                                  generator=g).to(DEVICE),
        "slot_mapping": slot_mapping.to(DEVICE),
    }


def _run_fused(inp, with_k_out=True, q_fp8_dtype=FP8, rope_first=False):
    num_tokens, num_heads, _ = inp["q"].shape
    q_fp8 = torch.empty_like(inp["q"], dtype=q_fp8_dtype)
    weights_out = torch.empty(num_tokens,
                              num_heads,
                              dtype=torch.float32,
                              device=DEVICE)
    kv_cache = inp["kv_cache"].clone()
    k_out = (torch.empty(num_tokens,
                         HEAD_DIM,
                         dtype=torch.bfloat16,
                         device=DEVICE) if with_k_out else None)
    torch.ops._xpu_C.deepseek_fused_indexer_qk_rope_fp8_cache(
        inp["q"], inp["positions"], inp["cos_sin_cache"], inp["weights"],
        inp["softmax_scale"], inp["head_scale"], q_fp8, weights_out, inp["k"],
        inp["k_norm_weight"], inp["k_norm_bias"], LN_EPS, kv_cache,
        inp["slot_mapping"], k_out, rope_first)
    return q_fp8, weights_out, kv_cache, k_out


def _check_k_close(k_out: torch.Tensor, k_ref: torch.Tensor):
    """LayerNorm summation order may flip a rare bf16 rounding."""
    k_out, k_ref = k_out.cpu().float(), k_ref.cpu().float()
    close = torch.isclose(k_out, k_ref, rtol=2**-6, atol=1e-5)
    assert close.all(), f"max diff {(k_out - k_ref).abs().max().item()}"
    mismatch = (k_out != k_ref).float().mean().item()
    assert mismatch < 0.01, f"{mismatch:.2%} of K elements differ"


def _check_cache(inp, kv_cache, k_bf16):
    """Inserted slots hold quant(k_bf16); every other byte is untouched."""
    slots = inp["slot_mapping"].cpu()
    valid = slots >= 0
    tokens = torch.arange(slots.numel())[valid]
    ref_fp8, ref_scale = _quant_k(k_bf16[tokens.to(k_bf16.device)])
    got_fp8, got_scale = _read_cache(kv_cache, slots[valid])
    torch.testing.assert_close(got_fp8.view(torch.uint8),
                               ref_fp8.view(torch.uint8),
                               rtol=0,
                               atol=0)
    torch.testing.assert_close(got_scale, ref_scale, rtol=0, atol=0)

    written = _written_mask(kv_cache, slots[valid])
    assert torch.equal(kv_cache.cpu()[~written],
                       inp["kv_cache"].cpu()[~written])


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("cos_sin_dtype", COS_SIN_DTYPES)
@pytest.mark.parametrize("rope_first", ROPE_FIRST)
def test_fused_indexer_qk_rope_fp8_cache(num_tokens, num_heads, block_size,
                                         cos_sin_dtype, rope_first):
    inp = _make_inputs(num_tokens, num_heads, block_size, cos_sin_dtype)
    q_fp8, weights_out, kv_cache, k_out = _run_fused(inp,
                                                     rope_first=rope_first)
    ref_q_fp8, ref_weights, ref_k = _reference(inp, rope_first)

    torch.testing.assert_close(q_fp8.cpu().view(torch.uint8),
                               ref_q_fp8.view(torch.uint8),
                               rtol=0,
                               atol=0)
    torch.testing.assert_close(weights_out.cpu(), ref_weights, rtol=0, atol=0)
    _check_k_close(k_out, ref_k)
    _check_cache(inp, kv_cache, k_out)

    # k_out is a debug output only: without it the results are identical.
    q_fp8_2, weights_out_2, kv_cache_2, _ = _run_fused(inp,
                                                       with_k_out=False,
                                                       rope_first=rope_first)
    assert torch.equal(q_fp8_2.view(torch.uint8), q_fp8.view(torch.uint8))
    assert torch.equal(weights_out_2, weights_out)
    assert torch.equal(kv_cache_2, kv_cache)


@pytest.mark.parametrize("num_tokens", [5, 70])
@pytest.mark.parametrize("rope_first", ROPE_FIRST)
def test_fused_indexer_padded_batch(num_tokens, rope_first):
    """slot_mapping may cover only the first tokens of a padded batch."""
    num_slots = num_tokens - 3
    inp = _make_inputs(num_tokens, 32, 16, num_slots=num_slots, seed=1)
    q_fp8, weights_out, kv_cache, k_out = _run_fused(inp,
                                                     rope_first=rope_first)
    ref_q_fp8, ref_weights, ref_k = _reference(inp, rope_first)

    torch.testing.assert_close(q_fp8.cpu().view(torch.uint8),
                               ref_q_fp8.view(torch.uint8),
                               rtol=0,
                               atol=0)
    torch.testing.assert_close(weights_out.cpu(), ref_weights, rtol=0, atol=0)
    _check_k_close(k_out, ref_k)
    _check_cache(inp, kv_cache, k_out)


def test_fused_indexer_uint8_q_output():
    inp = _make_inputs(9, 32, 16, seed=2)
    q_fp8, weights_out, kv_cache, _ = _run_fused(inp)
    q_u8, weights_u8, kv_cache_u8, _ = _run_fused(inp,
                                                  q_fp8_dtype=torch.uint8)
    assert torch.equal(q_u8, q_fp8.view(torch.uint8))
    assert torch.equal(weights_u8, weights_out)
    assert torch.equal(kv_cache_u8, kv_cache)


@pytest.mark.parametrize("num_tokens", [1, 64, 300])
@pytest.mark.parametrize("num_heads", [32, 64])
@pytest.mark.parametrize("rope_first", ROPE_FIRST)
def test_fused_indexer_matches_unfused_kernels(num_tokens, num_heads,
                                               rope_first):
    """Compare with the unfused XPU kernels used by vLLM (bf16 RoPE cache)."""
    inp = _make_inputs(num_tokens, num_heads, 64, seed=3)
    q_fp8, weights_out, kv_cache, k_out = _run_fused(inp,
                                                     rope_first=rope_first)

    # Unfused path: LayerNorm -> rotary_embedding (in place on the rope
    # slices) -> per_token_group_fp8_quant -> weight fold ->
    # indexer_k_quant_and_cache.
    rope = _rope_cols(rope_first)
    q = inp["q"].clone()
    k = F.layer_norm(inp["k"].float(), (HEAD_DIM, ), inp["k_norm_weight"],
                     inp["k_norm_bias"], LN_EPS).to(torch.bfloat16)
    torch.ops._C.rotary_embedding(inp["positions"], q[..., rope], k[:, rope],
                                  ROPE_DIM, inp["cos_sin_cache"], False)
    q2 = q.view(-1, HEAD_DIM)
    ref_q_fp8 = torch.empty_like(q2, dtype=FP8)
    q_scale = torch.empty(q2.shape[0], 1, dtype=torch.float32, device=DEVICE)
    torch.ops._C.per_token_group_fp8_quant(q2, ref_q_fp8, q_scale, HEAD_DIM,
                                           1e-10, -FP8_MAX, FP8_MAX, True,
                                           False, False)
    ref_weights = (inp["weights"] * q_scale.view(num_tokens, num_heads) *
                   (inp["softmax_scale"] * inp["head_scale"]))
    ref_kv_cache = inp["kv_cache"].clone()
    torch.ops._C_cache_ops.indexer_k_quant_and_cache(k, ref_kv_cache,
                                                     inp["slot_mapping"],
                                                     HEAD_DIM, "ue8m0")

    assert torch.equal(q_fp8.view(torch.uint8).view(-1, HEAD_DIM),
                       ref_q_fp8.view(torch.uint8))
    assert torch.equal(weights_out, ref_weights)
    _check_k_close(k_out, k)
    # Wherever the bf16 K rows agree, the cache entries agree bit for bit.
    slots = inp["slot_mapping"].cpu()
    same_k = (k_out == k).all(-1).cpu() & (slots >= 0)
    got_fp8, got_scale = _read_cache(kv_cache, slots[same_k])
    ref_fp8, ref_scale = _read_cache(ref_kv_cache, slots[same_k])
    assert torch.equal(got_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(got_scale, ref_scale)
    assert same_k.sum() >= 0.9 * (slots >= 0).sum()


def test_fused_indexer_rejects_bad_args():
    inp = _make_inputs(4, 32, 16, seed=4)
    too_many_slots = dict(inp)
    too_many_slots["slot_mapping"] = torch.zeros(5,
                                                 dtype=torch.int64,
                                                 device=DEVICE)
    with pytest.raises(RuntimeError, match="slot_mapping"):
        _run_fused(too_many_slots)

    bad_cache = dict(inp)
    bad_cache["kv_cache"] = inp["kv_cache"][..., :HEAD_DIM]
    with pytest.raises(RuntimeError, match="kv_cache"):
        _run_fused(bad_cache)

    bad_cos_sin = dict(inp)
    bad_cos_sin["cos_sin_cache"] = inp["cos_sin_cache"].double()
    with pytest.raises(RuntimeError, match="cos_sin_cache"):
        _run_fused(bad_cos_sin)
