# SPDX-License-Identifier: Apache-2.0

import os
import random
from typing import Optional, Union

import numpy as np
import pytest
import torch

from tests.ops.fp8_quant_op import (get_tma_aligned_size,
                                    per_token_group_quant_fp8,
                                    scaled_fp8_quant, scaled_quantize)
from tests.ops.mx_utils import to_mxfp

# Legacy compatibility: used by skipif below. Now handled by conftest.py
# for the general case via SKIP_IN_MINI_SCOPE or TEST_SCOPE_PARAMS.
_test_scope = os.getenv("XPU_KERNEL_TEST_SCOPE", "").strip().lower()
_is_mini_scope = (_test_scope == "mini" or os.getenv(
    "XPU_KERNEL_PYTEST_PROFILER", "").strip().upper() == "MINI")
SKIP_TEST_FOR_MINI_SCOPE = _is_mini_scope


def as_float32_tensor(x: Union[float, torch.tensor]) -> torch.tensor:
    return torch.as_tensor(x, dtype=torch.float32, device="xpu")


def ref_dynamic_per_tensor_fp8_quant(x, fp8_dtype=torch.float8_e5m2):

    fp8_traits = torch.finfo(fp8_dtype)
    fp8_traits_max = fp8_traits.max
    fp8_traits_min = fp8_traits.min
    fp8_max = as_float32_tensor(fp8_traits_max)
    one = as_float32_tensor(1.0)

    # For fp8, in order to match the xpu kernel output, we have to do exactly
    # the same operations as in the corresponding fp8 kernel to prevent
    # rounding errors.

    x_max = as_float32_tensor(x.abs().max())
    ref_scale = x_max / fp8_max
    ref_iscale = one / ref_scale
    ref_out = ((as_float32_tensor(x) * ref_iscale).clamp(
        fp8_traits_min, fp8_traits_max).to(fp8_dtype))
    return ref_out, ref_scale.view((1, ))


def ref_dynamic_per_token_quant(
    x: torch.tensor,
    quant_dtype: torch.dtype,
    scale_ub: Optional[torch.tensor] = None
) -> tuple[torch.tensor, torch.tensor]:

    assert quant_dtype in [torch.float8_e5m2, torch.float8_e4m3fn]
    # if scale_ub is not None:
    #     assert quant_dtype == FP8_DTYPE

    qtype_traits = torch.finfo(quant_dtype)
    qtype_traits_max = qtype_traits.max
    qtype_traits_min = qtype_traits.min
    qtype_max = as_float32_tensor(qtype_traits_max)
    s_1 = as_float32_tensor(1.0)
    s_512 = as_float32_tensor(512.0)

    # For fp8, in order to match the cuda kernel output, we have to do exactly
    # the same operations as in the corresponding fp8 kernel to prevent
    # rounding errors.

    # Compute scales
    x_token_max, _ = x.abs().max(dim=-1)
    x_token_max = as_float32_tensor(x_token_max)
    if scale_ub is not None:
        x_token_max = x_token_max.clamp(max=scale_ub)
    scales = (x_token_max / qtype_max)[:, None]

    # Quant
    min_scaling_factor = s_1 / (qtype_max * s_512)
    scales = scales.clamp(min=min_scaling_factor)
    torch_out = as_float32_tensor(x) / scales
    torch_out = torch_out.clamp(qtype_traits_min,
                                qtype_traits_max).to(quant_dtype)

    return torch_out, scales


def ref_per_block_quant(
    x: torch.Tensor,
    block_m: int = 1,
    block_n: int = 128,
    fp8_dtype=torch.float8_e4m3fn,
    eps: float = 1e-10,
):
    """
    Reference FP8 2D block quantization

    Args:
        x: [M, N] float tensor (fp16/fp32)
        block_m: block rows
        block_n: block cols
        fp8_dtype: torch.float8_e4m3fn or e5m2
    Returns:
        q: FP8 tensor [M, N]
        scales: FP32 tensor [ceil(M/BM), ceil(N/BN)]
    """
    assert fp8_dtype == torch.float8_e4m3fn
    assert x.dim() == 2
    M, N = x.shape
    device = x.device

    assert (
        block_m <= M and block_n <= N and M % block_m == 0 and N % block_n == 0
    ), f"Invalid block size: block_m={block_m}, block_n={block_n}, M={M}, N={N}"
    BM, BN = block_m, block_n
    grid_m = (M + BM - 1) // BM
    grid_n = (N + BN - 1) // BN

    scales = torch.empty((grid_m, grid_n), device=device, dtype=torch.float32)
    q = torch.empty_like(x, dtype=fp8_dtype)

    FP8_MAX = 448.0

    for gm in range(grid_m):
        for gn in range(grid_n):
            m0 = gm * BM
            n0 = gn * BN
            m1 = min(m0 + BM, M)
            n1 = min(n0 + BN, N)

            block = x[m0:m1, n0:n1]

            # absmax
            amax = block.abs().max()
            scale = amax / FP8_MAX
            scale = torch.clamp(scale, min=eps)

            scales[gm, gn] = scale

            # quantize
            q_block = (block / scale).to(fp8_dtype)
            q[m0:m1, n0:n1] = q_block

    return q, scales


def assert_close_percentage(a: torch.Tensor,
                            b: torch.Tensor,
                            mismatch_threshold: float = 0.01):
    """
    Assert that two tensors are close within a mismatch percentage.

    Args:
        a (torch.Tensor): First tensor.
        b (torch.Tensor): Second tensor.
        mismatch_threshold (float):
            Allowed mismatch ratio (0.01 = 1% mismatch allowed).

    Raises:
        AssertionError: If mismatch percentage exceeds the threshold.
    """
    if a.shape != b.shape:
        raise AssertionError(f"Shape mismatch: {a.shape} vs {b.shape}")

    mismatch_mask = a != b
    mismatch_count = mismatch_mask.sum().item()
    total_count = a.numel()
    mismatch_ratio = mismatch_count / total_count

    if mismatch_ratio > mismatch_threshold:
        raise AssertionError(
            f"Tensors differ in {mismatch_ratio * 100:.2f}% of elements "
            f"(allowed {mismatch_threshold * 100:.2f}%)")


def assert_fp8_within_ulp(a: torch.Tensor, b: torch.Tensor, max_ulp: int = 1):
    """Assert two fp8 tensors differ by at most `max_ulp` fp8 steps."""

    def ordinal(t):
        bits = t.view(torch.uint8).to(torch.int16)
        mag = bits & 0x7F
        return torch.where(bits >= 0x80, -mag, mag)

    diff = (ordinal(a) - ordinal(b)).abs()
    worst = diff.max().item() if diff.numel() else 0
    if worst > max_ulp:
        raise AssertionError(
            f"fp8 values differ by up to {worst} ulp (allowed {max_ulp})")


def seed_everything(seed):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)


DTYPES = [torch.half, torch.bfloat16, torch.float]
HIDDEN_SIZES = [
    1,
    2,
    3,
    4,
    16,
    67,
    768,
    2048,
    5120,
    5137,
    8192,
    8193,
]  # Arbitrary values for testing
HIDDEN_SIZES += list(range(1024, 1033))  # vectorized conversion edge cases
NUM_TOKENS = [1, 7, 83, 4096]  # Arbitrary values for testing
SCALE_UBS = [True, False]
SEEDS = [0]
FP8_DTYPES = [torch.float8_e5m2, torch.float8_e4m3fn]

# block quant parameters
MXFP8_HP_DTYPES = [torch.float, torch.bfloat16]
NUM_TOKENS_BLOCK_QUANT = [1, 2, 3, 4, 8, 31]
HIDDEN_SIZES_BLOCK_QUANT = [256]
GROUP_SIZE = [32, 64, 128]
COLUMN_MAJOR_SCALE = [True, False]
TMA_ALIGNED_SCALE = [True, False]

# Test static FP8 quantization with 2D group scales
GROUP_SHAPES_2D = [
    (-1, -1),  # Per-tensor
    (-1, 1),  # Per-channel
    (1, -1),  # Per-token
    (-1, 128),  # Per-head quantization
    (1, 128),  # DeepSeek-style per-token-per-group (group_m=1, group_n=128)
    (128, 128),  # DeepSeek-style block quantization
    (1, 64),  # Smaller group size
    (1, 16),  # Small group (scalar path in kernel)
    (4, 256),  # Non-trivial both dimensions
]
# Use sizes divisible by all group shapes
NUM_TOKENS_GROUP = [128, 512]
HIDDEN_SIZES_GROUP = [256, 1024, 2048]

# override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "test_per_block_fp8_quant": {
        "num_tokens_block_quant": [1],
        "hidden_size_block_quant": [64],
        "group_size": [32],
    },
    "test_per_block_mxfp8_quant": {
        "num_tokens_block_quant": [1],
        "hidden_size_block_quant": [64],
    },
    "default": {
        "num_tokens": [1],
        "hidden_size": [1],
    },
}


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_dynamic_per_tensor_fp8_quant(
    num_tokens: int,
    hidden_size: int,
    fp8_dtype: torch.dtype,
    dtype: torch.dtype,
    seed: int,
) -> None:
    seed_everything(seed)

    x = torch.rand(num_tokens, hidden_size, dtype=dtype, device="xpu")

    ref_out, ref_scale = ref_dynamic_per_tensor_fp8_quant(x, fp8_dtype)

    ops_out, ops_scale = scaled_fp8_quant(x, fp8_dtype=fp8_dtype)

    torch.testing.assert_close(ref_scale, ops_scale)
    # The asm path converts float -> half -> fp8, whose double rounding leaves
    # ~1% of elements 1 ulp off (more on tiny tensors).
    assert_close_percentage(
        ref_out.to(dtype=torch.float32),
        ops_out.to(dtype=torch.float32),
        mismatch_threshold=0.02,
    )  # 2% mismatch allowed
    assert_fp8_within_ulp(ref_out, ops_out)


@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_dynamic_per_tensor_fp8_quant_scale_exact(
    fp8_dtype: torch.dtype,
    dtype: torch.dtype,
    seed: int,
) -> None:
    seed_everything(seed)
    fp8_max = torch.tensor(torch.finfo(fp8_dtype).max, dtype=torch.float32)

    # Vary the magnitude so that absmax / fp8_max covers many different values.
    for magnitude in torch.rand(64) * 100 + 0.01:
        x = (torch.rand(8, 256, device="xpu") * magnitude).to(dtype)
        _, ops_scale = scaled_fp8_quant(x, fp8_dtype=fp8_dtype)
        # Divide on the CPU: the scale must equal the IEEE absmax / fp8_max.
        ref_scale = x.abs().max().float().cpu() / fp8_max
        assert torch.equal(ops_scale.cpu().view(()), ref_scale)


@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES)
@torch.inference_mode()
def test_dynamic_per_tensor_fp8_quant_scale_inf(
    fp8_dtype: torch.dtype,
) -> None:
    x = torch.rand(8, 256, device="xpu")
    x[0, 0] = float("inf")
    _, ops_scale = scaled_fp8_quant(x, fp8_dtype=fp8_dtype)
    assert torch.isinf(ops_scale).all()


@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_dynamic_per_tensor_fp8_quant_all_zero(
    fp8_dtype: torch.dtype,
    dtype: torch.dtype,
) -> None:
    # A zero scale must quantize zeros to 0, not the fp8 max (0 * inf = NaN).
    x = torch.zeros(7, 1024, dtype=dtype, device="xpu")
    ops_out, _ = scaled_fp8_quant(x, fp8_dtype=fp8_dtype)
    assert torch.count_nonzero(ops_out.view(torch.uint8)) == 0


@pytest.mark.parametrize("num_tokens", [7, 4096])
@pytest.mark.parametrize("hidden_size", [67, 2048])
@pytest.mark.parametrize("strided", ["input", "output", "both"])
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_dynamic_per_tensor_fp8_quant_strided(
    num_tokens: int,
    hidden_size: int,
    strided: str,
    dtype: torch.dtype,
) -> None:
    seed_everything(0)
    fp8_dtype = torch.float8_e4m3fn
    pad = 64
    x_full = torch.rand(num_tokens,
                        hidden_size + pad,
                        dtype=dtype,
                        device="xpu")
    x = x_full[:, :hidden_size]
    ref_out, ref_scale = ref_dynamic_per_tensor_fp8_quant(x.contiguous(),
                                                          fp8_dtype)

    x_k = x_full[:, :hidden_size]
    if strided == "output":
        x_k = x_k.contiguous()
    output = None
    if strided in ("output", "both"):
        output = torch.empty(num_tokens,
                             hidden_size + pad,
                             dtype=fp8_dtype,
                             device="xpu")[:, :hidden_size]
    ops_out, ops_scale = scaled_fp8_quant(x_k,
                                          output=output,
                                          fp8_dtype=fp8_dtype)

    torch.testing.assert_close(ref_scale, ops_scale)
    assert_fp8_within_ulp(ref_out, ops_out)


@pytest.mark.parametrize("num_tokens", [1, 4096])
@pytest.mark.parametrize("hidden_size", [5, 2048])
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_dynamic_fp8_quant_all_zero(num_tokens: int, hidden_size: int,
                                    dtype: torch.dtype) -> None:
    fp8_dtype = torch.float8_e4m3fn
    x = torch.zeros(num_tokens, hidden_size, dtype=dtype, device="xpu")

    out, scale = scaled_fp8_quant(x, fp8_dtype=fp8_dtype)
    # All-zero rows clamp to the minimum scaling factor (not 0), matching the
    # per-token path, so 1 / scale stays finite.
    min_scaling_factor = 1.0 / (torch.finfo(fp8_dtype).max * 512.0)
    torch.testing.assert_close(scale.float().reshape(()),
                               torch.tensor(min_scaling_factor, device="xpu"))
    assert torch.equal(out.float(), torch.zeros_like(x, dtype=torch.float))

    out, scales = scaled_fp8_quant(x,
                                   use_per_token_if_dynamic=True,
                                   fp8_dtype=fp8_dtype)
    _, ref_scales = ref_dynamic_per_token_quant(x, fp8_dtype)
    torch.testing.assert_close(ref_scales, scales)
    assert torch.equal(out.float(), torch.zeros_like(x, dtype=torch.float))


@pytest.mark.parametrize("shape", [(0, 2048), (0, 0), (4, 0)])
@torch.inference_mode()
def test_dynamic_fp8_quant_empty(shape: tuple[int, int]) -> None:
    fp8_dtype = torch.float8_e4m3fn
    x = torch.empty(shape, dtype=torch.bfloat16, device="xpu")
    out = torch.empty(shape, dtype=fp8_dtype, device="xpu")

    scale = torch.full((1, ), 123.0, device="xpu")
    torch.ops._C.dynamic_scaled_fp8_quant(out, x, scale)
    assert scale.item() == 0.0

    scales = torch.empty((shape[0], 1), device="xpu")
    torch.ops._C.dynamic_per_token_scaled_fp8_quant(out, x, scales, None)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scale_ub", SCALE_UBS)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES)
@torch.inference_mode()
def test_dynamic_per_token_fp8_quant(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    scale_ub: bool,
    seed: int,
    fp8_dtype: torch.dtype,
) -> None:
    seed_everything(seed)

    x = (torch.rand(num_tokens, hidden_size, dtype=dtype, device="xpu") + 1e-6
         )  # avoid nans

    scale_ub = torch.mean(x).to(dtype=torch.float32,
                                device="xpu") if scale_ub else None
    ref_out, ref_scales = ref_dynamic_per_token_quant(x, fp8_dtype, scale_ub)

    ops_out, ops_scales = scaled_fp8_quant(x,
                                           scale_ub=scale_ub,
                                           use_per_token_if_dynamic=True,
                                           fp8_dtype=fp8_dtype)

    torch.testing.assert_close(ref_scales, ops_scales)
    # See test_dynamic_per_tensor_fp8_quant for the asm rounding tolerance.
    assert_close_percentage(
        ref_out.to(dtype=torch.float32),
        ops_out.to(dtype=torch.float32),
        mismatch_threshold=0.02,
    )  # 2% mismatch allowed
    assert_fp8_within_ulp(ref_out, ops_out)


@pytest.mark.parametrize("num_tokens_block_quant", NUM_TOKENS_BLOCK_QUANT)
@pytest.mark.parametrize("hidden_size_block_quant", HIDDEN_SIZES_BLOCK_QUANT)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("group_size", GROUP_SIZE)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("column_major_scale", COLUMN_MAJOR_SCALE)
@pytest.mark.parametrize("tma_aligned_scale", TMA_ALIGNED_SCALE)
@torch.inference_mode()
def test_per_block_fp8_quant(
    num_tokens_block_quant: int,
    hidden_size_block_quant: int,
    dtype: torch.dtype,
    group_size: int,
    seed: int,
    column_major_scale: bool,
    tma_aligned_scale: bool,
) -> None:
    seed_everything(seed)

    x = (torch.rand(num_tokens_block_quant,
                    hidden_size_block_quant,
                    dtype=dtype,
                    device="xpu") + 1e-6)  # avoid nans

    ref_out, ref_scales = ref_per_block_quant(x, 1, group_size)

    ops_out, ops_scales = per_token_group_quant_fp8(
        x,
        group_size=group_size,
        dtype=torch.float8_e4m3fn,
        use_ue8m0=False,
        column_major_scales=column_major_scale,
        tma_aligned_scales=tma_aligned_scale)

    assert torch.allclose(ref_out.float(),
                          ops_out.float(),
                          atol=0.15,
                          rtol=0.15)
    assert torch.allclose(ref_scales.float(),
                          ops_scales.float(),
                          atol=0.01,
                          rtol=0.01)

    if column_major_scale:
        assert ops_scales.stride()[-2] == 1
        if tma_aligned_scale:
            assert ops_scales.stride()[-1] == get_tma_aligned_size(
                num_tokens_block_quant, 4)


# Regression test: groups wider than one 32-lane sub-group in the vectorized
# kernel (e.g. fp32 group 256 at one chunk per lane needs 64 lanes) must still
# reduce across the whole group. 8192 tokens saturates the device.
@pytest.mark.parametrize("num_tokens", [3, 8192])
@pytest.mark.parametrize("dtype", [torch.float, torch.bfloat16])
@pytest.mark.parametrize("group_size", [256, 512])
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES)
@torch.inference_mode()
def test_per_token_group_quant_fp8_wide_group(num_tokens: int,
                                              dtype: torch.dtype,
                                              group_size: int,
                                              fp8_dtype: torch.dtype) -> None:
    seed_everything(0)
    hidden = 1024
    x = torch.randn(num_tokens, hidden, dtype=dtype, device="xpu") * 4
    # Put each group's absmax in its last element so a partial reduction
    # gives a wrong scale.
    x.view(num_tokens, -1, group_size)[..., -1] = 64.0

    fp8_max = torch.finfo(fp8_dtype).max
    xg = x.float().view(num_tokens, -1, group_size)
    ref_scales = (xg.abs().amax(dim=-1).clamp(min=1e-10) / fp8_max)
    ref_out = (xg / ref_scales.unsqueeze(-1)).clamp(
        -fp8_max, fp8_max).to(fp8_dtype).view(num_tokens, hidden)

    ops_out, ops_scales = per_token_group_quant_fp8(x,
                                                    group_size=group_size,
                                                    dtype=fp8_dtype,
                                                    use_ue8m0=False)

    torch.testing.assert_close(ops_scales.float(),
                               ref_scales,
                               atol=0,
                               rtol=1e-5)
    # fp32 -> e5m2 may round a few ties differently from torch.
    assert_close_percentage(ops_out.float(),
                            ref_out.float(),
                            mismatch_threshold=0.01)


@pytest.mark.parametrize("num_tokens_block_quant", NUM_TOKENS_BLOCK_QUANT)
@pytest.mark.parametrize("hidden_size_block_quant", HIDDEN_SIZES_BLOCK_QUANT)
@pytest.mark.parametrize("mxfp8_hp_dtypes", MXFP8_HP_DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("column_major_scale", COLUMN_MAJOR_SCALE)
@pytest.mark.parametrize("tma_aligned_scale", TMA_ALIGNED_SCALE)
@torch.inference_mode()
def test_per_block_mxfp8_quant(
    num_tokens_block_quant: int,
    hidden_size_block_quant: int,
    mxfp8_hp_dtypes: torch.dtype,
    seed: int,
    column_major_scale: bool,
    tma_aligned_scale: bool,
) -> None:
    seed_everything(seed)

    x = (torch.rand(num_tokens_block_quant,
                    hidden_size_block_quant,
                    dtype=mxfp8_hp_dtypes,
                    device="xpu") + 1e-6)  # avoid nans

    ref_scales, ref_out = to_mxfp(x)

    ops_out, ops_scales = per_token_group_quant_fp8(
        x,
        group_size=32,
        dtype=torch.float8_e4m3fn,
        use_ue8m0=True,
        column_major_scales=column_major_scale,
        tma_aligned_scales=tma_aligned_scale)

    assert torch.allclose(ref_out.float(),
                          ops_out.float(),
                          atol=0.15,
                          rtol=0.15)
    assert torch.allclose(ref_scales.float(),
                          ops_scales.float(),
                          atol=0.01,
                          rtol=0.01)


# Regression test for a case with large activations where an int32 index cannot
# represent the number of elements.
@torch.inference_mode()
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES)
@pytest.mark.skipif(
    SKIP_TEST_FOR_MINI_SCOPE,
    reason="skip fp8 quant large shape test for the mini pytest profiler.")
def test_fp8_quant_large(seed: int, fp8_dtype: torch.dtype) -> None:
    seed_everything(seed)

    num_tokens = 1024000  # Mistral-Nemo's max_position_embeddings
    hidden_size = 1152  # Smallest hidden_size to reproduce the error
    dtype = torch.bfloat16

    x = torch.rand(num_tokens, hidden_size, dtype=dtype, device="xpu")
    ref_out, scale = ref_dynamic_per_tensor_fp8_quant(x, fp8_dtype)

    ops_out, _ = scaled_fp8_quant(x, scale, fp8_dtype=fp8_dtype)

    # Minimize memory footprint in this test by freeing x and upconverting
    # the outputs in place. (torch.allclose does not support fp8)
    del x
    ref_out = ref_out.to(dtype=dtype)
    ops_out = ops_out.to(dtype=dtype)

    torch.testing.assert_close(ref_out, ops_out)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS_GROUP)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES_GROUP)
@pytest.mark.parametrize("group_shape", GROUP_SHAPES_2D)
@pytest.mark.parametrize("dtype", DTYPES)
# Skip float8_e5m2; it is less accurate than float8_e4m3fn and rarely used in models. # noqa: E501
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_static_fp8_quant_group_2d(
    num_tokens: int,
    hidden_size: int,
    group_shape: tuple[int, int],
    dtype: torch.dtype,
    fp8_dtype: torch.dtype,
    seed: int,
) -> None:
    """Test static FP8 quantization with 2D group scales using scaled_quantize."""  # noqa: E501
    # Normalize group_shape (-1 means full extent)
    norm_group_m = num_tokens if group_shape[0] == -1 else group_shape[0]
    norm_group_n = hidden_size if group_shape[1] == -1 else group_shape[1]

    # Skip if sizes are not divisible by group shape
    if num_tokens % norm_group_m != 0 or hidden_size % norm_group_n != 0:
        pytest.skip(
            f"Skipping: ({num_tokens}, {hidden_size}) not divisible by "
            f"group_shape ({group_shape[0]}, {group_shape[1]})")

    seed_everything(seed)

    x = torch.rand(num_tokens, hidden_size, dtype=dtype, device="xpu")
    ref_out, scale = scaled_quantize(x,
                                     group_shape,
                                     fp8_dtype,
                                     compute_dtype=torch.float32)
    ops_out, ops_scale = scaled_fp8_quant(x,
                                          scale=scale,
                                          fp8_dtype=fp8_dtype,
                                          group_shape=group_shape)
    torch.testing.assert_close(scale, ops_scale)
    torch.testing.assert_close(ref_out.float(),
                               ops_out.float(),
                               rtol=1.2e-1,
                               atol=1e-5)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS_GROUP)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES_GROUP)
@pytest.mark.parametrize("dtype", DTYPES)
# Skip float8_e5m2; it is less accurate than float8_e4m3fn and rarely used in models. # noqa: E501
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("group_shape", [(1, -1),
                                         (-1, 1)])  # per-token, per-channel
@torch.inference_mode()
def test_static_fp8_quant_1d_scale(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    fp8_dtype: torch.dtype,
    seed: int,
    group_shape: tuple[int, int],
) -> None:
    """Test static FP8 quantization with 1D scale (per-token or per-channel)."""
    seed_everything(seed)

    x = torch.rand(num_tokens, hidden_size, dtype=dtype, device="xpu")
    ref_out, scale_2d = scaled_quantize(x,
                                        group_shape,
                                        fp8_dtype,
                                        compute_dtype=torch.float32)

    # Flatten scale to 1D for testing 1D scale path
    scale_1d = scale_2d.flatten()
    ops_out, ops_scale = scaled_fp8_quant(x,
                                          scale=scale_1d,
                                          fp8_dtype=fp8_dtype,
                                          group_shape=group_shape)

    torch.testing.assert_close(scale_1d, ops_scale)
    torch.testing.assert_close(ref_out.float(),
                               ops_out.float(),
                               rtol=0.12,
                               atol=0.0)


@pytest.mark.parametrize("num_tokens, hidden_size", [(1, 32), (64, 2560)])
@pytest.mark.parametrize("column_major", [False, True])
@torch.inference_mode()
def test_per_token_group_quant_mxfp8_e8m0_scales(num_tokens: int,
                                                 hidden_size: int,
                                                 column_major: bool) -> None:
    torch.manual_seed(0)
    x = torch.randn(num_tokens,
                    hidden_size,
                    dtype=torch.bfloat16,
                    device="xpu")

    def run(scale_dtype):
        q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        shape = (num_tokens, hidden_size // 32)
        if column_major:
            s = torch.empty(shape[::-1],
                            dtype=scale_dtype,
                            device="xpu").t()
        else:
            s = torch.empty(shape, dtype=scale_dtype, device="xpu")
        torch.ops._C.per_token_group_fp8_quant(x, q, s, 32, 1e-10, -448.0,
                                               448.0, True, False, False)
        return q, s

    ref_q, ref_s = run(torch.float32)
    q, s = run(torch.float8_e8m0fnu)
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(s.view(torch.uint8),
                       ref_s.to(torch.float8_e8m0fnu).view(torch.uint8))


if __name__ == "__main__":
    test_dynamic_per_tensor_fp8_quant(1024, 1024, torch.float8_e5m2,
                                      torch.float16, 0)
