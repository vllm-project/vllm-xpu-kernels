# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

import tests.register_ops as ops
from tests.utils import seed_everything

DTYPES = [torch.half, torch.bfloat16]
FP8_DTYPES = [torch.float8_e4m3fn, torch.float8_e5m2]
NUM_TOKENS = [1, 7, 83, 512]
NUM_TOKENS_NUM_VALID = [
    *[(t, None) for t in NUM_TOKENS],
    (83, 0),
    (83, 36),
    (83, 120),
    (20000, 13010),
]
HIDDEN_SIZES = [16, 128, 512, 4096]
SEEDS = [0]
XPU_DEVICES = [
    f"xpu:{i}" for i in range(1 if torch.xpu.device_count() == 1 else 2)
]

MINI_PYTEST_PARAMS = {
    "default": {
        "num_tokens, num_valid": [(1, None), (83, 36)],
        "hidden_size": [16],
    },
}


def ref_silu_and_mul_quant(
    x: torch.Tensor,
    scale: torch.Tensor,
    fp8_dtype: torch.dtype,
) -> torch.Tensor:
    """Reference implementation: SiLU+Mul then static FP8 quant."""
    d = x.shape[-1] // 2
    silu_mul_out = F.silu(x[..., :d]) * x[..., d:]

    fp8_max = torch.finfo(fp8_dtype).max
    inv_scale = 1.0 / scale.item()
    result = (silu_mul_out.float() * inv_scale).clamp(-fp8_max, fp8_max)
    return result.to(fp8_dtype)


@pytest.mark.parametrize("num_tokens, num_valid", NUM_TOKENS_NUM_VALID)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_quant(
    num_tokens: int,
    num_valid: int | None,
    hidden_size: int,
    dtype: torch.dtype,
    fp8_dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    seed_everything(seed)
    torch.set_default_device(device)

    x = torch.randn(num_tokens, hidden_size * 2, dtype=dtype)
    scale = torch.tensor([0.5], dtype=torch.float32, device=device)

    # Reference
    ref_out = ref_silu_and_mul_quant(x, scale, fp8_dtype)

    # Fused kernel. Rows past num_valid must keep the sentinel byte.
    d = x.shape[-1] // 2
    out = torch.empty(num_tokens, d, dtype=fp8_dtype, device=device)
    out.view(torch.uint8).fill_(7)
    num_valid_tokens = None if num_valid is None else torch.tensor(
        [num_valid], dtype=torch.int32, device=device)
    ops.silu_and_mul_quant(out, x, scale, num_valid_tokens)
    rows = num_tokens if num_valid is None else min(num_valid, num_tokens)

    assert out.dtype == fp8_dtype
    assert out.shape == ref_out.shape
    # sycl::exp and torch's exp may differ by 1 ulp, which can flip a rare
    # fp16/bf16 rounding (seen on large shapes): allow one fp8 step.
    finfo = torch.finfo(fp8_dtype)
    torch.testing.assert_close(
        out[:rows].to(dtype=torch.float32),
        ref_out[:rows].to(dtype=torch.float32),
        atol=finfo.smallest_normal,
        rtol=finfo.eps,
    )
    assert bool((out[rows:].view(torch.uint8) == 7).all())


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_quant_vs_separate(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    fp8_dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    seed_everything(seed)
    torch.set_default_device(device)

    x = torch.randn(num_tokens, hidden_size * 2, dtype=dtype)
    scale = torch.tensor([0.5], dtype=torch.float32, device=device)

    # Separate ops
    d = x.shape[-1] // 2
    silu_mul_out = torch.empty(num_tokens, d, dtype=dtype, device=device)
    ops.silu_and_mul(silu_mul_out, x)

    separate_out = torch.empty(num_tokens, d, dtype=fp8_dtype, device=device)
    ops.static_scaled_fp8_quant(separate_out, silu_mul_out, scale)

    # Fused kernel
    fused_out = torch.empty(num_tokens, d, dtype=fp8_dtype, device=device)
    ops.silu_and_mul_quant(fused_out, x, scale)

    assert fused_out.dtype == fp8_dtype
    assert fused_out.shape == separate_out.shape
    torch.testing.assert_close(
        fused_out.to(dtype=torch.float32),
        separate_out.to(dtype=torch.float32),
    )
