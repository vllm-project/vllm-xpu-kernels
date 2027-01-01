# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
import torch

from tests.ops.mx_utils import (FP4_EBITS, FP4_MBITS, _floatx_unpacked_to_f32,
                                from_blocked_format, to_mxfp, unpack_uint4)
from tests.register_ops import mxfp4_gemm_w4a16, onednn_available
from vllm_xpu_kernels import _xpu_C

pytestmark = pytest.mark.skipif(
    not onednn_available(),
    reason="oneDNN kernels are not built "
    "(rebuild with VLLM_XPU_ENABLE_ONEDNN=ON)")

DTYPES = [torch.float16, torch.bfloat16]
MNK_FACTORS = [
    (1, 32, 1024),
    (9, 8192, 8192),
    (17, 2048, 8192),
    (17, 4096, 4096),
    (16, 2048, 8192),
    (64, 8768, 8192),
    (300, 512, 2048),
    (2048, 1024, 2048),
]

MINI_PYTEST_PARAMS = {
    "default": {
        "mnk_factors": [(1, 32, 32), (32, 64, 64)],
    }
}


@pytest.mark.parametrize("mnk_factors", MNK_FACTORS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("use_bias", [False, True])
def test_mxfp4_gemm_w4a16(mnk_factors, dtype, use_bias):
    """bf16/fp16 activations x MXFP4 weights (weight-only, no activation
    quantization) match a matmul against the dequantized weights."""
    m, n, k = mnk_factors
    inputs = torch.randn((m, k), dtype=dtype).xpu()
    weights = torch.randn((n, k), dtype=torch.float).xpu() * 0.01
    w_scale, w_lp = to_mxfp(weights, format="mxfp4")  # [n, k/32], [n, k/2]
    w_hp = from_blocked_format(
        _floatx_unpacked_to_f32(unpack_uint4(w_lp), FP4_EBITS, FP4_MBITS),
        w_scale,
        blocksize=32,
    )
    bias = torch.randn(n, dtype=dtype).xpu() if use_bias else None

    output = mxfp4_gemm_w4a16(inputs, w_lp.t(), w_scale.t().contiguous(), bias)

    ref = inputs.float() @ w_hp.float().t()
    if bias is not None:
        ref = ref + bias.float()
    assert output.dtype == dtype and output.shape == (m, n)
    torch.testing.assert_close(output.float(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "bad", ["a_k_strided", "k_not_32", "scale_shape", "bias_strided"])
def test_mxfp4_gemm_w4a16_rejects_bad_layout(bad):
    """Layouts the kernel would misread raise instead of returning garbage."""
    m, n, k = 4, 64, 128
    if bad == "k_not_32":
        k = 48
    a = torch.randn((m, k), dtype=torch.bfloat16).xpu()
    if bad == "a_k_strided":
        a = torch.randn((k, m), dtype=torch.bfloat16).xpu().t()
    w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8).xpu()
    s = torch.full((max(k // 32, 1) + (bad == "scale_shape"), n), 127,
                   dtype=torch.uint8).xpu()
    bias = None
    if bad == "bias_strided":
        bias = torch.randn(2 * n, dtype=torch.bfloat16).xpu()[::2]
    with pytest.raises(RuntimeError):
        mxfp4_gemm_w4a16(a, w.view(torch.float4_e2m1fn_x2).t(),
                         s.view(torch.float8_e8m0fnu), bias)


@pytest.mark.parametrize("dtype", DTYPES)
def test_mxfp4_gemm_w4a16_row_boundaries(dtype):
    """Exact FP32 sums for both sides of the small-M dispatch boundaries."""
    n = k = 4096
    rng = torch.Generator().manual_seed(703)
    w = torch.randint(256, (n, k // 2), generator=rng, dtype=torch.uint8)
    s = torch.randint(117, 121, (k // 32, n), generator=rng, dtype=torch.uint8)
    a = torch.randint(-4, 5, (33, k), generator=rng).float() / 4

    # Exercise every E2M1 code in each nibble, including both signed zeros.
    codes = torch.arange(n) % 16
    w[:, 0] = codes | ((15 - codes) << 4)
    # Probe both ends of K and both sides of a group boundary. The remaining
    # rows exercise all blocks with exactly representable quarter-step inputs.
    probes = [0, 1, 30, 31, 32, 33, k - 2, k - 1]
    a[:len(probes)].zero_()
    a[torch.arange(len(probes)), probes] = 1

    magnitudes = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.])
    lut = torch.cat((magnitudes, -magnitudes))
    weights = lut[unpack_uint4(w).long()].view(n, k // 32, 32)
    weights *= torch.exp2(s.t().float() - 127).unsqueeze(-1)
    ref = (a @ weights.reshape(n, k).t()).to(dtype)

    a = a.to(dtype).xpu()
    b = w.xpu().view(torch.float4_e2m1fn_x2).t()
    scale = s.xpu().view(torch.float8_e8m0fnu)
    for m in (0, 1, 8, 9, 16, 17, 24, 25, 32, 33):
        out = mxfp4_gemm_w4a16(a[:m], b, scale)
        torch.testing.assert_close(out.cpu(), ref[:m], atol=0, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m", [16, 17])
def test_mxfp4_gemm_w4a16_scale_endpoints(dtype, m):
    """E8M0 special bytes and FP16 range limits before and after scaling."""
    n = k = 8192
    codes = [0, 102, 103, 127, 142, 143, 254, 255]
    values = [2.0**(c - 127) if c != 255 else float("nan") for c in codes]
    s = torch.full((k // 32, n), 127, dtype=torch.uint8)
    s[0] = torch.tensor(codes).repeat(n // len(codes))
    # Only the first group contributes. Its weights are +1 or -1.
    w = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
    w[n // 2:] = 0xaa
    # oneDNN can overflow the FP16 scale before multiplication. Only the
    # G31 companion guarantees finite rescaling and zero times 2^127.
    companion = Path(_xpu_C.__file__).with_name("libmxfp4_bmg.so")
    raw = (torch.ops._xpu_C.is_bmg_g31(torch.xpu.current_device())
           and companion.is_file())
    if raw:
        # The third DPAS tile must not fold 2^14 into the scale.
        w[6::16] = 0
        factors = [1., 2.0**-16, 1024., 0.5]
    else:
        factors = [1., -1., 1., -1.]
    sums = torch.tensor(factors).repeat((m + 3) // 4)[:m]
    a = torch.zeros((m, k), dtype=dtype)
    a[:, :32] = sums[:, None] / 32
    ref = sums[:, None] * torch.tensor(values).repeat(n // len(codes))
    ref[:, n // 2:] *= -1
    if raw:
        ref[:, 6::16] = 0

    out = mxfp4_gemm_w4a16(a.xpu(),
                           w.xpu().view(torch.float4_e2m1fn_x2).t(),
                           s.xpu().view(torch.float8_e8m0fnu))
    torch.testing.assert_close(out.cpu(),
                               ref.to(dtype),
                               atol=0,
                               rtol=0,
                               equal_nan=True)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", ["padded_a", "padded_b", "odd_n", "k_tail",
                                  "bias"])
def test_mxfp4_gemm_w4a16_fallback(dtype, case):
    """Valid oneDNN layouts and bias must keep working in the small-M range."""
    m = 17
    k = 8224 if case == "k_tail" else 8192
    n = 8193 if case == "odd_n" else 8192
    a = torch.zeros((m, k + (32 if case == "padded_a" else 0)), dtype=dtype)
    a[:, :32] = torch.arange(1, m + 1)[:, None] / 32
    w = torch.full((n, k // 2 + (16 if case == "padded_b" else 0)),
                   0x22,
                   dtype=torch.uint8)
    w[1::2] = 0xaa
    s = torch.full((k // 32, n), 127, dtype=torch.uint8)
    s[:, ::3] = 128

    a = a.xpu()[:, :k]
    w = w.xpu()[:, :k // 2]
    s = s.xpu()
    bias = torch.arange(n).remainder(4).to(dtype) if case == "bias" else None
    out = mxfp4_gemm_w4a16(a,
                           w.view(torch.float4_e2m1fn_x2).t(),
                           s.view(torch.float8_e8m0fnu),
                           bias.xpu() if bias is not None else None)
    ref = torch.arange(1, m + 1).float()[:, None].repeat(1, n)
    ref[:, 1::2] *= -1
    ref[:, ::3] *= 2
    if bias is not None:
        ref += bias.float()
    torch.testing.assert_close(out.cpu(), ref.to(dtype), atol=0, rtol=0)
