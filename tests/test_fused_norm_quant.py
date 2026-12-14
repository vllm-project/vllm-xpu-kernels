# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# UT for fused RMSNorm + Quantization kernels.
# Adapted from tests/kernels/core/test_fused_quant_layernorm.py (CUDA).

import pytest
import torch

import vllm_xpu_kernels._C  # noqa: F401 – registers torch.ops._C.*
from tests.ops.layernorm_op import RMSNorm
from tests.utils import KERNEL_DEVICE

DTYPES = [torch.half, torch.bfloat16]
# XPU FP8 default is e4m3fn; INT8 is always tested
QUANT_DTYPES = [torch.float8_e4m3fn, torch.int8]

NUM_TOKENS = [1, 7, 83, 2048]
HIDDEN_SIZES = [64, 128, 1024, 5120]
ADD_RESIDUAL = [False, True]
GROUP_SIZES = [64, 128]
SEEDS = [0]
EPS = 1e-6

XPU_DEVICES = [
    f"xpu:{i}" for i in range(1 if torch.xpu.device_count() == 1 else 2)
]

MINI_PYTEST_PARAMS = {
    "default": {
        "num_tokens": [4],
        "HIDDEN_SIZES": [64],
        "GROUP_SIZES": [64],
    },
    "test_rms_norm_per_block_quant_e8m0_scales": {
        "num_tokens, hidden_size": [(7, 256), (83, 1536)],
        "group_size": [32, 128],
        "add_residual": [True],
        "dtype": [torch.bfloat16],
    },
    "test_rms_norm_per_block_quant_e8m0_scales_packed_edges": {
        "num_tokens": [5],
        "hidden_size": [96, 160],
        "scale_offset": [0, 1],
    },
}


@pytest.fixture(autouse=True)
def reset_device(reset_default_device):
    pass


def _ref_rms_norm(
    layer: RMSNorm,
    x: torch.Tensor,
    residual: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    x_f32 = x.float()
    if residual is not None:
        residual = residual.clone()
        # Kernel: z = input + residual, stored as orig_dtype, then read back
        z_half = (x_f32 + residual.float()).to(x.dtype)
        residual = z_half.clone()
        x_f32 = z_half.float()
    variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(variance + layer.variance_epsilon)
    normed = x_f32 * inv_rms * layer.weight.float()
    return normed, residual


def _ref_per_token_quant(
    normed: torch.Tensor,
    quant_dtype: torch.dtype,
    scale_ub: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference dynamic per-token quantization."""
    num_tokens = normed.numel() // normed.shape[-1]
    normed_2d = normed.view(num_tokens, -1).float()

    if quant_dtype == torch.int8:
        absmax = normed_2d.abs().amax(dim=1, keepdim=True)  # [T, 1]
        scale = torch.where(absmax > 0, absmax / 127.0,
                            torch.ones_like(absmax))
        q = (normed_2d / scale).round().clamp(-128, 127).to(torch.int8)
        return q, scale.squeeze(1)
    else:
        # FP8 e4m3fn
        fp8_max = torch.finfo(quant_dtype).max
        absmax = normed_2d.abs().amax(dim=1, keepdim=True)  # [T, 1]
        if scale_ub is not None:
            absmax = torch.min(absmax, scale_ub.float())
        min_sf = 1.0 / (fp8_max * 512.0)
        scale = torch.clamp(absmax / fp8_max, min=min_sf)  # [T, 1]
        inv_scale = 1.0 / scale
        q = (normed_2d * inv_scale).clamp(-fp8_max, fp8_max).to(quant_dtype)
        return q, scale.squeeze(1)


def _ref_per_group_quant(
    normed: torch.Tensor,
    group_size: int,
    quant_dtype: torch.dtype,
    scale_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference dynamic per-column-group quantization."""
    num_tokens = normed.numel() // normed.shape[-1]
    hidden = normed.shape[-1]
    num_groups = hidden // group_size
    normed_2d = normed.view(num_tokens, hidden).float()

    q_out = torch.empty_like(normed_2d, dtype=quant_dtype)
    scales = torch.empty(num_tokens,
                         num_groups,
                         dtype=torch.float32,
                         device=normed.device)

    fp8_max = torch.finfo(
        quant_dtype).max if quant_dtype != torch.int8 else 127.0
    min_sf = 1.0 / (fp8_max * 512.0) if quant_dtype != torch.int8 else 0.0

    for g in range(num_groups):
        chunk = normed_2d[:, g * group_size:(g + 1) * group_size]  # [T, G]
        absmax = chunk.abs().amax(dim=1, keepdim=True)  # [T, 1]

        if quant_dtype == torch.int8:
            scale = torch.where(absmax > 0, absmax / 127.0,
                                torch.ones_like(absmax))
            q = (chunk / scale).round().clamp(-128, 127).to(torch.int8)
        else:
            scale = torch.clamp(absmax / fp8_max, min=min_sf)
            if scale_ue8m0:
                # log2 in fp64 so a scale one ulp above a power of two still
                # rounds up, matching the kernel's exact exponent ceil.
                scale = torch.exp2(
                    torch.ceil(
                        torch.log2(
                            torch.clamp(scale.abs(),
                                        min=1e-10).double()))).float()
            inv_scale = 1.0 / scale
            q = (chunk * inv_scale).clamp(-fp8_max, fp8_max).to(quant_dtype)

        q_out[:, g * group_size:(g + 1) * group_size] = q
        scales[:, g] = scale.squeeze(1)

    return q_out, scales


def _ops_per_token_quant(
    weight: torch.Tensor,
    x: torch.Tensor,
    quant_dtype: torch.dtype,
    residual: torch.Tensor | None,
    scale_ub: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    x = x.contiguous()
    out = torch.empty_like(x, dtype=quant_dtype)
    num_tokens = x.numel() // x.shape[-1]
    scales = torch.empty(num_tokens, dtype=torch.float32, device=x.device)
    if residual is not None:
        residual = residual.clone().contiguous()
    torch.ops._C.rms_norm_dynamic_per_token_quant(out, x, weight, scales, EPS,
                                                  scale_ub, residual)
    return out, scales, residual


def _ops_per_group_quant(
    weight: torch.Tensor,
    x: torch.Tensor,
    quant_dtype: torch.dtype,
    group_size: int,
    residual: torch.Tensor | None,
    scale_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    x = x.contiguous()
    out = torch.empty_like(x, dtype=quant_dtype)
    num_tokens = x.numel() // x.shape[-1]
    num_groups = x.shape[-1] // group_size
    scales = torch.empty(num_tokens,
                         num_groups,
                         dtype=torch.float32,
                         device=x.device)
    if residual is not None:
        residual = residual.clone().contiguous()
    torch.ops._C.rms_norm_per_block_quant(
        out,
        x,
        weight,
        scales,
        EPS,
        None,  # scale_ub (not used for per-block)
        residual,
        group_size,
        False,  # is_scale_transposed
        scale_ue8m0,
    )
    return out, scales, residual


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_rms_norm_dynamic_per_token_quant(
    num_tokens: int,
    hidden_size: int,
    add_residual: bool,
    dtype: torch.dtype,
    quant_dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    torch.manual_seed(seed)
    torch.set_default_device("xpu")
    torch.xpu.set_device(device)

    layer = RMSNorm(hidden_size, eps=EPS).to(dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)

    scale = 1.0 / hidden_size
    x = torch.randn(num_tokens, hidden_size, dtype=dtype) * scale
    residual = torch.randn_like(x) * scale if add_residual else None

    # Reference: native RMSNorm + per-token quant
    ref_normed, ref_residual = _ref_rms_norm(layer, x, residual)
    ref_q, ref_scales = _ref_per_token_quant(ref_normed, quant_dtype)

    # Kernel
    ops_q, ops_scales, ops_residual = _ops_per_token_quant(
        layer.weight.data, x, quant_dtype, residual, None)

    assert ops_q.dtype == quant_dtype
    assert ops_scales.dtype == torch.float32

    if quant_dtype == torch.int8:
        torch.testing.assert_close(ref_scales,
                                   ops_scales,
                                   atol=1e-6,
                                   rtol=1e-6)
        torch.testing.assert_close(ref_q, ops_q, atol=1, rtol=0)
    else:
        # FP8: scales should be close; compare quantized values or dequantized
        torch.testing.assert_close(ref_scales,
                                   ops_scales,
                                   atol=1e-5,
                                   rtol=1e-5)
        ref_qf = ref_q.float()
        ops_qf = ops_q.float()
        if not torch.allclose(ref_qf, ops_qf, atol=1e-6):
            # Fallback: dequantize both with their own scales and compare.
            # NOTE: It is possible that some future test cases trigger this
            # max diff due to precision issues. If such an error is
            # encountered, it's recommended to inspect the differences between
            # all corresponding elements from each tensor (e.g. by looping over
            # them) and checking how many the max diff error shows up on (just
            # a few bad elements should still be considered acceptable).
            ref_deq = ref_qf * ref_scales.view(-1, 1)
            ops_deq = ops_qf * ops_scales.view(-1, 1)
            torch.testing.assert_close(ref_deq, ops_deq, atol=0.2, rtol=0.15)

    if add_residual:
        torch.testing.assert_close(ref_residual,
                                   ops_residual,
                                   atol=1e-2,
                                   rtol=1e-2)


@pytest.mark.parametrize("num_tokens", [1, 7, 83, 2048])
@pytest.mark.parametrize("hidden_size", [128, 1024, 5120])
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_dtype", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_rms_norm_per_block_quant(
    num_tokens: int,
    hidden_size: int,
    group_size: int,
    add_residual: bool,
    dtype: torch.dtype,
    quant_dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    if hidden_size % group_size != 0:
        pytest.skip(f"hidden_size {hidden_size} not divisible by \
            group_size {group_size}")

    torch.manual_seed(seed)
    torch.set_default_device("xpu")
    torch.xpu.set_device(device)

    layer = RMSNorm(hidden_size, eps=EPS).to(dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)

    scale = 1.0 / hidden_size
    x = torch.randn(num_tokens, hidden_size, dtype=dtype) * scale
    residual = torch.randn_like(x) * scale if add_residual else None

    # Reference: native RMSNorm + per-group quant
    ref_normed, ref_residual = _ref_rms_norm(layer, x, residual)
    ref_q, ref_scales = _ref_per_group_quant(ref_normed, group_size,
                                             quant_dtype)

    # Kernel
    ops_q, ops_scales, ops_residual = _ops_per_group_quant(
        layer.weight.data, x, quant_dtype, group_size, residual)

    assert ops_q.dtype == quant_dtype
    assert ops_scales.dtype == torch.float32
    assert ops_scales.shape == (num_tokens, hidden_size // group_size)

    torch.testing.assert_close(ref_scales, ops_scales, atol=1e-4, rtol=1e-4)

    if quant_dtype == torch.int8:
        torch.testing.assert_close(ref_q, ops_q, atol=1, rtol=0)
    else:
        num_groups = hidden_size // group_size
        ref_qf = ref_q.float().view(num_tokens, num_groups, group_size)
        ops_qf = ops_q.float().view(num_tokens, num_groups, group_size)
        if not torch.allclose(ref_qf, ops_qf, atol=1e-6):
            ref_scales_e = ref_scales.unsqueeze(-1)
            ops_scales_e = ops_scales.unsqueeze(-1)
            ref_deq = ref_qf * ref_scales_e
            ops_deq = ops_qf * ops_scales_e
            torch.testing.assert_close(ref_deq, ops_deq, atol=0.2, rtol=0.15)

    if add_residual:
        torch.testing.assert_close(ref_residual,
                                   ops_residual,
                                   atol=1e-2,
                                   rtol=1e-2)


# Regression test: the quant loop reduces a group within one 32-lane sub-group,
# so groups wider than 32 chunks (fp32 group 256 at one chunk per lane) must be
# split over more chunks per lane. Each group's absmax sits in its last element
# so a partial reduction gives a wrong scale; 8192 tokens saturates the device.
@pytest.mark.parametrize("num_tokens", [3, 8192])
@pytest.mark.parametrize("group_size", [256, 512, 1024])
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("dtype", [torch.float, torch.bfloat16])
@pytest.mark.parametrize("quant_dtype", [torch.float8_e4m3fn, torch.int8])
@torch.inference_mode()
def test_rms_norm_per_block_quant_wide_group(
    num_tokens: int,
    group_size: int,
    add_residual: bool,
    dtype: torch.dtype,
    quant_dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    hidden_size = 2048
    layer = RMSNorm(hidden_size, eps=EPS).to(device="xpu", dtype=dtype)
    layer.weight.data.fill_(1.0)
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device="xpu")
    x.view(num_tokens, -1, group_size)[..., -1] = 16.0
    residual = torch.zeros_like(x) if add_residual else None

    if dtype == torch.float and group_size == 1024:
        # 256 chunks per group cannot fit a sub-group even at 4 per lane.
        with pytest.raises(RuntimeError, match="too large"):
            _ops_per_group_quant(layer.weight.data, x, quant_dtype, group_size,
                                 residual)
        return

    ref_normed, _ = _ref_rms_norm(layer, x, residual)
    ref_q, ref_scales = _ref_per_group_quant(ref_normed, group_size,
                                             quant_dtype)
    ops_q, ops_scales, _ = _ops_per_group_quant(layer.weight.data, x,
                                                quant_dtype, group_size,
                                                residual)

    torch.testing.assert_close(ref_scales, ops_scales, atol=1e-4, rtol=1e-3)
    num_groups = hidden_size // group_size
    ref_deq = ref_q.float().view(num_tokens, num_groups,
                                 group_size) * ref_scales.unsqueeze(-1)
    ops_deq = ops_q.float().view(num_tokens, num_groups,
                                 group_size) * ops_scales.unsqueeze(-1)
    torch.testing.assert_close(ref_deq, ops_deq, atol=0.2, rtol=0.15)


# Rows too wide for the MX kernel (hidden 32768 bf16) fall back to the
# per-block kernel, which stages the whole row in SLM.
@pytest.mark.parametrize("num_tokens", [1, 64])
@pytest.mark.parametrize("hidden_size", [32768])
@torch.inference_mode()
def test_rms_norm_per_block_quant_mx_wide_row(num_tokens: int,
                                              hidden_size: int) -> None:
    torch.manual_seed(0)
    layer = RMSNorm(hidden_size, eps=EPS).to(device="xpu",
                                             dtype=torch.bfloat16)
    layer.weight.data.normal_(mean=1.0, std=0.1)
    x = torch.randn(num_tokens,
                    hidden_size,
                    dtype=torch.bfloat16,
                    device="xpu")

    ref_normed, _ = _ref_rms_norm(layer, x, None)
    ref_q, ref_scales = _ref_per_group_quant(ref_normed,
                                             32,
                                             torch.float8_e4m3fn,
                                             scale_ue8m0=True)
    ops_q, ops_scales, _ = _ops_per_group_quant(layer.weight.data,
                                                x,
                                                torch.float8_e4m3fn,
                                                32,
                                                None,
                                                scale_ue8m0=True)

    torch.testing.assert_close(ref_scales, ops_scales, atol=0, rtol=0)
    ref_deq = ref_q.float().view(num_tokens, -1, 32) * ref_scales.unsqueeze(-1)
    ops_deq = ops_q.float().view(num_tokens, -1, 32) * ops_scales.unsqueeze(-1)
    torch.testing.assert_close(ref_deq, ops_deq, atol=0.2, rtol=0.15)


@pytest.mark.parametrize("num_tokens", [4, 83])
@pytest.mark.parametrize("hidden_size", [128, 1536])
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_dtype", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_rms_norm_per_block_quant_noncontiguous(
    num_tokens: int,
    hidden_size: int,
    group_size: int,
    dtype: torch.dtype,
    quant_dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    """Test rms_norm_per_block_quant with non-contiguous input.

    Simulates the DeepSeekV3 MLA pattern: fused_qkv_a_proj outputs a
    combined tensor (N, hidden_size + extra), then torch.split() produces
    a slice with row stride > hidden_size but last-dim stride == 1.
    The kernel must accept this and produce the same result as a contiguous
    copy of the same data.
    """
    if hidden_size % group_size != 0:
        pytest.skip(f"hidden_size {hidden_size} not divisible by "
                    f"group_size {group_size}")

    torch.manual_seed(seed)
    torch.set_default_device("xpu")
    torch.xpu.set_device(device)

    layer = RMSNorm(hidden_size, eps=EPS).to(dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)

    # Simulate fused projection output: combined tensor with extra columns.
    # After split(), x_noncontig has shape (N, hidden_size) but stride
    # (hidden_size + extra, 1) — last-dim contiguous, rows non-contiguous.
    extra = 576  # arbitrary extra columns (e.g. kv_lora_rank in DeepSeekV3)
    fused = torch.randn(num_tokens, hidden_size + extra, dtype=dtype)
    fused *= 1.0 / hidden_size
    x_noncontig, _ = fused.split([hidden_size, extra], dim=-1)

    assert x_noncontig.stride(0) == hidden_size + extra  # non-contiguous row
    assert x_noncontig.stride(-1) == 1  # last dim contiguous
    assert not x_noncontig.is_contiguous()

    x_contig = x_noncontig.contiguous()

    # Kernel on non-contiguous input
    out_noncontig = torch.empty_like(x_noncontig, dtype=quant_dtype)
    num_groups = hidden_size // group_size
    scales_noncontig = torch.empty(num_tokens,
                                   num_groups,
                                   dtype=torch.float32,
                                   device=device)
    torch.ops._C.rms_norm_per_block_quant(
        out_noncontig,
        x_noncontig,
        layer.weight.data,
        scales_noncontig,
        EPS,
        None,
        None,  # no residual
        group_size,
        False,
    )

    # Kernel on contiguous input (reference)
    out_contig = torch.empty_like(x_contig, dtype=quant_dtype)
    scales_contig = torch.empty(num_tokens,
                                num_groups,
                                dtype=torch.float32,
                                device=device)
    torch.ops._C.rms_norm_per_block_quant(
        out_contig,
        x_contig,
        layer.weight.data,
        scales_contig,
        EPS,
        None,
        None,
        group_size,
        False,
    )

    torch.testing.assert_close(scales_noncontig,
                               scales_contig,
                               atol=1e-6,
                               rtol=1e-6)
    if quant_dtype == torch.int8:
        torch.testing.assert_close(out_noncontig, out_contig, atol=1, rtol=0)
    else:
        nc_f = out_noncontig.float()
        c_f = out_contig.float()
        if not torch.allclose(nc_f, c_f, atol=1e-6):
            nc_deq = nc_f.view(num_tokens, num_groups,
                               group_size) * scales_noncontig.unsqueeze(-1)
            c_deq = c_f.view(num_tokens, num_groups,
                              group_size) * scales_contig.unsqueeze(-1)
            torch.testing.assert_close(nc_deq, c_deq, atol=0.2, rtol=0.15)


def _ops_rms_norm_static_fp8_quant(
    weight: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    torch.ops._C.rms_norm_static_fp8_quant(out, x, weight, scale, EPS)
    return out


def _ops_fused_add_rms_norm_static_fp8_quant(
    weight: torch.Tensor,
    x: torch.Tensor,
    residual: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty(x.shape[-1], dtype=torch.float8_e4m3fn,
                      device=x.device).expand_as(x).contiguous()
    residual = residual.clone().contiguous()
    torch.ops._C.fused_add_rms_norm_static_fp8_quant(out, x, residual, weight,
                                                     scale, EPS)
    return out, residual


def _ref_static_fp8_quant(
    normed: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Reference static FP8 quantization with pre-computed scale."""
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    inv_scale = 1.0 / scale.float()
    q = (normed.float() * inv_scale).clamp(-fp8_max, fp8_max)
    return q.to(torch.float8_e4m3fn)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@pytest.mark.parametrize("strided_input", [False, True])
@torch.inference_mode()
def test_rms_norm_static_fp8_quant(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
    strided_input: bool,
) -> None:
    torch.manual_seed(seed)
    torch.set_default_device("xpu")
    torch.xpu.set_device(device)

    layer = RMSNorm(hidden_size, eps=EPS).to(dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)

    scale_val = 1.0
    quant_scale = torch.tensor(scale_val, dtype=torch.float32)
    input_scale = 1.0 / hidden_size
    last_dim = 2 * hidden_size if strided_input else hidden_size
    x = torch.randn(num_tokens, last_dim, dtype=dtype) * input_scale
    x = x[..., :hidden_size]
    if num_tokens > 1:
        assert x.is_contiguous() != strided_input

    # Reference: native RMSNorm then static FP8 quant
    ref_normed, _ = _ref_rms_norm(layer, x, None)
    ref_q = _ref_static_fp8_quant(ref_normed, quant_scale)

    # Kernel
    ops_q = _ops_rms_norm_static_fp8_quant(layer.weight.data, x, quant_scale)

    assert ops_q.dtype == torch.float8_e4m3fn
    # FP8 has coarse quantization; boundary elements may differ by up to 1 LSB.
    ref_qf = ref_q.float()
    ops_qf = ops_q.float()
    if not torch.allclose(ref_qf, ops_qf, atol=1e-6):
        ref_deq = ref_qf * quant_scale
        ops_deq = ops_qf * quant_scale
        torch.testing.assert_close(ref_deq, ops_deq, atol=0.2, rtol=0.15)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@pytest.mark.parametrize("strided_input", [False, True])
@torch.inference_mode()
def test_fused_add_rms_norm_static_fp8_quant(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
    strided_input: bool,
) -> None:
    torch.manual_seed(seed)
    torch.set_default_device("xpu")
    torch.xpu.set_device(device)

    layer = RMSNorm(hidden_size, eps=EPS).to(dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)

    scale_val = 1.0
    quant_scale = torch.tensor(scale_val, dtype=torch.float32)
    input_scale = 1.0 / hidden_size
    last_dim = 2 * hidden_size if strided_input else hidden_size
    x = torch.randn(num_tokens, last_dim, dtype=dtype) * input_scale
    x = x[..., :hidden_size]
    if num_tokens > 1:
        assert x.is_contiguous() != strided_input
    residual = torch.randn(num_tokens, hidden_size, dtype=dtype) * input_scale

    # Reference: native RMSNorm (with residual) then static FP8 quant
    ref_normed, ref_residual = _ref_rms_norm(layer, x, residual)
    ref_q = _ref_static_fp8_quant(ref_normed, quant_scale)

    # Kernel
    ops_q, ops_residual = _ops_fused_add_rms_norm_static_fp8_quant(
        layer.weight.data, x, residual, quant_scale)

    assert ops_q.dtype == torch.float8_e4m3fn
    # Compare quantized values first, then fall back to dequantized comparison.
    ref_qf = ref_q.float()
    ops_qf = ops_q.float()
    if not torch.allclose(ref_qf, ops_qf, atol=1e-6):
        ref_deq = ref_qf * quant_scale
        ops_deq = ops_qf * quant_scale
        torch.testing.assert_close(ref_deq, ops_deq, atol=0.2, rtol=0.15)
    torch.testing.assert_close(ops_residual,
                               ref_residual,
                               atol=1e-2,
                               rtol=1e-2)


MXFP8_GROUP_SIZES = [32]
# 32..256 use the short-row kernel.
MXFP8_HIDDEN_SIZES = [32, 64, 128, 256, 1024, 5120]


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", MXFP8_HIDDEN_SIZES)
@pytest.mark.parametrize("group_size", MXFP8_GROUP_SIZES)
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_rms_norm_per_block_mxfp8_quant(
    num_tokens: int,
    hidden_size: int,
    group_size: int,
    add_residual: bool,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    if hidden_size % group_size != 0:
        pytest.skip(f"hidden_size {hidden_size} not divisible by \
            group_size {group_size}")

    torch.manual_seed(seed)
    torch.set_default_device("xpu")
    torch.xpu.set_device(device)

    quant_dtype = torch.float8_e4m3fn

    layer = RMSNorm(hidden_size, eps=EPS).to(dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)

    scale = 1.0 / hidden_size
    x = torch.randn(num_tokens, hidden_size, dtype=dtype) * scale
    residual = torch.randn_like(x) * scale if add_residual else None

    ref_normed, ref_residual = _ref_rms_norm(layer, x, residual)
    ref_q, ref_scales = _ref_per_group_quant(ref_normed,
                                             group_size,
                                             quant_dtype,
                                             scale_ue8m0=True)

    # Kernel
    ops_q, ops_scales, ops_residual = _ops_per_group_quant(layer.weight.data,
                                                           x,
                                                           quant_dtype,
                                                           group_size,
                                                           residual,
                                                           scale_ue8m0=True)

    assert ops_q.dtype == quant_dtype
    assert ops_scales.dtype == torch.float32
    assert ops_scales.shape == (num_tokens, hidden_size // group_size)

    log2_s = torch.log2(ops_scales.float())
    torch.testing.assert_close(log2_s, log2_s.round(), atol=1e-5, rtol=0)

    torch.testing.assert_close(ref_scales, ops_scales, atol=1e-4, rtol=1e-4)

    num_groups = hidden_size // group_size
    ref_qf = ref_q.float().view(num_tokens, num_groups, group_size)
    ops_qf = ops_q.float().view(num_tokens, num_groups, group_size)
    if not torch.allclose(ref_qf, ops_qf, atol=1e-6):
        ref_scales_e = ref_scales.unsqueeze(-1)
        ops_scales_e = ops_scales.unsqueeze(-1)
        ref_deq = ref_qf * ref_scales_e
        ops_deq = ops_qf * ops_scales_e
        torch.testing.assert_close(ref_deq, ops_deq, atol=0.2, rtol=0.15)

    if add_residual:
        torch.testing.assert_close(ref_residual,
                                   ops_residual,
                                   atol=1e-2,
                                   rtol=1e-2)


from tests.ops.mx_utils import to_mxfp  # noqa: E402

MXFP4_GROUP_SIZE = 32
MXFP4_HIDDEN_SIZES = [32, 64, 128, 256, 1024, 5120]


def _ops_rms_norm_mxfp4_quant(
    weight: torch.Tensor,
    x: torch.Tensor,
    group_size: int,
    residual: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    x = x.contiguous()
    num_tokens = x.numel() // x.shape[-1]
    hidden = x.shape[-1]
    num_groups = hidden // group_size
    out = torch.empty(num_tokens, hidden // 2, device=x.device,
                      dtype=torch.uint8)
    scales = torch.empty(num_tokens, num_groups, device=x.device,
                         dtype=torch.float32)
    if residual is not None:
        residual = residual.clone().contiguous()
    torch.ops._C.rms_norm_mxfp4_quant(out, x, weight, scales, EPS, residual,
                                      group_size)
    return out, scales, residual


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", MXFP4_HIDDEN_SIZES)
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_rms_norm_mxfp4_quant(
    num_tokens: int,
    hidden_size: int,
    add_residual: bool,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    if hidden_size % MXFP4_GROUP_SIZE != 0:
        pytest.skip(f"hidden_size {hidden_size} not divisible by 32")

    torch.manual_seed(seed)
    torch.set_default_device("xpu")
    torch.xpu.set_device(device)

    layer = RMSNorm(hidden_size, eps=EPS).to(dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)

    scale = 1.0 / hidden_size
    x = torch.randn(num_tokens, hidden_size, dtype=dtype) * scale
    residual = torch.randn_like(x) * scale if add_residual else None

    ref_normed, ref_residual = _ref_rms_norm(layer, x, residual)
    ref_scale_e8m0, ref_q_packed = to_mxfp(
        ref_normed.float().contiguous(),
        block_size=MXFP4_GROUP_SIZE,
        format="mxfp4")
    ref_exp = ref_scale_e8m0.view(torch.uint8).to(torch.int32)
    ref_scales_f32 = torch.where(
        ref_exp == 0,
        torch.ones_like(ref_exp, dtype=torch.float32),
        torch.exp2((ref_exp - 127).to(torch.float32)),
    )

    # Kernel
    ops_q, ops_scales, ops_residual = _ops_rms_norm_mxfp4_quant(
        layer.weight.data, x, MXFP4_GROUP_SIZE, residual)

    assert ops_q.dtype == torch.uint8
    assert ops_q.shape == (num_tokens, hidden_size // 2)
    assert ops_scales.dtype == torch.float32
    assert ops_scales.shape == (num_tokens, hidden_size // MXFP4_GROUP_SIZE)

    log2_s = torch.log2(ops_scales.float())
    torch.testing.assert_close(log2_s, log2_s.round(), atol=1e-5, rtol=0)

    torch.testing.assert_close(ref_scales_f32, ops_scales,
                               atol=1e-5, rtol=1e-5)

    ref_q_u8 = ref_q_packed.view(torch.uint8)
    if not torch.equal(ref_q_u8, ops_q):
        from tests.ops.mx_utils import _floatx_unpacked_to_f32, unpack_uint4
        ref_unpacked = unpack_uint4(ref_q_u8.cpu())
        ops_unpacked = unpack_uint4(ops_q.cpu())
        ref_f = _floatx_unpacked_to_f32(ref_unpacked, 2, 1).to(x.device)
        ops_f = _floatx_unpacked_to_f32(ops_unpacked, 2, 1).to(x.device)
        ref_deq = ref_f * ref_scales_f32.unsqueeze(-1).repeat(
            1, 1, MXFP4_GROUP_SIZE).reshape_as(ref_f)
        ops_deq = ops_f * ops_scales.unsqueeze(-1).repeat(
            1, 1, MXFP4_GROUP_SIZE).reshape_as(ops_f)
        torch.testing.assert_close(ref_deq, ops_deq, atol=0.5, rtol=0.5)

    if add_residual:
        torch.testing.assert_close(ref_residual, ops_residual,
                                   atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens, num_heads, hidden_size", [(1, 48, 128),
                                                                (4, 24, 128),
                                                                (16, 12, 128),
                                                                (3, 5, 1024)])
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_rms_norm_mx_quant_3d_input(
    num_tokens: int,
    num_heads: int,
    hidden_size: int,
    dtype: torch.dtype,
) -> None:
    """A [tokens, heads, hidden] input is normalized per row of its 2-D view.

    Rows used to be strided by input.stride(0), i.e. heads * hidden.
    """
    torch.manual_seed(0)
    rows = num_tokens * num_heads
    num_groups = hidden_size // 32
    x = torch.randn(num_tokens,
                    num_heads,
                    hidden_size,
                    dtype=dtype,
                    device="xpu")
    weight = torch.randn(hidden_size, dtype=dtype, device="xpu")

    def mxfp8(inp):
        out = torch.empty(rows,
                          hidden_size,
                          dtype=torch.float8_e4m3fn,
                          device="xpu")
        scales = torch.empty(rows, num_groups, device="xpu")
        torch.ops._C.rms_norm_per_block_quant(out, inp, weight, scales, EPS,
                                              None, None, 32, False, True)
        return out.view(torch.uint8), scales

    def mxfp4(inp):
        out = torch.empty(rows,
                          hidden_size // 2,
                          dtype=torch.uint8,
                          device="xpu")
        scales = torch.empty(rows, num_groups, device="xpu")
        torch.ops._C.rms_norm_mxfp4_quant(out, inp, weight, scales, EPS, None,
                                          32)
        return out, scales

    x2d = x.reshape(rows, hidden_size)
    for op in (mxfp8, mxfp4):
        for got, want in zip(op(x), op(x2d)):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


from tests.ops.mx_utils import e8m0_bits  # noqa: E402


def _run_rms_norm_per_block_quant(x, weight, residual, group_size,
                                  is_scale_transposed, scale_dtype):
    rows, hidden = x.numel() // x.shape[-1], x.shape[-1]
    num_groups = hidden // group_size
    out = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn,
                      device=KERNEL_DEVICE)
    if is_scale_transposed:
        scales = torch.empty(num_groups, rows, dtype=scale_dtype,
                             device=KERNEL_DEVICE).t()
    else:
        scales = torch.empty(rows, num_groups, dtype=scale_dtype,
                             device=KERNEL_DEVICE)
    residual = None if residual is None else residual.clone()
    torch.ops._C.rms_norm_per_block_quant(out, x, weight, scales, EPS, None,
                                          residual, group_size,
                                          is_scale_transposed, True)
    return out, scales, residual


# group_size 32 covers the MX short-row (<= 256) and vectorized kernels, the
# others the generic per-block kernel.
@pytest.mark.parametrize("num_tokens, hidden_size", [(1, 128), (1, 4096),
                                                     (7, 256), (7, 5120),
                                                     (83, 1536), (2048, 4096)])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("is_scale_transposed", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_rms_norm_per_block_quant_e8m0_scales(
    num_tokens: int,
    hidden_size: int,
    group_size: int,
    add_residual: bool,
    is_scale_transposed: bool,
    dtype: torch.dtype,
) -> None:
    """e8m0 scales hold the exponents of the float32 ue8m0 scales."""
    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden_size, dtype=dtype,
                    device=KERNEL_DEVICE)
    x[:, ::97] *= 64
    weight = torch.randn(hidden_size, dtype=dtype, device=KERNEL_DEVICE)
    residual = torch.randn_like(x) if add_residual else None

    ref_q, ref_s, ref_res = _run_rms_norm_per_block_quant(
        x, weight, residual, group_size, is_scale_transposed, torch.float32)
    q, s, res = _run_rms_norm_per_block_quant(x, weight, residual,
                                              group_size, is_scale_transposed,
                                              torch.float8_e8m0fnu)

    assert s.dtype == torch.float8_e8m0fnu
    torch.testing.assert_close(q.view(torch.uint8),
                               ref_q.view(torch.uint8),
                               rtol=0,
                               atol=0)
    torch.testing.assert_close(s.contiguous().view(torch.uint8),
                               e8m0_bits(ref_s),
                               rtol=0,
                               atol=0)
    torch.testing.assert_close(s.float(), ref_s, rtol=0, atol=0)
    if add_residual:
        torch.testing.assert_close(res, ref_res, rtol=0, atol=0)


# Packed e8m0 stores: rows with 1-2 groups (short kernel packs across rows),
# group counts that are not a multiple of 4, and scale pointers that are not
# 4-byte aligned.
@pytest.mark.parametrize("num_tokens", [1, 5, 83])
@pytest.mark.parametrize("hidden_size", [32, 64, 96, 160, 2080])
@pytest.mark.parametrize("scale_offset", [0, 1, 3])
@torch.inference_mode()
def test_rms_norm_per_block_quant_e8m0_scales_packed_edges(
        num_tokens: int, hidden_size: int, scale_offset: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16,
                    device=KERNEL_DEVICE)
    x[:, ::97] *= 64
    weight = torch.randn(hidden_size, dtype=torch.bfloat16,
                         device=KERNEL_DEVICE)
    ref_q, ref_s, _ = _run_rms_norm_per_block_quant(x, weight, None, 32,
                                                    False, torch.float32)
    num_groups = hidden_size // 32
    numel = num_tokens * num_groups
    buf = torch.full((numel + scale_offset + 4, ), 0x55, dtype=torch.uint8,
                     device=KERNEL_DEVICE)
    scales = buf[scale_offset:scale_offset + numel].view(
        torch.float8_e8m0fnu).view(num_tokens, num_groups)
    out = torch.empty_like(ref_q)
    torch.ops._C.rms_norm_per_block_quant(out, x, weight, scales, EPS, None,
                                          None, 32, False, True)
    torch.testing.assert_close(out.view(torch.uint8),
                               ref_q.view(torch.uint8),
                               rtol=0,
                               atol=0)
    torch.testing.assert_close(scales.view(torch.uint8), e8m0_bits(ref_s),
                               rtol=0,
                               atol=0)
    assert (buf[:scale_offset] == 0x55).all()
    assert (buf[scale_offset + numel:] == 0x55).all()


@torch.inference_mode()
def test_rms_norm_per_block_quant_e8m0_scales_invalid() -> None:
    x = torch.randn(4, 128, dtype=torch.bfloat16, device=KERNEL_DEVICE)
    weight = torch.ones(128, dtype=torch.bfloat16, device=KERNEL_DEVICE)
    scales = torch.empty(4, 4, dtype=torch.float8_e8m0fnu,
                         device=KERNEL_DEVICE)
    for out_dtype, ue8m0 in ((torch.float8_e4m3fn, False),
                             (torch.int8, True)):
        out = torch.empty(4, 128, dtype=out_dtype, device=KERNEL_DEVICE)
        with pytest.raises(RuntimeError, match="e8m0|ue8m0|scale_ue8m0"):
            torch.ops._C.rms_norm_per_block_quant(out, x, weight, scales, EPS,
                                                  None, None, 32, False,
                                                  ue8m0)
    with pytest.raises(RuntimeError, match="float32 or float8_e8m0fnu"):
        out = torch.empty(4, 128, dtype=torch.float8_e4m3fn,
                          device=KERNEL_DEVICE)
        torch.ops._C.rms_norm_per_block_quant(
            out, x, weight, scales.view(torch.uint8), EPS, None, None, 32,
            False, True)
    # Layout must match is_scale_transposed.
    out = torch.empty(4, 128, dtype=torch.float8_e4m3fn, device=KERNEL_DEVICE)
    strided = torch.empty(4, 8, dtype=torch.float8_e8m0fnu,
                          device=KERNEL_DEVICE)[:, ::2]
    col_major = torch.empty(4, 4, dtype=torch.float8_e8m0fnu,
                            device=KERNEL_DEVICE).t()
    for bad, transposed in ((strided, False), (col_major, False),
                            (scales, True)):
        with pytest.raises(RuntimeError, match="row-major or column-major"):
            torch.ops._C.rms_norm_per_block_quant(out, x, weight, bad, EPS,
                                                  None, None, 32, transposed,
                                                  True)
