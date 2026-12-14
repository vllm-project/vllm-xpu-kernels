# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

import tests.register_ops as ops
from tests.ops.mx_utils import e8m0_bits
from tests.utils import REF_DEVICE, seed_everything

DEVICE = REF_DEVICE
DTYPES = [torch.float16, torch.bfloat16]
QUANT_DTYPES = [torch.float8_e4m3fn, torch.float8_e5m2]
APPROXIMATE_MODES = ["none", "tanh"]
IS_SCALE_TRANSPOSED = [False, True]

XPU_DEVICES = [
    f"xpu:{i}" for i in range(min(torch.xpu.device_count(), 2))
] or ["xpu:0"]

pytestmark = pytest.mark.skipif(
    torch.xpu.device_count() == 0,
    reason="fused_gelu_mxfp8_quant tests require XPU",
)

MINI_PYTEST_PARAMS = {
    "test_fused_gelu_mxfp8_quant": {
        "num_tokens, hidden_size": [(1, 32), (7, 96)],
        "dtype": [torch.bfloat16],
        "quant_dtype": [torch.float8_e4m3fn],
        "device": [XPU_DEVICES[0]],
    },
    "test_fused_gelu_mxfp8_quant_e8m0_scales": {
        "num_tokens, hidden_size": [(1, 32), (7, 96)],
        "dtype": [torch.bfloat16],
        "quant_dtype": [torch.float8_e4m3fn],
    },
    "test_fused_gelu_mxfp8_quant_e8m0_scales_unaligned": {
        "num_tokens, hidden_size": [(5, 96)],
        "scale_offset": [1],
    },
}


def _reference(
    x: torch.Tensor,
    quant_dtype: torch.dtype,
    approximate: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 GELU + 32-element MXFP8 quantization reference.

    x must already have the input dtype used by the kernel. GELU is evaluated
    in FP32 and is not rounded back to FP16/BF16 before finding group absmax.
    Returned scales are FP32 *reference values*, not the op's output dtype.
    """
    res = F.gelu(x.float(), approximate=approximate)
    grouped = res.reshape(x.shape[0], -1, 32)

    fp8_max = torch.finfo(quant_dtype).max
    min_scale = 1.0 / (fp8_max * 512.0)
    y = (grouped.abs().amax(dim=-1) / fp8_max).clamp(min=min_scale)

    # Use float64 for the reference exponent calculation to avoid a
    # float32 log2 result rounding across a power-of-two boundary.
    scales = torch.exp2(torch.ceil(torch.log2(y.double()))).float()
    q = (grouped / scales.unsqueeze(-1)).clamp(-fp8_max, fp8_max)

    return q.reshape_as(res).to(quant_dtype), scales


def _run(
    x: torch.Tensor,
    quant_dtype: torch.dtype = torch.float8_e4m3fn,
    approximate: str = "none",
    is_scale_transposed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return ops.fused_gelu_mxfp8_quant(
        x,
        quant_dtype=quant_dtype,
        approximate=approximate,
        is_scale_transposed=is_scale_transposed,
    )


def _empty_outputs(
    num_tokens: int,
    hidden_size: int,
    device: str,
    quant_dtype: torch.dtype = torch.float8_e4m3fn,
    is_scale_transposed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate outputs independently of the register_ops.py wrapper."""
    out = torch.empty(
        (num_tokens, hidden_size), device=device, dtype=quant_dtype
    )
    num_groups = hidden_size // 32

    if is_scale_transposed:
        scales = torch.empty(
            (num_groups, num_tokens),
            device=device,
            dtype=torch.float8_e8m0fnu,
        ).t()
    else:
        scales = torch.empty(
            (num_tokens, num_groups),
            device=device,
            dtype=torch.float8_e8m0fnu,
        )

    return out, scales


def _assert_reference_close(
    x: torch.Tensor,
    out: torch.Tensor,
    scales: torch.Tensor,
    quant_dtype: torch.dtype,
    approximate: str,
) -> None:
    ref_out, ref_scales = _reference(
        x.to(DEVICE), quant_dtype, approximate
    )
    actual_out = out.to(DEVICE).float()
    actual_scales = scales.contiguous().to(DEVICE).float()

    assert torch.isfinite(actual_out).all()
    assert torch.isfinite(actual_scales).all()
    assert (actual_scales > 0).all()
    log2_s = torch.log2(actual_scales)
    torch.testing.assert_close(log2_s, log2_s.round(), atol=1e-5, rtol=0)

    # MXFP8 scales are powers of two. Require direct agreement with the
    # FP32 reference scales instead of allowing a whole exponent step.
    torch.testing.assert_close(
        actual_scales,
        ref_scales,
        atol=1e-5,
        rtol=1e-5,
    )

    actual_deq = actual_out * actual_scales.repeat_interleave(32, dim=1)
    ref_deq = ref_out.float() * ref_scales.repeat_interleave(32, dim=1)
    torch.testing.assert_close(actual_deq, ref_deq, rtol=0.20, atol=0.05)


@pytest.mark.parametrize(
    "num_tokens, hidden_size",
    [
        (1, 32),
        (1, 96),
        (1, 5120),
        (7, 96),
        (16, 1024),
        (64, 2048),
        (83, 160),
        (300, 7168),
        (7176, 5120),
        (35337, 6144),
    ],
)
@pytest.mark.parametrize("approximate", APPROXIMATE_MODES)
@pytest.mark.parametrize("is_scale_transposed", IS_SCALE_TRANSPOSED)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_fused_gelu_mxfp8_quant(
    num_tokens: int,
    hidden_size: int,
    approximate: str,
    is_scale_transposed: bool,
    quant_dtype: torch.dtype,
    dtype: torch.dtype,
    device: str,
) -> None:
    """Numerics, output shapes, both modes, FP8 types and dense layouts."""
    seed_everything(0)
    torch.xpu.set_device(device)

    x_ref = torch.randn(
        (num_tokens, hidden_size), dtype=dtype, device=DEVICE
    )
    x_ref[:, ::97] *= 8

    x = x_ref.to(device)
    out, scales = _run(
        x, quant_dtype, approximate, is_scale_transposed
    )

    assert out.shape == x.shape
    assert out.dtype == quant_dtype
    assert out.is_contiguous()
    assert scales.shape == (num_tokens, hidden_size // 32)
    assert scales.dtype == torch.float8_e8m0fnu

    # For singleton dimensions, row-/column-major may both be contiguous.
    if num_tokens > 1 and hidden_size > 32:
        assert scales.is_contiguous() != is_scale_transposed
    if is_scale_transposed:
        assert scales.t().is_contiguous()

    _assert_reference_close(
        x_ref, out, scales, quant_dtype, approximate
    )


@pytest.mark.parametrize("approximate", APPROXIMATE_MODES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("hidden_size", [32, 96, 160, 1024])
@pytest.mark.parametrize("num_tokens", [0, 1, 5, 83])
@pytest.mark.parametrize("is_scale_transposed", IS_SCALE_TRANSPOSED)
@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_shapes_and_empty(
    approximate: str,
    dtype: torch.dtype,
    hidden_size: int,
    num_tokens: int,
    is_scale_transposed: bool,
) -> None:
    """Empty token dimension and incomplete final work-groups."""
    x = torch.zeros(
        (num_tokens, hidden_size), device=XPU_DEVICES[0], dtype=dtype
    )
    out, scales = _run(
        x, approximate=approximate,
        is_scale_transposed=is_scale_transposed
    )

    assert out.shape == x.shape
    assert scales.shape == (num_tokens, hidden_size // 32)
    assert scales.dtype == torch.float8_e8m0fnu
    if num_tokens:
        assert torch.count_nonzero(out.float()) == 0
        assert torch.isfinite(scales.float()).all()


@pytest.mark.parametrize("approximate", APPROXIMATE_MODES)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("is_scale_transposed", IS_SCALE_TRANSPOSED)
@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_zero_input(
    approximate: str,
    quant_dtype: torch.dtype,
    dtype: torch.dtype,
    is_scale_transposed: bool,
) -> None:
    """Zero groups use the minimum power-of-two scale, encoded as e8m0."""
    x = torch.zeros((5, 96), device=XPU_DEVICES[0], dtype=dtype)
    out, scales = _run(
        x, quant_dtype, approximate, is_scale_transposed
    )
    _, ref_scales = _reference(
        x.to(DEVICE), quant_dtype, approximate
    )

    assert torch.count_nonzero(out.float()) == 0
    torch.testing.assert_close(
        scales.contiguous().view(torch.uint8).to(DEVICE),
        e8m0_bits(ref_scales),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "num_tokens, hidden_size",
    [(1, 32), (1, 96), (5, 160), (83, 96)],
)
@pytest.mark.parametrize("approximate", APPROXIMATE_MODES)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("is_scale_transposed", IS_SCALE_TRANSPOSED)
@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_tail_groups(
    num_tokens: int,
    hidden_size: int,
    approximate: str,
    quant_dtype: torch.dtype,
    dtype: torch.dtype,
    is_scale_transposed: bool,
) -> None:
    """One, three and five groups per row; short final work-group."""
    seed_everything(3)
    x = torch.randn(
        (num_tokens, hidden_size),
        device=XPU_DEVICES[0],
        dtype=dtype,
    )
    out, scales = _run(
        x, quant_dtype, approximate, is_scale_transposed
    )

    assert out.shape == x.shape
    assert scales.shape == (num_tokens, hidden_size // 32)
    _assert_reference_close(
        x, out, scales, quant_dtype, approximate
    )


@pytest.mark.parametrize(
    "num_tokens, hidden_size",
    [(1, 32), (1, 1536), (7, 96), (83, 160), (83, 1024)],
)
@pytest.mark.parametrize("approximate", APPROXIMATE_MODES)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("is_scale_transposed", IS_SCALE_TRANSPOSED)
@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_e8m0_scales(
    num_tokens: int,
    hidden_size: int,
    approximate: str,
    quant_dtype: torch.dtype,
    dtype: torch.dtype,
    is_scale_transposed: bool,
) -> None:
    """Check e8m0 storage, including the transposed scale layout."""
    seed_everything(1)
    x = torch.randn(
        (num_tokens, hidden_size),
        device=XPU_DEVICES[0],
        dtype=dtype,
    )
    x[:, ::97] *= 8

    out, scales = _run(
        x, quant_dtype, approximate, is_scale_transposed
    )
    _, ref_scales = _reference(
        x.to(DEVICE), quant_dtype, approximate
    )

    actual_scales = scales.contiguous().to(DEVICE).float()
    log2_s = torch.log2(actual_scales)
    torch.testing.assert_close(log2_s, log2_s.round(), atol=1e-5, rtol=0)
    torch.testing.assert_close(
        actual_scales,
        ref_scales,
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.isfinite(out.float()).all()

    # Decoding the stored e8m0 bytes must agree with treating the tensor
    # as e8m0 values. Check the bytes against their decoded FP32 exponents,
    # independently of erf/tanh reference rounding.
    torch.testing.assert_close(
        scales.contiguous().view(torch.uint8).to(DEVICE),
        e8m0_bits(actual_scales),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "num_tokens, hidden_size",
    [(1, 32), (1, 96), (5, 1536), (83, 160)],
)
@pytest.mark.parametrize("scale_offset", [1, 3])
@pytest.mark.parametrize("approximate", APPROXIMATE_MODES)
@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_e8m0_scales_unaligned(
    num_tokens: int,
    hidden_size: int,
    scale_offset: int,
    approximate: str,
) -> None:
    """Packed scale-store fallback must not corrupt surrounding bytes."""
    seed_everything(2)
    device = XPU_DEVICES[0]
    x = torch.randn(
        (num_tokens, hidden_size),
        device=device,
        dtype=torch.bfloat16,
    )
    ref_q, ref_s = _run(x, approximate=approximate)

    num_groups = hidden_size // 32
    count = num_tokens * num_groups
    buf = torch.full(
        (count + scale_offset + 4,),
        0x55,
        dtype=torch.uint8,
        device=device,
    )
    scales = buf[scale_offset:scale_offset + count].view(
        torch.float8_e8m0fnu
    ).view(num_tokens, num_groups)
    out = torch.empty_like(ref_q)

    torch.ops._C.fused_gelu_mxfp8_quant(
        out, x, scales, 32, approximate, False
    )

    torch.testing.assert_close(
        out.view(torch.uint8).to(DEVICE),
        ref_q.view(torch.uint8).to(DEVICE),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        scales.view(torch.uint8).to(DEVICE),
        ref_s.view(torch.uint8).to(DEVICE),
        rtol=0,
        atol=0,
    )
    assert (buf[:scale_offset] == 0x55).all().item()
    assert (buf[scale_offset + count:] == 0x55).all().item()


@pytest.mark.parametrize("approximate", APPROXIMATE_MODES)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_signed_values(
    approximate: str,
    quant_dtype: torch.dtype,
    dtype: torch.dtype,
) -> None:
    """Both GELU modes on negative, near-zero and positive inputs."""
    values = torch.tensor(
        [-8.0, -4.0, -2.0, -1.5, -0.5, -0.01,
         0.0, 0.01, 0.5, 1.5, 4.0, 8.0],
        dtype=dtype,
        device=XPU_DEVICES[0],
    )
    x = values.repeat(32)[:320].reshape(1, 320)

    out, scales = _run(x, quant_dtype, approximate)
    _assert_reference_close(
        x, out, scales, quant_dtype, approximate
    )


@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_schema_defaults() -> None:
    """Omitting mode/layout selects 'none' and row-major."""
    device = XPU_DEVICES[0]
    x = torch.randn((7, 96), device=device, dtype=torch.bfloat16)
    out, scales = _empty_outputs(7, 96, device)

    torch.ops._C.fused_gelu_mxfp8_quant(out, x, scales, 32)
    explicit_q, explicit_s = _run(x, approximate="none")

    torch.testing.assert_close(
        out.view(torch.uint8),
        explicit_q.view(torch.uint8),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        scales.view(torch.uint8),
        explicit_s.view(torch.uint8),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("bad_mode", ["", "erf", "fast", "TANH"])
@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_invalid_mode(
    bad_mode: str,
) -> None:
    device = XPU_DEVICES[0]
    x = torch.zeros((4, 128), device=device, dtype=torch.bfloat16)
    out, scales = _empty_outputs(4, 128, device)

    with pytest.raises(RuntimeError, match="approximate"):
        torch.ops._C.fused_gelu_mxfp8_quant(
            out, x, scales, 32, bad_mode, False
        )


@pytest.mark.parametrize("bad_group_size", [0, 16, 64, 128])
@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_invalid_group_size(
    bad_group_size: int,
) -> None:
    device = XPU_DEVICES[0]
    x = torch.zeros((4, 128), device=device, dtype=torch.bfloat16)
    out, scales = _empty_outputs(4, 128, device)

    with pytest.raises(RuntimeError, match="group_size"):
        torch.ops._C.fused_gelu_mxfp8_quant(
            out, x, scales, bad_group_size
        )


@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_invalid_shapes_and_dtypes() -> None:
    device = XPU_DEVICES[0]
    x = torch.zeros((4, 128), device=device, dtype=torch.bfloat16)
    out, scales = _empty_outputs(4, 128, device)

    cases = [
        (
            torch.zeros((4, 128), device=device, dtype=torch.float32),
            out,
            scales,
            "input must be",
        ),
        (
            x,
            torch.empty((4, 128), device=device, dtype=torch.float32),
            scales,
            "out must be",
        ),
        (
            x,
            out,
            torch.empty((4, 4), device=device, dtype=torch.float32),
            "scales must be float8_e8m0fnu",
        ),
        (
            x,
            torch.empty((4, 96), device=device,
                        dtype=torch.float8_e4m3fn),
            scales,
            "same shape",
        ),
        (
            torch.zeros((4, 100), device=device, dtype=torch.bfloat16),
            torch.empty((4, 100), device=device,
                        dtype=torch.float8_e4m3fn),
            torch.empty((4, 3), device=device,
                        dtype=torch.float8_e8m0fnu),
            "hidden_size",
        ),
        (
            x.unsqueeze(0),
            out,
            scales,
            "2-dimensional",
        ),
        (
            x,
            out,
            torch.empty((4, 5), device=device,
                        dtype=torch.float8_e8m0fnu),
            "logical shape",
        ),
        (
            x,
            out,
            torch.empty((5, 4), device=device,
                        dtype=torch.float8_e8m0fnu),
            "logical shape",
        ),
    ]

    for bad_input, bad_out, bad_scales, message in cases:
        with pytest.raises(RuntimeError, match=message):
            torch.ops._C.fused_gelu_mxfp8_quant(
                bad_out, bad_input, bad_scales, 32
            )


@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_invalid_layouts() -> None:
    device = XPU_DEVICES[0]
    x = torch.zeros((5, 128), device=device, dtype=torch.bfloat16)
    out, row_major = _empty_outputs(5, 128, device)
    _, col_major = _empty_outputs(
        5, 128, device, is_scale_transposed=True
    )
    strided = torch.empty(
        (5, 8), device=device, dtype=torch.float8_e8m0fnu
    )[:, ::2]

    for bad_scales, transposed in [
        (strided, False),
        (strided, True),
        (col_major, False),
        (row_major, True),
    ]:
        with pytest.raises(RuntimeError, match="layout"):
            torch.ops._C.fused_gelu_mxfp8_quant(
                out, x, bad_scales, 32, "none", transposed
            )

    noncontiguous_input = torch.empty(
        (5, 256), device=device, dtype=torch.bfloat16
    )[:, ::2]
    with pytest.raises(RuntimeError, match="contiguous"):
        torch.ops._C.fused_gelu_mxfp8_quant(
            out, noncontiguous_input, row_major, 32
        )

    noncontiguous_out = torch.empty(
        (5, 256), device=device, dtype=torch.float8_e4m3fn
    )[:, ::2]
    with pytest.raises(RuntimeError, match="contiguous"):
        torch.ops._C.fused_gelu_mxfp8_quant(
            noncontiguous_out, x, row_major, 32
        )


@torch.inference_mode()
def test_fused_gelu_mxfp8_quant_invalid_empty_width() -> None:
    device = XPU_DEVICES[0]
    x = torch.empty((0, 0), device=device, dtype=torch.bfloat16)
    out = torch.empty(
        (0, 0), device=device, dtype=torch.float8_e4m3fn
    )
    scales = torch.empty(
        (0, 0), device=device, dtype=torch.float8_e8m0fnu
    )

    with pytest.raises(RuntimeError, match="hidden_size"):
        torch.ops._C.fused_gelu_mxfp8_quant(
            out, x, scales, 32
        )
