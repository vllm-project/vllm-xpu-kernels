# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm_xpu_kernels._C  # noqa: F401
from tests.ops.layernorm_op import RMSNormGated
from tests.utils import opcheck

DTYPES = [torch.half, torch.bfloat16]
NUM_TOKENS = [1, 7, 83, 4096]
# 128 is the KDA/GDN head_dim (hits the multi-row path); the odd sizes exercise
# the scalar fallback and the single-row vectorized path.
HIDDEN_SIZES = [8, 128, 769, 5120, 8199]
ACTIVATIONS = ["sigmoid", "swish"]
HAS_WEIGHT = [False, True]
SEEDS = [0]
XPU_DEVICES = [
    f"xpu:{i}" for i in range(min(2, torch.xpu.device_count()))
] if torch.xpu.is_available() else []

# override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "num_tokens": [7],
        "hidden_size": [128],
    },
}


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("has_weight", HAS_WEIGHT)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_rms_norm_gated(
    num_tokens: int,
    hidden_size: int,
    activation: str,
    has_weight: bool,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    torch.manual_seed(seed)

    layer = RMSNormGated(hidden_size,
                         activation=activation,
                         has_weight=has_weight).to(device=device, dtype=dtype)
    if has_weight:
        layer.weight.data.normal_(mean=1.0, std=0.1)

    scale = 1 / (2 * hidden_size)
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device) * scale
    gate = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)

    ref_out = layer.forward_native(x, gate)
    out = layer(x, gate)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)

    weight = layer.weight.data if has_weight else None
    opcheck(
        torch.ops._C.fused_rms_norm_gated,
        (out, x, gate, weight, layer.variance_epsilon, activation),
    )


@pytest.mark.parametrize("num_tokens", [1, 5, 32])
@pytest.mark.parametrize("num_heads", [4, 32])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_rms_norm_gated_per_head(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    activation: str,
    dtype: torch.dtype,
    device: str,
) -> None:
    """Per-(token, head) normalization with a head_dim weight, i.e. how the
    linear-attention output norm is applied."""
    torch.manual_seed(0)

    layer = RMSNormGated(head_dim, activation=activation).to(device=device,
                                                             dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)

    x = torch.randn(num_tokens, num_heads, head_dim, device=device,
                    dtype=dtype)
    gate = torch.randn(num_tokens, num_heads, head_dim, device=device,
                       dtype=dtype)

    ref_out = layer.forward_native(x, gate)
    out = layer(x, gate)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_rms_norm_gated_strided(activation: str, dtype: torch.dtype) -> None:
    """The gate typically arrives as a slice of a fused projection, so both
    input and gate may be non-contiguous views."""
    torch.manual_seed(0)

    num_tokens, num_heads, head_dim = 17, 8, 128
    layer = RMSNormGated(head_dim, activation=activation).to(device="xpu",
                                                             dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)

    fused = torch.randn(num_tokens, 2 * num_heads * head_dim, device="xpu",
                        dtype=dtype)
    x, gate = fused.split([num_heads * head_dim] * 2, dim=-1)
    x = x.view(num_tokens, num_heads, head_dim)
    gate = gate.view(num_tokens, num_heads, head_dim)
    assert not x.is_contiguous()

    ref_out = layer.forward_native(x, gate)
    out = layer(x, gate)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "layout",
    [
        # Kimi's output gate: a head-split slice of a wider projection.
        "row-strided-heads",
        # Same, with a row pitch that breaks the vectorized loads.
        "odd-pitch-heads",
        # A plain 2D slice.
        "row-strided-2d",
        # Leading dims that do not collapse to two levels.
        "permuted",
    ],
)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_rms_norm_gated_reads_strided_rows_in_place(layout: str,
                                                    dtype: torch.dtype):
    """Strided ``input``/``gate`` must give exactly what their dense copies
    give, whether the op reads them in place or has to fall back to a copy."""
    torch.manual_seed(0)
    device = "xpu"
    num_tokens, num_heads, head_dim = 33, 4, 128
    hidden = num_heads * head_dim
    if layout == "permuted":
        x = torch.randn(num_heads, num_tokens, 3, head_dim, dtype=dtype,
                        device=device).permute(1, 2, 0, 3)
        gate = torch.randn_like(x)
    else:
        pitch = {"odd-pitch-heads": 2 * hidden + 3}.get(layout, 2 * hidden + 64)
        fused = torch.randn(num_tokens, pitch, dtype=dtype, device=device)
        x = fused[:, :hidden]
        gate = fused[:, hidden:2 * hidden]
        if layout != "row-strided-2d":
            x = x.view(num_tokens, num_heads, head_dim)
            gate = gate.view(num_tokens, num_heads, head_dim)
        assert not gate.is_contiguous()
    weight = torch.randn(x.shape[-1], dtype=dtype, device=device)

    results = []
    for args in ((x, gate), (x.contiguous(), gate.contiguous())):
        out = torch.empty(x.shape, dtype=dtype, device=device)
        torch.ops._C.fused_rms_norm_gated(out, *args, weight, 1e-5, "sigmoid")
        results.append(out)
    # The odd pitch takes the scalar kernel, whose reduction order differs from
    # the vectorized one the dense copy takes.
    tolerance = 1e-2 if layout == "odd-pitch-heads" else 0.0
    torch.testing.assert_close(results[0],
                               results[1],
                               atol=tolerance,
                               rtol=tolerance)


@torch.inference_mode()
def test_rms_norm_gated_rejects_unknown_activation() -> None:
    x = torch.randn(4, 128, device="xpu", dtype=torch.bfloat16)
    gate = torch.randn_like(x)
    out = torch.empty_like(x)
    with pytest.raises(RuntimeError, match="unsupported activation"):
        torch.ops._C.fused_rms_norm_gated(out, x, gate, None, 1e-5, "relu")


@pytest.mark.parametrize("shape", [(), (1, 0)])
@pytest.mark.parametrize("has_weight", HAS_WEIGHT)
@torch.inference_mode()
def test_rms_norm_gated_rejects_invalid_dimensions(shape, has_weight):
    x = torch.empty(shape, device="xpu", dtype=torch.bfloat16)
    gate = torch.empty_like(x)
    out = torch.empty_like(x)
    weight = torch.empty(0, device="xpu", dtype=x.dtype) if has_weight else None
    message = "at least one dimension" if not shape else "hidden_size"
    with pytest.raises(RuntimeError, match=message):
        torch.ops._C.fused_rms_norm_gated(out, x, gate, weight, 1e-5)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("has_weight", HAS_WEIGHT)
@torch.inference_mode()
def test_rms_norm_gated_empty_rows(dtype, activation, has_weight):
    x = torch.empty(0, 128, device="xpu", dtype=dtype)
    gate = torch.empty_like(x)
    out = torch.empty_like(x)
    weight = torch.ones(128, device="xpu", dtype=dtype) if has_weight else None
    torch.ops._C.fused_rms_norm_gated(out, x, gate, weight, 1e-5, activation)
    torch.xpu.synchronize()
    assert out.shape == x.shape
    assert out.numel() == 0


@pytest.mark.parametrize("operand", ["input", "gate", "out", "weight"])
@pytest.mark.parametrize("other_device", ["cpu", "xpu:1"])
@torch.inference_mode()
def test_rms_norm_gated_rejects_mixed_devices(operand, other_device):
    if other_device == "xpu:1" and torch.xpu.device_count() < 2:
        pytest.skip("requires two XPU devices")
    tensors = {
        name: torch.ones(2, 128, device="xpu:0", dtype=torch.bfloat16)
        for name in ("input", "gate", "out")
    }
    tensors["weight"] = torch.ones(128, device="xpu:0", dtype=torch.bfloat16)
    tensors[operand] = tensors[operand].to(other_device)
    message = ("input must be on XPU" if operand == "input"
               and other_device == "cpu" else "same device")
    with pytest.raises(RuntimeError, match=message):
        torch.ops._C.fused_rms_norm_gated(
            tensors["out"], tensors["input"], tensors["gate"],
            tensors["weight"], 1e-5)


@pytest.mark.parametrize("dtype,hidden_size", [
    (torch.bfloat16, 256),
    (torch.float16, 256),
    (torch.float32, 128),
])
@pytest.mark.parametrize("activation", ACTIVATIONS)
@torch.inference_mode()
def test_rms_norm_gated_full_sub_group_rows(dtype, hidden_size, activation):
    """Rows of exactly 32 vector lanes fill one sub-group of the multi-row
    kernel, whose reduction needs that sub-group size."""
    torch.manual_seed(0)
    layer = RMSNormGated(hidden_size, activation=activation).to(device="xpu",
                                                               dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)
    x = torch.randn(16, hidden_size, dtype=dtype, device="xpu")
    gate = torch.randn_like(x)
    torch.testing.assert_close(layer(x, gate),
                               layer.forward_native(x, gate),
                               atol=1e-2,
                               rtol=1e-2)


@pytest.mark.parametrize("operand", ["input", "gate"])
@torch.inference_mode()
def test_rms_norm_gated_in_place(operand):
    """`out` may be exactly `input` (or `gate`): vLLM normalizes in place."""
    torch.manual_seed(0)
    x = torch.randn(32, 4, 128, dtype=torch.bfloat16, device="xpu")
    gate = torch.randn_like(x)
    weight = torch.randn(128, dtype=torch.bfloat16, device="xpu")
    expected = torch.empty_like(x)
    torch.ops._C.fused_rms_norm_gated(expected, x, gate, weight, 1e-5,
                                      "sigmoid")
    out = x if operand == "input" else gate
    torch.ops._C.fused_rms_norm_gated(out, x, gate, weight, 1e-5, "sigmoid")
    torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("operand", ["input", "gate"])
@torch.inference_mode()
def test_rms_norm_gated_in_place_on_strided_slice(operand):
    """vLLM normalizes head-split slices of a row-strided projection in place
    (`out` is exactly `input`, or `gate`): a non-contiguous `out` is written
    through a dense temporary, and the rest of the projection row is left
    alone."""
    torch.manual_seed(0)
    num_tokens, num_heads, head_dim = 33, 4, 128
    hidden = num_heads * head_dim
    fused = torch.randn(num_tokens, 3 * hidden, dtype=torch.bfloat16,
                        device="xpu")
    x = fused[:, :hidden].view(num_tokens, num_heads, head_dim)
    gate = fused[:, hidden:2 * hidden].view(num_tokens, num_heads, head_dim)
    weight = torch.randn(head_dim, dtype=torch.bfloat16, device="xpu")
    expected = torch.empty(x.shape, dtype=x.dtype, device="xpu")
    torch.ops._C.fused_rms_norm_gated(expected, x.clone(), gate.clone(),
                                      weight, 1e-5, "sigmoid")
    rest = fused[:, 2 * hidden:].clone()
    out = x if operand == "input" else gate
    assert not out.is_contiguous()
    torch.ops._C.fused_rms_norm_gated(out, x, gate, weight, 1e-5, "sigmoid")
    torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)
    assert torch.equal(fused[:, 2 * hidden:], rest)


@torch.inference_mode()
def test_rms_norm_gated_overlapping_out_is_copied_first():
    """A strided operand that overlaps `out` without being `out` is read from
    a copy, so rows cannot race with each other's writes."""
    torch.manual_seed(0)
    rows, hidden = 16, 128
    buf = torch.randn(rows * hidden + hidden, dtype=torch.float16,
                      device="xpu")
    out = buf[hidden:].view(rows, hidden)
    # Same storage as `out`, shifted back by one row.
    x = torch.as_strided(buf, (rows, hidden), (hidden, 1), 0)
    gate = torch.randn(rows, hidden, dtype=torch.float16, device="xpu")
    expected = torch.empty(rows, hidden, dtype=torch.float16, device="xpu")
    torch.ops._C.fused_rms_norm_gated(expected, x.clone(), gate, None, 1e-5,
                                      "sigmoid")
    torch.ops._C.fused_rms_norm_gated(out, x, gate, None, 1e-5, "sigmoid")
    torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("out_is", ["input", "separate"])
@torch.inference_mode()
def test_rms_norm_gated_weight_aliasing_out(out_is):
    """A `weight` inside `out`'s storage is read from a copy, so rows that
    write `out` first cannot change the weight other rows still read."""
    torch.manual_seed(0)
    # Enough rows that work-groups still start after row 0 is written.
    rows, hidden = 1 << 16, 128
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="xpu")
    gate = torch.randn_like(x)
    out = x if out_is == "input" else torch.randn_like(x)
    weight = out[0]
    expected = torch.empty_like(x)
    torch.ops._C.fused_rms_norm_gated(expected, x.clone(), gate,
                                      weight.clone(), 1e-5, "sigmoid")
    torch.ops._C.fused_rms_norm_gated(out, x, gate, weight, 1e-5, "sigmoid")
    torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("operand", ["weight", "input"])
@torch.inference_mode()
def test_rms_norm_gated_weak_ref_aliasing_out(operand):
    """Overlap is judged by bytes, not storages: a `weak_ref_tensor` view
    (a `from_blob` tensor with its own storage) of `out`'s memory must still
    be read from a copy."""
    torch.manual_seed(0)
    rows, hidden = 1 << 16, 128
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="xpu")
    gate = torch.randn_like(x)
    weight = torch.randn(hidden, dtype=torch.bfloat16, device="xpu")
    if operand == "weight":
        out = torch.randn_like(x)
        weight = torch.ops._C.weak_ref_tensor(out[1])
    else:
        # `out` shifted one row ahead of `input` in the same buffer.
        buf = torch.randn((rows + 1) * hidden,
                          dtype=torch.bfloat16,
                          device="xpu")
        x = torch.ops._C.weak_ref_tensor(buf[:rows * hidden].view(rows,
                                                                  hidden))
        out = buf[hidden:].view(rows, hidden)
    expected = torch.empty_like(out)
    torch.ops._C.fused_rms_norm_gated(expected, x.clone(), gate,
                                      weight.clone(), 1e-5, "sigmoid")
    torch.ops._C.fused_rms_norm_gated(out, x, gate, weight, 1e-5, "sigmoid")
    torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)


@torch.inference_mode()
def test_rms_norm_gated_transposed_input():
    """RMSNormGated handles non-overlapping transposed inputs."""
    torch.manual_seed(0)
    layer = RMSNormGated(128, activation="sigmoid").to(device="xpu",
                                                       dtype=torch.bfloat16)
    x = torch.randn(4, 32, 128, device="xpu",
                    dtype=torch.bfloat16).transpose(0, 1)
    gate = torch.randn_like(x)
    assert not x.is_contiguous() and not torch.empty_like(x).is_contiguous()
    torch.testing.assert_close(layer(x, gate),
                               layer.forward_native(x, gate),
                               atol=1e-2,
                               rtol=1e-2)
