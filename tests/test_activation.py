# SPDX-License-Identifier: Apache-2.0
import random

import pytest
import torch

from tests.allclose_default import get_default_atol, get_default_rtol
from tests.ops.activation_op import (ClampedRelu2NoMul, FastGELU,
                                     FatreluAndMul, GeluAndMul, MulAndSilu,
                                     NewGELU, QuickGELU, Relu2NoMul,
                                     SiluAndMul)
from tests.utils import KERNEL_DEVICE, opcheck, seed_everything

DTYPES = [torch.half, torch.bfloat16, torch.float]
NUM_TOKENS = [7, 83, 2048]  # Arbitrary values for testing
D = [512, 1800, 3000, 13824]  # Cover scalar and vectorized kernels
SEEDS = [0]
XPU_DEVICES = [
    f"xpu:{i}" for i in range(1 if torch.xpu.device_count() == 1 else 2)
]

#override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "num_tokens": [1],
        "d": [128],
    },
}


@pytest.mark.parametrize(
    "activation",
    ["silu_and_mul", "mul_and_silu", "gelu", "gelu_tanh", "fatrelu"])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_act_and_mul(
    activation: str,
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    seed_everything(seed)
    torch.set_default_device(device)
    x = torch.randn(num_tokens, 2 * d, dtype=dtype)
    if activation == "silu_and_mul":
        layer = SiluAndMul()
        fn = torch.ops._C.silu_and_mul
    elif activation == "mul_and_silu":
        layer = MulAndSilu()
        fn = torch.ops._C.mul_and_silu
    elif activation == "gelu":
        layer = GeluAndMul(approximate="none")
        fn = torch.ops._C.gelu_and_mul
    elif activation == "gelu_tanh":
        layer = GeluAndMul(approximate="tanh")
        fn = torch.ops._C.gelu_tanh_and_mul
    elif activation == "fatrelu":
        threshold = random.uniform(0, 1)
        layer = FatreluAndMul(threshold)
        fn = torch.ops._C.fatrelu_and_mul
    out = layer(x)
    ref_out = layer.forward_native(x)

    if activation == "fatrelu":
        torch.testing.assert_close(out, ref_out, atol=0.0, rtol=0.0)
    else:
        torch.testing.assert_close(out, ref_out, atol=1e-3, rtol=1e-3)

    d = x.shape[-1] // 2
    output_shape = (x.shape[:-1] + (d, ))
    out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    if activation == "fatrelu":
        opcheck(fn, (out, x, threshold))
    else:
        opcheck(fn, (out, x))


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("linear_beta", [-1.0, 2.0])
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_situ_and_mul(
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    linear_beta: float,
    device: str,
) -> None:
    seed_everything(0)
    beta = 1.7
    x = torch.randn(num_tokens, 2 * d, dtype=dtype, device=device)
    gate, up = x.float().chunk(2, dim=-1)
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta > 0:
        up = linear_beta * torch.tanh(up / linear_beta)
    ref_out = (gate * up).to(dtype)
    out = torch.empty_like(ref_out)

    torch.ops._C.situ_and_mul(out, x, beta, linear_beta)

    torch.testing.assert_close(
        out,
        ref_out,
        atol=get_default_atol(out),
        rtol=get_default_rtol(out),
    )
    opcheck(torch.ops._C.situ_and_mul, (out, x, beta, linear_beta))


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("odd_width", "last dimension must be positive and even"),
        ("noncontiguous_input", "input must be contiguous"),
        ("noncontiguous_output", "output must be contiguous"),
        ("wrong_output_shape", "output last dimension must be half"),
        ("wrong_output_dtype", "input and output must have the same dtype"),
    ],
)
@pytest.mark.parametrize("device", XPU_DEVICES)
def test_situ_and_mul_rejects_invalid_tensor_contract(
    case: str,
    error: str,
    device: str,
) -> None:
    x = torch.randn(2, 8, device=device)
    out = torch.empty(2, 4, device=device)
    if case == "odd_width":
        x = torch.randn(2, 7, device=device)
        out = torch.empty(2, 3, device=device)
    elif case == "noncontiguous_input":
        x = torch.randn(2, 16, device=device)[:, ::2]
    elif case == "noncontiguous_output":
        out = torch.empty(2, 8, device=device)[:, ::2]
    elif case == "wrong_output_shape":
        out = torch.empty(2, 3, device=device)
    elif case == "wrong_output_dtype":
        out = out.to(torch.bfloat16)

    with pytest.raises(RuntimeError, match=error):
        torch.ops._C.situ_and_mul(out, x, 1.7, 2.0)


@pytest.mark.parametrize("beta", [0.0, -1.0, float("nan"), float("inf")])
@pytest.mark.parametrize("device", XPU_DEVICES)
def test_situ_and_mul_rejects_invalid_beta(
    beta: float,
    device: str,
) -> None:
    x = torch.randn(2, 8, device=device)
    out = torch.empty(2, 4, device=device)

    with pytest.raises(RuntimeError, match="finite and greater than zero"):
        torch.ops._C.situ_and_mul(out, x, beta, 2.0)


@pytest.mark.parametrize(
    "linear_beta", [float("nan"), float("inf"), float("-inf")]
)
@pytest.mark.parametrize("device", XPU_DEVICES)
def test_situ_and_mul_rejects_invalid_linear_beta(
    linear_beta: float,
    device: str,
) -> None:
    x = torch.randn(2, 8, device=device)
    out = torch.empty(2, 4, device=device)

    with pytest.raises(RuntimeError, match="linear_beta must be finite"):
        torch.ops._C.situ_and_mul(out, x, 1.7, linear_beta)


@pytest.mark.parametrize("activation",
                         [(FastGELU, torch.ops._C.gelu_fast),
                          (NewGELU, torch.ops._C.gelu_new),
                          (QuickGELU, torch.ops._C.gelu_quick),
                          (Relu2NoMul, torch.ops._C.relu2_no_mul),
                          (ClampedRelu2NoMul,
                           torch.ops._C.clamped_relu2_no_mul)])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_activation(
    activation: tuple[type[torch.nn.Module], torch._ops.OpOverloadPacket],
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    seed_everything(seed)
    torch.set_default_device(device)
    x = torch.randn(num_tokens, d, dtype=dtype)
    layer = activation[0]()
    fn = activation[1]
    out = layer(x)
    ref_out = layer.forward_native(x)
    torch.testing.assert_close(out,
                               ref_out,
                               atol=get_default_atol(out),
                               rtol=get_default_rtol(out))

    out = torch.empty_like(x)
    opcheck(fn, (out, x, *getattr(layer, "opcheck_args", ())))


@pytest.mark.parametrize("limit",
                         [0.0, -1.0, float("nan"), float("inf"), 1e40, 1e-50])
def test_clamped_relu2_no_mul_rejects_invalid_limit(limit: float) -> None:
    x = torch.zeros(2, 8, device=KERNEL_DEVICE)
    out = torch.empty_like(x)

    with pytest.raises(RuntimeError, match="finite positive FP32 limit"):
        torch.ops._C.clamped_relu2_no_mul(out, x, limit)


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("wrong_output_shape", "matching input and output shapes"),
        ("wrong_output_dtype", "matching input and output dtypes"),
        ("noncontiguous_input", "contiguous input and output"),
        ("noncontiguous_output", "contiguous input and output"),
        ("wrong_output_device", "on the same XPU device"),
    ],
)
def test_clamped_relu2_no_mul_rejects_invalid_tensor_contract(
    case: str,
    error: str,
) -> None:
    x = torch.zeros(2, 8, dtype=torch.float32, device=KERNEL_DEVICE)
    out = torch.empty_like(x)
    if case == "wrong_output_shape":
        out = out.view(4, 4)
    elif case == "wrong_output_dtype":
        out = torch.empty_like(x, dtype=torch.bfloat16)
    elif case == "noncontiguous_input":
        x = torch.zeros(8, 2, dtype=x.dtype, device=x.device).T
    elif case == "noncontiguous_output":
        out = torch.empty(8, 2, dtype=x.dtype, device=x.device).T
    elif case == "wrong_output_device":
        x = x[:0]
        out = torch.empty_like(x, device="cpu")

    with pytest.raises(RuntimeError, match=error):
        torch.ops._C.clamped_relu2_no_mul(out, x, 16.0)


def test_clamped_relu2_no_mul_accepts_empty_input() -> None:
    x = torch.empty(0, 8, device=KERNEL_DEVICE)
    out = torch.empty_like(x)
    torch.ops._C.clamped_relu2_no_mul(out, x, 16.0)


def test_clamped_relu2_no_mul_preserves_nan() -> None:
    x = torch.tensor([[-128.0, float("nan"), 128.0]],
                     dtype=torch.bfloat16,
                     device=KERNEL_DEVICE)
    out = torch.empty_like(x)
    torch.ops._C.clamped_relu2_no_mul(out, x, 2.0)

    expected = x.new_tensor([[0.0, float("nan"), 4.0]])
    torch.testing.assert_close(out, expected, equal_nan=True)


@pytest.mark.parametrize("limit", [7.0, 1.0])
@pytest.mark.parametrize("alpha_beta", [(1.0, 0.0), (1.702, 1.0)])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", D)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", XPU_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_with_clamp(
    limit: float,
    alpha_beta: tuple[float, float],
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    """The clamped SwiGLU must match the eager expansion it replaces, which is
    what the DeepSeek-V4 shared expert runs today."""
    seed_everything(seed)
    torch.set_default_device(device)
    alpha, beta = alpha_beta
    # Scale up so the clamp is actually exercised on both branches.
    x = torch.randn(num_tokens, 2 * d, dtype=dtype) * 4.0

    gate = torch.clamp(x[..., :d].float(), max=limit)
    up = torch.clamp(x[..., d:].float(), min=-limit, max=limit)
    # The kernel evaluates the whole expression in fp32 and rounds once on
    # store, so the reference has to do the same: an eager half/bfloat16
    # expansion would round at every step and drift from the kernel.
    ref_out = (gate * torch.sigmoid(alpha * gate) * (up + beta)).to(dtype)

    out = torch.empty(num_tokens, d, dtype=dtype)
    torch.ops._C.silu_and_mul_with_clamp(out, x, limit, alpha, beta)
    torch.testing.assert_close(out,
                               ref_out,
                               atol=get_default_atol(ref_out),
                               rtol=get_default_rtol(ref_out))

    opcheck(torch.ops._C.silu_and_mul_with_clamp,
            (out, x, limit, alpha, beta))


def _situ_ref(out, x, beta, linear_beta):
    g, u = x.float().chunk(2, dim=-1)
    gate = 0.5 * beta * torch.tanh(g / beta) * (1 + torch.tanh(g * 0.5))
    up = linear_beta * torch.tanh(u / linear_beta) if linear_beta > 0 else u
    out.copy_(gate * up)


def _no_mul_ref(fn):
    return lambda out, x: out.copy_(fn(x.float()))


# name -> (reference op, input dim multiple, masked op params, bit-exact).
# The params are (clamp_limit, alpha, beta, situ_beta, situ_linear_beta).
_C = torch.ops._C
_MASKED_ACTS = {
    "silu": (_C.silu_and_mul, 2, (), True),
    "silu_with_clamp":
    (lambda o, x: _C.silu_and_mul_with_clamp(o, x, 7.0, 1.702, 1.0), 2,
     (7.0, 1.702, 1.0), True),
    "swigluoai_uninterleave":
    (lambda o, x: _C.silu_and_mul_with_clamp(o, x, 7.0, 1.702, 1.0), 2,
     (7.0, 1.702, 1.0), True),
    "gelu": (_C.gelu_and_mul, 2, (), True),
    "gelu_tanh": (_C.gelu_tanh_and_mul, 2, (), True),
    "situ": (lambda o, x: _situ_ref(o, x, 4.0, 25.0), 2, (0.0, 1.0, 0.0, 4.0,
                                                          25.0), False),
    "swigluoai": (_C.swigluoai_and_mul, 2, (7.0, 1.702), True),
    "swiglustep": (_C.swiglustep_and_mul, 2, (7.0, ), True),
    "silu_no_mul": (_no_mul_ref(torch.nn.functional.silu), 1, (), False),
    "gelu_no_mul": (_no_mul_ref(torch.nn.functional.gelu), 1, (), False),
    "gelu_tanh_no_mul":
    (_no_mul_ref(lambda x: torch.nn.functional.gelu(x, approximate="tanh")), 1,
     (), False),
    "relu2_no_mul": (_C.relu2_no_mul, 1, (), True),
    "clamped_relu2_no_mul":
    (lambda o, x: _C.clamped_relu2_no_mul(o, x, 1.5), 1, (1.5, ), True),
}


# 20000 rows exceed the capped grid, so the grid-stride loop runs more than
# once per work-group; a count past the row count or below zero must clamp.
# Odd d forces the scalar (VEC_SIZE=1) path. A list of counts selects the
# batched [E, T, D] layout with one count per expert.
@pytest.mark.parametrize("activation", list(_MASKED_ACTS))
@pytest.mark.parametrize("d", [99, 256])
@pytest.mark.parametrize("num_tokens, counts", [(83, 0), (83, 38), (83, 120),
                                                (20000, 13010),
                                                (83, [0, 38, 120, -5])])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float])
@torch.inference_mode()
def test_masked_moe_activation(activation: str, d: int, num_tokens: int,
                               counts, dtype: torch.dtype) -> None:
    """Only each expert's valid row prefix is written."""
    seed_everything(0)
    op, in_mult, params, exact = _MASKED_ACTS[activation]
    counts = counts if isinstance(counts, list) else [counts]
    batched = len(counts) > 1
    lead = (len(counts), num_tokens) if batched else (num_tokens, )
    x = torch.randn(*lead, in_mult * d, dtype=dtype, device=KERNEL_DEVICE)
    ref = torch.empty(*lead, d, dtype=dtype, device=KERNEL_DEVICE)
    op(ref.view(-1, d), x.clone().view(-1, in_mult * d))
    out = torch.full_like(ref, 1024.0)
    valid = torch.tensor(counts, dtype=torch.int32, device=KERNEL_DEVICE)
    torch.ops._C.masked_moe_activation(out, x.clone(), valid, activation,
                                       *params)
    tol = {} if not exact else {"rtol": 0, "atol": 0}
    for e, count in enumerate(counts):
        o, r = (out[e], ref[e]) if batched else (out, ref)
        rows = max(0, min(count, num_tokens))
        torch.testing.assert_close(o[:rows], r[:rows], **tol)
        assert bool((o[rows:] == 1024.0).all())


# A one-element storage offset keeps d divisible by the vector width but
# breaks the 16-byte alignment the vectorized path needs.
@pytest.mark.parametrize("activation", ["silu", "silu_no_mul"])
@pytest.mark.parametrize("misaligned", ["input", "out"])
@torch.inference_mode()
def test_masked_moe_activation_misaligned(activation: str,
                                          misaligned: str) -> None:
    seed_everything(0)
    op, in_mult, params, _ = _MASKED_ACTS[activation]
    num_tokens, d, count = 83, 256, 38
    x_buf = torch.randn(num_tokens * in_mult * d + 1,
                        dtype=torch.bfloat16,
                        device=KERNEL_DEVICE)
    out_buf = torch.full((num_tokens * d + 1, ),
                         1024.0,
                         dtype=torch.bfloat16,
                         device=KERNEL_DEVICE)
    x_off = 1 if misaligned == "input" else 0
    out_off = 1 if misaligned == "out" else 0
    x = x_buf[x_off:x_off + num_tokens * in_mult * d].view(
        num_tokens, in_mult * d)
    out = out_buf[out_off:out_off + num_tokens * d].view(num_tokens, d)
    ref = torch.empty(num_tokens, d, dtype=x.dtype, device=KERNEL_DEVICE)
    op(ref, x.clone())
    valid = torch.tensor([count], dtype=torch.int32, device=KERNEL_DEVICE)
    torch.ops._C.masked_moe_activation(out, x, valid, activation, *params)
    torch.testing.assert_close(out[:count], ref[:count], rtol=0, atol=0)
    assert bool((out[count:] == 1024.0).all())


@torch.inference_mode()
def test_masked_moe_activation_rejects_out_on_other_device() -> None:
    x = torch.randn(4, 64, dtype=torch.bfloat16, device=KERNEL_DEVICE)
    out = torch.empty(4, 32, dtype=torch.bfloat16)
    valid = torch.tensor([2], dtype=torch.int32, device=KERNEL_DEVICE)
    with pytest.raises(RuntimeError, match="same XPU device"):
        torch.ops._C.masked_moe_activation(out, x, valid, "silu")
