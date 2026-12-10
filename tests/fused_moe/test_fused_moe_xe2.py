# SPDX-License-Identifier: Apache-2.0
import gc

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401
from tests.ops.fp8_quant_op import scaled_fp8_quant
from tests.utils import format_tc, run_with_xpu_graph, seed_everything
from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available()
    or (not torch.ops._xpu_C.is_bmg(0) and not torch.ops._xpu_C.is_pvc(0)),
    reason="XE2 CUTLASS tests only run on BMG or PVC.")

DEVICE = "xpu"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("capacity,k,n", [(1, 128, 128), (32, 136, 264),
                                          (129, 256, 512), (0, 128, 128)])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("tile_m", [0, 8, 16, 32, 64, 128, 256])
def test_batched_gemm_variable_rows(dtype, capacity, k, n, has_bias, tile_m):
    """Fixed expert strides must not be confused with packed row offsets."""
    torch.manual_seed(7)
    e = 4
    a = torch.randn((e, capacity, k), device=DEVICE, dtype=dtype) / 10
    b = torch.randn((e, k, n), device=DEVICE, dtype=dtype) / 10
    bias = torch.randn(
        (e, n), device=DEVICE, dtype=dtype) / 10 if has_bias else None
    counts = torch.tensor([0, capacity, capacity // 2,
                           min(1, capacity)],
                          device=DEVICE,
                          dtype=torch.int32)
    out = torch.full((e, capacity, n), -17, device=DEVICE, dtype=dtype)
    torch.ops._xpu_C.cutlass_batched_gemm_interface(a, b, bias, out, counts,
                                                    tile_m)
    expected = torch.bmm(a.float(), b.float())
    if bias is not None:
        expected += bias.float().unsqueeze(1)
    valid = torch.arange(capacity, device=DEVICE)[None, :] < counts[:, None]
    expected = torch.where(valid[:, :, None], expected.to(dtype), -17)
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize("tile_m", [0, 8, 64, 128, 256])
def test_batched_gemm_graph_changing_counts(tile_m):
    """Replay must use live device counts, including newly empty experts."""
    torch.manual_seed(8)
    capacity = 1025
    a = torch.randn(
        (4, capacity, 128), device=DEVICE, dtype=torch.bfloat16) / 10
    b = torch.randn((4, 128, 256), device=DEVICE, dtype=torch.bfloat16) / 10
    out = torch.empty((4, capacity, 256), device=DEVICE, dtype=a.dtype)
    counts = torch.full((4, ), capacity, device=DEVICE, dtype=torch.int32)

    def run():
        out.zero_()
        torch.ops._xpu_C.cutlass_batched_gemm_interface(
            a, b, None, out, counts, tile_m)

    stream = torch.xpu.Stream()
    stream.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(stream):
        run()
    torch.xpu.current_stream().wait_stream(stream)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        run()
    for values in ([0, 1, 17, capacity], [capacity, 0, 2, 0], [0, 0, 0, 0]):
        counts.copy_(torch.tensor(values, device=DEVICE, dtype=torch.int32))
        graph.replay()
        valid = torch.arange(capacity, device=DEVICE)[None, :] < counts[:,
                                                                        None]
        expected = torch.bmm(a.float(), b.float()).to(a.dtype)
        expected.masked_fill_(~valid[:, :, None], 0)
        torch.testing.assert_close(out, expected, atol=2e-3, rtol=2e-2)


def test_batched_gemm_rejects_invalid_metadata():
    a = torch.empty((2, 4, 128), device=DEVICE, dtype=torch.bfloat16)
    b = torch.empty((2, 128, 128), device=DEVICE, dtype=a.dtype)
    out = torch.empty_like(a)
    counts = torch.full((2, ), 4, device=DEVICE, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="int32"):
        torch.ops._xpu_C.cutlass_batched_gemm_interface(
            a, b, None, out, counts)
    with pytest.raises(RuntimeError, match="same FP16 or BF16 dtype"):
        torch.ops._xpu_C.cutlass_batched_gemm_interface(
            a, b.float(), None, out, counts.int())
    with pytest.raises(RuntimeError, match="tile_m"):
        torch.ops._xpu_C.cutlass_batched_gemm_interface(
            a, b, None, out, counts.int(), 7)


@pytest.mark.parametrize(
    "misaligned",
    ["input", "weight", "output", "input_stride", "output_stride"])
def test_batched_gemm_rejects_unaligned_surfaces(misaligned):
    capacity = 37 if misaligned.endswith("_stride") else 32
    k = 136 if misaligned == "input_stride" else 128
    n = 264 if misaligned == "output_stride" else 256
    shapes = {
        "input": (2, capacity, k),
        "weight": (2, k, n),
        "output": (2, capacity, n)
    }
    tensors = {}
    for name, shape in shapes.items():
        if name == misaligned:
            size = shape[0] * shape[1] * shape[2]
            tensors[name] = torch.zeros(size + 8,
                                        device=DEVICE,
                                        dtype=torch.bfloat16)[8:].view(shape)
        else:
            tensors[name] = torch.zeros(shape,
                                        device=DEVICE,
                                        dtype=torch.bfloat16)
    counts = torch.full((2, ), capacity, device=DEVICE, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="64-byte"):
        torch.ops._xpu_C.cutlass_batched_gemm_interface(
            tensors["input"], tensors["weight"], None, tensors["output"],
            counts, 64)


# shape for Llama-4-scout
FUSED_MOE_MNK_FACTORS = [
    (1, 5120, 8192),
    (4, 5120, 8192),
    (16, 5120, 8192),
    (8192, 5120, 8192),
]
NUM_EXPERTS = [16]
TOP_KS = [1]
EP_RANK = [0, 1, 2, 3]
EP_SIZE = [4]

# override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "m,n,k": [(1, 256, 128)],
        "e": [2],
        "topk": [1],
        "dtype": [torch.bfloat16],
        "has_bias": [True],
    },
}


def dequantize_uint4(qweight, scales, group_size):
    import numpy as np
    k = qweight.shape[1] * 2
    n = qweight.shape[0]
    unpack_idx = np.array([0, 1])
    data = qweight[:, [i // 2 for i in range(k)]]
    shift = (torch.tensor(unpack_idx[[i % 2 for i in range(k)]],
                          dtype=torch.int32,
                          device="xpu")[None, :].expand([n, -1]) * 4)
    dst_data = (data >> shift) & 0xF
    expand_scales = scales[:, [i // group_size for i in range(k)]]
    weight_16 = (dst_data - 8) * expand_scales

    return weight_16.to(scales.dtype)


def dequantize_mxfp4(qweight, scales, group_size, dtype):
    import numpy as np
    k = qweight.shape[1] * 2
    n = qweight.shape[0]
    unpack_idx = np.array([0, 1])
    data = qweight[:, [i // 2 for i in range(k)]]
    shift = (torch.tensor(unpack_idx[[i % 2 for i in range(k)]],
                          dtype=torch.int32,
                          device="xpu")[None, :].expand([n, -1]) * 4)
    dst_data = (data >> shift) & 0xF

    table = torch.tensor([
        +0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
                         dtype=dtype,
                         device="xpu")
    dst_data = table[dst_data]
    expand_scales = scales[:, [i // group_size for i in range(k)]]
    dst_scale = (expand_scales.to(torch.int32) << 7).to(torch.uint16).view(
        torch.bfloat16).to(dtype)
    weight_16 = dst_data * dst_scale

    return weight_16.to(dtype)


def ref_fused_moe(x,
                  w13,
                  w13_bias,
                  w2,
                  w2_bias,
                  flat_expert_weights,
                  flat_expert_indices,
                  num_per_tok,
                  activation,
                  num_experts,
                  ep_rank=0,
                  ep_size=1,
                  gemm1_clamp_limit=None):
    if activation == "silu":
        act_fn = torch.nn.SiLU()
        linear_fn = lambda up: up
    elif activation == "situ":

        def situ(gate):
            return 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)

        def situ_linear(up):
            return 25.0 * torch.tanh(up / 25.0)

        act_fn = situ
        linear_fn = situ_linear
    else:
        raise ValueError(f"Unsupported reference activation: {activation}")

    expert_start_id = num_experts * ep_rank
    expert_end_id = expert_start_id + num_experts
    expert_cache = torch.zeros_like(x)
    idxs = flat_expert_indices.argsort()
    counts = flat_expert_indices.bincount().cpu().numpy()
    tokens_per_expert = counts.cumsum()
    token_idxs = idxs // num_per_tok
    for expert_id, end_idx in enumerate(tokens_per_expert):
        start_idx = 0 if expert_id == 0 else tokens_per_expert[expert_id - 1]
        if (start_idx == end_idx) or (expert_id
                                      < expert_start_id) or (expert_id
                                                             >= expert_end_id):
            continue
        exp_token_idxs = token_idxs[start_idx:end_idx]
        expert_tokens = x[exp_token_idxs]

        expert_w13 = w13[expert_id, :, :]
        w1, w3 = torch.split(expert_w13,
                             int(list(expert_w13.shape)[0] / 2),
                             dim=0)
        if w13_bias is not None:
            w1_bias, w3_bias = w13_bias[expert_id, :].chunk(2)
        gemm1 = (expert_tokens.to(torch.float32) @ w1.T.to(torch.float32))
        if w13_bias is not None:
            gemm1 += w1_bias.to(torch.float32)
        up = (expert_tokens.to(torch.float32) @ w3.T.to(torch.float32))
        if w13_bias is not None:
            up += w3_bias.to(torch.float32)
        if gemm1_clamp_limit is not None and gemm1_clamp_limit > 0:
            gemm1.clamp_(max=gemm1_clamp_limit)
            up.clamp_(min=-gemm1_clamp_limit, max=gemm1_clamp_limit)
        gate = act_fn(gemm1)
        up = linear_fn(up)
        expert_out = ((gate * up) @ w2[expert_id, :, :].T.to(torch.float32))
        if w2_bias is not None:
            expert_out += w2_bias[expert_id, :].to(torch.float32)
        expert_out = expert_out.to(x.dtype)
        expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])
        expert_cache.scatter_reduce_(0,
                                     exp_token_idxs.view(-1, 1).repeat(
                                         1, x.shape[-1]),
                                     expert_out,
                                     reduce='sum')

    return expert_cache


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("w_dtype",
                         [torch.float8_e5m2, torch.float8_e4m3fn, None],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("activation", ["silu", "situ"])
@pytest.mark.parametrize("use_graph", [False, True])
def test_fused_moe(m, n, k, e, topk, dtype, w_dtype, has_bias, activation,
                   use_graph):
    seed_everything(7)

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = torch.randn((num_experts, 2 * intermediate_size, hidden_size),
                      device=DEVICE,
                      dtype=dtype) / 16
    w2 = torch.randn((num_experts, hidden_size, intermediate_size),
                     device=DEVICE,
                     dtype=dtype) / 16
    ref_a = a.clone()

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    if w_dtype is not None:
        w13_fp8 = torch.empty_like(w13, dtype=w_dtype)
        w2_fp8 = torch.empty_like(w2, dtype=w_dtype)

        # scale
        random_exponents = torch.randint(-3, 4, (num_experts, ), device=DEVICE)
        w13_scales = torch.pow(2.0, random_exponents.float())
        random_exponents = torch.randint(-3, 4, (num_experts, ), device=DEVICE)
        w2_scales = torch.pow(2.0, random_exponents.float())

        for i in range(num_experts):
            w13_fp8[i], _ = scaled_fp8_quant(w13[i],
                                             w13_scales[i].to(torch.float32),
                                             False,
                                             False,
                                             fp8_dtype=w_dtype)
            w2_fp8[i], _ = scaled_fp8_quant(w2[i],
                                            w2_scales[i].to(torch.float32),
                                            False,
                                            False,
                                            fp8_dtype=w_dtype)
        w13 = w13_fp8
        w2 = w2_fp8

        ref_w13 = torch.empty_like(w13_fp8, dtype=dtype)
        ref_w2 = torch.empty_like(w2_fp8, dtype=dtype)
        for i in range(num_experts):
            ref_w13[i] = w13_fp8[i].to(dtype) * w13_scales[i]
            ref_w2[i] = w2_fp8[i].to(dtype) * w2_scales[i]
    else:
        w13_scales = None
        w2_scales = None
        ref_w13 = w13
        ref_w2 = w2

    ref_out = ref_fused_moe(
        ref_a,
        ref_w13,
        w13_bias,
        ref_w2,
        w2_bias,
        flat_expert_weights,
        flat_expert_indices,
        topk,
        activation,
        e,
    )

    fused_moe_impl = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=w13_bias,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=w2_bias,
        n_experts_per_token=topk,
        activation=activation,
        num_experts=e,
        activation_situ_beta=4.0 if activation == "situ" else None,
        activation_situ_linear_beta=(25.0 if activation == "situ" else None),
    )
    fused_moe_impl.prepack_weights()

    def run(hidden_states, topk_weights, topk_ids, impl=fused_moe_impl):
        output = torch.empty_like(ref_out)
        impl.apply(
            output=output,
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
        )
        return output

    # Under graph, routing is zeroed during capture (all tokens -> expert 0).
    moe_inputs = [a, expert_scores, expert_indices]
    output = (run_with_xpu_graph(run, moe_inputs) if use_graph else run(
        *moe_inputs))

    if dtype == torch.float16:
        rtol = 1e-2
        atol = 1e-2
    else:
        rtol = 2e-2
        atol = 2e-2
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)
    del fused_moe_impl


@pytest.mark.parametrize("m,n,k", [(1, 256, 128), (16, 256, 128)])
@pytest.mark.parametrize("e", [4])
@pytest.mark.parametrize("topk", [1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
def test_fused_moe_hooks(m, n, k, e, topk, dtype):
    """Hooks adding biases to the grouped GEMM outputs must match a
    reference that applies the same biases inside the experts."""
    seed_everything(7)

    a = torch.randn((m, n), device=DEVICE, dtype=dtype) / 16
    w13 = torch.randn((e, 2 * k, n), device=DEVICE, dtype=dtype) / 16
    w2 = torch.randn((e, n, k), device=DEVICE, dtype=dtype) / 16
    w13_bias = torch.randn((e, 2 * k), device=DEVICE, dtype=dtype) / 16
    w2_bias = torch.randn((e, n), device=DEVICE, dtype=dtype) / 16

    scores = torch.randn((m, e), device=DEVICE, dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    ref_out = ref_fused_moe(
        a.clone(),
        w13,
        w13_bias,
        w2,
        w2_bias,
        expert_scores.view(-1, 1),
        expert_indices.view(-1),
        topk,
        "silu",
        e,
    )

    fused_moe_impl = XpuFusedMoe(
        w13=w13,
        w13_scales=None,
        w13_bias=None,
        w2=w2,
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
    )
    fused_moe_impl.prepack_weights()

    flat_experts = expert_indices.view(-1).long()
    calls = []

    def activation_hook(gemm1_output, row_map):
        calls.append(("act", tuple(gemm1_output.shape), tuple(row_map.shape)))
        gemm1_output[row_map.view(-1).long()] += w13_bias[flat_experts]

    def output_hook(gemm2_output, act_output, row_map):
        calls.append(("out", tuple(gemm2_output.shape), tuple(row_map.shape)))
        assert act_output.shape == (m * topk, k)
        gemm2_output[row_map.view(-1).long()] += w2_bias[flat_experts]

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
        activation_hook=activation_hook,
        output_hook=output_hook,
    )

    assert calls == [
        ("act", (m * topk, 2 * k), (m, topk)),
        ("out", (m * topk, n), (m, topk)),
    ]
    rtol, atol = (1e-2, 1e-2) if dtype == torch.float16 else (2e-2, 2e-2)
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)
    del fused_moe_impl


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_int4(m, n, k, e, topk, dtype, has_bias):
    seed_everything(7)
    torch.xpu.empty_cache()
    gc.collect()

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    group_size = 128

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = (torch.randint(
        0,
        0xff, [num_experts, 2 * intermediate_size, hidden_size // 2],
        device=DEVICE)).to(torch.uint8)
    w2 = (torch.randint(0,
                        0xff,
                        [num_experts, hidden_size, intermediate_size // 2],
                        device=DEVICE)).to(torch.uint8)
    ref_a = a.clone()

    # scale
    group_num_13 = hidden_size // group_size
    group_num_2 = intermediate_size // group_size
    assert hidden_size % group_size == 0, \
        "hidden_size must be divisible by group_size"
    assert intermediate_size % group_size == 0, \
        "intermediate_size must be divisible by group_size"
    random_exponents = torch.randint(
        -5,
        -4, (num_experts, 2 * intermediate_size, group_num_13),
        device=DEVICE)
    w13_scales = torch.pow(2.0, random_exponents.float()).to(dtype)
    random_exponents = torch.randint(-5,
                                     -4,
                                     (num_experts, hidden_size, group_num_2),
                                     device=DEVICE)
    w2_scales = torch.pow(2.0, random_exponents.float()).to(dtype)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        ref_13[i] = dequantize_uint4(w13[i], w13_scales[i], group_size)
        ref_2[i] = dequantize_uint4(w2[i], w2_scales[i], group_size)

    ref_out = ref_fused_moe(ref_a, ref_13, w13_bias, ref_2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e)

    fused_moe_impl = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=w13_bias,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=w2_bias,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
    )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    if dtype == torch.float16:
        rtol = 2e-2
        atol = 2e-2
    else:
        rtol = 2e-1
        atol = 2e-1
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_fused_moe_mxfp4(m, n, k, e, topk, dtype, has_bias, activation):
    seed_everything(7)

    torch.xpu.empty_cache()
    gc.collect()

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    group_size = 32

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = (torch.randint(
        0,
        0xff, [num_experts, 2 * intermediate_size, hidden_size // 2],
        device=DEVICE)).to(torch.uint8)
    w2 = (torch.randint(0,
                        0xff,
                        [num_experts, hidden_size, intermediate_size // 2],
                        device=DEVICE)).to(torch.uint8)
    ref_a = a.clone()

    # scale
    group_num_13 = hidden_size // group_size
    group_num_2 = intermediate_size // group_size
    w13_scales = torch.randint(
        0,
        0x6f, (num_experts, 2 * intermediate_size, group_num_13),
        dtype=torch.uint8,
        device=DEVICE)
    w2_scales = torch.randint(0,
                              0x6f, (num_experts, hidden_size, group_num_2),
                              dtype=torch.uint8,
                              device=DEVICE)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        ref_13[i] = dequantize_mxfp4(w13[i], w13_scales[i], group_size, dtype)
        ref_2[i] = dequantize_mxfp4(w2[i], w2_scales[i], group_size, dtype)

    ref_out = ref_fused_moe(
        ref_a,
        ref_13,
        w13_bias,
        ref_2,
        w2_bias,
        flat_expert_weights,
        flat_expert_indices,
        topk,
        activation,
        e,
    )

    fused_moe_impl = XpuFusedMoe(
        w13=w13.view(torch.float4_e2m1fn_x2),
        w13_scales=w13_scales,
        w13_bias=w13_bias,
        w2=w2.view(torch.float4_e2m1fn_x2),
        w2_scales=w2_scales,
        w2_bias=w2_bias,
        n_experts_per_token=topk,
        activation=activation,
        num_experts=e,
        activation_situ_beta=4.0 if activation == "situ" else None,
        activation_situ_linear_beta=(25.0 if activation == "situ" else None),
    )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    if dtype == torch.float16:
        rtol = 1e-2
        atol = 1e-2
    else:
        rtol = 2e-2
        atol = 2e-2
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)


@pytest.mark.parametrize("m,n,k", [(1, 256, 128), (4, 256, 128)])
@pytest.mark.parametrize("e", [4])
@pytest.mark.parametrize("topk", [2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_mxfp8(m, n, k, e, topk, dtype, has_bias):
    """Native MXFP8 fused MoE vs dequant-weight reference."""
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    seed_everything(7)
    torch.xpu.empty_cache()
    gc.collect()

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    group_size = 32
    assert hidden_size % group_size == 0
    assert intermediate_size % group_size == 0

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    from tests.ops.mx_utils import to_mxfp

    # XpuFusedMoe takes weights in the vLLM checkpoint layout [E, N, K] with
    # [E, N, K // group] scales and relayouts them for the target kernel.
    w13 = torch.empty(num_experts,
                      2 * intermediate_size,
                      hidden_size,
                      dtype=torch.float8_e4m3fn,
                      device=DEVICE)
    w2 = torch.empty(num_experts,
                     hidden_size,
                     intermediate_size,
                     dtype=torch.float8_e4m3fn,
                     device=DEVICE)
    w13_scales = torch.empty(num_experts,
                             2 * intermediate_size,
                             hidden_size // group_size,
                             dtype=torch.uint8,
                             device=DEVICE)
    w2_scales = torch.empty(num_experts,
                            hidden_size,
                            intermediate_size // group_size,
                            dtype=torch.uint8,
                            device=DEVICE)
    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        w13_hp = torch.randn(
            2 * intermediate_size, hidden_size, dtype=torch.float32) / 16
        w2_hp = torch.randn(
            hidden_size, intermediate_size, dtype=torch.float32) / 16
        # to_mxfp blocks the last dim, which is K in the checkpoint layout.
        sc13, lp13 = to_mxfp(w13_hp, format="mxfp8")
        sc2, lp2 = to_mxfp(w2_hp, format="mxfp8")
        w13[i] = lp13.to(DEVICE)
        w2[i] = lp2.to(DEVICE)
        w13_scales[i] = sc13.view(torch.uint8).to(DEVICE)
        w2_scales[i] = sc2.view(torch.uint8).to(DEVICE)
        # Dequant gold (same as moe_utils.dequant_mxfp8_wei)
        ref_13[i] = (lp13.to(torch.float32) * sc13.view(
            torch.float8_e8m0fnu).to(torch.float32).repeat_interleave(
                group_size, dim=-1)).to(dtype).to(DEVICE)
        ref_2[i] = (
            lp2.to(torch.float32) *
            sc2.view(torch.float8_e8m0fnu).to(torch.float32).repeat_interleave(
                group_size, dim=-1)).to(dtype).to(DEVICE)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None

    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)
    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    # Local ref_fused_moe expects [E, N, K] and uses A @ W.T.
    ref_out = ref_fused_moe(a.clone(), ref_13, w13_bias, ref_2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e)

    fused_moe_impl = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=w13_bias,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=w2_bias,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
    )
    fused_moe_impl.prepack_weights()
    assert fused_moe_impl.is_mxfp8
    assert fused_moe_impl._use_ref is False

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    # Native path is W8A16 (bf16/fp16 A, MXFP8 B); gold is dequant-weight bf16.
    # Act-side qdq from moe_utils.ref_fused_moe is intentionally not applied.
    torch.testing.assert_close(output, ref_out, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("m,n,k", [(4, 256, 256)])
@pytest.mark.parametrize("e", [4])
@pytest.mark.parametrize("topk", [2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_fp8block(m, n, k, e, topk, dtype, has_bias):
    """Native block-FP8 fused MoE (in-kernel scales) vs dequant-weight ref."""
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    seed_everything(7)
    torch.xpu.empty_cache()
    gc.collect()

    from vllm_xpu_kernels.moe_utils import dequant_fp8_block_wei

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    assert hidden_size % 128 == 0
    assert intermediate_size % 128 == 0

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    # Checkpoint layout [E, N, K] with [E, N/128, K/128] block scales.
    w13 = torch.empty(num_experts,
                      2 * intermediate_size,
                      hidden_size,
                      dtype=torch.float8_e4m3fn,
                      device=DEVICE)
    w2 = torch.empty(num_experts,
                     hidden_size,
                     intermediate_size,
                     dtype=torch.float8_e4m3fn,
                     device=DEVICE)
    w13_scales = (torch.randn(num_experts, (2 * intermediate_size) // 128,
                              hidden_size // 128,
                              device=DEVICE,
                              dtype=torch.float32).abs() + 0.01)
    w2_scales = (torch.randn(num_experts,
                             hidden_size // 128,
                             intermediate_size // 128,
                             device=DEVICE,
                             dtype=torch.float32).abs() + 0.01)
    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        w13_hp = torch.randn(2 * intermediate_size,
                             hidden_size,
                             device=DEVICE,
                             dtype=torch.float32) / 16
        w2_hp = torch.randn(
            hidden_size, intermediate_size, device=DEVICE,
            dtype=torch.float32) / 16
        w13[i] = w13_hp.to(torch.float8_e4m3fn)
        w2[i] = w2_hp.to(torch.float8_e4m3fn)
        ref_13[i] = dequant_fp8_block_wei(w13[i], w13_scales[i]).to(dtype)
        ref_2[i] = dequant_fp8_block_wei(w2[i], w2_scales[i]).to(dtype)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None

    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)
    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_out = ref_fused_moe(a.clone(), ref_13, w13_bias, ref_2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e)

    fused_moe_impl = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=w13_bias,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=w2_bias,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
    )
    fused_moe_impl.prepack_weights()
    assert fused_moe_impl.is_block_fp8
    assert fused_moe_impl.gemm1_wei_scales is not None
    assert fused_moe_impl.w13.dtype == torch.float8_e4m3fn
    assert fused_moe_impl._use_ref is False

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )
    torch.testing.assert_close(output, ref_out, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("num_tokens", [1, 4, 16])
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_fused_moe_mxfp4_topk16(num_tokens, activation):
    test_fused_moe_mxfp4(
        num_tokens,
        256,
        256,
        32,
        16,
        torch.bfloat16,
        False,
        activation,
    )


FUSED_MOE_MNK_FACTORS = [
    (1, 1024, 1024),
    (4, 1024, 1024),
    (16, 1024, 1024),
    (8192, 1024, 1024),
]


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("ep_rank", EP_RANK)
@pytest.mark.parametrize("ep_size", EP_SIZE)
@pytest.mark.parametrize("dtype", [torch.float16], ids=format_tc)
@pytest.mark.parametrize("w_dtype", [torch.float8_e5m2, None], ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_ep(m, n, k, e, topk, ep_rank, ep_size, dtype, w_dtype,
                      has_bias):
    seed_everything(7)

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = torch.randn((num_experts, 2 * intermediate_size, hidden_size),
                      device=DEVICE,
                      dtype=dtype) / 16
    w2 = torch.randn((num_experts, hidden_size, intermediate_size),
                     device=DEVICE,
                     dtype=dtype) / 16
    ref_a = a.clone()

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    if w_dtype is not None:
        w13_fp8 = torch.empty_like(w13, dtype=w_dtype)
        w2_fp8 = torch.empty_like(w2, dtype=w_dtype)

        # scale
        random_exponents = torch.randint(-3, 4, (num_experts, ), device=DEVICE)
        w13_scales = torch.pow(2.0, random_exponents.float())
        random_exponents = torch.randint(-3, 4, (num_experts, ), device=DEVICE)
        w2_scales = torch.pow(2.0, random_exponents.float())

        for i in range(num_experts):
            w13_fp8[i], _ = scaled_fp8_quant(w13[i],
                                             w13_scales[i].to(torch.float32),
                                             False,
                                             False,
                                             fp8_dtype=w_dtype)
            w2_fp8[i], _ = scaled_fp8_quant(w2[i],
                                            w2_scales[i].to(torch.float32),
                                            False,
                                            False,
                                            fp8_dtype=w_dtype)
        w13 = w13_fp8
        w2 = w2_fp8

        ref_w13 = torch.empty_like(w13_fp8, dtype=dtype)
        ref_w2 = torch.empty_like(w2_fp8, dtype=dtype)
        for i in range(num_experts):
            ref_w13[i] = w13_fp8[i].to(dtype) * w13_scales[i]
            ref_w2[i] = w2_fp8[i].to(dtype) * w2_scales[i]
    else:
        w13_scales = None
        w2_scales = None
        ref_w13 = w13
        ref_w2 = w2

    e //= ep_size

    ref_out = ref_fused_moe(ref_a, ref_w13, w13_bias, ref_w2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e, ep_rank, ep_size)

    expert_start_id = e * ep_rank
    expert_end_id = expert_start_id + e

    fused_moe_impl = XpuFusedMoe(
        w13=w13[expert_start_id:expert_end_id],
        w13_scales=w13_scales[expert_start_id:expert_end_id]
        if w13_scales is not None else None,
        w13_bias=w13_bias[expert_start_id:expert_end_id]
        if w13_bias is not None else None,
        w2=w2[expert_start_id:expert_end_id],
        w2_scales=w2_scales[expert_start_id:expert_end_id]
        if w2_scales is not None else None,
        w2_bias=w2_bias[expert_start_id:expert_end_id]
        if w2_bias is not None else None,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
        ep_rank=ep_rank,
        ep_size=ep_size,
    )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    if dtype == torch.float16:
        rtol = 1e-2
        atol = 1e-2
    else:
        rtol = 2e-2
        atol = 2e-2
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("ep_rank", EP_RANK)
@pytest.mark.parametrize("ep_size", EP_SIZE)
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_int4_ep(m, n, k, e, topk, ep_rank, ep_size, dtype,
                           has_bias):
    seed_everything(7)
    torch.xpu.empty_cache()
    gc.collect()

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    group_size = 128

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = (torch.randint(
        0,
        0xff, [num_experts, 2 * intermediate_size, hidden_size // 2],
        device=DEVICE)).to(torch.uint8)
    w2 = (torch.randint(0,
                        0xff,
                        [num_experts, hidden_size, intermediate_size // 2],
                        device=DEVICE)).to(torch.uint8)
    ref_a = a.clone()

    # scale
    group_num_13 = hidden_size // group_size
    group_num_2 = intermediate_size // group_size
    assert hidden_size % group_size == 0, \
        "hidden_size must be divisible by group_size"
    assert intermediate_size % group_size == 0, \
        "intermediate_size must be divisible by group_size"
    random_exponents = torch.randint(
        -5,
        -4, (num_experts, 2 * intermediate_size, group_num_13),
        device=DEVICE)
    w13_scales = torch.pow(2.0, random_exponents.float()).to(dtype)
    random_exponents = torch.randint(-5,
                                     -4,
                                     (num_experts, hidden_size, group_num_2),
                                     device=DEVICE)
    w2_scales = torch.pow(2.0, random_exponents.float()).to(dtype)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        ref_13[i] = dequantize_uint4(w13[i], w13_scales[i], group_size)
        ref_2[i] = dequantize_uint4(w2[i], w2_scales[i], group_size)

    e //= ep_size

    ref_out = ref_fused_moe(ref_a, ref_13, w13_bias, ref_2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e, ep_rank, ep_size)

    expert_start_id = e * ep_rank
    expert_end_id = expert_start_id + e

    fused_moe_impl = XpuFusedMoe(
        w13=w13[expert_start_id:expert_end_id],
        w13_scales=w13_scales[expert_start_id:expert_end_id]
        if w13_scales is not None else None,
        w13_bias=w13_bias[expert_start_id:expert_end_id]
        if w13_bias is not None else None,
        w2=w2[expert_start_id:expert_end_id],
        w2_scales=w2_scales[expert_start_id:expert_end_id]
        if w2_scales is not None else None,
        w2_bias=w2_bias[expert_start_id:expert_end_id]
        if w2_bias is not None else None,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
        ep_rank=ep_rank,
        ep_size=ep_size,
    )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    if dtype == torch.float16:
        rtol = 2e-2
        atol = 2e-2
    else:
        rtol = 2e-1
        atol = 2e-1
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("ep_rank", EP_RANK)
@pytest.mark.parametrize("ep_size", EP_SIZE)
@pytest.mark.parametrize("dtype", [torch.float16], ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
def test_fused_moe_mxfp4_ep(m, n, k, e, topk, ep_rank, ep_size, dtype,
                            has_bias):
    seed_everything(7)

    torch.xpu.empty_cache()
    gc.collect()

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e
    group_size = 32

    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 16
    w13 = (torch.randint(
        0,
        0xff, [num_experts, 2 * intermediate_size, hidden_size // 2],
        device=DEVICE)).to(torch.uint8)
    w2 = (torch.randint(0,
                        0xff,
                        [num_experts, hidden_size, intermediate_size // 2],
                        device=DEVICE)).to(torch.uint8)
    ref_a = a.clone()

    # scale
    group_num_13 = hidden_size // group_size
    group_num_2 = intermediate_size // group_size
    w13_scales = torch.randint(
        0,
        0x6f, (num_experts, 2 * intermediate_size, group_num_13),
        dtype=torch.uint8,
        device=DEVICE)
    w2_scales = torch.randint(0,
                              0x6f, (num_experts, hidden_size, group_num_2),
                              dtype=torch.uint8,
                              device=DEVICE)

    if has_bias:
        w13_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=DEVICE,
            dtype=dtype) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE, dtype=dtype) / 16
    else:
        w13_bias = None
        w2_bias = None
    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_13 = torch.empty(num_experts,
                         2 * intermediate_size,
                         hidden_size,
                         dtype=dtype,
                         device=DEVICE)
    ref_2 = torch.empty(num_experts,
                        hidden_size,
                        intermediate_size,
                        dtype=dtype,
                        device=DEVICE)

    for i in range(num_experts):
        ref_13[i] = dequantize_mxfp4(w13[i], w13_scales[i], group_size, dtype)
        ref_2[i] = dequantize_mxfp4(w2[i], w2_scales[i], group_size, dtype)

    e //= ep_size

    ref_out = ref_fused_moe(ref_a, ref_13, w13_bias, ref_2, w2_bias,
                            flat_expert_weights, flat_expert_indices, topk,
                            "silu", e, ep_rank, ep_size)

    expert_start_id = e * ep_rank
    expert_end_id = expert_start_id + e

    fused_moe_impl = XpuFusedMoe(
        w13=w13[expert_start_id:expert_end_id].view(torch.float4_e2m1fn_x2),
        w13_scales=w13_scales[expert_start_id:expert_end_id]
        if w13_scales is not None else None,
        w13_bias=w13_bias[expert_start_id:expert_end_id]
        if w13_bias is not None else None,
        w2=w2[expert_start_id:expert_end_id].view(torch.float4_e2m1fn_x2),
        w2_scales=w2_scales[expert_start_id:expert_end_id]
        if w2_scales is not None else None,
        w2_bias=w2_bias[expert_start_id:expert_end_id]
        if w2_bias is not None else None,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
        ep_rank=ep_rank,
        ep_size=ep_size,
    )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    if dtype == torch.float16:
        rtol = 1e-2
        atol = 1e-2
    else:
        rtol = 2e-2
        atol = 2e-2
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", [16])
@pytest.mark.parametrize("topk", [1])
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=format_tc)
@pytest.mark.parametrize("gemm1_clamp_limit", [5.0, 10.0])
def test_fused_moe_clamp_limit(m, n, k, e, topk, dtype, gemm1_clamp_limit):
    """Test that gemm1_clamp_limit correctly clamps gate/up after GEMM1."""
    seed_everything(7)

    input_len = m
    hidden_size = n
    intermediate_size = k
    num_experts = e

    # Use /2 scaling so GEMM1 std ≈ 0.25 * sqrt(k) ≈ 8 for k=1024,
    # ensuring values exceed clamp_limit=5.0 (~53%) and 10.0 (~21%).
    a = torch.randn((input_len, hidden_size), device=DEVICE, dtype=dtype) / 2
    w13 = torch.randn((num_experts, 2 * intermediate_size, hidden_size),
                      device=DEVICE,
                      dtype=dtype) / 2
    w2 = torch.randn((num_experts, hidden_size, intermediate_size),
                     device=DEVICE,
                     dtype=dtype) / 16
    ref_a = a.clone()

    # moe gate
    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_scores.view(-1, 1)

    ref_out = ref_fused_moe(ref_a,
                            w13.clone(),
                            None,
                            w2.clone(),
                            None,
                            flat_expert_weights,
                            flat_expert_indices,
                            topk,
                            "silu",
                            e,
                            gemm1_clamp_limit=gemm1_clamp_limit)

    fused_moe_impl = XpuFusedMoe(
        w13=w13,
        w13_scales=None,
        w13_bias=None,
        w2=w2,
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
        gemm1_clamp_limit=gemm1_clamp_limit,
    )
    fused_moe_impl.prepack_weights()

    output = torch.empty_like(ref_out)
    fused_moe_impl.apply(
        output=output,
        hidden_states=a,
        topk_weights=expert_scores,
        topk_ids=expert_indices,
    )

    # Use relative tolerance proportional to output magnitude since bf16
    # accumulation error scales with intermediate values after clamp.
    output_scale = ref_out.abs().max().item()
    rtol = 2e-2
    atol = max(output_scale * 0.02, 0.5)
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)

    # Verify clamp actually took effect: without clamp the result should differ.
    ref_out_no_clamp = ref_fused_moe(ref_a,
                                     w13.transpose(-1, -2).clone(),
                                     None,
                                     w2.transpose(-1, -2).clone(),
                                     None,
                                     flat_expert_weights,
                                     flat_expert_indices,
                                     topk,
                                     "silu",
                                     e,
                                     gemm1_clamp_limit=None)
    assert not torch.allclose(output, ref_out_no_clamp, rtol=rtol,
                              atol=atol), \
        f"clamp_limit={gemm1_clamp_limit} should produce different results"
