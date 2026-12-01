# SPDX-License-Identifier: Apache-2.0
import random

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401
from tests.ops.fp8_quant_op import scaled_fp8_quant
from tests.utils import format_tc, run_with_xpu_graph, seed_everything
from vllm_xpu_kernels.fused_moe_interface import (cutlass_grouped_gemm,
                                                  cutlass_grouped_gemm_xe2)

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available() or
    (not torch.ops._xpu_C.is_bmg(0) and not torch.ops._xpu_C.is_pvc(0)),
    reason="XE2 CUTLASS tests only run on BMG or PVC.")

DEVICE = "xpu"

# shape for Llama-4-scout
FUSED_MOE_MNK_FACTORS = [
    (1, 5120, 8192),
    (4, 5120, 8192),
    (16, 5120, 8192),
    (8192, 5120, 8192),
]
NUM_EXPERTS = [16]
TOP_KS = [1]


def random_partition(size_a: int, target: int):
    cuts = sorted(random.sample(range(target + size_a - 1), size_a - 1))
    cuts = [-1] + cuts + [target + size_a - 1]
    result = [cuts[i + 1] - cuts[i] - 1 for i in range(size_a)]
    return result


MINI_PYTEST_PARAMS = {
    "default": {
        "m,n,k": [(1, 256, 128)],
        "e": [2],
        "topk": [1],
        "dtype": [torch.bfloat16],
        "has_bias": [True]
    }
}


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.skipif(True, reason="Need Fix API, skip for now")
def test_grouped_gemm(m, n, k, e, topk, dtype, has_bias):
    seed_everything(7)
    num_experts = e
    token_per_group = random_partition(e, m * topk)
    assert (len(token_per_group) == e)
    # input
    input_A = torch.randn((sum(token_per_group), k),
                          dtype=dtype,
                          device=DEVICE).contiguous()
    ref_A = input_A
    # weight
    input_B = torch.randn((num_experts, n, k), dtype=dtype, device=DEVICE)
    input_B = input_B.transpose(-1, -2).contiguous()
    if has_bias:
        bias = torch.randn((num_experts, n), dtype=dtype, device=DEVICE)
    else:
        bias = None

    # output offset
    output = torch.empty((sum(token_per_group), n), dtype=dtype, device=DEVICE)
    cutlass_grouped_gemm(input_A, input_B, bias, output, token_per_group, n, k,
                         num_experts)
    # ref gg
    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = token_per_group[i]
        if cur_token_num == 0:
            continue
        input = ref_A[pre_token_sum:pre_token_sum + cur_token_num, :]
        weight = input_B[i, :, :]
        expert_output = input @ weight
        if has_bias:
            expert_output += bias[i]
        ref.append(expert_output)
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0)

    torch.testing.assert_close(output, ref, rtol=2e-2, atol=1e-2)


def init_rows_for_experts(tokens, topk, num_rows_per_expert):
    if num_rows_per_expert.shape[0] == 1:
        num_rows_per_expert[0] = tokens * topk
        return
    n_experts = num_rows_per_expert.numel()
    rand = torch.rand(tokens, n_experts, device=num_rows_per_expert.device)
    topk_idx = torch.topk(rand, topk, dim=1).indices  # [tokens, topk]
    flat_idx = topk_idx.flatten()
    num_rows_per_expert += torch.bincount(flat_idx, minlength=n_experts)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("use_graph", [False, True])
def test_xe_grouped_gemm(m, n, k, e, topk, dtype, has_bias, use_graph):
    seed_everything(7)
    num_experts = e
    total_m = m * topk
    # input
    input_A = torch.randn((total_m, k), dtype=dtype,
                          device=DEVICE).contiguous()
    ref_A = input_A
    # weight
    input_B = torch.randn((num_experts, k, n), dtype=dtype, device=DEVICE)
    if has_bias:
        bias = torch.randn((num_experts, n), dtype=dtype, device=DEVICE)
    else:
        bias = None

    # output offset
    num_rows_per_expert = torch.zeros(num_experts,
                                      device=DEVICE,
                                      dtype=torch.int32)
    init_rows_for_experts(m, topk, num_rows_per_expert)

    def run(a, rows_per_expert):
        output = torch.empty((total_m, n), dtype=dtype, device=DEVICE)
        cutlass_grouped_gemm_xe2(a, input_B, None, bias, output,
                                 rows_per_expert, n, k, num_experts)
        return output

    # Under graph, rows per expert are zeroed during capture.
    gemm_inputs = [input_A, num_rows_per_expert]
    output = (run_with_xpu_graph(run, gemm_inputs)
              if use_graph else run(*gemm_inputs))

    # ref gg
    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = num_rows_per_expert[i]
        if cur_token_num == 0:
            continue
        input = ref_A[pre_token_sum:pre_token_sum + cur_token_num, :].to(
            torch.float32)
        weight = input_B[i, :, :].to(torch.float32)
        expert_output_fp32 = input @ weight
        if has_bias:
            expert_output_fp32 += bias[i]
        ref.append(expert_output_fp32.to(dtype))
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0)

    torch.testing.assert_close(output, ref, rtol=2e-2, atol=1e-2)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e5m2, torch.float8_e4m3fn],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [False, True])
def test_xe_grouped_gemm_fp8(m, n, k, e, topk, dtype, fp8_dtype, has_bias):
    seed_everything(7)
    num_experts = e
    total_m = m * topk
    # input
    input_A = torch.randn((total_m, k), dtype=dtype,
                          device=DEVICE).contiguous()
    ref_A = input_A
    # weight
    input_B = torch.randn((num_experts, k, n), dtype=dtype, device=DEVICE)
    # scale
    random_exponents = torch.randint(-3, 4, (num_experts, ), device=DEVICE)
    scale_B = torch.pow(2.0, random_exponents.float())
    if has_bias:
        bias = torch.randn((num_experts, n), dtype=dtype, device=DEVICE) * 100
    else:
        bias = None

    # quantize weight
    input_B_fp8 = torch.empty_like(input_B, dtype=fp8_dtype)
    for i in range(num_experts):
        input_B_fp8[i], _ = scaled_fp8_quant(input_B[i],
                                             scale_B[i].to(torch.float32),
                                             False,
                                             False,
                                             fp8_dtype=fp8_dtype)
    input_B_dequatize = torch.empty_like(input_B, dtype=dtype)
    for i in range(num_experts):
        input_B_dequatize[i] = (input_B_fp8[i].to(torch.float32) *
                                scale_B[i]).to(dtype)

    # output offset
    num_rows_per_expert = torch.zeros(num_experts,
                                      device=DEVICE,
                                      dtype=torch.int32)
    init_rows_for_experts(m, topk, num_rows_per_expert)
    output = torch.empty((total_m, n), dtype=dtype, device=DEVICE)

    cutlass_grouped_gemm_xe2(input_A, input_B_fp8, scale_B, bias, output,
                             num_rows_per_expert, n, k, num_experts)
    # ref gg
    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = num_rows_per_expert[i]
        if cur_token_num == 0:
            continue
        # mma uses fp32 as calculate dtype
        # so here use fp32 to avoid accuracy error
        input = ref_A[pre_token_sum:pre_token_sum + cur_token_num, :].to(
            torch.float32)
        weight = input_B_dequatize[i, :, :].to(torch.float32)
        expert_output_fp32 = input @ weight
        if has_bias:
            expert_output_fp32 += bias[i]
        ref.append(expert_output_fp32.to(dtype))
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0)

    torch.testing.assert_close(output, ref, rtol=1e-2, atol=1e-2)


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


def implement_zp(qweight, zp=None):
    assert qweight.dtype == torch.uint8, "Input tensor must be uint8"

    high_u4 = (qweight >> 4) & 0x0F
    low_u4 = qweight & 0x0F

    high_s8 = high_u4.to(torch.int8)
    low_s8 = low_u4.to(torch.int8)

    high_s8 = high_s8 - 8
    low_s8 = low_s8 - 8

    def pack_compact(a, b):

        def process_number(x):
            sign = (x < 0).to(torch.uint8)
            abs_low3 = (x.view(torch.uint8) & 0x7).to(torch.uint8)
            return (sign << 3) | abs_low3

        packed_a = process_number(a)
        packed_b = process_number(b)

        return (packed_a << 4) | packed_b

    result = pack_compact(high_s8, low_s8)

    return result


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [False, True])
def test_xe_grouped_gemm_int4(m, n, k, e, topk, dtype, has_bias):
    seed_everything(7)
    num_experts = e
    group_size = 128
    group_num = k // group_size
    total_m = m * topk
    # input
    input_A = torch.randn((total_m, k), dtype=dtype,
                          device=DEVICE).contiguous()
    ref_A = input_A
    # weight
    input_B_uint4 = (torch.randint(0,
                                   0xff, [num_experts, n, k // 2],
                                   device=DEVICE)).to(torch.uint8)
    # scale
    random_exponents = torch.randint(-3,
                                     4, (num_experts, n, group_num),
                                     device=DEVICE)
    scale_B = torch.pow(2.0, random_exponents.float()).to(dtype)

    if has_bias:
        bias = torch.randn((num_experts, n), dtype=dtype, device=DEVICE) * 100
    else:
        bias = None

    input_B_16 = torch.empty(num_experts, n, k, dtype=dtype, device=DEVICE)
    input_B_int4 = torch.empty_like(input_B_uint4).to(torch.int8)
    for i in range(num_experts):
        # default zp=8
        input_B_16[i] = dequantize_uint4(input_B_uint4[i], scale_B[i],
                                         group_size)
        input_B_int4[i] = implement_zp(input_B_uint4[i], None)

    # output offset
    num_rows_per_expert = torch.zeros(num_experts,
                                      device=DEVICE,
                                      dtype=torch.int32)
    init_rows_for_experts(m, topk, num_rows_per_expert)

    output = torch.empty((total_m, n), dtype=dtype, device=DEVICE)
    cutlass_grouped_gemm_xe2(input_A, input_B_int4, scale_B, bias, output,
                             num_rows_per_expert, n, k, num_experts)
    # ref gg
    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = num_rows_per_expert[i]
        if cur_token_num == 0:
            continue
        # mma uses fp32 as calculate dtype
        # so here use fp32 to avoid accuracy error
        input = ref_A[pre_token_sum:pre_token_sum + cur_token_num, :].to(
            torch.float32)
        weight = input_B_16[i, :, :].to(torch.float32)
        expert_output_fp32 = input @ weight.T
        if has_bias:
            expert_output_fp32 += bias[i]
        ref.append(expert_output_fp32.to(dtype))
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0)

    torch.testing.assert_close(output, ref, rtol=1e-2, atol=1e-2)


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
    # weight_16 = dst_data

    return weight_16.to(dtype)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [False, True])
def test_xe_grouped_gemm_mxfp4(m, n, k, e, topk, dtype, has_bias):
    seed_everything(7)
    num_experts = e
    group_size = 32
    group_num = k // group_size
    total_m = m * topk
    # input
    input_A = torch.randn((total_m, k), dtype=dtype,
                          device=DEVICE).contiguous()
    ref_A = input_A
    # weight
    input_B_mxfp4 = (torch.randint(0,
                                  0xff, [num_experts, n, k // 2],
                                  device=DEVICE)).to(torch.uint8)
    # scale
    scale_B = torch.randint(0,
                            0x7f, (num_experts, n, group_num),
                            dtype=torch.uint8,
                            device="xpu")

    if has_bias:
        bias = torch.randn((num_experts, n), dtype=dtype, device=DEVICE) * 100
    else:
        bias = None

    input_B_16 = torch.empty(num_experts, n, k, dtype=dtype, device=DEVICE)
    for i in range(num_experts):
        input_B_16[i] = dequantize_mxfp4(input_B_mxfp4[i], scale_B[i],
                                         group_size, dtype)

    # output offset
    num_rows_per_expert = torch.zeros(num_experts,
                                      device=DEVICE,
                                      dtype=torch.int32)
    init_rows_for_experts(m, topk, num_rows_per_expert)

    output = torch.empty((total_m, n), dtype=dtype, device=DEVICE)
    input_B_mxfp4 = input_B_mxfp4.view(torch.float4_e2m1fn_x2)
    cutlass_grouped_gemm_xe2(input_A, input_B_mxfp4, scale_B, bias, output,
                             num_rows_per_expert, n, k, num_experts)
    # ref gg
    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = num_rows_per_expert[i]
        if cur_token_num == 0:
            continue
        # mma uses fp32 as calculate dtype
        # so here use fp32 to avoid accuracy error
        input = ref_A[pre_token_sum:pre_token_sum + cur_token_num, :].to(
            torch.float32)
        weight = input_B_16[i, :, :].to(torch.float32)
        expert_output_fp32 = input @ weight.T
        if has_bias:
            expert_output_fp32 += bias[i]
        ref.append(expert_output_fp32.to(dtype))
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0)

    torch.testing.assert_close(output, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "weight_format,k,group_size,scale_pitch_bytes",
    [
        # Scale row pitch (group_num * sizeof(scale)) below, unaligned to and
        # at multiples of the 2D block I/O limits.
        ("int4", 256, 128, 4),
        ("int4", 1408, 128, 22),
        ("int4", 3072, 128, 48),
        ("int4", 4224, 128, 66),
        ("int4", 4096, 128, 64),
        ("int4", 5120, 128, 80),
        # MXFP4 uses one-byte E8M0 scales.
        ("mxfp4", 704, 32, 22),
        ("mxfp4", 2048, 32, 64),
    ],
)
def test_xe_grouped_gemm_scale_pitch(monkeypatch, weight_format, k, group_size,
                                     scale_pitch_bytes):
    """Check INT4/MXFP4 grouped GEMM across scale row pitches on Xe2."""
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    # Force CUTLASS so this test continues to guard CUTLASS scale-pitch logic.
    monkeypatch.setenv("VLLM_XPU_MOE_DECODE_GEMV", "0")

    seed_everything(7)
    num_experts, m, n = 2, 1, 256
    group_num = k // group_size
    scale_element_size = 2 if weight_format == "int4" else 1
    assert group_num * scale_element_size == scale_pitch_bytes

    input_a = torch.randn((num_experts * m, k), dtype=torch.float16,
                          device=DEVICE).contiguous() / 8
    num_rows_per_expert = torch.full((num_experts, ),
                                     m,
                                     dtype=torch.int32,
                                     device=DEVICE)

    if weight_format == "int4":
        packed_weight = torch.randint(0,
                                      0xFF,
                                      (num_experts, n, k // 2),
                                      dtype=torch.uint8,
                                      device=DEVICE)
        scales = torch.pow(
            2.0,
            torch.randint(-3,
                          4,
                          (num_experts, n, group_num),
                          device=DEVICE).float()).to(torch.float16)
        weight = implement_zp(packed_weight).to(torch.int8)
        dequantized_weight = torch.stack([
            dequantize_uint4(packed_weight[i], scales[i], group_size)
            for i in range(num_experts)
        ])
    else:
        packed_weight = torch.randint(0,
                                      0xFF,
                                      (num_experts, n, k // 2),
                                      dtype=torch.uint8,
                                      device=DEVICE)
        scales = torch.randint(120,
                               128,
                               (num_experts, n, group_num),
                               dtype=torch.uint8,
                               device=DEVICE)
        weight = packed_weight.view(torch.float4_e2m1fn_x2)
        dequantized_weight = torch.stack([
            dequantize_mxfp4(packed_weight[i], scales[i], group_size,
                              torch.float16) for i in range(num_experts)
        ])

    output = torch.empty((num_experts * m, n), dtype=torch.float16,
                         device=DEVICE)
    cutlass_grouped_gemm_xe2(input_a, weight, scales, None, output,
                             num_rows_per_expert, n, k, num_experts)

    reference = torch.stack([
        input_a[i].to(torch.float32) @ dequantized_weight[i].to(
            torch.float32).T for i in range(num_experts)
    ]).to(torch.float16)
    torch.testing.assert_close(output, reference, rtol=2e-2, atol=2e-2)


def dequantize_mxfp8_wei_kn(wei, wei_scale, group_size=32):
    """Dequant MXFP8 weight [K, N] with scales [K/group, N] (E8M0 bits)."""
    scale_f = wei_scale.view(torch.float8_e8m0fnu).to(torch.float32)
    return wei.to(torch.float32) * scale_f.repeat_interleave(group_size, dim=0)


@pytest.mark.parametrize("m,n,k", [(1, 256, 128), (4, 256, 128)])
@pytest.mark.parametrize("e", [2])
@pytest.mark.parametrize("topk", [1])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [False, True])
def test_xe_grouped_gemm_mxfp8(m, n, k, e, topk, dtype, has_bias):
    """Native MXFP8 W8A16 grouped GEMM vs dequant+matmul gold."""
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    seed_everything(7)
    num_experts = e
    group_size = 32
    assert k % group_size == 0
    group_num = k // group_size
    total_m = m * topk

    input_A = torch.randn((total_m, k), dtype=dtype,
                          device=DEVICE).contiguous() / 10
    weight_hp = torch.randn((num_experts, k, n), dtype=torch.float32,
                            device=DEVICE) / 10
    input_B = torch.empty(num_experts, k, n, dtype=torch.float8_e4m3fn,
                          device=DEVICE)
    scale_B = torch.empty(num_experts,
                          group_num,
                          n,
                          dtype=torch.uint8,
                          device=DEVICE)

    from tests.ops.mx_utils import to_mxfp
    for i in range(num_experts):
        # to_mxfp blocks the last dim; we need E8M0 along K → quantize [N, K].
        sc, lp = to_mxfp(weight_hp[i].transpose(0, 1).contiguous().cpu(),
                         format="mxfp8")
        input_B[i] = lp.transpose(0, 1).contiguous().to(device=DEVICE)
        scale_B[i] = sc.transpose(0, 1).contiguous().view(
            torch.uint8).to(device=DEVICE)

    if has_bias:
        bias = torch.randn((num_experts, n), dtype=dtype, device=DEVICE) / 10
    else:
        bias = None

    num_rows_per_expert = torch.zeros(num_experts,
                                      device=DEVICE,
                                      dtype=torch.int32)
    init_rows_for_experts(m, topk, num_rows_per_expert)

    output = torch.empty((total_m, n), dtype=dtype, device=DEVICE)
    cutlass_grouped_gemm_xe2(input_A, input_B, scale_B, bias, output,
                             num_rows_per_expert, n, k, num_experts)

    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = int(num_rows_per_expert[i].item())
        if cur_token_num == 0:
            continue
        inp = input_A[pre_token_sum:pre_token_sum + cur_token_num].to(
            torch.float32)
        wei = dequantize_mxfp8_wei_kn(input_B[i], scale_B[i], group_size)
        expert_out = inp @ wei
        if has_bias:
            expert_out = expert_out + bias[i].to(torch.float32)
        ref.append(expert_out.to(dtype))
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0)

    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)


# A_avg_M = m * topk / e picks the tile policy, so with e=2 these m values
# straddle both dispatch thresholds (<=8, <=32, else).
BLOCK_FP8_MNK_FACTORS = [
    (1, 256, 256),
    (4, 256, 256),
    (64, 256, 256),
    (128, 256, 256),
]


@pytest.mark.parametrize("m,n,k", BLOCK_FP8_MNK_FACTORS)
@pytest.mark.parametrize("e", [2])
@pytest.mark.parametrize("topk", [1])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e5m2, torch.float8_e4m3fn],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [False, True])
def test_xe_grouped_gemm_block_fp8(m, n, k, e, topk, dtype, fp8_dtype,
                                   has_bias):
    """Native block-FP8 W8A16 grouped GEMM vs dequant+matmul gold.

    Keeps FP8 weights + float32 2D scales [E, K/128, N/128] in memory.
    """
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    seed_everything(7)
    from vllm_xpu_kernels.moe_utils import dequant_fp8_block_wei

    num_experts = e
    group_size = 128
    assert k % group_size == 0 and n % group_size == 0
    total_m = m * topk

    input_A = torch.randn((total_m, k), dtype=dtype,
                          device=DEVICE).contiguous() / 10
    input_B = torch.empty(num_experts, k, n, dtype=fp8_dtype,
                          device=DEVICE)
    scale_B = (torch.randn(num_experts,
                           k // group_size,
                           n // group_size,
                           dtype=torch.float32,
                           device=DEVICE).abs() + 0.01)

    for i in range(num_experts):
        hp = torch.randn(k, n, dtype=torch.float32, device=DEVICE) / 10
        input_B[i] = hp.to(fp8_dtype)

    if has_bias:
        bias = torch.randn((num_experts, n), dtype=dtype, device=DEVICE) / 10
    else:
        bias = None

    num_rows_per_expert = torch.zeros(num_experts,
                                      device=DEVICE,
                                      dtype=torch.int32)
    init_rows_for_experts(m, topk, num_rows_per_expert)

    output = torch.empty((total_m, n), dtype=dtype, device=DEVICE)
    cutlass_grouped_gemm_xe2(input_A, input_B, scale_B, bias, output,
                             num_rows_per_expert, n, k, num_experts)

    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = int(num_rows_per_expert[i].item())
        if cur_token_num == 0:
            continue
        inp = input_A[pre_token_sum:pre_token_sum + cur_token_num].to(
            torch.float32)
        wei = dequant_fp8_block_wei(input_B[i], scale_B[i])
        expert_out = inp @ wei
        if has_bias:
            expert_out = expert_out + bias[i].to(torch.float32)
        ref.append(expert_out.to(dtype))
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0)

    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)


# Exponent extremes for the wide-scale test: adjacent K blocks differ by
# 2^(2*BLOCK_FP8_MAX_EXP), and the full range spans 2^-20 .. 2^20 ratios.
BLOCK_FP8_MAX_EXP = 10


@pytest.mark.parametrize("m,n,k", [(4, 256, 1024), (128, 256, 1024)])
@pytest.mark.parametrize("pattern", ["alternating", "descending", "ascending"])
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=format_tc)
def test_xe_grouped_gemm_block_fp8_wide_scales(m, n, k, pattern, dtype):
    """Block scales laid out to force the worst case for the K-block rescale.

    The mainloop carries the accumulator in units of the current block's
    scale, so what matters is the ratio between adjacent K blocks, not the
    magnitude. Random exponents would not reliably produce large ratios, so
    each pattern is constructed:
      alternating -- every adjacent pair swings the full 2^(2*MAX_EXP)
      descending  -- scales shrink, so the accumulator grows monotonically
      ascending   -- scales grow, so the accumulator shrinks monotonically
    """
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    seed_everything(7)
    from vllm_xpu_kernels.moe_utils import dequant_fp8_block_wei

    num_experts, topk, group_size = 2, 1, 128
    total_m = m * topk
    num_k_blocks = k // group_size
    num_n_blocks = n // group_size

    input_A = torch.randn((total_m, k), dtype=dtype,
                          device=DEVICE).contiguous() / 10
    input_B = torch.empty(num_experts, k, n, dtype=torch.float8_e4m3fn,
                          device=DEVICE)
    for i in range(num_experts):
        hp = torch.randn(k, n, dtype=torch.float32, device=DEVICE) / 10
        input_B[i] = hp.to(torch.float8_e4m3fn)

    hi = float(BLOCK_FP8_MAX_EXP)
    if pattern == "alternating":
        per_k = torch.tensor([hi if i % 2 == 0 else -hi
                              for i in range(num_k_blocks)])
    elif pattern == "descending":
        per_k = torch.linspace(hi, -hi, num_k_blocks)
    else:
        per_k = torch.linspace(-hi, hi, num_k_blocks)

    # Exact powers of two so the reference dequant introduces no rounding of
    # its own and any mismatch is attributable to the kernel.
    exponents = per_k.to(DEVICE).view(1, num_k_blocks, 1).expand(
        num_experts, num_k_blocks, num_n_blocks)
    scale_B = torch.pow(2.0, exponents).contiguous()

    # Fail loudly if a shape change ever makes this test stop being "wide".
    assert scale_B.max() / scale_B.min() >= 2.0**(2 * BLOCK_FP8_MAX_EXP - 1)

    num_rows_per_expert = torch.zeros(num_experts,
                                      device=DEVICE,
                                      dtype=torch.int32)
    init_rows_for_experts(m, topk, num_rows_per_expert)

    output = torch.empty((total_m, n), dtype=dtype, device=DEVICE)
    cutlass_grouped_gemm_xe2(input_A, input_B, scale_B, None, output,
                             num_rows_per_expert, n, k, num_experts)

    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = int(num_rows_per_expert[i].item())
        if cur_token_num == 0:
            continue
        inp = input_A[pre_token_sum:pre_token_sum + cur_token_num].to(
            torch.float32)
        wei = dequant_fp8_block_wei(input_B[i], scale_B[i])
        ref.append((inp @ wei).to(dtype))
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0)

    # Scales spanning 2^20 make the dominant K block ~1e6 larger than the
    # smallest results, and a near-cancelled element cannot be resolved more
    # finely than one bf16 ULP of the terms that formed it. Measured error is
    # flat in the block ratio (~1e-3 of max) rather than growing with it, so
    # the floor is set from the output magnitude instead of using atol=0.
    atol = float(ref.abs().max()) * 2**-8
    torch.testing.assert_close(output, ref, rtol=3e-2, atol=atol)


NVFP4_MNK_FACTORS = [
    (4, 256, 256),
    (16, 256, 512),
    (64, 512, 512),
    (128, 512, 512),
]

_E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


@pytest.mark.parametrize("m,n,k", NVFP4_MNK_FACTORS)
@pytest.mark.parametrize("e", [2, 8])
@pytest.mark.parametrize("topk", [1])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [False, True])
def test_xe_grouped_gemm_nvfp4(m, n, k, e, topk, dtype, has_bias):
    """Native NVFP4 (E2M1 weights + E4M3FN gs=16 scales) Xe2 grouped GEMM."""
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    seed_everything(7)
    num_experts = e
    group_size = 16
    assert k % 32 == 0 and n % 16 == 0
    total_m = m * topk

    input_A = torch.randn((total_m, k), dtype=dtype,
                          device=DEVICE).contiguous() / 10
    # Packed E2M1 weights [E, N, K // 2] as uint8, E4M3FN scales [E, N, K // 16]
    input_B = torch.randint(0,
                            256, (num_experts, n, k // 2),
                            dtype=torch.uint8,
                            device=DEVICE).contiguous()
    scale_B = torch.randint(40,
                            72, (num_experts, n, k // group_size),
                            dtype=torch.uint8,
                            device=DEVICE).view(torch.float8_e4m3fn).contiguous()
    bias = (torch.randn((num_experts, n), dtype=dtype, device=DEVICE) /
            10 if has_bias else None)

    num_rows_per_expert = torch.zeros(num_experts,
                                      device=DEVICE,
                                      dtype=torch.int32)
    init_rows_for_experts(m, topk, num_rows_per_expert)

    output = torch.empty((total_m, n), dtype=dtype, device=DEVICE)
    cutlass_grouped_gemm_xe2(input_A, input_B, scale_B, bias, output,
                             num_rows_per_expert, n, k, num_experts)

    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=DEVICE)
    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = int(num_rows_per_expert[i].item())
        if cur_token_num == 0:
            continue
        inp = input_A[pre_token_sum:pre_token_sum + cur_token_num].to(
            torch.float32)
        b_packed = input_B[i].to(torch.int64)
        lo = lut[b_packed & 0xF]
        hi = lut[(b_packed >> 4) & 0xF]
        w = torch.stack([lo, hi], dim=-1).reshape(n, k // group_size,
                                                  group_size)
        sc = scale_B[i].to(torch.float32).unsqueeze(-1)
        wei = (w * sc).reshape(n, k)
        expert_out = inp @ wei.t()
        if has_bias:
            expert_out = expert_out + bias[i].to(torch.float32)
        ref.append(expert_out.to(dtype))
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0)

    atol = max(2e-2, float(ref.abs().max()) * 2e-2)
    torch.testing.assert_close(output, ref, rtol=2e-2, atol=atol)


def _ref_fp4_grouped_gemm(weight_format, input_A, input_B, scale_B, bias,
                          num_rows_per_expert, n, k, dtype):
    group_size = 16 if weight_format == "nvfp4" else 32
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=DEVICE)
    b_u8 = input_B.view(torch.uint8)
    out = torch.zeros((input_A.shape[0], n), dtype=dtype, device=DEVICE)
    pre = 0
    for i in range(num_rows_per_expert.numel()):
        r = int(num_rows_per_expert[i].item())
        if r == 0:
            continue
        inp = input_A[pre:pre + r].to(torch.float32)
        b_packed = b_u8[i].to(torch.int64)
        lo = lut[b_packed & 0xF]
        hi = lut[(b_packed >> 4) & 0xF]
        w = torch.stack([lo, hi], dim=-1).reshape(n, k // group_size,
                                                  group_size)
        if weight_format == "nvfp4":
            sc = scale_B[i].to(torch.float32).unsqueeze(-1)
        else:
            sc = torch.exp2(scale_B[i].to(torch.float32) - 127.0).unsqueeze(-1)
        wei = (w * sc).reshape(n, k)
        y = inp @ wei.t()
        if bias is not None:
            y = y + bias[i].to(torch.float32)
        out[pre:pre + r] = y.to(dtype)
        pre += r
    return out


@pytest.mark.parametrize("weight_format", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize(
    "e,n,k,row_pattern",
    [
        # Inkling-2-Mini single-stream decode (8 experts x 1 row)
        (128, 2304, 1152, [1] * 8),
        (128, 2304, 2304, [1] * 8),
        # E > 128 (multi-chunk active-expert scan)
        (256, 512, 1152, [1] * 8),
        # Stacked multi-row experts (MC=4 path, e.g. topk<=4 or hot experts)
        (128, 2304, 1152, [8]),
        (128, 2304, 1152, [4, 4]),
        (16, 256, 96, [2, 3, 1]),
        # Tail N (% 8 == 0, not % 32 == 0) + padding rows + empty experts
        (16, 120, 96, [1, 2]),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("has_bias", [False, True])
def test_xe_moe_decode_gemv_fp4(monkeypatch, weight_format, e, n, k,
                                row_pattern, dtype, has_bias):
    """128-GRF NVFP4/MXFP4 decode GEMV parity vs FP32 ref and CUTLASS."""
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    seed_everything(11)
    active_rows = sum(row_pattern)
    # Include trailing padding row on the last case to test untouched tail.
    total_m = active_rows + (1 if n == 120 else 0)
    group_size = 16 if weight_format == "nvfp4" else 32

    input_A = torch.randn((total_m, k), dtype=dtype,
                          device=DEVICE).contiguous() / 10
    b_raw = torch.randint(0,
                          256, (e, n, k // 2),
                          dtype=torch.uint8,
                          device=DEVICE).contiguous()
    if weight_format == "nvfp4":
        input_B = b_raw
        scale_B = torch.randint(40,
                                72, (e, n, k // group_size),
                                dtype=torch.uint8,
                                device=DEVICE).view(
                                    torch.float8_e4m3fn).contiguous()
    else:
        input_B = b_raw.view(torch.float4_e2m1fn_x2)
        scale_B = torch.randint(120,
                                128, (e, n, k // group_size),
                                dtype=torch.uint8,
                                device=DEVICE).contiguous()

    bias = (torch.randn((e, n), dtype=dtype, device=DEVICE).contiguous() /
            10 if has_bias else None)
    num_rows_per_expert = torch.zeros(e, device=DEVICE, dtype=torch.int32)
    stride = max(1, e // max(len(row_pattern), 1))
    for idx, cnt in enumerate(row_pattern):
        num_rows_per_expert[idx * stride] = cnt

    sentinel = 123.0
    out_gemv = torch.full((total_m, n), sentinel, dtype=dtype, device=DEVICE)
    monkeypatch.setenv("VLLM_XPU_MOE_DECODE_GEMV", "1")
    monkeypatch.setenv("VLLM_XPU_MOE_DECODE_GEMV_MAX_ROWS", "8")
    cutlass_grouped_gemm_xe2(input_A, input_B, scale_B, bias, out_gemv,
                             num_rows_per_expert, n, k, e)

    ref = _ref_fp4_grouped_gemm(weight_format, input_A, input_B, scale_B, bias,
                                num_rows_per_expert, n, k, dtype)
    atol = max(2e-2, float(ref[:active_rows].abs().max()) * 2e-2)
    torch.testing.assert_close(out_gemv[:active_rows],
                               ref[:active_rows],
                               rtol=2e-2,
                               atol=atol)
    if total_m > active_rows:
        assert torch.all(out_gemv[active_rows:] == sentinel)

    # Also verify in-process parity against CUTLASS when GEMV is disabled.
    out_cutlass = torch.full((total_m, n),
                             sentinel,
                             dtype=dtype,
                             device=DEVICE)
    monkeypatch.setenv("VLLM_XPU_MOE_DECODE_GEMV", "0")
    cutlass_grouped_gemm_xe2(input_A, input_B, scale_B, bias, out_cutlass,
                             num_rows_per_expert, n, k, e)
    torch.testing.assert_close(out_gemv[:active_rows],
                               out_cutlass[:active_rows],
                               rtol=2e-2,
                               atol=atol)


def test_xe_moe_decode_gemv_validation_passthrough(monkeypatch):
    """Invalid inputs must fall through to CUTLASS TORCH_CHECKs (no OOB)."""
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    monkeypatch.setenv("VLLM_XPU_MOE_DECODE_GEMV", "1")
    e, n, k, m = 4, 256, 128, 4
    a = torch.randn((m, k), dtype=torch.bfloat16, device=DEVICE)
    b = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8,
                      device=DEVICE).view(torch.float4_e2m1fn_x2)
    s = torch.randint(120, 128, (e, n, k // 32), dtype=torch.uint8,
                      device=DEVICE)
    rows = torch.tensor([1, 1, 1, 1], dtype=torch.int32, device=DEVICE)
    d = torch.empty((m, n), dtype=torch.bfloat16, device=DEVICE)

    # 1D bias must be rejected (CUTLASS requires 2D [E, N]).
    bad_bias = torch.zeros((n, ), dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(RuntimeError):
        cutlass_grouped_gemm_xe2(a, b, s, bad_bias, d, rows, n, k, e)

    # Bare uint8 weights + uint8 scales must not silently run as MXFP4.
    with pytest.raises(RuntimeError):
        cutlass_grouped_gemm_xe2(a, b.view(torch.uint8), s, None, d, rows, n,
                                 k, e)


@pytest.mark.parametrize("weight_format", ["nvfp4", "mxfp4"])
def test_xe_moe_decode_gemv_xpu_graph_replay(monkeypatch, weight_format):
    """XPU graph replay with changing routing must be bitwise equal to eager."""
    if not torch.xpu.is_available() or not hasattr(torch.xpu, "XPUGraph"):
        pytest.skip("XPU Graph required")
    monkeypatch.setenv("VLLM_XPU_MOE_DECODE_GEMV", "1")
    seed_everything(13)
    e, n, k, m = 32, 256, 256, 8
    group_size = 16 if weight_format == "nvfp4" else 32
    a = torch.randn((m, k), dtype=torch.bfloat16, device=DEVICE) / 10
    b_raw = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8,
                          device=DEVICE)
    if weight_format == "nvfp4":
        b = b_raw
        s = torch.randint(40, 72, (e, n, k // group_size), dtype=torch.uint8,
                          device=DEVICE).view(torch.float8_e4m3fn)
    else:
        b = b_raw.view(torch.float4_e2m1fn_x2)
        s = torch.randint(120, 128, (e, n, k // group_size), dtype=torch.uint8,
                          device=DEVICE)

    rows = torch.zeros(e, dtype=torch.int32, device=DEVICE)
    rows[:8] = 1
    out_g = torch.empty((m, n), dtype=torch.bfloat16, device=DEVICE)

    # Warmup then capture
    cutlass_grouped_gemm_xe2(a, b, s, None, out_g, rows, n, k, e)
    torch.xpu.synchronize()
    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g):
        cutlass_grouped_gemm_xe2(a, b, s, None, out_g, rows, n, k, e)

    # Replay with different routing (including stacked multi-row experts)
    rows.zero_()
    rows[3] = 4
    rows[17] = 3
    rows[29] = 1
    g.replay()
    torch.xpu.synchronize()

    out_eager = torch.empty((m, n), dtype=torch.bfloat16, device=DEVICE)
    cutlass_grouped_gemm_xe2(a, b, s, None, out_eager, rows, n, k, e)
    torch.xpu.synchronize()
    assert torch.equal(out_g, out_eager)
