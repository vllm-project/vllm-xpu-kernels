# SPDX-License-Identifier: Apache-2.0
import random

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401
from tests.ops.mx_utils import (_bfloat16_to_float4_e2m1fn_x2,
                                _floatx_unpacked_to_f32, unpack_uint4)
from tests.utils import KERNEL_DEVICE, REF_DEVICE, seed_everything
from vllm_xpu_kernels.fused_moe_interface import (
    cutlass_grouped_gemm as _cutlass_grouped_gemm)
from vllm_xpu_kernels.fused_moe_interface import (
    prepack_xe3_grouped_gemm_weight, xe3_grouped_gemm_b_prepack_group,
    xe3_grouped_gemm_dtype)


def cutlass_grouped_gemm(input_A, input_A_scale, input_B, *args, **kwargs):
    """The grouped GEMM over weights in the unpacked kernel layout, prepacked
    first when this build's Xe3 kernel reads them prepacked."""
    dtype = xe3_grouped_gemm_dtype(input_A, input_A_scale, input_B)
    prepacked = xe3_grouped_gemm_b_prepack_group(dtype) > 0
    if prepacked:
        input_B = prepack_xe3_grouped_gemm_weight(input_B, dtype)
    return _cutlass_grouped_gemm(input_A, input_A_scale, input_B, *args,
                                 b_prepacked=prepacked, **kwargs)

_CRI_GROUPED_GEMM_WARMED_UP = False


def maybe_warm_up_cri_grouped_gemm() -> None:
    global _CRI_GROUPED_GEMM_WARMED_UP

    if _CRI_GROUPED_GEMM_WARMED_UP:
        return
    if not torch.xpu.is_available() or not torch.ops._xpu_C.is_cri(0):
        return

    # CRI simulator warmup: the very first CUTLASS grouped GEMM dispatch
    # in a fresh process may produce incorrect results. Run a dummy GEMM
    # at test runtime, not import time, so pytest collection stays safe.
    _m, _n, _k = 32, 128, 128
    _a = torch.randn(_m, _k, dtype=torch.bfloat16, device="xpu")
    _b = torch.randn(1, _k, _n, dtype=torch.bfloat16, device="xpu")
    _o = torch.zeros(_m, _n, dtype=torch.bfloat16, device="xpu")
    cutlass_grouped_gemm(_a, None, _b, None, None, _o, [_m], _n, _k, 1)
    torch.xpu.current_stream().synchronize()
    del _a, _b, _o
    _CRI_GROUPED_GEMM_WARMED_UP = True

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available() or
    (not torch.ops._xpu_C.is_cri(0) and not torch.ops._xpu_C.is_nvl_p(0)),
    reason="XE3 tests only run on CRI or NVL_P.")

DEVICE = REF_DEVICE


def _to_kernel(x):
    return None if x is None else x.to(KERNEL_DEVICE)


@pytest.fixture(scope="module", autouse=True)
def warm_up_cri_grouped_gemm():
    maybe_warm_up_cri_grouped_gemm()

FUSED_MOE_MNK_FACTORS = [
    (1, 5120, 8192),
    (4, 5120, 8192),
    (16, 5120, 8192),
    (8192, 5120, 8192),
]
NUM_EXPERTS = [16]
TOP_KS = [1]

# MXFP uses BLK_M=256 tiles; CRI simulator hangs or produces NaN when
# per-expert M is too small. m=256 with seed=8 random partition gives
# [116, 140] for e=2, which avoids the simulator limitation.
MINI_MNK_MXFP = (256, 128, 128)

MINI_PYTEST_PARAMS = {
    "test_grouped_gemm": {
        "m,n,k": [(32, 128, 256)],
        "e": [2],
        "topk": [1],
        "dtype": [torch.bfloat16],
        "has_bias": [True],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_mxfp": {
        "m,n,k": [MINI_MNK_MXFP],
        "e": [2],
        "topk": [1],
        "recipe": ["mxfp4"],
        "has_bias": [True],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_w4a8": {
        "m,n,k": [MINI_MNK_MXFP],
        "e": [2],
        "topk": [1],
        "has_bias": [True],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_fp8block": {
        "m,n,k": [(32, 128, 256)],
        "e": [2],
        "topk": [1],
        "recipe": ["128x128"],
        "has_bias": [True],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_fp8_pertensor": {
        "m,n,k": [(32, 128, 256)],
        "e": [2],
        "topk": [1],
        "has_bias": [True],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_mid_batch": {
        "m,n,k": [(32, 256, 768), (192, 256, 768)],
    },
    "test_grouped_gemm_mxfp_mid_batch": {
        "m,n,k": [(32, 256, 768), (192, 256, 768)],
    },
    # Smallest shapes that still take the narrow normal tile: one expert over
    # NarrowNormalMinRows and the dtype's Mid ceiling, the narrowest ragged N
    # above WholeNMax, and a K past kShortKTiles.
    "test_grouped_gemm_ragged_n": {
        "m,n,k": [(768, 768, 320)],
        "e": [1],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_mxfp8_ragged_n": {
        "m,n,k": [(512, 768, 320)],
        "e": [1],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_fixed_counts": {
        "case": ["e128_fallback", "e128_skew"],
    },
    "test_grouped_gemm_w4a8_tiny_window": {
        "case": ["partial"],
        "n": [1280],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_mxfp_tiny_window": {
        "case": ["buckets"],
        "n": [1152],
        "recipe": ["mxfp4"],
        "has_bias": [False],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_mxfp4_prefill_ep": {
        "case": ["buckets"],
        "n,k": [(640, 512)],
        "w2": [False],
    },
    "test_grouped_gemm_mxfp_fixed_counts": {
        "case": ["e128_fallback"],
    },
    "test_grouped_gemm_mxfp8_short_k_n3072": {
        "n": [3072],
        "k": [128],
        "has_bias": [False],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_mxfp4_short_k_half": {
        "n": [2048],
        "k": [192],
        "has_bias": [False],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_mxfp4_short_k_half_uniform": {
        "k": [192],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_packed_counts": {
        "case": ["e32_heavy"],
    },
    "test_grouped_gemm_mxfp8_whole_n": {
        "n": [384],
        "k": [512],
        "scheduler": ["default", "dynamic"],
    },
    "test_grouped_gemm_bf16_whole_n": {
        "n": [288],
        "has_bias": [True],
    },
    "test_grouped_gemm_fp8_pertensor_whole_n": {
        "n": [384],
        "k": [512],
        "has_bias": [True],
        "scheduler": ["default"],
    },
    "test_grouped_gemm_fp8_pertensor_large": {
        "m,n,k,topk": [(16, 256, 256, 8)],
        "scheduler": ["default"],
    },
}


def random_partition(size_a: int, target: int):
    cuts = sorted(random.sample(range(target + size_a - 1), size_a - 1))
    cuts = [-1] + cuts + [target + size_a - 1]
    result = [cuts[i + 1] - cuts[i] - 1 for i in range(size_a)]
    return result


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm(m,
                      n,
                      k,
                      e,
                      topk,
                      dtype,
                      has_bias,
                      scheduler,
                      rows_per_expert=None,
                      fp32_ref=False):
    seed_everything(7)
    num_experts = e
    if rows_per_expert is None:
        rows_per_expert = random_partition(e, m * topk)
    assert (len(rows_per_expert) == e)
    # input
    input_A = torch.randn((sum(rows_per_expert), k),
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
    total_m = sum(rows_per_expert)
    output = torch.zeros((total_m, n), dtype=dtype, device=DEVICE)
    output_kernel = output.to(KERNEL_DEVICE)
    cutlass_grouped_gemm(_to_kernel(input_A), None, _to_kernel(input_B), None,
                         _to_kernel(bias), output_kernel,
                         rows_per_expert, n, k, num_experts,
                         scheduler=scheduler)
    output = output_kernel.to(DEVICE)
    # ref gg
    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = rows_per_expert[i]
        if cur_token_num == 0:
            continue
        input = ref_A[pre_token_sum:pre_token_sum + cur_token_num, :]
        weight = input_B[i, :, :]
        if fp32_ref:
            # One rounding, as the kernel stores: a bf16 matmul rounds before
            # the bias lands and can miss a cancelling output by a few ulps.
            expert_output = input.float() @ weight.float()
            if has_bias:
                expert_output += bias[i].float()
            expert_output = expert_output.to(dtype)
        else:
            expert_output = input @ weight
            if has_bias:
                expert_output += bias[i]
        ref.append(expert_output)
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0)

    torch.testing.assert_close(output, ref, rtol=2e-2, atol=1e-2)


def ceil_div(a, b):
    return (a + b - 1) // b


# largest power of 2 representable in `torch.float8_e4m3fn`
F8E4M3_LARGEST_POW2 = 8
# largest power of 2 representable in `torch.float4_e2m1fn_x2`
FP4E2M1FN_LARGEST_POW2 = 2.0
# max value of `torch.float8_e4m3fn` (448)
F8E4M3_MAX_VAL = torch.finfo(torch.float8_e4m3fn).max
# exponent bias of `torch.float8_e8m0fnu`
F8E8M0_EXP_BIAS = 127
# exponent and mantissa bits of `torch.float4_e2m1fn_x2`
FP4_EBITS, FP4_MBITS = 2, 1
FP4_MAX_VAL = 6.0
def data_to_mx_scale(x, block_size, recipe):
    # simple implementation of https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
    # section 6.3, not all edge cases (such as NaN) are handled/tested
    if recipe == "mxfp8":
        largest_pow2 = F8E4M3_LARGEST_POW2
    elif recipe == "mxfp4":
        largest_pow2 = FP4E2M1FN_LARGEST_POW2
    else:
        raise ValueError(
            f"data_to_mx_scale(): Unsupported mx recipe: {recipe}")
    orig_shape = x.shape
    x = x.reshape(-1, block_size)
    max_abs = torch.amax(torch.abs(x), 1)
    largest_p2_lt_max_abs = torch.floor(torch.log2(max_abs))
    scale_e8m0_unbiased = largest_p2_lt_max_abs - largest_pow2
    scale_e8m0_unbiased = torch.clamp(scale_e8m0_unbiased,
                                      -1 * F8E8M0_EXP_BIAS, F8E8M0_EXP_BIAS)
    scale_e8m0_biased = scale_e8m0_unbiased + F8E8M0_EXP_BIAS
    scale_e8m0_biased = scale_e8m0_biased.to(torch.uint8)
    scale_e8m0_biased = scale_e8m0_biased.view(torch.float8_e8m0fnu)
    return scale_e8m0_biased.reshape(*orig_shape[:-1],
                                     orig_shape[-1] // block_size)


def fp4_e2m1fn_x2_to_float(t: torch.Tensor) -> torch.Tensor:
    return _floatx_unpacked_to_f32(unpack_uint4(t.cpu()),
                                   FP4_EBITS, FP4_MBITS).to(t.device)


def bfloat16_to_fp4_e2m1fn_x2(t: torch.Tensor) -> torch.Tensor:
    assert t.dtype == torch.bfloat16
    assert t.shape[-1] % 2 == 0
    return _bfloat16_to_float4_e2m1fn_x2(t)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("recipe", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm_mxfp(m,
                           n,
                           k,
                           e,
                           topk,
                           recipe,
                           has_bias,
                           scheduler,
                           rows_per_expert=None,
                           w2=False,
                           extra_rows=0):
    if recipe == "mxfp4" and torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip(reason="MXFP4 is not supported on NVL_P")
    seed_everything(8)
    num_experts = e
    if rows_per_expert is None:
        rows_per_expert = random_partition(e, m * topk)
    assert (len(rows_per_expert) == e)


    BLOCK_SIZE = 32
    m = sum(rows_per_expert)
    A_ref = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16)
    B_ref = torch.randn((num_experts, n, k),
                        device=DEVICE,
                        dtype=torch.bfloat16)
    A_scale = data_to_mx_scale(A_ref, BLOCK_SIZE, recipe)  # (m, scale_k)
    # cutlass PR #570 requires per-expert scale-A surface width to be a
    # multiple of 4 elements (4-byte aligned 2D block load). Allocate the
    # scale-A buffer with each expert's M dimension padded up to 4 and
    # leave the padding rows as zeros (they are out-of-bounds rows that
    # the kernel ignores via the problem shape M).
    scale_k = ceil_div(k, BLOCK_SIZE)
    padded_rows_per_expert = [(gm + 3) & ~3 for gm in rows_per_expert]
    padded_m_total = sum(padded_rows_per_expert)
    A_scale_k = torch.zeros((padded_m_total + extra_rows, scale_k),
                            dtype=A_scale.dtype,
                            device=DEVICE)
    cumu_m = 0
    cumu_padded = 0
    for gm, gm_padded in zip(rows_per_expert, padded_rows_per_expert):
        if gm != 0:
            # Per-expert scale block is stored MN-major (column-major along M).
            # Use the padded M as the leading dimension so the kernel can
            # consume a 4-aligned surface width.
            cur_slice = A_scale_k[cumu_padded:cumu_padded + gm_padded, :].view(
                scale_k, gm_padded)[:, :gm]
            cur_slice.copy_(A_scale[cumu_m:cumu_m + gm, :].transpose(
                -1, -2).contiguous())
        cumu_m += gm
        cumu_padded += gm_padded
    if recipe == "mxfp8":
        B_scale = data_to_mx_scale(B_ref, BLOCK_SIZE,
                                   recipe)  # (e, n, scale_k)
        B_scale = B_scale.transpose(-1, -2).contiguous().transpose(-1, -2)
        assert (A_scale_k.is_contiguous())
        max_val = F8E4M3_MAX_VAL
        min_val = -1 * max_val
        A = (A_ref.reshape(-1, BLOCK_SIZE) /
             A_scale.reshape(m * ceil_div(k, BLOCK_SIZE), 1).float()).reshape(
                 m, k)
        A = A.clamp(min=min_val, max=max_val).to(torch.float8_e4m3fn)
        B = (B_ref.reshape(-1, BLOCK_SIZE) / B_scale.reshape(
            num_experts * n * ceil_div(k, BLOCK_SIZE), 1).float()).reshape(
                num_experts, n, k)
        B = B.clamp(min=min_val,
                    max=max_val).to(torch.float8_e4m3fn)  # (e, n, k)
        B = B.transpose(-1, -2).contiguous().transpose(-1, -2)
    elif recipe == "mxfp4":
        B_scale = data_to_mx_scale(B_ref, BLOCK_SIZE, recipe)
        B_scale = B_scale.transpose(-1, -2).contiguous().transpose(-1, -2)
        max_val = FP4_MAX_VAL
        min_val = -1 * max_val
        A = (A_ref.reshape(-1, BLOCK_SIZE) / A_scale.reshape(
            m * ceil_div(k, BLOCK_SIZE), 1).bfloat16()).reshape(m, k)
        A = A.clamp(min=min_val, max=max_val)
        A = bfloat16_to_fp4_e2m1fn_x2(A)
        B = (B_ref.reshape(-1, BLOCK_SIZE) / B_scale.reshape(
            num_experts * n * ceil_div(k, BLOCK_SIZE), 1).bfloat16()).reshape(
                num_experts, n, k)
        B = B.clamp(min=min_val, max=max_val)
        B = bfloat16_to_fp4_e2m1fn_x2(B)

    if has_bias:
        bias = torch.randn((num_experts, n),
                           dtype=torch.float32,
                           device=DEVICE)
    else:
        bias = None
    # extra_rows: A, its scales and D hold rows past the counted ones, as the
    # remap buffers do under expert parallelism. The kernel may read those A
    # rows but must leave the output rows alone.
    A_k = A
    if extra_rows:
        A_k = torch.empty((m + extra_rows, A.shape[1]),
                          dtype=A.dtype,
                          device=DEVICE)
        A_bytes = A_k.view(torch.uint8)
        A_bytes[:m] = A.view(torch.uint8)
        A_bytes[m:] = torch.randint(0,
                                    256, (extra_rows, A_bytes.shape[1]),
                                    dtype=torch.uint8,
                                    device=DEVICE)
    output = torch.zeros((m + extra_rows, n),
                         dtype=torch.bfloat16,
                         device=DEVICE)
    output_kernel = output.to(KERNEL_DEVICE)
    cutlass_grouped_gemm(_to_kernel(A_k), _to_kernel(A_scale_k), _to_kernel(B),
                         _to_kernel(B_scale), _to_kernel(bias), output_kernel,
                         rows_per_expert, n, k, num_experts,
                         scheduler=scheduler,
                         w2=w2)
    output = output_kernel.to(DEVICE)
    assert not output[m:].any(), "rows past the counted ones were written"
    output = output[:m]
    # ref gg
    if recipe == "mxfp8":
        A_dq = A.float().reshape(-1, BLOCK_SIZE) * (A_scale.reshape(
            m * ceil_div(k, BLOCK_SIZE), 1).float())
        B_dq = B.float().reshape(-1, BLOCK_SIZE) * (B_scale.reshape(
            num_experts * n * ceil_div(k, BLOCK_SIZE), 1).float())
    elif recipe == "mxfp4":
        A_dq = fp4_e2m1fn_x2_to_float(A).reshape(-1, BLOCK_SIZE) * (
            A_scale.reshape(m * ceil_div(k, BLOCK_SIZE), 1).float())
        B_dq = fp4_e2m1fn_x2_to_float(B).reshape(
            -1, BLOCK_SIZE) * (B_scale.reshape(
                num_experts * n * ceil_div(k, BLOCK_SIZE), 1).float())
    A_dq = A_dq.reshape(m, k)
    B_dq = B_dq.reshape(num_experts, n, k)

    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = rows_per_expert[i]
        if cur_token_num == 0:
            continue
        input = A_dq[pre_token_sum:pre_token_sum + cur_token_num, :]
        weight = B_dq[i, :, :]
        expert_output = input @ weight.transpose(-1, -2).contiguous()
        if has_bias:
            expert_output += bias[i]
        ref.append(expert_output)
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0).bfloat16()

    print("ref: ", ref, ref.shape)
    print("ker: ", output, output.shape)
    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)


# Mid batch: more rows in total than the decode ceiling (128), but spread over
# 128 experts so that none exceeds it. The first two stay under 8 rows an
# expert and take the plan-free decode launch; 192 tokens is 12 an expert, so
# it goes to the general kernel, which checks the counts on the device. K=768
# has a scale_K (24) that is not a multiple of 16, so the MX cases also cover
# the per-tile alignment check.
MID_BATCH_MNK = [(32, 1536, 2048), (64, 2048, 768), (192, 2048, 768)]


@pytest.mark.parametrize("m,n,k", MID_BATCH_MNK)
@pytest.mark.parametrize("scheduler", ["static"])
def test_grouped_gemm_mid_batch(m, n, k, scheduler):
    test_grouped_gemm(m, n, k, 128, 8, torch.bfloat16, False, scheduler)


@pytest.mark.parametrize("m,n,k", MID_BATCH_MNK)
@pytest.mark.parametrize("recipe", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("scheduler", ["static"])
def test_grouped_gemm_mxfp_mid_batch(m, n, k, recipe, scheduler):
    test_grouped_gemm_mxfp(m, n, k, 128, 8, recipe, False, scheduler)


# MXFP4 prefill kernels of both entries, from 128 rows an expert on average.
@pytest.mark.parametrize("m,n,k", [(4096, 2560, 320), (2048, 5120, 576),
                                   (2048, 5120, 288), (2048, 640, 2560),
                                   (4096, 1152, 5120)])
@pytest.mark.parametrize("w2", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
def test_grouped_gemm_mxfp4_prefill(m, n, k, w2, has_bias):
    test_grouped_gemm_mxfp(m, n, k, 128, 8, "mxfp4", has_bias, "default",
                           w2=w2)


# Expert parallelism: A, its scales and D are sized for every routed row and
# the rank's experts hold few of them, so the row total takes the MXFP4
# prefill kernels while most experts fit a partial Tiny tile. The w13 kernels
# and the w2 kernel below MinK read such a tile's A at the bucket's height
# (PrefillFullTileA, PrefillShortKFullTileA); the w2 kernel from MinK on does
# so in its Tiny64 and Tiny128 tiles (HalfMidFullTileAFromTiny64). K=512 is
# under MinK (no Mid buckets); N=640 leaves a partial half-width tile.
#   partial  every expert a partial Tiny128 tile
#   buckets  all four Tiny buckets, one empty expert
#   skewed   two experts past the Tiny ceiling next to partial Tiny tiles
EP_PREFILL_COUNTS = {
    "partial": [72, 85, 100, 127, 96, 97, 65, 113],
    "buckets": [1, 8, 20, 33, 64, 127, 0, 40],
    "skewed": [300, 10, 0, 50, 128, 129, 1, 64],
}


@pytest.mark.parametrize("case", list(EP_PREFILL_COUNTS))
@pytest.mark.parametrize("n,k", [(1024, 2048), (640, 512)])
@pytest.mark.parametrize("w2", [False, True])
def test_grouped_gemm_mxfp4_prefill_ep(case, n, k, w2):
    counts = EP_PREFILL_COUNTS[case]
    # Buffers of 512 rows an expert, under a fifth of them counted.
    extra_rows = 4 * 128 * len(counts) - sum(counts)
    test_grouped_gemm_mxfp(0, n, k, len(counts), 1, "mxfp4", False, "default",
                           counts, w2=w2, extra_rows=extra_rows)


# Ragged N: a 512-wide normal tile leaves a quarter of the padded N unused at
# N=768 and a sixth at N=1280, so the host takes the 256-wide normal variant
# instead (see greedy_normal_n). Only the normal buckets switch, and the mean
# rows an expert decides both the switch and the bucket, so random_partition
# still leaves Mid and Tiny experts whose widths the plan has to agree with at
# the same time. Every recipe other than MXFP8 and BF16 already tiles normals
# at 256. These are prefill-sized, so "default" resolves to a dynamic handout.
RAGGED_N_MNK = [(6144, 768, 2048), (6144, 1280, 2048)]


@pytest.mark.parametrize("m,n,k", RAGGED_N_MNK)
@pytest.mark.parametrize("e", [8])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm_ragged_n(m, n, k, e, scheduler):
    test_grouped_gemm(m, n, k, e, 1, torch.bfloat16, False, scheduler)


@pytest.mark.parametrize("m,n,k", RAGGED_N_MNK)
@pytest.mark.parametrize("e", [8])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm_mxfp8_ragged_n(m, n, k, e, scheduler):
    test_grouped_gemm_mxfp(m, n, k, e, 1, "mxfp8", False, scheduler)


# More rows than a decode launch, at most 128 an expert on average: the general
# kernel, which checks the counts on the device and runs Tiny tiles when none
# is past the ceiling. W4A8 there reads a partial Tiny tile's A at the bucket's
# height (FullTileAWindow). K=512 keeps the MX scales on the Aligned store.
# MXFP8 and MXFP4 at K=2048 run that branch on half-width tiles with K rotated
# (TinyWindowNarrow); N=1152 leaves a partial 256-wide tile.
#   partial  every expert under 128 rows, most of them partial Tiny128 tiles
#   buckets  every expert under 128 rows, over all four Tiny buckets
#   skewed   two experts past the ceiling, so the general plan runs
TINY_WINDOW_COUNTS = {
    "partial": [72, 85, 100, 127, 96, 97, 65, 113],
    "buckets": [1, 8, 20, 33, 64, 127, 0, 40],
    "skewed": [300, 10, 0, 50, 128, 129, 1, 64],
}


@pytest.mark.parametrize("case", list(TINY_WINDOW_COUNTS))
@pytest.mark.parametrize("n", [1280, 2048])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm_w4a8_tiny_window(case, n, scheduler):
    counts = TINY_WINDOW_COUNTS[case]
    test_grouped_gemm_w4a8(0, n, 512, len(counts), 1, False, scheduler,
                           counts)


@pytest.mark.parametrize("case", list(TINY_WINDOW_COUNTS))
@pytest.mark.parametrize("n", [1152, 1280])
@pytest.mark.parametrize("recipe", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm_mxfp_tiny_window(case, n, recipe, has_bias, scheduler):
    counts = TINY_WINDOW_COUNTS[case]
    test_grouped_gemm_mxfp(0, n, 2048, len(counts), 1, recipe, has_bias,
                           scheduler, counts)
    # The w2 entry (MXFP4W2), rotating over a partial last K tile.
    if recipe == "mxfp4":
        test_grouped_gemm_mxfp(0, n, 1952, len(counts), 1, recipe, has_bias,
                               scheduler, counts, w2=True)


def fixed_counts(e, heavy):
    # 0..4 rows an expert, zeros included, so the total passes the decode
    # ceiling while every expert stays under it. `heavy` puts one expert over
    # it; the last expert is kept non-empty so that at 512 experts its offsets
    # come from the second scan chunk.
    counts = [(i * 7) % 5 for i in range(e)]
    counts[-1] = 3
    if heavy:
        counts[3] = heavy
    return counts


# Counts the decode schedules have to get right, all with
# 128 < total <= E * 8. Which schedule runs depends on experts per K tile:
# at or under 32 the plan-free launch takes it and walks an over-ceiling
# expert in 128-row slices; past it the general kernel checks the counts on
# the device. K=512 and K=256 split the cases between the two.
#   e512_decode    every expert <= 128, taken with four counts a load
#   e510_decode    same, but E % 4 != 0 takes the scalar loop
#   e128_fallback  one expert at 129 rows, one past the ceiling
#   e512_fallback  one expert over, so the general plan is built with 513
#                  entries on a 512-wide workgroup: two scan chunks
#   e128_skew      most of the batch on one expert, still under 8 rows an
#                  expert: the plan-free launch walks it in six slices, the
#                  last one partial
FIXED_COUNT_CASES = {
    "e512_decode": (512, 0),
    "e510_decode": (510, 0),
    "e128_fallback": (128, 129),
    "e512_fallback": (512, 200),
    "e128_skew": (128, 700),
}


@pytest.mark.parametrize("case", list(FIXED_COUNT_CASES))
@pytest.mark.parametrize("k", [512, 256])
@pytest.mark.parametrize("scheduler", ["static"])
def test_grouped_gemm_fixed_counts(case, k, scheduler):
    e, heavy = FIXED_COUNT_CASES[case]
    counts = fixed_counts(e, heavy)
    test_grouped_gemm(0, 256, k, e, 1, torch.bfloat16, False, scheduler,
                      counts)


# Few experts on a long K (32 at K=4096), where the plan-free launch ranks
# the non-empty experts so their workgroups come first in the grid.
#   e32_packed  zeros included, every expert <= 4 rows
#   e32_heavy   one expert at 100 rows: past 64 with the weights spilling the
#               LLC, so a dynamic request takes the persistent grid
#   e32_slices  one expert at 180 rows, walked in two slices
PACKED_COUNT_CASES = {
    "e32_packed": (32, 0),
    "e32_heavy": (32, 100),
    "e32_slices": (32, 180),
}


@pytest.mark.parametrize("case", list(PACKED_COUNT_CASES))
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm_packed_counts(case, scheduler):
    e, heavy = PACKED_COUNT_CASES[case]
    counts = fixed_counts(e, heavy)
    test_grouped_gemm(0, 256, 4096, e, 1, torch.bfloat16, False, scheduler,
                      counts)


@pytest.mark.parametrize("case", list(FIXED_COUNT_CASES))
@pytest.mark.parametrize("k", [512, 256])
@pytest.mark.parametrize("recipe", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("scheduler", ["static"])
def test_grouped_gemm_mxfp_fixed_counts(case, k, recipe, scheduler):
    e, heavy = FIXED_COUNT_CASES[case]
    counts = fixed_counts(e, heavy)
    test_grouped_gemm_mxfp(0, 256, k, e, 1, recipe, False, scheduler,
                           counts)


# MXFP8 with a K loop of at most 4 tiles runs on the half-width general path.
# N = 1536 / 3072 must stay on MidN 256 there: the half-width MidN 384 kernel
# spilled to private memory after #427 and ran 2-4x slower. Bias takes the
# Native store and no bias CheckAlignment; the counts reach Tiny and Normal
# buckets.
SHORT_K_COUNTS = [0, 1, 31, 64, 65, 128, 129, 200, 257, 300, 1000, 7] * 2


@pytest.mark.parametrize("n", [1536, 3072])
@pytest.mark.parametrize("k", [128, 192, 256])
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("scheduler", ["default", "dynamic"])
def test_grouped_gemm_mxfp8_short_k_n3072(n, k, has_bias, scheduler):
    test_grouped_gemm_mxfp(0, n, k, len(SHORT_K_COUNTS), 1, "mxfp8", has_bias,
                           scheduler, SHORT_K_COUNTS)


# MXFP4 with at most 4 K tiles (K <= 512 at its 128-wide K tile) also runs on
# the half-width general path. K = 192 / 320 are not K-tile multiples and pad
# in the prepacked layout; the dynamic scheduler hands out the short tiles.
@pytest.mark.parametrize("n", [2048, 2560])
@pytest.mark.parametrize("k", [128, 192, 320, 384, 512])
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("scheduler", ["default", "dynamic"])
def test_grouped_gemm_mxfp4_short_k_half(n, k, has_bias, scheduler):
    test_grouped_gemm_mxfp(0, n, k, len(SHORT_K_COUNTS), 1, "mxfp4", has_bias,
                           scheduler, SHORT_K_COUNTS)


# Equal experts past 128 rows each take the MXFP4 Uniform store, here on the
# half-width path.
@pytest.mark.parametrize("k", [192, 512])
@pytest.mark.parametrize("scheduler", ["default", "dynamic"])
def test_grouped_gemm_mxfp4_short_k_half_uniform(k, scheduler):
    counts = [300] * 8
    test_grouped_gemm_mxfp(0, 2048, k, len(counts), 1, "mxfp4", False,
                           scheduler, counts)


# MXFP8 and BF16 prefill with 256 < N <= 384 take the whole-N launch (one N
# tile of 320 or 384 columns, row buckets 32, 64, 96 and 128, larger experts
# peeled 128 rows at a time) once the batch averages 8 rows an expert. The
# counts land on every bucket edge and peel, with empty experts in between;
# K=2560 is the qwen3-next TP4 w13 shape, and BF16 N=288 pads the 320 tile.
WHOLE_N_COUNTS = [0, 1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129,
                  0, 255, 256, 257, 300, 1000, 7, 8, 9, 0] * 2


@pytest.mark.parametrize("n", [256, 320, 384])
@pytest.mark.parametrize("k", [2560, 512])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm_mxfp8_whole_n(n, k, scheduler):
    counts = WHOLE_N_COUNTS
    test_grouped_gemm_mxfp(0, n, k, len(counts), 1, "mxfp8", False,
                           scheduler, counts)


@pytest.mark.parametrize("n", [256, 288, 320, 384])
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("scheduler", ["default", "dynamic"])
def test_grouped_gemm_bf16_whole_n(n, has_bias, scheduler):
    counts = WHOLE_N_COUNTS
    test_grouped_gemm(0, n, 512, len(counts), 1, torch.bfloat16, has_bias,
                      scheduler, counts, fp32_ref=True)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm_w4a8(m,
                           n,
                           k,
                           e,
                           topk,
                           has_bias,
                           scheduler,
                           rows_per_expert=None):
    # W4A8: MXFP8 activation (A, e4m3 + e8m0 scale) x MXFP4 weight
    # (B, e2m1 + e8m0 scale). The kernel consumes A natively and upconverts the
    # 4-bit weight to e4m3 (lossless) before the block-scaled DPAS.
    if torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip(reason="W4A8 (MXFP4 weight) is not supported on NVL_P")
    seed_everything(8)
    num_experts = e
    if rows_per_expert is None:
        rows_per_expert = random_partition(e, m * topk)
    assert (len(rows_per_expert) == e)

    BLOCK_SIZE = 32
    m = sum(rows_per_expert)
    scale_k = ceil_div(k, BLOCK_SIZE)
    A_ref = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16)
    B_ref = torch.randn((num_experts, n, k),
                        device=DEVICE,
                        dtype=torch.bfloat16)

    # --- Activation A -> MXFP8 (mirrors the mxfp8 branch of the mxfp test). ---
    A_scale = data_to_mx_scale(A_ref, BLOCK_SIZE, "mxfp8")  # (m, scale_k)
    # cutlass PR #570 requires per-expert scale-A surface width to be a multiple
    # of 4 elements; pad each expert's M up to 4 and store the scale MN-major.
    padded_rows_per_expert = [(gm + 3) & ~3 for gm in rows_per_expert]
    padded_m_total = sum(padded_rows_per_expert)
    A_scale_k = torch.zeros((padded_m_total, scale_k),
                            dtype=A_scale.dtype,
                            device=DEVICE)
    cumu_m = 0
    cumu_padded = 0
    for gm, gm_padded in zip(rows_per_expert, padded_rows_per_expert):
        if gm != 0:
            cur_slice = A_scale_k[cumu_padded:cumu_padded + gm_padded, :].view(
                scale_k, gm_padded)[:, :gm]
            cur_slice.copy_(A_scale[cumu_m:cumu_m + gm, :].transpose(
                -1, -2).contiguous())
        cumu_m += gm
        cumu_padded += gm_padded
    assert (A_scale_k.is_contiguous())
    A = (A_ref.reshape(-1, BLOCK_SIZE) /
         A_scale.reshape(m * scale_k, 1).float()).reshape(m, k)
    A = A.clamp(min=-F8E4M3_MAX_VAL,
                max=F8E4M3_MAX_VAL).to(torch.float8_e4m3fn)

    # --- Weight B -> MXFP4 (mirrors the mxfp4 branch of the mxfp test). ---
    B_scale = data_to_mx_scale(B_ref, BLOCK_SIZE, "mxfp4")  # (e, n, scale_k)
    B_scale = B_scale.transpose(-1, -2).contiguous().transpose(-1, -2)
    B = (B_ref.reshape(-1, BLOCK_SIZE) / B_scale.reshape(
        num_experts * n * scale_k, 1).bfloat16()).reshape(num_experts, n, k)
    B = B.clamp(min=-FP4_MAX_VAL, max=FP4_MAX_VAL)
    B = bfloat16_to_fp4_e2m1fn_x2(B)

    if has_bias:
        bias = torch.randn((num_experts, n),
                           dtype=torch.float32,
                           device=DEVICE)
    else:
        bias = None
    output = torch.zeros((m, n), dtype=torch.bfloat16, device=DEVICE)
    output_kernel = output.to(KERNEL_DEVICE)
    cutlass_grouped_gemm(_to_kernel(A), _to_kernel(A_scale_k), _to_kernel(B),
                         _to_kernel(B_scale), _to_kernel(bias), output_kernel,
                         rows_per_expert, n, k, num_experts,
                         scheduler=scheduler)
    output = output_kernel.to(DEVICE)

    # ref gg: dequantize A (fp8) and B (fp4) then matmul per expert.
    A_dq = (A.float().reshape(-1, BLOCK_SIZE) *
            A_scale.reshape(m * scale_k, 1).float()).reshape(m, k)
    B_dq = (fp4_e2m1fn_x2_to_float(B).reshape(-1, BLOCK_SIZE) *
            B_scale.reshape(num_experts * n * scale_k, 1).float()).reshape(
                num_experts, n, k)

    ref = []
    pre_token_sum = 0
    for i in range(num_experts):
        cur_token_num = rows_per_expert[i]
        if cur_token_num == 0:
            continue
        input = A_dq[pre_token_sum:pre_token_sum + cur_token_num, :]
        weight = B_dq[i, :, :]
        # Contiguous: torch's XPU fp32 matmul is wrong for a transposed
        # operand at a few rows and K = 8192.
        expert_output = input @ weight.T.contiguous()
        if has_bias:
            expert_output += bias[i]
        ref.append(expert_output)
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0).bfloat16()

    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)


def hp_from_128x128(x_lp, x_scale):
    orig_shape = x_lp.shape
    M, K = orig_shape
    x_lp = x_lp.view(M // 128, 128, K // 128, 128)
    x_scale = x_scale.unsqueeze(1).unsqueeze(-1)
    x_hp = x_lp.to(torch.float32)
    x_hp = x_hp * x_scale
    return x_hp.reshape(orig_shape).to(torch.float32)


def hp_from_1x128(x_lp, x_scale):
    orig_shape = x_lp.shape
    x_lp = x_lp.reshape(x_lp.shape[0], x_lp.shape[-1] // 128, 128)
    x_hp = x_lp.to(torch.float32)
    x_hp = x_hp * x_scale.unsqueeze(-1)
    return x_hp.reshape(orig_shape).to(torch.float32)


def fill_zero(x_fp8):
    mask = (x_fp8.float() == 0)
    x_fp8[mask] = torch.randn_like(x_fp8.float())[mask].to(x_fp8.dtype)


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("recipe", ["128x128"])
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm_fp8block(m, n, k, e, topk, recipe, has_bias, scheduler):
    assert (recipe == "128x128")
    seed_everything(8)
    num_experts = e
    rows_per_expert = random_partition(e, m * topk)
    assert (len(rows_per_expert) == e)

    m = sum(rows_per_expert)

    A_fp32 = torch.randn((m, k), device=DEVICE, dtype=torch.float32)
    a_fp8 = A_fp32.to(torch.float8_e4m3fn)
    a_scales = torch.randn(m * k // 128, device=DEVICE,
                           dtype=torch.float32).reshape(m, k // 128)
    fill_zero(a_scales)
    assert (not (a_scales == 0).any())

    B_fp32 = torch.randn((num_experts, n, k),
                         device=DEVICE,
                         dtype=torch.float32)
    b_fp8 = B_fp32.to(torch.float8_e4m3fn).transpose(
        -1, -2).contiguous().transpose(-1, -2)
    b_scales = torch.randn(num_experts * (n // 128) * (k // 128),
                           device=DEVICE,
                           dtype=torch.float32).reshape(
                               num_experts, n // 128, k // 128)
    fill_zero(b_scales)
    assert (not (b_scales == 0).any())

    if has_bias:
        bias = torch.randn((num_experts, n),
                           dtype=torch.float32,
                           device=DEVICE)
    else:
        bias = None

    output = torch.zeros((m, n), dtype=torch.bfloat16, device=DEVICE)
    output_kernel = output.to(KERNEL_DEVICE)
    cutlass_grouped_gemm(_to_kernel(a_fp8), _to_kernel(a_scales),
                         _to_kernel(b_fp8), _to_kernel(b_scales),
                         _to_kernel(bias), output_kernel,
                         rows_per_expert, n, k, num_experts,
                         scheduler=scheduler)
    output = output_kernel.to(DEVICE)

    # ref gg
    ref = []
    pre_token_sum = 0
    a_ref = hp_from_1x128(a_fp8, a_scales)
    for i in range(num_experts):
        cur_token_num = rows_per_expert[i]
        if cur_token_num == 0:
            continue
        input = a_ref[pre_token_sum:pre_token_sum + cur_token_num, :]
        weight = hp_from_128x128(b_fp8[i, :, :], b_scales[i, :, :])

        expert_output = input @ weight.T
        if has_bias:
            expert_output += bias[i]
        ref.append(expert_output)
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0).bfloat16()

    print("ref: ", ref, ref.shape)
    print("ker: ", output, output.shape)
    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)


# Block-FP8 tiles of 192 rows and up keep the accumulator in units of the
# current K group's scale. Switching to a group whose scale is zero, or tiny
# against the scales so far, must not overflow (2^21 accumulated at 2^10,
# then a unit of 2^-100, is 2^131), and a zero-scale group adds nothing.
# One expert of 256 rows runs a 256-row tile; every element is
# 128 * 128 * 128 * 32 * 32 = 2^31 from the large group.
@pytest.mark.parametrize("small_scale", [0.0, 2.0**-50],
                         ids=["scale_0", "scale_2^-50"])
@pytest.mark.parametrize("small_values", [0.0, 128.0],
                         ids=["values_0", "values_128"])
@pytest.mark.parametrize("small_first", [False, True],
                         ids=["large_first", "small_first"])
def test_grouped_gemm_fp8block_scale_range(small_scale, small_values,
                                           small_first):
    m = n = k = 256
    num_experts = 1
    rows_per_expert = [m]
    big, small = (1, 0) if small_first else (0, 1)

    a = torch.full((m, k), 128.0, device=DEVICE)
    a[:, small * 128:(small + 1) * 128] = small_values
    a_fp8 = a.to(torch.float8_e4m3fn)
    b = torch.full((num_experts, n, k), 128.0, device=DEVICE)
    b[:, :, small * 128:(small + 1) * 128] = small_values
    b_fp8 = b.to(torch.float8_e4m3fn)
    b_fp8 = b_fp8.transpose(-1, -2).contiguous().transpose(-1, -2)
    a_scales = torch.empty((m, k // 128), device=DEVICE)
    a_scales[:, big] = 32.0
    a_scales[:, small] = small_scale
    b_scales = torch.empty((num_experts, n // 128, k // 128), device=DEVICE)
    b_scales[:, :, big] = 32.0
    b_scales[:, :, small] = small_scale

    output = torch.zeros((m, n), dtype=torch.bfloat16, device=DEVICE)
    output_kernel = output.to(KERNEL_DEVICE)
    cutlass_grouped_gemm(_to_kernel(a_fp8), _to_kernel(a_scales),
                         _to_kernel(b_fp8), _to_kernel(b_scales), None,
                         output_kernel, rows_per_expert, n, k, num_experts)
    output = output_kernel.to(DEVICE)

    ref = (hp_from_1x128(a_fp8, a_scales)
           @ hp_from_128x128(b_fp8[0], b_scales[0]).T).bfloat16()
    assert torch.isfinite(output.float()).all()
    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)
    assert (ref.float() == 2.0**31).all()


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm_fp8_pertensor(m,
                                    n,
                                    k,
                                    e,
                                    topk,
                                    has_bias,
                                    scheduler,
                                    rows_per_expert=None):
    # Per-tensor FP8: a single global scalar scales all of A (shape [1]); one
    # scalar per expert scales that expert's B (shape [E]).
    seed_everything(8)
    num_experts = e
    if rows_per_expert is None:
        rows_per_expert = random_partition(e, m * topk)
    assert (len(rows_per_expert) == e)

    m = sum(rows_per_expert)

    A_fp32 = torch.randn((m, k), device=DEVICE, dtype=torch.float32)
    a_fp8 = A_fp32.to(torch.float8_e4m3fn)
    a_scale = torch.randn(1, device=DEVICE, dtype=torch.float32)
    fill_zero(a_scale)
    assert (not (a_scale == 0).any())

    B_fp32 = torch.randn((num_experts, n, k),
                         device=DEVICE,
                         dtype=torch.float32)
    b_fp8 = B_fp32.to(torch.float8_e4m3fn).transpose(
        -1, -2).contiguous().transpose(-1, -2)
    b_scale = torch.randn(num_experts, device=DEVICE, dtype=torch.float32)
    fill_zero(b_scale)
    assert (not (b_scale == 0).any())

    if has_bias:
        bias = torch.randn((num_experts, n),
                           dtype=torch.float32,
                           device=DEVICE)
    else:
        bias = None

    output = torch.zeros((m, n), dtype=torch.bfloat16, device=DEVICE)
    output_kernel = output.to(KERNEL_DEVICE)
    cutlass_grouped_gemm(_to_kernel(a_fp8), _to_kernel(a_scale),
                         _to_kernel(b_fp8), _to_kernel(b_scale),
                         _to_kernel(bias), output_kernel,
                         rows_per_expert, n, k, num_experts,
                         scheduler=scheduler)
    output = output_kernel.to(DEVICE)

    # ref gg: dequantize A by the single scalar and each expert's B by its
    # scalar, then matmul per expert.
    ref = []
    pre_token_sum = 0
    a_ref = a_fp8.float() * a_scale.item()
    for i in range(num_experts):
        cur_token_num = rows_per_expert[i]
        if cur_token_num == 0:
            continue
        input = a_ref[pre_token_sum:pre_token_sum + cur_token_num, :]
        weight = b_fp8[i, :, :].float() * b_scale[i].item()

        expert_output = input @ weight.T
        if has_bias:
            expert_output += bias[i]
        ref.append(expert_output)
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0).bfloat16()

    print("ref: ", ref, ref.shape)
    print("ker: ", output, output.shape)
    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("n", [256, 320, 384])
@pytest.mark.parametrize("k", [2560, 512])
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("scheduler", ["default", "dynamic"])
def test_grouped_gemm_fp8_pertensor_whole_n(n, k, has_bias, scheduler):
    counts = WHOLE_N_COUNTS
    test_grouped_gemm_fp8_pertensor(0, n, k, len(counts), 1, has_bias,
                                    scheduler, counts)


# Large-scale per-tensor FP8 cases: many experts, varied topk
FP8_PERTENSOR_LARGE_CASES = [
    # (m, n, k, topk)
    (1, 3072, 4096, 8),       # decode
    (16, 3072, 4096, 8),      # small batch
    (512, 3072, 4096, 8),     # medium batch
    (16384, 3072, 4096, 8),   # large batch
    (131072, 3072, 4096, 1),  # prefill: large M triggers prefill tile policy
]


@pytest.mark.parametrize("m,n,k,topk", FP8_PERTENSOR_LARGE_CASES)
@pytest.mark.parametrize("e", [192])
@pytest.mark.parametrize("has_bias", [False])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_grouped_gemm_fp8_pertensor_large(m, n, k, e, topk, has_bias,
                                          scheduler):
    seed_everything(8)
    num_experts = e
    rows_per_expert = random_partition(e, m * topk)
    assert (len(rows_per_expert) == e)

    m = sum(rows_per_expert)

    A_fp32 = torch.randn((m, k), device=DEVICE, dtype=torch.float32)
    a_fp8 = A_fp32.to(torch.float8_e4m3fn)
    a_scale = torch.randn(1, device=DEVICE, dtype=torch.float32)
    fill_zero(a_scale)

    B_fp32 = torch.randn((num_experts, n, k),
                         device=DEVICE,
                         dtype=torch.float32)
    b_fp8 = B_fp32.to(torch.float8_e4m3fn).transpose(
        -1, -2).contiguous().transpose(-1, -2)
    b_scale = torch.randn(num_experts, device=DEVICE, dtype=torch.float32)
    fill_zero(b_scale)

    output = torch.zeros((m, n), dtype=torch.bfloat16, device=DEVICE)
    output_kernel = output.to(KERNEL_DEVICE)
    cutlass_grouped_gemm(_to_kernel(a_fp8), _to_kernel(a_scale),
                         _to_kernel(b_fp8), _to_kernel(b_scale),
                         None, output_kernel,
                         rows_per_expert, n, k, num_experts,
                         scheduler=scheduler)
    torch.xpu.synchronize()
    output = output_kernel.to(DEVICE)

    # ref
    ref = []
    pre_token_sum = 0
    a_ref = a_fp8.float() * a_scale.item()
    for i in range(num_experts):
        cur_token_num = rows_per_expert[i]
        if cur_token_num == 0:
            continue
        input = a_ref[pre_token_sum:pre_token_sum + cur_token_num, :]
        weight = b_fp8[i, :, :].float() * b_scale[i].item()
        expert_output = input @ weight.T
        ref.append(expert_output)
        pre_token_sum += cur_token_num
    ref = torch.cat(ref, dim=0).bfloat16()

    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)


def _prepack_reference(weight, group):
    """Element-wise prepack in the DPAS B register image order (generalized
    to an atom group for 4-bit)."""
    num_experts = weight.shape[0]
    if weight.dtype == torch.float4_e2m1fn_x2:
        src = weight.view(torch.uint8).view(torch.int32)
        n, k_dwords = src.shape[1], src.shape[2]
        dst = torch.empty_like(src)
        for e in range(num_experts):
            for nn in range(n):
                for kd in range(k_dwords):
                    atom = kd // 8
                    row = (((atom // group) * (n // 16) + nn // 16) * group +
                           atom % group) * 8 + kd % 8
                    dst.view(num_experts, -1)[e, row * 16 + nn % 16] = \
                        src[e, nn, kd]
        return dst.view(torch.uint8).view(weight.dtype)
    kn = weight if weight.is_contiguous() else weight.transpose(1, 2)
    word = torch.uint8 if kn.element_size() == 1 else torch.int16
    src = kn.view(word)
    k, n = src.shape[1], src.shape[2]
    pack = 4 // kn.element_size()
    k_atom = 8 * pack
    dst = torch.empty_like(src).view(num_experts, -1)
    for e in range(num_experts):
        for kk in range(k):
            atom = kk // k_atom
            row = (((atom // group) * (n // 16) + 0) * group +
                   atom % group) * 8 + (kk % k_atom) // pack
            for nn in range(n):
                r = row + (nn // 16) * group * 8
                dst[e, (r * 16 + nn % 16) * pack + kk % pack] = src[e, kk, nn]
    out = dst.view(src.shape).view(weight.dtype)
    return out if weight.is_contiguous() else out.transpose(1, 2)


@pytest.mark.parametrize("dtype,torch_dtype", [
    ("bf16", torch.bfloat16),
    ("fp16", torch.float16),
    ("fp8_block", torch.float8_e4m3fn),
    ("mxfp4", torch.float4_e2m1fn_x2),
])
@pytest.mark.parametrize("group", [1, 2])
@pytest.mark.parametrize("transposed", [False, True])
def test_prepack_xe3_grouped_gemm_weight_layout(dtype, torch_dtype, group,
                                                transposed):
    if torch_dtype == torch.float4_e2m1fn_x2 and transposed:
        pytest.skip("4-bit weights are only taken as [E, N, K/2]")
    num_experts, n = 2, 32
    if torch_dtype == torch.float4_e2m1fn_x2:
        k = 64 * group * 2
        weight = torch.randint(0, 256, (num_experts, n, k // 2),
                               dtype=torch.uint8).view(torch_dtype)
    else:
        k = 256 // (8 * torch.empty((), dtype=torch_dtype).element_size()) \
            * group * 2
        bits = torch.randint(0, 120, (num_experts, k, n), dtype=torch.uint8) \
            if torch_dtype == torch.float8_e4m3fn else \
            torch.randn(num_experts, k, n).to(torch_dtype)
        weight = bits.view(torch_dtype) if bits.dtype == torch.uint8 else bits
        if transposed:
            weight = weight.transpose(1, 2)
    packed = prepack_xe3_grouped_gemm_weight(weight, dtype, group=group)
    ref = _prepack_reference(weight, group)
    assert packed.shape == weight.shape and packed.stride() == weight.stride()


    def raw(t):
        return (t if t.is_contiguous() else t.transpose(1, 2)).view(torch.uint8)

    assert torch.equal(raw(packed), raw(ref))


@pytest.mark.parametrize("dtype,torch_dtype,k", [
    ("bf16", torch.bfloat16, 176),
    ("fp8_block", torch.float8_e4m3fn, 176),
    ("mxfp4", torch.float4_e2m1fn_x2, 160),
])
@pytest.mark.parametrize("transposed", [False, True])
def test_prepack_xe3_grouped_gemm_weight_k_tail(dtype, torch_dtype, k,
                                                transposed):
    # A K that is not a whole prepack group is zero-padded up to one: the
    # image equals the prepack of the explicitly zero-padded weight.
    if torch_dtype == torch.float4_e2m1fn_x2 and transposed:
        pytest.skip("4-bit weights are only taken as [E, N, K/2]")
    num_experts, n, group = 2, 32, 1
    if torch_dtype == torch.float4_e2m1fn_x2:
        weight = torch.randint(1, 256, (num_experts, n, k // 2),
                               dtype=torch.uint8).view(torch_dtype)
        k_group = 64
        padded = torch.nn.functional.pad(
            weight.view(torch.uint8),
            (0, (-k % k_group) // 2)).view(torch_dtype)
    else:
        if torch_dtype == torch.bfloat16:
            group = 2
        bits = torch.randint(1, 120, (num_experts, k, n), dtype=torch.uint8) \
            if torch_dtype == torch.float8_e4m3fn else \
            torch.randn(num_experts, k, n).to(torch_dtype)
        weight = bits.view(torch_dtype) if bits.dtype == torch.uint8 else bits
        pack = 4 // weight.element_size()
        k_group = 8 * pack * group
        word = torch.uint8 if weight.element_size() == 1 else torch.int16
        padded = torch.nn.functional.pad(
            weight.view(word), (0, 0, 0, -k % k_group)).view(torch_dtype)
        if transposed:
            weight, padded = weight.transpose(1, 2), padded.transpose(1, 2)
    packed = prepack_xe3_grouped_gemm_weight(weight, dtype, group=group)
    ref = prepack_xe3_grouped_gemm_weight(padded, dtype, group=group)
    assert packed.shape == ref.shape and packed.stride() == ref.stride()

    def raw(t):
        return (t if t.is_contiguous() else t.transpose(1, 2)).view(torch.uint8)

    assert torch.equal(raw(packed), raw(ref))


# K not a whole prepack group: glm-4.5-air tp8 w2 (K=176, bf16 / fp8) and
# qwen3.8-next-flash tp4 / llama-4-scout tp16 w2 (K=160, mxfp4).
K_TAIL_MNK = [(16, 4096, 176), (2048, 4096, 176)]
K_TAIL_MNK_MXFP = [(16, 2560, 160), (2048, 2560, 160)]


@pytest.mark.parametrize("m,n,k", K_TAIL_MNK)
@pytest.mark.parametrize("scheduler", ["default", "static"])
def test_grouped_gemm_k_tail(m, n, k, scheduler):
    test_grouped_gemm(m, n, k, 16, 4, torch.bfloat16, False, scheduler)


@pytest.mark.parametrize("m,n,k", K_TAIL_MNK_MXFP)
@pytest.mark.parametrize("recipe", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("scheduler", ["default", "static"])
def test_grouped_gemm_mxfp_k_tail(m, n, k, recipe, scheduler):
    test_grouped_gemm_mxfp(m, n, k, 16, 4, recipe, False, scheduler)


@pytest.mark.parametrize("m,n,k", K_TAIL_MNK)
@pytest.mark.parametrize("scheduler", ["default", "static"])
def test_grouped_gemm_fp8_pertensor_k_tail(m, n, k, scheduler):
    test_grouped_gemm_fp8_pertensor(m, n, k, 16, 4, False, scheduler)


def _mxfp4_operands(rows_per_expert, n, k):
    """A, its padded MN-major scales, B and B scales for an MXFP4 grouped GEMM,
    on the kernel device, laid out as test_grouped_gemm_mxfp builds them."""
    block = 32
    e, m, scale_k = len(rows_per_expert), sum(rows_per_expert), k // block
    a_ref = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16)
    b_ref = torch.randn((e, n, k), device=DEVICE, dtype=torch.bfloat16)
    a_scale = data_to_mx_scale(a_ref, block, "mxfp4")
    padded = [(r + 3) & ~3 for r in rows_per_expert]
    a_scale_k = torch.zeros((sum(padded), scale_k),
                            dtype=a_scale.dtype,
                            device=DEVICE)
    row, prow = 0, 0
    for r, pr in zip(rows_per_expert, padded):
        if r:
            a_scale_k[prow:prow + pr, :].view(scale_k, pr)[:, :r].copy_(
                a_scale[row:row + r, :].transpose(-1, -2))
        row, prow = row + r, prow + pr
    b_scale = data_to_mx_scale(b_ref, block, "mxfp4")
    b_scale = b_scale.transpose(-1, -2).contiguous().transpose(-1, -2)
    a = (a_ref.reshape(-1, block) /
         a_scale.reshape(-1, 1).bfloat16()).reshape(m, k)
    b = (b_ref.reshape(-1, block) /
         b_scale.reshape(-1, 1).bfloat16()).reshape(e, n, k)
    a = bfloat16_to_fp4_e2m1fn_x2(a.clamp(-FP4_MAX_VAL, FP4_MAX_VAL))
    b = bfloat16_to_fp4_e2m1fn_x2(b.clamp(-FP4_MAX_VAL, FP4_MAX_VAL))
    return [_to_kernel(t) for t in (a, a_scale_k, b, b_scale)]


def _routed_counts(e, topk, tokens, heavy=0):
    counts = [0] * e
    for _ in range(tokens):
        for x in random.sample(range(e), topk):
            counts[x] += 1
    counts[0] += heavy
    return counts


# A layer's MXFP4 w13 launch publishes the decode plan, and zeroes the w2 tile
# counter kept in it, for the layer's w2 launch. w2 has to match a launch that
# builds its own plan and counter, on the planned short-K decode tile (e256)
# and on the general kernel (e64), for two layers on one buffer.
# e64_over_ceiling: num_tokens understates the routing, so one expert passes
# the Tiny ceiling and w13 takes no decode path.
SHARED_PLAN_CASES = {
    "e256_short_k": (256, 8, 16, 0, 512, 256, 256, 256),
    "e64_general": (64, 8, 64, 0, 512, 1024, 256, 1024),
    "e64_over_ceiling": (64, 8, 64, 200, 512, 1024, 256, 1024),
}


@pytest.mark.parametrize("case", list(SHARED_PLAN_CASES))
@pytest.mark.parametrize("scheduler", ["default", "dynamic"])
def test_grouped_gemm_mxfp4_shared_plan(case, scheduler):
    if torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip(reason="MXFP4 is not supported on NVL_P")
    seed_everything(8)
    e, topk, tokens, heavy, n13, k13, n2, k2 = SHARED_PLAN_CASES[case]
    counts = _routed_counts(e, topk, tokens, heavy)
    m = sum(counts)
    w13_ops = _mxfp4_operands(counts, n13, k13)
    w2_ops = _mxfp4_operands(counts, n2, k2)
    plan = torch.empty(4 * (e + 1), dtype=torch.int32, device=KERNEL_DEVICE)

    def w2(expert_plan):
        out = torch.zeros((m, n2), dtype=torch.bfloat16, device=KERNEL_DEVICE)
        cutlass_grouped_gemm(*w2_ops[:2], w2_ops[2], w2_ops[3], None, out,
                             counts, n2, k2, e, scheduler=scheduler,
                             num_tokens=tokens, w2=True,
                             expert_plan=expert_plan)
        return out

    ref = w2(None)
    for _ in range(2):
        out13 = torch.zeros((m, n13), dtype=torch.bfloat16,
                            device=KERNEL_DEVICE)
        cutlass_grouped_gemm(*w13_ops[:2], w13_ops[2], w13_ops[3], None,
                             out13, counts, n13, k13, e, scheduler=scheduler,
                             num_tokens=tokens, expert_plan=plan)
        torch.testing.assert_close(w2(plan), ref, rtol=0, atol=0)
