# SPDX-License-Identifier: Apache-2.0
import math
import os

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401
from tests.fused_moe.test_grouped_gemm_xe3 import (
    bfloat16_to_fp4_e2m1fn_x2, data_to_mx_scale, fp4_e2m1fn_x2_to_float,
    hp_from_1x128, hp_from_128x128, maybe_warm_up_cri_grouped_gemm)
from tests.utils import (KERNEL_DEVICE, REF_DEVICE, e8m0_filled_empty,
                         seed_everything)
from vllm_xpu_kernels.fused_moe_interface import (REF_FUSED_MOE_ENV,
                                                  SCHEDULER_ENV,
                                                  USE_MXFP4_FP8_ENV,
                                                  XpuFusedMoe,
                                                  _get_grouped_gemm_scheduler,
                                                  quant_fp8_act,
                                                  quant_mxfp_act)
from vllm_xpu_kernels.moe_utils import quant_act_xpu, quant_fp8_pertensor_act

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available() or
    (not torch.ops._xpu_C.is_cri(0) and not torch.ops._xpu_C.is_nvl_p(0)),
    reason="XE3 tests only run on CRI or NVL_P.")

# Device on which the reference tensors are built and the reference
# computation runs. Defaults to tests.utils.REF_DEVICE (selected via
# VLLM_XPU_TEST_REF_DEVICE: "xpu" by default, "cpu" for CPU-hosted reference
# tensors). The legacy VLLM_XPU_FUSED_MOE_TEST_DEVICE still overrides it when
# set. The kernel itself always runs on XPU.
DEVICE = (os.environ.get("VLLM_XPU_FUSED_MOE_TEST_DEVICE", "").strip().lower()
          or REF_DEVICE)
assert DEVICE in ("xpu", "cpu"), (
    f"VLLM_XPU_FUSED_MOE_TEST_DEVICE must be 'xpu' or 'cpu', got {DEVICE!r}")


def _to_kernel(x):
    return None if x is None else x.to(KERNEL_DEVICE)


def _ref_quant_fp8_pertensor_act(x):
    # dynamic_scaled_fp8_quant has no CPU kernel: run it on KERNEL_DEVICE and
    # bring the result back to the reference device.
    q, scale = quant_fp8_pertensor_act(_to_kernel(x))
    return q.to(x.device), scale.to(x.device)


@pytest.fixture(scope="module", autouse=True)
def warm_up_cri_grouped_gemm():
    maybe_warm_up_cri_grouped_gemm()

# shape for Llama-4-scout
FUSED_MOE_MNK_FACTORS = [
    (1, 5120, 8192),
    (4, 5120, 8192),
    (16, 5120, 8192),
    (8192, 5120, 8192),
]
NUM_EXPERTS = [16]
TOP_KS = [1, 2]
EP_RANK = [0, 1, 2, 3]
EP_SIZE = [4]

MINI_PYTEST_PARAMS = {
    "default": {
        "m,n,k": [(64, 256, 256)],
        "e": [2],
        "topk": [2],
        "recipe": ["bf16", "mxfp8", "mxfp4", "fp8block", "fp8", "mxfp4_fp8"],
        "has_bias": [True],
        "scheduler": ["default"],
    },
    "test_fused_moe_swiglu_limit_in_act_quant": {
        "m,n,k": [(256, 512, 256)],
        "recipe": ["mxfp8", "mxfp4", "fp8block", "mxfp4_fp8"],
        "gemm1_clamp_limit": [0.05],
    },
    # Only the mx recipes have M-padded scale surfaces; the default bf16
    # recipe is unsupported here.
    "test_fused_moe_mx_scale_surfaces_need_no_fill": {
        "m": [37],
        "recipe": ["mxfp8", "mxfp4", "mxfp4_fp8"],
    },
    "test_fused_moe_bias_with_padding_routes": {
        "routing": ["halfpad"],
        "recipe": ["mxfp4"],
        "fused_gate_up": [False],
    },
    "test_fused_moe_mxfp4_ep": {
        "m": [384],
        "n,k": [(256, 512)],
        "ep_rank": [3],
    },
}

RECIPE_TO_DTYPE = {
    "bf16": (torch.bfloat16, None),
    "fp16": (torch.float16, None),
    "mxfp8": (torch.float8_e4m3fn, torch.float8_e8m0fnu),
    "fp8block": (torch.float8_e4m3fn, torch.float32),
    "mxfp4": (torch.float4_e2m1fn_x2, torch.float8_e8m0fnu),
    # Per-tensor fp8: one scalar per expert for the weights.
    "fp8": (torch.float8_e4m3fn, torch.float32),
    # W4A8: mxfp4 weights consumed with mxfp8 activations.
    "mxfp4_fp8": (torch.float4_e2m1fn_x2, torch.float8_e8m0fnu),
}


def quant_fp8_pertensor_weight(w):
    """Quantize [E, ...] weights to fp8 with a single scalar per expert."""
    F8E4M3_MAX_VAL = torch.finfo(torch.float8_e4m3fn).max
    num_experts = w.shape[0]
    amax = w.reshape(num_experts, -1).float().abs().amax(dim=1)
    scales = (amax / F8E4M3_MAX_VAL).clamp(min=torch.finfo(torch.float32).eps)
    q = (w.float() / scales.view(-1, 1, 1)).clamp(
        -F8E4M3_MAX_VAL, F8E4M3_MAX_VAL).to(torch.float8_e4m3fn)
    return q, scales


def quant_mxfp_weight(w, recipe):
    # max value of `torch.float8_e4m3fn` (448)
    F8E4M3_MAX_VAL = torch.finfo(torch.float8_e4m3fn).max
    FP4_MAX_VAL = 6.0

    BLOCK_SIZE = 32
    if recipe == "mxfp8":
        max_val = F8E4M3_MAX_VAL
        min_val = -1 * max_val
    elif recipe == "mxfp4":
        max_val = FP4_MAX_VAL
        min_val = -1 * max_val

    orig_shape = w.shape
    w_scales = data_to_mx_scale(w.to(torch.bfloat16), BLOCK_SIZE, recipe)
    if recipe == "mxfp8":
        w = (w.to(torch.bfloat16).reshape(-1, BLOCK_SIZE) /
             w_scales.reshape(-1, 1).float()).reshape(orig_shape)
        w = w.clamp(min=min_val,
                    max=max_val).to(torch.float8_e4m3fn)  # (e, n, k)
    elif recipe == "mxfp4":
        w = (w.to(torch.bfloat16).reshape(-1, BLOCK_SIZE) /
             w_scales.reshape(-1, 1).bfloat16()).reshape(orig_shape)
        w = w.clamp(min=min_val, max=max_val)
        w = bfloat16_to_fp4_e2m1fn_x2(w)
    return w, w_scales


def _ref_matmul(x, w):
    """x @ w.T in fp32. w.T is made contiguous: torch's XPU fp32 matmul
    returns wrong values for a transposed operand at a few rows and a long K
    (e.g. M <= 4, K = 8192)."""
    return x.to(torch.float32) @ w.T.to(torch.float32).contiguous()


def ref_fused_moe(recipe,
                  x,
                  w13,
                  w13_scales,
                  w13_bias,
                  w2,
                  w2_scales,
                  w2_bias,
                  expert_weights,
                  expert_indices,
                  num_per_tok,
                  activation,
                  num_experts,
                  ep_rank=0,
                  ep_size=1):

    flat_expert_indices = expert_indices.view(-1)
    flat_expert_weights = expert_weights.view(-1, 1)

    expert_start_id = num_experts * ep_rank
    expert_end_id = expert_start_id + num_experts
    expert_cache = torch.zeros_like(x).to(torch.float32)
    idxs = flat_expert_indices.argsort()
    counts = flat_expert_indices.bincount().cpu().numpy()
    tokens_per_expert = counts.cumsum()
    token_idxs = idxs // num_per_tok

    if recipe == "fp8block":
        _q, _scale = quant_fp8_act(x)
        x = hp_from_1x128(_q, _scale)
    elif recipe == "mxfp8":
        act_ori_shape = x.shape
        w13_ori_shape = w13.shape
        w2_ori_shape = w2.shape
        _q, _scale = quant_mxfp_act(x, "mxfp8")
        x = _q.float().reshape(-1, 32) * (_scale.reshape(-1, 1).float())
        x = x.reshape(act_ori_shape)
        w13 = w13.float().reshape(-1, 32) * (w13_scales.reshape(-1, 1).float())
        w2 = w2.float().reshape(-1, 32) * (w2_scales.reshape(-1, 1).float())
        w13 = w13.reshape(w13_ori_shape)
        w2 = w2.reshape(w2_ori_shape)
    elif recipe == "mxfp4":
        act_ori_shape = x.shape
        _q, _scale = quant_mxfp_act(x, "mxfp4")
        x = fp4_e2m1fn_x2_to_float(_q).reshape(-1, 32) * (_scale.reshape(
            -1, 1).float())
        x = x.reshape(act_ori_shape)
        w13_ori_shape = w13.shape
        w2_ori_shape = w2.shape
        w13 = fp4_e2m1fn_x2_to_float(w13).reshape(
            -1, 32) * (w13_scales.reshape(-1, 1).float())
        w2 = fp4_e2m1fn_x2_to_float(w2).reshape(-1, 32) * (w2_scales.reshape(
            -1, 1).float())
        w13 = w13.reshape(w13_ori_shape[:-1] + (w13_ori_shape[-1] * 2, ))
        w2 = w2.reshape(w2_ori_shape[:-1] + (w2_ori_shape[-1] * 2, ))
    elif recipe == "mxfp4_fp8":
        # W4A8: mxfp8 activations against mxfp4 weights.
        act_ori_shape = x.shape
        _q, _scale = quant_mxfp_act(x, "mxfp8")
        x = _q.float().reshape(-1, 32) * (_scale.reshape(-1, 1).float())
        x = x.reshape(act_ori_shape)
        w13_ori_shape = w13.shape
        w2_ori_shape = w2.shape
        w13 = fp4_e2m1fn_x2_to_float(w13).reshape(
            -1, 32) * (w13_scales.reshape(-1, 1).float())
        w2 = fp4_e2m1fn_x2_to_float(w2).reshape(-1, 32) * (w2_scales.reshape(
            -1, 1).float())
        w13 = w13.reshape(w13_ori_shape[:-1] + (w13_ori_shape[-1] * 2, ))
        w2 = w2.reshape(w2_ori_shape[:-1] + (w2_ori_shape[-1] * 2, ))
    elif recipe == "fp8":
        _q, _scale = _ref_quant_fp8_pertensor_act(x)
        x = _q.float() * _scale
        w13 = w13.float() * w13_scales.view(-1, 1, 1)
        w2 = w2.float() * w2_scales.view(-1, 1, 1)

    for expert_id, end_idx in enumerate(tokens_per_expert):
        start_idx = 0 if expert_id == 0 else tokens_per_expert[expert_id - 1]
        if (start_idx == end_idx) or (expert_id
                                      < expert_start_id) or (expert_id
                                                             >= expert_end_id):
            continue
        exp_token_idxs = token_idxs[start_idx:end_idx]
        expert_tokens = x[exp_token_idxs]

        ### dequant weight13
        expert_w13 = w13[expert_id, :, :]
        if recipe == "fp8block":
            expert_w13 = hp_from_128x128(w13[expert_id, :, :],
                                         w13_scales[expert_id, :, :])
        ###

        w1, w3 = torch.split(expert_w13,
                             int(list(expert_w13.shape)[0] / 2),
                             dim=0)
        if w13_bias is not None:
            w1_bias, w3_bias = w13_bias[expert_id, :].chunk(2)
        act_fn = torch.nn.SiLU()
        gemm1 = _ref_matmul(expert_tokens, w1)
        if w13_bias is not None:
            gemm1 += w1_bias.to(torch.float32)

        gate = act_fn(gemm1)
        up = _ref_matmul(expert_tokens, w3)
        if w13_bias is not None:
            up += w3_bias.to(torch.float32)

        ### quant act for gemm2 and dequant weight 2
        gemm2_input = gate * up
        expert_w2 = w2[expert_id, :, :]
        if recipe == "fp8block":
            expert_w2 = hp_from_128x128(w2[expert_id, :, :],
                                        w2_scales[expert_id, :, :])
            _q, _scale = quant_fp8_act(gemm2_input)
            gemm2_input = hp_from_1x128(_q, _scale)
        elif recipe == "mxfp8":
            _q, _scale = quant_mxfp_act(gemm2_input, "mxfp8")
            gemm2_input = _q.float().reshape(-1, 32) * (_scale.reshape(
                -1, 1).float())
            gemm2_input = gemm2_input.reshape(_q.shape)
        elif recipe == "mxfp4":
            _q, _scale = quant_mxfp_act(gemm2_input, "mxfp4")
            gemm2_input = fp4_e2m1fn_x2_to_float(_q).reshape(
                -1, 32) * (_scale.reshape(-1, 1).float())
            gemm2_input = gemm2_input.reshape(_q.shape[:-1] +
                                              (_q.shape[-1] * 2, ))
        elif recipe == "mxfp4_fp8":
            _q, _scale = quant_mxfp_act(gemm2_input, "mxfp8")
            gemm2_input = _q.float().reshape(-1, 32) * (_scale.reshape(
                -1, 1).float())
            gemm2_input = gemm2_input.reshape(_q.shape)
        elif recipe == "fp8":
            _q, _scale = _ref_quant_fp8_pertensor_act(gemm2_input)
            gemm2_input = _q.float() * _scale
        ###

        expert_out = _ref_matmul(gemm2_input, expert_w2)

        if w2_bias is not None:
            expert_out += w2_bias[expert_id, :].to(torch.float32)

        expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])
        expert_cache.scatter_reduce_(0,
                                     exp_token_idxs.view(-1, 1).repeat(
                                         1, x.shape[-1]),
                                     expert_out,
                                     reduce='sum')
    if recipe in ["bf16", "fp16"]:
        expert_cache = expert_cache.to(x.dtype)
    return expert_cache


# Serving never passes `scheduler`, so what this returns for an unset env var
# is the schedule every deployment gets.
@pytest.mark.parametrize("value,expected", [
    (None, "default"), ("", "default"), ("   ", "default"),
    ("default", "default"), ("static", "static"), ("dynamic", "dynamic"),
    ("Dynamic", "dynamic"), ("  STATIC  ", "static"),
])
def test_grouped_gemm_scheduler_env(value, expected, monkeypatch):
    if value is None:
        monkeypatch.delenv(SCHEDULER_ENV, raising=False)
    else:
        monkeypatch.setenv(SCHEDULER_ENV, value)
    assert _get_grouped_gemm_scheduler() == expected


# Including the booleans the variable used to take: reading "1" as dynamic
# under the new name would be a trap.
@pytest.mark.parametrize("value", ["fastest", "1", "0", "on", "off"])
def test_grouped_gemm_scheduler_env_rejects_unknown(value, monkeypatch):
    monkeypatch.setenv(SCHEDULER_ENV, value)
    with pytest.raises(ValueError, match="not a tile schedule"):
        _get_grouped_gemm_scheduler()


@pytest.mark.parametrize("m,n,k", FUSED_MOE_MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("recipe", [
    "bf16", "fp16", "mxfp8", "mxfp4", "fp8block", "fp8", "mxfp4_fp8"
])
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("scheduler", ["default", "static", "dynamic"])
def test_fused_moe(m, n, k, e, topk, recipe, has_bias, scheduler, monkeypatch):
    if recipe in ("mxfp4", "mxfp4_fp8") and torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip(reason="MXFP4 is not supported on NVL_P")
    if topk > e:
        pytest.skip(f"topk={topk} > num_experts={e}")

    # Select the Xe3 grouped-GEMM tile schedule for both gemm1 and gemm2.
    # "default" is the one serving uses, so it is covered here too.
    monkeypatch.setenv(SCHEDULER_ENV, scheduler)

    # W4A8 shares the mxfp4 weight dtype, so it is only reachable through the
    # opt-in env var that _get_recipe() consults.
    if recipe == "mxfp4_fp8":
        monkeypatch.setenv(USE_MXFP4_FP8_ENV, "1")

    seed_everything(7)
    data_dtype, scale_dtype = RECIPE_TO_DTYPE.get(recipe, (None, None))

    input_len = m
    hidden_size = k
    intermediate_size = n
    num_experts = e
    block_k = 1
    data_factor = 1.0 / math.sqrt(hidden_size)

    hidden_states = torch.randn(
        (input_len, hidden_size), device=DEVICE,
        dtype=torch.float32) * data_factor
    w13 = torch.randn((num_experts, 2 * intermediate_size, hidden_size),
                      device=DEVICE,
                      dtype=torch.float32) * data_factor
    w2 = torch.randn((num_experts, hidden_size, intermediate_size),
                     device=DEVICE,
                     dtype=torch.float32) * data_factor
    w13_scales = None
    w2_scales = None

    if data_dtype in [torch.bfloat16, torch.float16]:
        hidden_states = hidden_states.to(data_dtype)
        w13 = w13.to(data_dtype)
        w2 = w2.to(data_dtype)
    elif recipe == "fp8block":
        w13 = w13.to(data_dtype)
        w2 = w2.to(data_dtype)
        block_k = 128
        w13_scales = torch.rand(
            num_experts * (2 * intermediate_size // block_k) *
            (hidden_size // block_k),
            device=DEVICE,
            dtype=torch.float32).reshape(
                num_experts, 2 * intermediate_size // block_k,
                hidden_size // block_k) * 0.01 + 0.01  # [0.01,0.02]
        w2_scales = torch.rand(
            num_experts * (hidden_size // block_k) *
            (intermediate_size // block_k),
            device=DEVICE,
            dtype=torch.float32).reshape(
                num_experts, hidden_size // block_k,
                intermediate_size // block_k) * 0.005 + 0.005  # [0.005,0.01]
    elif recipe == "mxfp8":
        block_k = 32
        w13, w13_scales = quant_mxfp_weight(w13, "mxfp8")
        w2, w2_scales = quant_mxfp_weight(w2, "mxfp8")
    elif recipe == "mxfp4" or recipe == "mxfp4_fp8":
        block_k = 32
        w13, w13_scales = quant_mxfp_weight(w13, "mxfp4")
        w2, w2_scales = quant_mxfp_weight(w2, "mxfp4")
    elif recipe == "fp8":
        w13, w13_scales = quant_fp8_pertensor_weight(w13)
        w2, w2_scales = quant_fp8_pertensor_weight(w2)

    if has_bias:
        w13_bias = torch.randn((num_experts, 2 * intermediate_size),
                               device=DEVICE,
                               dtype=torch.float32) / 16
        w2_bias = torch.randn(
            (num_experts, hidden_size), device=DEVICE,
            dtype=torch.float32) / 16
        if data_dtype in [torch.float16, torch.bfloat16]:
            w13_bias = w13_bias.to(data_dtype)
            w2_bias = w2_bias.to(data_dtype)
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

    # vLLM quantizes bf16 activations, and the MX quant kernels writing e8m0
    # scales only take 16-bit input. Round the fp32 test data to bf16 once so
    # the reference and the kernel quantize the same values.
    if recipe not in ["bf16", "fp16"]:
        hidden_states = hidden_states.to(torch.bfloat16).to(torch.float32)

    ref_out = ref_fused_moe(recipe, hidden_states, w13, w13_scales, w13_bias,
                            w2, w2_scales, w2_bias, expert_scores,
                            expert_indices, topk, "silu", e)

    # XpuFusedMoe.apply consumes pre-quantized activations together with their
    # scales (a1q_scale), so quantize the hidden states up-front for the
    # quantized recipes (bf16/fp16 pass the activations through unchanged).
    # The cast to bf16 is exact: hidden_states was rounded to bf16 above.
    kernel_hidden_states = _to_kernel(hidden_states)
    a1q_scale = None
    if recipe not in ["bf16", "fp16"]:
        kernel_hidden_states, a1q_scale = quant_act_xpu(
            kernel_hidden_states.to(torch.bfloat16), recipe)

    fused_moe_impl = XpuFusedMoe(
        w13=_to_kernel(w13),
        w13_scales=_to_kernel(w13_scales),
        w13_bias=_to_kernel(w13_bias),
        w2=_to_kernel(w2),
        w2_scales=_to_kernel(w2_scales),
        w2_bias=_to_kernel(w2_bias),
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
        is_mxfp8=(recipe == "mxfp8"),
        is_mxfp4=(recipe in ("mxfp4", "mxfp4_fp8")),
        is_block_fp8=(recipe == "fp8block"),
        is_fp8=(recipe == "fp8"),
    )
    fused_moe_impl.prepack_weights()

    output = torch.empty((input_len, hidden_size),
                         dtype=hidden_states.dtype,
                         device=KERNEL_DEVICE)
    fused_moe_impl.apply(
        output=output,
        hidden_states=kernel_hidden_states,
        topk_weights=_to_kernel(expert_scores),
        topk_ids=_to_kernel(expert_indices),
        a1q_scale=a1q_scale,
    )
    # The kernel output lives on KERNEL_DEVICE (xpu); move it onto the same
    # device as the reference (DEVICE) so assert_close can compare them. When
    # DEVICE == "xpu" this is a no-op; when DEVICE == "cpu" it mirrors the
    # original CPU-hosted comparison.
    output = output.to(DEVICE)

    if data_dtype == torch.float16:
        rtol = 1e-2
        atol = 1e-2
    else:
        rtol = 2e-2
        atol = 2e-2
    torch.testing.assert_close(output, ref_out, rtol=rtol, atol=atol)


# Recipes whose fused act+quant kernel applies the SwiGLU limit itself.
SWIGLU_LIMIT_FUSED_RECIPES = ["mxfp8", "mxfp4", "fp8block", "mxfp4_fp8"]


@pytest.mark.parametrize("m,n,k", [(16, 256, 256), (256, 512, 256)])
@pytest.mark.parametrize("recipe", SWIGLU_LIMIT_FUSED_RECIPES)
@pytest.mark.parametrize("gemm1_clamp_limit", [0.05, 0.1])
def test_fused_moe_swiglu_limit_in_act_quant(m, n, k, recipe,
                                             gemm1_clamp_limit, monkeypatch):
    """Clamping inside the fused act+quant kernel is bitwise identical to the
    eager gate/up clamp_ it replaces."""
    import vllm_xpu_kernels.fused_moe_interface as fmi
    if recipe in ("mxfp4", "mxfp4_fp8") and torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip(reason="MXFP4 is not supported on NVL_P")
    if recipe == "mxfp4_fp8":
        monkeypatch.setenv(USE_MXFP4_FP8_ENV, "1")
    assert fmi.fused_act_quant_applies_swiglu_limit("silu", recipe)

    seed_everything(7)
    e, topk = 4, 2
    data_dtype, _ = RECIPE_TO_DTYPE[recipe]
    data_factor = 1.0 / math.sqrt(k)
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float32) * data_factor
    w13 = torch.randn(
        (e, 2 * n, k), device=DEVICE, dtype=torch.float32) * data_factor
    w2 = torch.randn(
        (e, k, n), device=DEVICE, dtype=torch.float32) * data_factor
    if recipe == "fp8block":
        w13_scales = torch.rand((e, 2 * n // 128, k // 128),
                                device=DEVICE) * 0.01 + 0.01
        w2_scales = torch.rand((e, k // 128, n // 128),
                               device=DEVICE) * 0.005 + 0.005
        w13, w2 = w13.to(data_dtype), w2.to(data_dtype)
    else:
        w_recipe = "mxfp8" if recipe == "mxfp8" else "mxfp4"
        w13, w13_scales = quant_mxfp_weight(w13, w_recipe)
        w2, w2_scales = quant_mxfp_weight(w2, w_recipe)
    w13_bias = torch.randn((e, 2 * n), device=DEVICE) / 16
    w2_bias = torch.randn((e, k), device=DEVICE) / 16
    scores = torch.randn((m, e), device=DEVICE, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1, sorted=False)
    # vLLM quantizes bf16 activations, and the MX quant kernels writing e8m0
    # scales only take 16-bit input.
    hidden_states, a1q_scale = quant_act_xpu(
        _to_kernel(x).to(torch.bfloat16), recipe)

    k_w13 = _to_kernel(w13)
    k_w13_scales = _to_kernel(w13_scales)
    k_w13_bias = _to_kernel(w13_bias)
    k_w2 = _to_kernel(w2)
    k_w2_scales = _to_kernel(w2_scales)
    k_w2_bias = _to_kernel(w2_bias)

    def _run(limit):
        moe = XpuFusedMoe(w13=k_w13.clone(),
                          w13_scales=k_w13_scales.clone(),
                          w13_bias=k_w13_bias,
                          w2=k_w2.clone(),
                          w2_scales=k_w2_scales.clone(),
                          w2_bias=k_w2_bias,
                          n_experts_per_token=topk,
                          activation="silu",
                          num_experts=e,
                          gemm1_clamp_limit=limit,
                          is_mxfp8=(recipe == "mxfp8"),
                          is_mxfp4=(recipe in ("mxfp4", "mxfp4_fp8")),
                          is_block_fp8=(recipe == "fp8block"))
        moe.prepack_weights()
        assert moe.recipe == recipe
        out = torch.empty((m, k), dtype=torch.float32, device=KERNEL_DEVICE)
        moe.apply(output=out,
                  hidden_states=hidden_states,
                  topk_weights=_to_kernel(topk_weights),
                  topk_ids=_to_kernel(topk_ids),
                  a1q_scale=a1q_scale)
        return out

    fused = _run(gemm1_clamp_limit)
    unclamped = _run(None)
    with monkeypatch.context() as mp:
        mp.setattr(fmi, "fused_act_quant_applies_swiglu_limit",
                   lambda *args: False)
        eager = _run(gemm1_clamp_limit)

    torch.testing.assert_close(fused, eager, atol=0, rtol=0)
    assert not torch.equal(fused, unclamped), \
        "the limit should clamp part of gemm1's output"



@pytest.mark.parametrize("m", [5, 37, 300])
@pytest.mark.parametrize("recipe", ["mxfp8", "mxfp4", "mxfp4_fp8"])
def test_fused_moe_mx_scale_surfaces_need_no_fill(m, recipe, monkeypatch):
    """The remap and act+quant kernels write every byte of the per-expert
    M-padded activation scale surfaces the grouped GEMM reads, so NaN-poisoned
    (0xFF) surfaces give the same output as zero-filled ones."""
    if recipe in ("mxfp4", "mxfp4_fp8") and torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip(reason="MXFP4 is not supported on NVL_P")
    # Run the native kernels that produce and read the padded surfaces.
    monkeypatch.delenv(REF_FUSED_MOE_ENV, raising=False)
    monkeypatch.setenv(USE_MXFP4_FP8_ENV,
                       "1" if recipe == "mxfp4_fp8" else "0")

    seed_everything(11)
    n, k, e, topk = 256, 256, 8, 2
    data_factor = 1.0 / math.sqrt(k)
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float32) * data_factor
    w13 = torch.randn(
        (e, 2 * n, k), device=DEVICE, dtype=torch.float32) * data_factor
    w2 = torch.randn(
        (e, k, n), device=DEVICE, dtype=torch.float32) * data_factor
    w_recipe = "mxfp8" if recipe == "mxfp8" else "mxfp4"
    w13, w13_scales = quant_mxfp_weight(w13, w_recipe)
    w2, w2_scales = quant_mxfp_weight(w2, w_recipe)
    scores = torch.randn((m, e), device=DEVICE, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1, sorted=False)
    hidden_states, a1q_scale = quant_act_xpu(
        _to_kernel(x).to(torch.bfloat16), recipe)
    moe = XpuFusedMoe(w13=_to_kernel(w13),
                      w13_scales=_to_kernel(w13_scales),
                      w13_bias=None,
                      w2=_to_kernel(w2),
                      w2_scales=_to_kernel(w2_scales),
                      w2_bias=None,
                      n_experts_per_token=topk,
                      activation="silu",
                      num_experts=e,
                      is_mxfp8=(recipe == "mxfp8"),
                      is_mxfp4=(recipe in ("mxfp4", "mxfp4_fp8")),
                      is_block_fp8=False)
    moe.prepack_weights()
    assert moe.recipe == recipe
    assert not moe._use_ref

    def _run(byte):
        out = torch.empty((m, k), dtype=torch.float32, device=KERNEL_DEVICE)
        with e8m0_filled_empty(byte):
            moe.apply(output=out,
                      hidden_states=hidden_states,
                      topk_weights=_to_kernel(topk_weights),
                      topk_ids=_to_kernel(topk_ids),
                      a1q_scale=a1q_scale)
        return out

    zero_filled = _run(0x00)
    poisoned = _run(0xFF)
    assert torch.isfinite(poisoned).all()
    torch.testing.assert_close(poisoned, zero_filled, atol=0, rtol=0)


@pytest.mark.parametrize("recipe", ["bf16", "mxfp8", "mxfp4"])
@pytest.mark.parametrize("topk", [2, 8])
def test_fused_moe_ordered_remap_gather(recipe, topk, monkeypatch):
    """Large launches without an expert map remap and gather in permuted-row
    order. The copies and the per-token accumulation order are unchanged, so
    the output must match the token-order kernels (taken by withholding the
    inverse row map from both ops), also when the launch is captured in an
    XPU graph and replayed with new inputs. bf16 is compared
    bit for bit; the MXFP GEMMs are not run-to-run reproducible with this
    unbalanced routing even in token order, so they get a tolerance."""
    if recipe == "mxfp4" and torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip(reason="MXFP4 is not supported on NVL_P")
    monkeypatch.delenv(REF_FUSED_MOE_ENV, raising=False)
    monkeypatch.setenv(USE_MXFP4_FP8_ENV, "0")

    tol = (dict(atol=0, rtol=0) if recipe == "bf16" else dict(atol=1e-2,
                                                              rtol=1e-2))
    seed_everything(13)
    m, n, k, e = 2048, 256, 5120, 16
    data_factor = 1.0 / math.sqrt(k)
    w13 = torch.randn(
        (e, 2 * n, k), device=DEVICE, dtype=torch.float32) * data_factor
    w2 = torch.randn(
        (e, k, n), device=DEVICE, dtype=torch.float32) * data_factor
    w13_scales = w2_scales = None
    if recipe == "bf16":
        w13, w2 = w13.to(torch.bfloat16), w2.to(torch.bfloat16)
    else:
        w13, w13_scales = quant_mxfp_weight(w13, recipe)
        w2, w2_scales = quant_mxfp_weight(w2, recipe)
    moe = XpuFusedMoe(w13=_to_kernel(w13),
                      w13_scales=_to_kernel(w13_scales),
                      w13_bias=None,
                      w2=_to_kernel(w2),
                      w2_scales=_to_kernel(w2_scales),
                      w2_bias=None,
                      n_experts_per_token=topk,
                      activation="silu",
                      num_experts=e,
                      is_mxfp8=(recipe == "mxfp8"),
                      is_mxfp4=(recipe == "mxfp4"))
    moe.prepack_weights()

    def make_inputs():
        x = (torch.randn((m, k), device=KERNEL_DEVICE) *
             data_factor).to(torch.bfloat16)
        scale = None
        if recipe != "bf16":
            x, scale = quant_act_xpu(x, recipe)
        scores = torch.randn((m, e), device=KERNEL_DEVICE)
        weights, ids = torch.topk(scores, k=topk, dim=-1, sorted=False)
        return x, scale, weights, ids

    def run(inputs, out):
        x, scale, weights, ids = inputs
        moe.apply(output=out,
                  hidden_states=x,
                  topk_weights=weights,
                  topk_ids=ids,
                  a1q_scale=scale)

    real_remap = torch.ops._moe_C.remap_hidden_states
    real_gather = torch.ops._moe_C.moe_gather
    token_order = False
    inverse_maps = []

    def spy_remap(*args, **kwargs):
        if token_order:
            kwargs["permuted_to_unpermuted_row"] = None
        return real_remap(*args, **kwargs)

    def spy_gather(*args):
        if token_order:
            args = args[:5]
        inverse_maps.append(args[5] if len(args) > 5 else None)
        return real_gather(*args)

    monkeypatch.setattr(torch.ops._moe_C, "remap_hidden_states", spy_remap)
    monkeypatch.setattr(torch.ops._moe_C, "moe_gather", spy_gather)

    def run_token_order(inputs, out):
        nonlocal token_order
        token_order = True
        try:
            run(inputs, out)
        finally:
            token_order = False

    inputs = make_inputs()
    out = torch.empty((m, k), dtype=torch.bfloat16, device=KERNEL_DEVICE)
    run_token_order(inputs, out)
    reference = out.clone()
    run(inputs, out)
    assert inverse_maps[0] is None and inverse_maps[1] is not None
    torch.testing.assert_close(out, reference, **tol)

    if not hasattr(torch.xpu, "XPUGraph"):
        return
    static_inputs = make_inputs()
    graph_out = torch.empty_like(out)
    run(static_inputs, graph_out)  # warm up outside the capture
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        run(static_inputs, graph_out)
    for _ in range(2):
        fresh = make_inputs()
        for dst, src in zip(static_inputs, fresh):
            if dst is not None:
                dst.copy_(src)
        graph.replay()
        run_token_order(fresh, out)
        torch.testing.assert_close(graph_out, out, **tol)


@pytest.mark.parametrize("m,same_tokens", [(1, False), (4, True), (4, False),
                                           (20, False), (100, False)])
def test_fused_moe_mxfp4_remap_plan(m, same_tokens, monkeypatch):
    """MXFP4 remap plan (1 token) is bitwise equal to the path without it."""
    if torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip(reason="MXFP4 is not supported on NVL_P")
    monkeypatch.delenv(REF_FUSED_MOE_ENV, raising=False)
    monkeypatch.setenv(USE_MXFP4_FP8_ENV, "0")
    import vllm_xpu_kernels.fused_moe_interface as fmi

    seed_everything(13)
    n, k, e, topk = 320, 1024, 256, 8
    data_factor = 1.0 / math.sqrt(k)
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float32) * data_factor
    if same_tokens:
        x = x[:1].expand(m, k).contiguous()
    w13 = torch.randn(
        (e, 2 * n, k), device=DEVICE, dtype=torch.float32) * data_factor
    w2 = torch.randn(
        (e, k, n), device=DEVICE, dtype=torch.float32) * data_factor
    w13, w13_scales = quant_mxfp_weight(w13, "mxfp4")
    w2, w2_scales = quant_mxfp_weight(w2, "mxfp4")
    scores = torch.randn((m, e), device=DEVICE, dtype=torch.float32)
    if same_tokens:
        scores = scores[:1].expand(m, e).contiguous()
    topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1, sorted=False)
    hidden_states, a1q_scale = quant_act_xpu(
        _to_kernel(x).to(torch.bfloat16), "mxfp4")
    moe = XpuFusedMoe(w13=_to_kernel(w13),
                      w13_scales=_to_kernel(w13_scales),
                      w13_bias=None,
                      w2=_to_kernel(w2),
                      w2_scales=_to_kernel(w2_scales),
                      w2_bias=None,
                      n_experts_per_token=topk,
                      activation="silu",
                      num_experts=e,
                      is_mxfp8=False,
                      is_mxfp4=True,
                      is_block_fp8=False)
    moe.prepack_weights()
    assert moe.recipe == "mxfp4"

    def _run():
        out = torch.empty((m, k), dtype=torch.float32, device=KERNEL_DEVICE)
        moe.apply(output=out,
                  hidden_states=hidden_states,
                  topk_weights=_to_kernel(topk_weights),
                  topk_ids=_to_kernel(topk_ids),
                  a1q_scale=a1q_scale)
        return out

    assert fmi._shares_decode_plan(m * topk, e, m)
    assert (m * topk <= fmi._REMAP_PLAN_MAX_ROWS) == (m == 1)
    from_remap = _run()
    monkeypatch.setattr(fmi, "_shares_decode_plan", lambda *args: False)
    from_gemm1 = _run()
    torch.testing.assert_close(from_remap, from_gemm1, atol=0, rtol=0)


@pytest.mark.parametrize("routing", ["allpad", "halfpad"])
@pytest.mark.parametrize("recipe", ["bf16", "mxfp4"])
@pytest.mark.parametrize("fused_gate_up", [False, True])
def test_fused_moe_bias_with_padding_routes(routing, recipe, fused_gate_up,
                                            monkeypatch):
    """Padding tokens (every route -1, as in vLLM's profile run) with expert
    biases. The grouped GEMMs see fewer routed rows than rows of A, and their
    bias expansion used to index past the bias for the unrouted tail rows
    (UR_RESULT_ERROR_DEVICE_LOST on gpt-oss)."""
    import vllm_xpu_kernels.fused_moe_interface as fmi
    if recipe == "mxfp4" and torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip(reason="MXFP4 is not supported on NVL_P")
    monkeypatch.delenv(REF_FUSED_MOE_ENV, raising=False)
    monkeypatch.setenv(USE_MXFP4_FP8_ENV, "0")
    # Cover the fused gate/up GEMM (the third bias caller) at a small m.
    monkeypatch.setattr(fmi, "GATE_UP_MIN_ROWS",
                        1 if fused_gate_up else 1 << 30)

    seed_everything(7)
    m, n, k, e, topk = 64, 256, 256, 8, 4
    data_dtype, _ = RECIPE_TO_DTYPE[recipe]
    data_factor = 1.0 / math.sqrt(k)
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float32) * data_factor
    w13 = torch.randn(
        (e, 2 * n, k), device=DEVICE, dtype=torch.float32) * data_factor
    w2 = torch.randn(
        (e, k, n), device=DEVICE, dtype=torch.float32) * data_factor
    w13_bias = torch.randn((e, 2 * n), device=DEVICE) / 16
    w2_bias = torch.randn((e, k), device=DEVICE) / 16
    if recipe == "bf16":
        x, w13, w2 = x.to(data_dtype), w13.to(data_dtype), w2.to(data_dtype)
        w13_bias, w2_bias = w13_bias.to(data_dtype), w2_bias.to(data_dtype)
        w13_scales = w2_scales = None
    else:
        w13, w13_scales = quant_mxfp_weight(w13, recipe)
        w2, w2_scales = quant_mxfp_weight(w2, recipe)
        # The kernel quantizes bf16 activations; round once so the reference
        # quantizes the same values.
        x = x.to(torch.bfloat16).to(torch.float32)

    scores = torch.randn((m, e), device=DEVICE, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1, sorted=False)
    topk_ids = topk_ids.to(torch.int32)
    pad = (torch.ones(m, dtype=torch.bool, device=DEVICE)
           if routing == "allpad" else
           torch.arange(m, device=DEVICE) % 2 == 1)
    # What the top-k kernel writes for padding tokens: id -1, weight 0.
    topk_ids = torch.where(pad[:, None], -1, topk_ids)
    topk_weights = torch.where(pad[:, None], 0.0, topk_weights)

    # The reference sends padding routes to expert 0 with weight 0, so they
    # contribute exactly 0, which is what moe_gather gives for -1 routes.
    ref_out = ref_fused_moe(recipe, x, w13, w13_scales, w13_bias, w2,
                            w2_scales, w2_bias, topk_weights,
                            topk_ids.clamp(min=0).long(), topk, "silu", e)

    hidden_states, a1q_scale = _to_kernel(x), None
    if recipe != "bf16":
        hidden_states, a1q_scale = quant_act_xpu(
            hidden_states.to(torch.bfloat16), recipe)
    moe = XpuFusedMoe(w13=_to_kernel(w13),
                      w13_scales=_to_kernel(w13_scales),
                      w13_bias=_to_kernel(w13_bias),
                      w2=_to_kernel(w2),
                      w2_scales=_to_kernel(w2_scales),
                      w2_bias=_to_kernel(w2_bias),
                      n_experts_per_token=topk,
                      activation="silu",
                      num_experts=e,
                      is_mxfp4=(recipe == "mxfp4"))
    moe.prepack_weights()
    assert moe.recipe == recipe
    assert not moe._use_ref
    if fused_gate_up and not moe._use_gate_up:
        pytest.skip(f"fused gate/up kernel not built for {recipe}/silu")

    out = torch.empty((m, k), dtype=x.dtype, device=KERNEL_DEVICE)
    moe.apply(output=out,
              hidden_states=hidden_states,
              topk_weights=_to_kernel(topk_weights),
              topk_ids=_to_kernel(topk_ids),
              a1q_scale=a1q_scale)
    torch.xpu.synchronize()
    out = out.to(DEVICE)

    assert torch.isfinite(out).all()
    assert (out[pad] == 0).all(), "padding tokens must produce 0"
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("m", [64, 384, 640, 2048])
@pytest.mark.parametrize("n,k", [(256, 512), (320, 2560), (1280, 2048)])
@pytest.mark.parametrize("ep_rank", [0, 3])
def test_fused_moe_mxfp4_ep(m, n, k, ep_rank, monkeypatch):
    """Expert parallelism: the rank holds 8 of 32 experts and gets every
    token, so both grouped GEMMs see m * topk rows of A with about a quarter
    of them routed. At 384 and 640 tokens that row total takes the MXFP4
    prefill kernels while each local expert fills part of a Tiny row tile (48
    or 80 rows on average), and the fused gate/up kernel writes gemm2's MXFP4
    input (n = 320 on its half-width tiles). At 2048 tokens a local expert
    averages 256 rows: the wide row tiles of that kernel. 64 tokens is a
    decode launch: gemm2 reuses a decode plan that the fused kernel does not
    write, so gate/up stays unfused."""
    if torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip(reason="MXFP4 is not supported on NVL_P")
    monkeypatch.delenv(REF_FUSED_MOE_ENV, raising=False)
    monkeypatch.setenv(USE_MXFP4_FP8_ENV, "0")

    seed_everything(17)
    e, ep_size, topk = 8, 4, 4
    total_experts = e * ep_size
    data_factor = 1.0 / math.sqrt(k)
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float32) * data_factor
    # The kernel quantizes bf16 activations; round once so the reference
    # quantizes the same values.
    x = x.to(torch.bfloat16).to(torch.float32)
    w13 = torch.randn((total_experts, 2 * n, k),
                      device=DEVICE,
                      dtype=torch.float32) * data_factor
    w2 = torch.randn(
        (total_experts, k, n), device=DEVICE,
        dtype=torch.float32) * data_factor
    w13, w13_scales = quant_mxfp_weight(w13, "mxfp4")
    w2, w2_scales = quant_mxfp_weight(w2, "mxfp4")
    scores = torch.randn((m, total_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1, sorted=False)

    ref_out = ref_fused_moe("mxfp4", x, w13, w13_scales, None, w2, w2_scales,
                            None, topk_weights, topk_ids, topk, "silu", e,
                            ep_rank, ep_size)

    lo, hi = e * ep_rank, e * (ep_rank + 1)
    routed = ((topk_ids >= lo) & (topk_ids < hi)).sum().item()
    prefill = m >= 384
    assert (m * topk >= 128 * e) == prefill
    assert (routed > 128 * e) == (m == 2048)
    hidden_states, a1q_scale = quant_act_xpu(
        _to_kernel(x).to(torch.bfloat16), "mxfp4")
    moe = XpuFusedMoe(w13=_to_kernel(w13[lo:hi].clone()),
                      w13_scales=_to_kernel(w13_scales[lo:hi].clone()),
                      w13_bias=None,
                      w2=_to_kernel(w2[lo:hi].clone()),
                      w2_scales=_to_kernel(w2_scales[lo:hi].clone()),
                      w2_bias=None,
                      n_experts_per_token=topk,
                      activation="silu",
                      num_experts=e,
                      ep_rank=ep_rank,
                      ep_size=ep_size,
                      is_mxfp4=True)
    moe.prepack_weights()
    assert moe.recipe == "mxfp4"
    assert not moe._use_ref

    gate_up = torch.ops._xpu_C.cutlass_grouped_gemm_gate_up_interface
    gate_up_quant = []

    def gate_up_spy(*args, **kwargs):
        gate_up_quant.append(kwargs.get("ptr_D_scale") is not None)
        return gate_up(*args, **kwargs)

    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_gate_up_interface", gate_up_spy)

    out = torch.empty((m, k), dtype=torch.float32, device=KERNEL_DEVICE)
    moe.apply(output=out,
              hidden_states=hidden_states,
              topk_weights=_to_kernel(topk_weights),
              topk_ids=_to_kernel(topk_ids),
              a1q_scale=a1q_scale)
    torch.xpu.synchronize()
    out = out.to(DEVICE)

    assert gate_up_quant == ([True]
                             if prefill and moe._gate_up_quant_reg else [])
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
