# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the fused MoE gate/up (gemm1 + activation) Xe3 kernel.

For each recipe/activation/clamp, checks cutlass_grouped_gemm_gate_up_interface
against the non-fused path it replaces (the fusion-correctness signal) and an
fp32 reference (the quant-error bound). Companion to test_fused_moe_xe3.py.
"""
import math

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401
from tests.fused_moe.test_fused_moe_xe3 import (RECIPE_TO_DTYPE,
                                                quant_fp8_pertensor_weight,
                                                quant_mxfp_weight)
from tests.fused_moe.test_grouped_gemm_xe3 import (
    fp4_e2m1fn_x2_to_float, hp_from_1x128, hp_from_128x128,
    maybe_warm_up_cri_grouped_gemm)
from tests.utils import KERNEL_DEVICE, seed_everything
from vllm_xpu_kernels.fused_moe_interface import (
    _gate_up_activation_id, _gate_up_kernel_built, _to_xe3_layout,
    prepack_xe3_grouped_gemm_weight, xe3_grouped_gemm_b_prepack_group,
    xe3_grouped_gemm_dtype)
from vllm_xpu_kernels.moe_utils import (mxfp_scale_padded_rows, quant_act_xpu,
                                        quant_mxfp_act_xpu,
                                        reorder_mxfp_scales)

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available()
    or (not torch.ops._xpu_C.is_cri(0) and not torch.ops._xpu_C.is_nvl_p(0)),
    reason="Fused gate/up is an XE3 kernel; runs on CRI or NVL_P only.")

DEVICE = KERNEL_DEVICE
SILU = 0  # MoEActivationKind id for silu
SWIGLUOAI = 3  # MoEActivationKind id for swigluoai (always clamped; limit 7.0)
# swigluoai's own hardcoded constants (see moe_swigluoai_and_mul in
# xe_moe_activation.hpp): glu = clamp(gate,+a)·sigmoid(1.702·clamp(gate,+a)),
# out = (clamp(up,±a) + 1)·glu, with a = 7.0.
SWIGLUOAI_ALPHA = 1.702
SWIGLUOAI_LIMIT = 7.0

# (m, inter, hidden). m is total tokens * topk after routing; these are the
# small prefill-ish shapes the correctness suite exercises, plus one wider one.
SHAPES = [
    (256, 256, 512),
    (512, 512, 1024),
    (1024, 256, 2048),
]
NUM_EXPERTS = [8]
RECIPES = ["bf16", "fp16", "mxfp8", "mxfp4", "fp8block", "fp8", "mxfp4_fp8"]


def _balanced_rows(total, e):
    base, rem = divmod(total, e)
    return [base + (1 if i < rem else 0) for i in range(e)]


def _apply_gate_up_act(gate, up, act_id):
    """fp32 reference of moe_apply_activation for the gate/up pair."""
    if act_id == SILU:
        return torch.nn.functional.silu(gate) * up
    if act_id == SWIGLUOAI:
        a = SWIGLUOAI_LIMIT
        cg = gate.clamp(max=a)
        cu = up.clamp(min=-a, max=a)
        glu = cg * torch.sigmoid(cg * SWIGLUOAI_ALPHA)
        return (cu + 1.0) * glu
    raise ValueError(f"unhandled activation id {act_id}")


def _ref_gate_up(a_f32, w13_f32, counts, bias_f32, clamp=0.0, act_id=SILU):
    """fp32 activation(gate, up), per expert, rows grouped per expert.

    a_f32    : [total, K] dequantized activations
    w13_f32  : [E, 2*inter, K] dequantized weights (gate = [:inter], up rest)
    bias_f32 : [E, 2*inter] or None
    clamp    : epilogue SwiGLU limit; 0 disables. Applied after bias, before the
               activation, matching the kernel's epilogue: gate is capped at
               +limit, up is clamped to [-limit, +limit]. (swigluoai applies its
               own hardcoded 7.0 clamp inside the activation, on top of this.)
    act_id   : MoEActivationKind id (SILU or SWIGLUOAI).
    """
    inter = w13_f32.shape[1] // 2
    out = torch.empty((a_f32.shape[0], inter), dtype=torch.float32,
                      device=a_f32.device)
    start = 0
    for e, c in enumerate(counts):
        if c == 0:
            continue
        rows = a_f32[start:start + c]
        w1 = w13_f32[e, :inter]
        w3 = w13_f32[e, inter:]
        gate = rows @ w1.T
        up = rows @ w3.T
        if bias_f32 is not None:
            gate = gate + bias_f32[e, :inter]
            up = up + bias_f32[e, inter:]
        if clamp > 0:
            gate = gate.clamp(max=clamp)
            up = up.clamp(min=-clamp, max=clamp)
        out[start:start + c] = _apply_gate_up_act(gate, up, act_id)
        start += c
    return out


def _dequant_w13(recipe, w13, w13_scales):
    """w13 back to fp32 [E, 2*inter, K] for the reference."""
    if recipe in ("bf16", "fp16"):
        return w13.float()
    if recipe == "fp8":
        return w13.float() * w13_scales.view(-1, 1, 1)
    if recipe == "fp8block":
        e = w13.shape[0]
        return torch.stack(
            [hp_from_128x128(w13[i], w13_scales[i]) for i in range(e)])
    shape = w13.shape
    if recipe == "mxfp8":
        w = w13.float().reshape(-1, 32) * w13_scales.reshape(-1, 1).float()
        return w.reshape(shape)
    # mxfp4 / mxfp4_fp8: weights are packed 4-bit along K.
    w = fp4_e2m1fn_x2_to_float(w13).reshape(-1, 32) \
        * w13_scales.reshape(-1, 1).float()
    return w.reshape(shape[0], shape[1], shape[2] * 2)


def _dequant_a(recipe, a, a_scale_rm):
    """Activations back to fp32 [total, K] for the reference.

    a_scale_rm is the ROW-MAJOR scale (before the MN-major reorder), so the
    reference dequant matches what was quantized.
    """
    if recipe in ("bf16", "fp16"):
        return a.float()
    if recipe == "fp8":
        return a.float() * a_scale_rm  # per-tensor scalar
    if recipe == "fp8block":
        return hp_from_1x128(a, a_scale_rm)
    shape = a.shape
    if recipe in ("mxfp8", "mxfp4_fp8"):
        x = a.float().reshape(-1, 32) * a_scale_rm.reshape(-1, 1).float()
        return x.reshape(shape)
    # mxfp4 packed activations.
    x = fp4_e2m1fn_x2_to_float(a).reshape(-1, 32) \
        * a_scale_rm.reshape(-1, 1).float()
    return x.reshape(shape[0], shape[1] * 2)


def _build(recipe, m, inter, hidden, e, has_bias, clamp=0.0, act_id=SILU):
    """Operands for one w13 gate/up GEMM, in the fused op's kernel layout."""
    data_dtype, _ = RECIPE_TO_DTYPE[recipe]
    data_factor = 1.0 / math.sqrt(hidden)
    counts = _balanced_rows(m, e)
    rows = torch.tensor(counts, dtype=torch.int32, device=DEVICE)

    w13 = torch.randn((e, 2 * inter, hidden), device=DEVICE,
                      dtype=torch.float32) * data_factor
    a_bf = torch.randn((m, hidden), device=DEVICE,
                       dtype=torch.bfloat16) * data_factor

    w13_scales = None
    a_scale_rm = None  # row-major (for the reference dequant)
    if recipe in ("bf16", "fp16"):
        w13 = w13.to(data_dtype)
        a = a_bf.to(data_dtype)
        a_scale = None
    elif recipe == "fp8block":
        w13 = w13.to(data_dtype)
        w13_scales = (torch.rand(e, 2 * inter // 128, hidden // 128,
                                 device=DEVICE) * 0.01 + 0.01)
        a, a_scale = quant_act_xpu(a_bf, "fp8block")
        a_scale_rm = a_scale
    elif recipe == "fp8":
        w13, w13_scales = quant_fp8_pertensor_weight(w13)
        a, a_scale = quant_act_xpu(a_bf, "fp8")
        a_scale_rm = a_scale
    else:
        w_recipe = "mxfp8" if recipe == "mxfp8" else "mxfp4"
        w13, w13_scales = quant_mxfp_weight(w13, w_recipe)
        a_recipe = "mxfp8" if recipe in ("mxfp8", "mxfp4_fp8") else "mxfp4"
        a, a_scale_rm = quant_act_xpu(a_bf, a_recipe)
        a_scale = reorder_mxfp_scales(a_scale_rm, rows)

    bias = None
    if has_bias:
        bias = torch.randn((e, 2 * inter), device=DEVICE,
                           dtype=torch.float32) / 16

    # References (fp32) before the layout rewrite.
    a_ref = _dequant_a(recipe, a, a_scale_rm)
    w13_ref = _dequant_w13(recipe, w13, w13_scales)
    ref = _ref_gate_up(a_ref, w13_ref, counts, bias, clamp, act_id)

    # B into Xe3 layout + prepack, as XpuFusedMoe does.
    w13_k, w13_scales_k = _to_xe3_layout(w13, w13_scales)
    xe3_dtype = xe3_grouped_gemm_dtype(a, a_scale, w13_k)
    b_prepacked = xe3_grouped_gemm_b_prepack_group(xe3_dtype) > 0
    if b_prepacked:
        w13_k = prepack_xe3_grouped_gemm_weight(w13_k, xe3_dtype)

    return dict(a=a, a_scale=a_scale, w13=w13_k, w13_scales=w13_scales_k,
                bias=bias, rows=rows, inter=inter, hidden=hidden,
                num_experts=e, tokens=m, b_prepacked=b_prepacked, ref=ref)


def _run_fused(x, clamp=0.0, act_id=SILU):
    out = torch.empty((x["tokens"], x["inter"]), dtype=torch.bfloat16,
                      device=DEVICE)
    torch.ops._xpu_C.cutlass_grouped_gemm_gate_up_interface(
        ptr_A=x["a"], ptr_A_scale=x["a_scale"], ptr_B=x["w13"],
        ptr_B_scale=x["w13_scales"], ptr_bias=x["bias"], ptr_D=out,
        rows_per_expert=x["rows"], inter=x["inter"], K=x["hidden"],
        num_experts=x["num_experts"], activation=act_id, clamp_limit=clamp,
        scheduler="default", num_tokens=x["tokens"],
        b_prepacked=x["b_prepacked"])
    return out


def _run_unfused(x, clamp=0.0, act_id=SILU):
    inter = x["inter"]
    gemm1 = torch.empty((x["tokens"], 2 * inter), dtype=torch.bfloat16,
                        device=DEVICE)
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(
        ptr_A=x["a"], ptr_A_scale=x["a_scale"], ptr_B=x["w13"],
        ptr_B_scale=x["w13_scales"], ptr_bias=x["bias"], ptr_D=gemm1,
        rows_per_expert=x["rows"], N=2 * inter, K=x["hidden"],
        num_experts=x["num_experts"], scheduler="default",
        num_tokens=x["tokens"], b_prepacked=x["b_prepacked"])
    g = gemm1.float()
    gate, up = g[:, :inter], g[:, inter:]
    if clamp > 0:
        gate = gate.clamp(max=clamp)
        up = up.clamp(min=-clamp, max=clamp)
    return _apply_gate_up_act(gate, up, act_id).to(torch.bfloat16)


# Quant recipes carry more noise vs the fp32 reference than bf16/fp16; the
# fused kernel's bf16 intermediate needs a bf16-rounding atol even unquantized.
# The fused-vs-unfused check (both bf16) is the tight one.
_REF_TOL = {
    "bf16": (3e-2, 3e-2),
    "fp16": (3e-2, 3e-2),
    "mxfp8": (5e-2, 5e-2),
    "fp8": (5e-2, 5e-2),
    "fp8block": (5e-2, 5e-2),
    "mxfp4": (1e-1, 1e-1),
    "mxfp4_fp8": (1e-1, 1e-1),
}


@pytest.fixture(scope="module", autouse=True)
def _warm_up():
    maybe_warm_up_cri_grouped_gemm()


@pytest.mark.parametrize("m,inter,hidden", SHAPES)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("clamp", [0.0, 0.5])
@pytest.mark.parametrize("activation", ["silu", "swigluoai"])
def test_fused_gate_up(m, inter, hidden, e, recipe, has_bias, clamp,
                       activation, monkeypatch):
    if recipe in ("mxfp4", "mxfp4_fp8") and torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip("MXFP4 is not supported on NVL_P")
    if recipe == "fp8block" and (hidden % 128 or (2 * inter) % 128):
        pytest.skip("fp8block needs N and K divisible by 128")
    # swigluoai is only ever built (and used) clamped; its kernel applies its
    # own hardcoded 7.0 limit, and the epilogue clamp_limit stacks on top. Skip
    # the unclamped swigluoai combo, which has no kernel.
    if activation == "swigluoai" and clamp == 0.0:
        pytest.skip("swigluoai is always clamped; no unclamped kernel")
    # Skip recipe/shape combos this build did not compile a fused kernel for.
    # The clamp (SwiGLU-limit) variant is a separate compiled kernel, so gate
    # on the actual (activation, clamp) pair.
    act_id = _gate_up_activation_id(activation)
    if not _gate_up_kernel_built(recipe, act_id, clamp=clamp > 0):
        pytest.skip(f"no fused gate/up kernel built for "
                    f"{recipe}/{activation}/clamp={clamp > 0}")

    seed_everything(7)
    x = _build(recipe, m, inter, hidden, e, has_bias, clamp, act_id)

    fused = _run_fused(x, clamp, act_id).float()
    unfused = _run_unfused(x, clamp, act_id).float()
    ref = x["ref"]

    # Fusion correctness: fused and non-fused are the same gemm1 and quant,
    # differing only in the activation fold, so they must agree tightly. This
    # is the real fusion signal and stays tight for every activation.
    torch.testing.assert_close(fused, unfused, rtol=2e-2, atol=2e-2)

    # Both must also track the fp32 reference within the recipe's quant noise.
    # swigluoai's (up + 1)·glu offset amplifies the gemm1 rounding error (fused
    # and unfused match to ~1e-7 above, so this is fp precision, not fusion);
    # give it a wider bound, wider still with a bias widening the gemm1 range.
    rtol, atol = _REF_TOL[recipe]
    if activation == "swigluoai":
        rtol = max(rtol, 1e-1)
        atol = max(atol, 3e-1 if has_bias else 1.5e-1)
    torch.testing.assert_close(fused, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("recipe", ["bf16", "mxfp8"])
def test_fused_gate_up_matches_unfused_many_rows(recipe, monkeypatch):
    """A larger prefill-shaped case, the regime fusion targets."""
    if not _gate_up_kernel_built(recipe, _gate_up_activation_id("silu"),
                                 clamp=False):
        pytest.skip(f"no fused gate/up kernel built for {recipe}/silu")
    seed_everything(7)
    x = _build(recipe, m=4096, inter=512, hidden=1024, e=8, has_bias=False)
    fused = _run_fused(x).float()
    unfused = _run_unfused(x).float()
    torch.testing.assert_close(fused, unfused, rtol=2e-2, atol=2e-2)


# MXFP4 prefill (>= 128 rows an expert, inter % 128 != 0): launch_gate_up_half,
# 64-wide half tiles. inter 320 is the Qwen3-Next shape (5 x 64, no N
# padding); the row counts hit the Tiny, Normal and Mid buckets. inter 512
# stays on launch_gate_up_general (the dispatch boundary).
@pytest.mark.parametrize("m,inter,hidden,e", [(8 * 160, 320, 2560, 8),
                                              (8 * 640, 320, 2560, 8),
                                              (16 * 300, 192, 1024, 16),
                                              (8 * 1000, 704, 2048, 8),
                                              (8 * 1000, 512, 2048, 8)])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("clamp", [0.0, 0.5])
def test_fused_gate_up_mxfp4_prefill(m, inter, hidden, e, has_bias, clamp):
    if torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip("MXFP4 is not supported on NVL_P")
    if not _gate_up_kernel_built("mxfp4", SILU, clamp=clamp > 0):
        pytest.skip("no fused gate/up kernel built for mxfp4/silu")
    seed_everything(7)
    x = _build("mxfp4", m, inter, hidden, e, has_bias, clamp, SILU)
    fused = _run_fused(x, clamp, SILU).float()
    unfused = _run_unfused(x, clamp, SILU).float()
    torch.testing.assert_close(fused, unfused, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(fused, x["ref"], rtol=1e-1, atol=1e-1)


def _e2m1_unsigned_zero(packed):
    """Packed e2m1 codes with -0 (code 8) written as +0."""
    p = packed.view(torch.uint8)
    lo, hi = p & 0x0F, p & 0xF0
    return lo.masked_fill(lo == 0x08, 0) | hi.masked_fill(hi == 0x80, 0)


# Rows an expert: 6 (Tiny8 tiles, 4-row subgroups), 9 (Tiny32), 37 and 100
# (partial Tiny64/Tiny128 tiles), 150 (a partly filled 192-row tile), 300
# (wide tiles plus a tail), and 300 and 640 on the half-width kernel (without
# bias; with it the general kernel).
# Counts off a multiple of 4 leave padding rows in the scale surface.
@pytest.mark.parametrize("m,inter,hidden,e", [(16 * 6 + 2, 256, 1024, 16),
                                              (16 * 9 + 1, 128, 1024, 16),
                                              (8 * 37 + 3, 256, 1024, 8),
                                              (8 * 100 + 5, 384, 2048, 8),
                                              (8 * 150 + 3, 384, 2048, 8),
                                              (8 * 300 + 2, 512, 2048, 8),
                                              (8 * 300 + 2, 320, 2560, 8),
                                              (8 * 640, 320, 2560, 8)])
@pytest.mark.parametrize("has_bias", [False, True])
def test_fused_gate_up_mxfp4_output(m, inter, hidden, e, has_bias):
    """With ptr_D_scale the op writes gemm2's MXFP4 input: what the MXFP4
    activation quantize kernel makes of the op's bf16 output, byte for byte
    up to the sign of a zero. That kernel and the half-width kernel encode a
    -0.0 as -0 (code 8), like the to_mxfp reference; the general kernel
    writes +0."""
    if torch.ops._xpu_C.is_nvl_p(0):
        pytest.skip("MXFP4 is not supported on NVL_P")
    if not _gate_up_kernel_built("mxfp4", SILU, clamp=False):
        pytest.skip("no fused gate/up kernel built for mxfp4/silu")
    seed_everything(7)
    x = _build("mxfp4", m, inter, hidden, e, has_bias)
    scale_rows = mxfp_scale_padded_rows(m, e)
    packed = torch.empty((m, inter // 2), dtype=torch.uint8, device=DEVICE)
    scales = torch.empty((scale_rows, inter // 32),
                         dtype=torch.float8_e8m0fnu, device=DEVICE)
    torch.ops._xpu_C.cutlass_grouped_gemm_gate_up_interface(
        ptr_A=x["a"], ptr_A_scale=x["a_scale"], ptr_B=x["w13"],
        ptr_B_scale=x["w13_scales"], ptr_bias=x["bias"], ptr_D=packed,
        rows_per_expert=x["rows"], inter=inter, K=hidden, num_experts=e,
        activation=SILU, clamp_limit=0.0, scheduler="default",
        num_tokens=m, b_prepacked=x["b_prepacked"], ptr_D_scale=scales)

    # Row 0: where each expert's rows start; row 1: the same with every
    # expert padded to a multiple of 4 rows (the scale surface's layout).
    counts = x["rows"].cpu()
    desc = torch.zeros((2, e + 1), dtype=torch.int32)
    desc[0, 1:] = torch.cumsum(counts, 0)
    desc[1, 1:] = torch.cumsum((counts + 3) // 4 * 4, 0)
    ref_packed, ref_scales = quant_mxfp_act_xpu(
        _run_fused(x), "mxfp4", desc.to(DEVICE), scale_rows)
    used = int(desc[1, -1])
    assert torch.equal(_e2m1_unsigned_zero(packed),
                       _e2m1_unsigned_zero(ref_packed))
    assert torch.equal(scales.view(torch.uint8)[:used],
                       ref_scales.view(torch.uint8)[:used])


# bf16 inter <= 128 (narrow-N buckets): 32-768 rows an expert, e = 8.
@pytest.mark.parametrize("m,inter", [(256, 80), (512, 64), (640, 80),
                                     (1024, 64), (2560, 80), (4096, 64),
                                     (6144, 64)])
@pytest.mark.parametrize("has_bias", [False, True])
def test_fused_gate_up_narrow_inter(m, inter, has_bias):
    if not _gate_up_kernel_built("bf16", _gate_up_activation_id("silu"),
                                 clamp=False):
        pytest.skip("no fused gate/up kernel built for bf16/silu")
    seed_everything(7)
    x = _build("bf16", m, inter, 1024, 8, has_bias)
    fused = _run_fused(x).float()
    torch.testing.assert_close(fused, _run_unfused(x).float(), rtol=2e-2,
                               atol=2e-2)
    torch.testing.assert_close(fused, x["ref"], rtol=3e-2, atol=3e-2)
