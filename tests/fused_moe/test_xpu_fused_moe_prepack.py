# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
import types

import pytest
import torch

_stubbed_c = False
for _ext in ("_C", "_moe_C", "_xpu_C"):
    _mod_name = f"vllm_xpu_kernels.{_ext}"
    if _mod_name not in sys.modules and importlib.util.find_spec(
            _mod_name) is None:
        sys.modules[_mod_name] = types.ModuleType(_mod_name)
        if _ext == "_C":
            _stubbed_c = True

if _stubbed_c:
    for _op_name in (
        "silu_and_mul",
        "gelu_and_mul",
        "gelu_tanh_and_mul",
        "swigluoai_and_mul",
        "relu2_no_mul",
        "swiglustep_and_mul",
        "situ_and_mul",
    ):
        if not hasattr(torch.ops._C, _op_name):
            setattr(torch.ops._C, _op_name, lambda *args, **kwargs: None)

import vllm_xpu_kernels.fused_moe_interface as fmi  # noqa: E402
from vllm_xpu_kernels.fused_moe_interface import (  # noqa: E402
    REF_FUSED_MOE_ENV, XpuFusedMoe, implement_zp,
    prepack_xe3_grouped_gemm_weight)


@pytest.mark.parametrize("uses_xe2", [True, False])
def test_init_does_not_mutate_and_prepack_converts_bf16(monkeypatch, uses_xe2):
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: uses_xe2)
    monkeypatch.setattr(fmi, "xe3_grouped_gemm_b_prepack_group", lambda _: 0)

    num_experts, inter_size, hidden_size = 2, 16, 32
    w13 = torch.nn.Parameter(
        torch.randn(num_experts, 2 * inter_size, hidden_size,
                    dtype=torch.bfloat16),
        requires_grad=False,
    )
    w2 = torch.nn.Parameter(
        torch.randn(num_experts, hidden_size, inter_size,
                    dtype=torch.bfloat16),
        requires_grad=False,
    )
    w13_orig = w13.detach().clone()
    w2_orig = w2.detach().clone()

    moe = XpuFusedMoe(
        w13=w13,
        w13_scales=None,
        w13_bias=None,
        w2=w2,
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )

    # __init__ must not mutate weights or mark w13.xpu_fused_moe.
    assert not hasattr(w13, "xpu_fused_moe")
    assert not hasattr(w13, "xpu_b_prepacked")
    assert moe.b_prepacked is False
    assert w13.shape == (num_experts, 2 * inter_size, hidden_size)
    assert w2.shape == (num_experts, hidden_size, inter_size)
    assert torch.equal(w13, w13_orig)
    assert torch.equal(w2, w2_orig)

    moe.prepack_weights()

    assert getattr(w13, "xpu_fused_moe", False) is True
    assert moe.b_prepacked is False
    assert moe.w13 is w13
    assert moe.w2 is w2
    assert w13.is_contiguous() and w2.is_contiguous()
    assert w13.shape == (num_experts, hidden_size, 2 * inter_size)
    assert w2.shape == (num_experts, inter_size, hidden_size)
    assert torch.equal(w13, w13_orig.transpose(-1, -2).contiguous())
    assert torch.equal(w2, w2_orig.transpose(-1, -2).contiguous())
    assert moe.inter_size == inter_size

    # Calling prepack_weights() again is a no-op because w13.xpu_fused_moe is
    # already set.
    moe.prepack_weights()
    assert w13.shape == (num_experts, hidden_size, 2 * inter_size)
    assert w2.shape == (num_experts, inter_size, hidden_size)
    assert torch.equal(w13, w13_orig.transpose(-1, -2).contiguous())
    assert torch.equal(w2, w2_orig.transpose(-1, -2).contiguous())
    assert moe.inter_size == inter_size


def test_prepack_xe3_b_prepack_and_reload(monkeypatch):
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: False)
    monkeypatch.setattr(fmi, "xe3_grouped_gemm_b_prepack_group", lambda _: 2)

    num_experts, inter_size, hidden_size = 2, 32, 64
    w13 = torch.nn.Parameter(
        torch.randn(num_experts, 2 * inter_size, hidden_size,
                    dtype=torch.bfloat16),
        requires_grad=False,
    )
    w2 = torch.nn.Parameter(
        torch.randn(num_experts, hidden_size, inter_size,
                    dtype=torch.bfloat16),
        requires_grad=False,
    )
    w13_orig = w13.detach().clone()
    w2_orig = w2.detach().clone()

    moe = XpuFusedMoe(
        w13=w13,
        w13_scales=None,
        w13_bias=None,
        w2=w2,
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )

    assert not hasattr(w13, "xpu_fused_moe")
    assert not hasattr(w13, "xpu_b_prepacked")
    assert moe.b_prepacked is False
    assert torch.equal(w13, w13_orig)

    moe.prepack_weights()

    expected_w13 = prepack_xe3_grouped_gemm_weight(
        w13_orig.transpose(-1, -2).contiguous(), "bf16", group=2)
    expected_w2 = prepack_xe3_grouped_gemm_weight(
        w2_orig.transpose(-1, -2).contiguous(), "bf16", group=2)
    assert getattr(w13, "xpu_fused_moe", False) is True
    assert getattr(w13, "xpu_b_prepacked", False) is True
    assert moe.b_prepacked is True
    assert moe.inter_size == inter_size
    assert torch.equal(w13, expected_w13)
    assert torch.equal(w2, expected_w2)

    # Idempotent: calling prepack_weights() again does not double-prepack.
    moe.prepack_weights()
    assert moe.b_prepacked is True
    assert moe.inter_size == inter_size
    assert torch.equal(w13, expected_w13)
    assert torch.equal(w2, expected_w2)

    # Constructing a new XpuFusedMoe over already-prepacked weights sees both
    # b_prepacked and inter_size immediately after __init__.
    moe_reloaded = XpuFusedMoe(
        w13=w13,
        w13_scales=None,
        w13_bias=None,
        w2=w2,
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )
    assert moe_reloaded.b_prepacked is True
    assert moe_reloaded.inter_size == inter_size


def test_prepack_xe3_mxfp4_writes_through_dtype_view(monkeypatch):
    # vLLM hands XpuFusedMoe fp4 views of its uint8 MXFP4 parameters.
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: False)
    monkeypatch.setattr(fmi, "xe3_grouped_gemm_b_prepack_group", lambda _: 1)

    fp4 = torch.float4_e2m1fn_x2
    num_experts, inter_size, hidden_size = 2, 64, 128
    w13_param = torch.nn.Parameter(
        torch.randint(0, 256, (num_experts, 2 * inter_size, hidden_size // 2),
                      dtype=torch.uint8),
        requires_grad=False,
    )
    w2_param = torch.nn.Parameter(
        torch.randint(0, 256, (num_experts, hidden_size, inter_size // 2),
                      dtype=torch.uint8),
        requires_grad=False,
    )
    w13_scales = torch.randint(1, 128,
                               (num_experts, 2 * inter_size, hidden_size // 32),
                               dtype=torch.uint8)
    w2_scales = torch.randint(1, 128,
                              (num_experts, hidden_size, inter_size // 32),
                              dtype=torch.uint8)
    expected_w13 = prepack_xe3_grouped_gemm_weight(
        w13_param.detach().clone().view(fp4), "mxfp4", group=1)
    expected_w2 = prepack_xe3_grouped_gemm_weight(
        w2_param.detach().clone().view(fp4), "mxfp4", group=1)

    moe = XpuFusedMoe(
        w13=w13_param.view(fp4),
        w13_scales=w13_scales,
        w13_bias=None,
        w2=w2_param.view(fp4),
        w2_scales=w2_scales,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )
    moe.prepack_weights()

    assert moe.b_prepacked is True
    assert moe.w13.data_ptr() == w13_param.data_ptr()
    assert moe.w2.data_ptr() == w2_param.data_ptr()
    assert torch.equal(w13_param, expected_w13.view(torch.uint8))
    assert torch.equal(w2_param, expected_w2.view(torch.uint8))


def test_init_accepts_non_contiguous_and_prepacked_weights(monkeypatch):
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: True)

    num_experts, inter_size, hidden_size = 2, 16, 32
    # Non-contiguous checkpoint tensor: __init__ must not assert contiguity.
    w13_nc = torch.randn(num_experts, hidden_size, 2 * inter_size,
                         dtype=torch.bfloat16).transpose(-1, -2)
    w2_nc = torch.randn(num_experts, inter_size, hidden_size,
                        dtype=torch.bfloat16).transpose(-1, -2)
    assert not w13_nc.is_contiguous() and not w2_nc.is_contiguous()

    moe_nc = XpuFusedMoe(
        w13=w13_nc,
        w13_scales=None,
        w13_bias=None,
        w2=w2_nc,
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )
    assert not w13_nc.is_contiguous()
    moe_nc.prepack_weights()
    assert w13_nc.is_contiguous() and w2_nc.is_contiguous()
    assert moe_nc.inter_size == inter_size

    # Already-prepacked weights ([E, K, 2*inter]): __init__ computes inter_size
    # without needing prepack_weights().
    moe_reloaded = XpuFusedMoe(
        w13=w13_nc,
        w13_scales=None,
        w13_bias=None,
        w2=w2_nc,
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )
    assert moe_reloaded.inter_size == inter_size


def _bf16_moe(num_experts=2, inter_size=16, hidden_size=32):
    return XpuFusedMoe(
        w13=torch.randn(num_experts, 2 * inter_size, hidden_size,
                        dtype=torch.bfloat16),
        w13_scales=None,
        w13_bias=None,
        w2=torch.randn(num_experts, hidden_size, inter_size,
                       dtype=torch.bfloat16),
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )


@pytest.mark.parametrize("uses_xe2", [True, False])
def test_uses_xe2_grouped_gemm_reports_kernel_choice(monkeypatch, uses_xe2):
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: uses_xe2)

    moe = _bf16_moe()

    assert moe.uses_xe2_grouped_gemm is uses_xe2
    with pytest.raises(AttributeError):
        moe.uses_xe2_grouped_gemm = not uses_xe2


def test_uses_xe2_grouped_gemm_follows_force_xe3p_kernel(monkeypatch):
    # FORCE_XE3P_KERNEL selects xe_3 before any device query, so this holds
    # on every device, Xe2 included.
    monkeypatch.setenv("FORCE_XE3P_KERNEL", "1")

    assert _bf16_moe().uses_xe2_grouped_gemm is False


@pytest.mark.parametrize("uses_xe2", [True, False])
def test_prepack_block_fp8_scales(monkeypatch, uses_xe2):
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: uses_xe2)
    monkeypatch.setattr(fmi, "xe3_grouped_gemm_b_prepack_group", lambda _: 0)

    num_experts, inter_size, hidden_size = 2, 128, 256
    w13 = torch.randn(num_experts, 2 * inter_size,
                      hidden_size).to(torch.float8_e4m3fn)
    w2 = torch.randn(num_experts, hidden_size,
                     inter_size).to(torch.float8_e4m3fn)
    w13_scales = torch.rand(num_experts, 2 * inter_size // 128,
                            hidden_size // 128,
                            dtype=torch.float32)
    w2_scales = torch.rand(num_experts, hidden_size // 128,
                           inter_size // 128,
                           dtype=torch.float32)
    w13_scales_orig = w13_scales.clone()
    w2_scales_orig = w2_scales.clone()

    moe = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=None,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )

    assert torch.equal(w13_scales, w13_scales_orig)
    assert torch.equal(w2_scales, w2_scales_orig)

    moe.prepack_weights()

    assert moe.inter_size == inter_size
    assert w13.shape == (num_experts, hidden_size, 2 * inter_size)
    assert w2.shape == (num_experts, inter_size, hidden_size)
    if uses_xe2:
        assert torch.equal(w13_scales,
                           w13_scales_orig.transpose(-1, -2).contiguous())
        assert torch.equal(w2_scales,
                           w2_scales_orig.transpose(-1, -2).contiguous())
    else:
        assert torch.equal(w13_scales, w13_scales_orig)
        assert torch.equal(w2_scales, w2_scales_orig)


def test_prepack_mxfp8_xe3_scales(monkeypatch):
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: False)
    monkeypatch.setattr(fmi, "xe3_grouped_gemm_b_prepack_group", lambda _: 0)

    num_experts, inter_size, hidden_size = 2, 32, 64
    w13 = torch.randn(num_experts, 2 * inter_size,
                      hidden_size).to(torch.float8_e4m3fn)
    w2 = torch.randn(num_experts, hidden_size,
                     inter_size).to(torch.float8_e4m3fn)
    w13_scales = torch.randint(1, 128,
                               (num_experts, 2 * inter_size, hidden_size // 32),
                               dtype=torch.uint8)
    w2_scales = torch.randint(1, 128,
                              (num_experts, hidden_size, inter_size // 32),
                              dtype=torch.uint8)
    w13_scales_orig = w13_scales.clone()
    w2_scales_orig = w2_scales.clone()

    moe = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=None,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )

    assert w13_scales.dtype == torch.uint8
    assert w2_scales.dtype == torch.uint8
    assert torch.equal(w13_scales, w13_scales_orig)
    assert torch.equal(w2_scales, w2_scales_orig)

    moe.prepack_weights()

    assert moe.inter_size == inter_size
    assert w13.shape == (num_experts, hidden_size, 2 * inter_size)
    assert w2.shape == (num_experts, inter_size, hidden_size)
    assert w13_scales.dtype == torch.float8_e8m0fnu
    assert w2_scales.dtype == torch.float8_e8m0fnu
    assert w13_scales.transpose(-1, -2).is_contiguous()
    assert w2_scales.transpose(-1, -2).is_contiguous()
    assert torch.equal(w13_scales.view(torch.uint8), w13_scales_orig)
    assert torch.equal(w2_scales.view(torch.uint8), w2_scales_orig)


def test_prepack_int4_applies_implement_zp(monkeypatch):
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: True)

    num_experts, inter_size, hidden_size = 2, 16, 64
    w13 = torch.randint(0, 256, (num_experts, 2 * inter_size, hidden_size // 2),
                        dtype=torch.uint8)
    w2 = torch.randint(0, 256, (num_experts, hidden_size, inter_size // 2),
                       dtype=torch.uint8)
    w13_scales = torch.rand(num_experts, 2 * inter_size, hidden_size // 32,
                            dtype=torch.bfloat16)
    w2_scales = torch.rand(num_experts, hidden_size, inter_size // 32,
                           dtype=torch.bfloat16)
    w13_orig = w13.clone()
    w2_orig = w2.clone()

    moe = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=None,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )

    # __init__ must not rewrite uint8 -> int8.
    assert w13.dtype == torch.uint8
    assert w2.dtype == torch.uint8
    assert torch.equal(w13, w13_orig)
    assert moe.inter_size == inter_size

    moe.prepack_weights()

    assert w13.dtype == torch.int8
    assert w2.dtype == torch.int8
    assert w13.is_contiguous() and w2.is_contiguous()
    assert moe.inter_size == inter_size
    for i in range(num_experts):
        assert torch.equal(w13[i], implement_zp(w13_orig[i]).to(torch.int8))
        assert torch.equal(w2[i], implement_zp(w2_orig[i]).to(torch.int8))


def test_prepack_ref_path_is_noop(monkeypatch):
    monkeypatch.setenv(REF_FUSED_MOE_ENV, "1")
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: True)

    num_experts, inter_size, hidden_size = 2, 16, 32
    w13 = torch.randn(num_experts, 2 * inter_size, hidden_size,
                      dtype=torch.bfloat16)
    w2 = torch.randn(num_experts, hidden_size, inter_size,
                     dtype=torch.bfloat16)
    w13_orig = w13.clone()
    w2_orig = w2.clone()

    moe = XpuFusedMoe(
        w13=w13,
        w13_scales=None,
        w13_bias=None,
        w2=w2,
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )
    assert moe._use_ref is True
    assert moe.inter_size == inter_size
    assert moe.b_prepacked is False

    moe.prepack_weights()

    assert w13.shape == (num_experts, 2 * inter_size, hidden_size)
    assert w2.shape == (num_experts, hidden_size, inter_size)
    assert torch.equal(w13, w13_orig)
    assert torch.equal(w2, w2_orig)
    assert moe.inter_size == inter_size
    assert moe.b_prepacked is False


def test_infer_recipe_from_tensor_dtypes():
    w_bf16 = torch.zeros((2, 32, 64), dtype=torch.bfloat16)
    w_fp16 = torch.zeros((2, 32, 64), dtype=torch.float16)
    w_fp8 = torch.zeros((2, 32, 64), dtype=torch.float8_e4m3fn)
    w_fp4 = torch.zeros((2, 32, 32), dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2)
    w_u8 = torch.zeros((2, 32, 32), dtype=torch.uint8)
    w_i8 = torch.zeros((2, 32, 32), dtype=torch.int8)

    s_1d = torch.ones((2, ), dtype=torch.float32)
    s_3d_f32 = torch.ones((2, 1, 1), dtype=torch.float32)
    s_e8m0 = torch.ones((2, 32, 2), dtype=torch.uint8).view(
        torch.float8_e8m0fnu)
    s_u8 = torch.ones((2, 32, 2), dtype=torch.uint8)
    s_bf16 = torch.ones((2, 32, 2), dtype=torch.bfloat16)

    assert fmi._infer_recipe(w_bf16, None) == "bf16"
    assert fmi._infer_recipe(w_fp16, None) == "bf16"
    assert fmi._infer_recipe(w_fp8, s_1d) == "fp8"
    assert fmi._infer_recipe(w_fp8, s_3d_f32) == "fp8block"
    assert fmi._infer_recipe(w_fp8, s_e8m0) == "mxfp8"
    assert fmi._infer_recipe(w_fp8, s_u8) == "mxfp8"
    assert fmi._infer_recipe(w_fp4, s_e8m0) == "mxfp4"
    assert fmi._infer_recipe(w_fp4, s_e8m0,
                             act_dtype=torch.float4_e2m1fn_x2) == "mxfp4"
    assert fmi._infer_recipe(w_fp4, s_e8m0,
                             act_dtype=torch.bfloat16) == "mxfp4"
    assert fmi._infer_recipe(w_fp4, s_e8m0,
                             act_dtype=torch.float16) == "mxfp4"
    assert fmi._infer_recipe(w_fp4, s_e8m0,
                             act_dtype=torch.float8_e4m3fn) == "mxfp4_fp8"
    assert fmi._infer_recipe(w_u8, s_bf16) == "int4"
    assert fmi._infer_recipe(w_i8, s_bf16) == "int4"

    with pytest.raises(ValueError, match="Unsupported act_dtype"):
        fmi._infer_recipe(w_fp4, s_e8m0, act_dtype=torch.int32)


def test_init_accepts_act_dtype_for_mxfp4(monkeypatch):
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: False)

    num_experts, inter_size, hidden_size = 2, 32, 64
    w13 = torch.zeros((num_experts, 2 * inter_size, hidden_size // 2),
                      dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    w2 = torch.zeros((num_experts, hidden_size, inter_size // 2),
                     dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    w13_scales = torch.ones((num_experts, 2 * inter_size, hidden_size // 32),
                            dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w2_scales = torch.ones((num_experts, hidden_size, inter_size // 32),
                           dtype=torch.uint8).view(torch.float8_e8m0fnu)

    moe_default = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=None,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )
    assert moe_default.recipe == "mxfp4"

    moe_w4a8 = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=None,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
        act_dtype=torch.float8_e4m3fn,
    )
    assert moe_w4a8.recipe == "mxfp4_fp8"


def test_resolve_runtime_recipe_honors_hidden_states(monkeypatch):
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: False)

    num_experts, inter_size, hidden_size = 2, 32, 64
    w13 = torch.zeros((num_experts, 2 * inter_size, hidden_size // 2),
                      dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    w2 = torch.zeros((num_experts, hidden_size, inter_size // 2),
                     dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    w13_scales = torch.ones((num_experts, 2 * inter_size, hidden_size // 32),
                            dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w2_scales = torch.ones((num_experts, hidden_size, inter_size // 32),
                           dtype=torch.uint8).view(torch.float8_e8m0fnu)

    moe = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=None,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )

    x_fp8 = torch.zeros((4, hidden_size), dtype=torch.float8_e4m3fn)
    x_fp4 = torch.zeros((4, hidden_size // 2),
                        dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    x_bf16 = torch.zeros((4, hidden_size), dtype=torch.bfloat16)
    a1q_scale = torch.ones((4, hidden_size // 32),
                           dtype=torch.uint8).view(torch.float8_e8m0fnu)

    assert moe._resolve_runtime_recipe(x_fp8, a1q_scale) == "mxfp4_fp8"
    assert moe._resolve_runtime_recipe(x_fp4, a1q_scale) == "mxfp4"
    assert moe._resolve_runtime_recipe(x_bf16, None) == "mxfp4"

    with pytest.raises(ValueError,
                       match="Unsupported quantized activation dtype"):
        moe._resolve_runtime_recipe(x_bf16, a1q_scale)


def test_apply_ref_uses_runtime_hidden_states_dtype(monkeypatch):
    monkeypatch.setenv(REF_FUSED_MOE_ENV, "1")
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: False)

    seen_recipes = []

    def fake_ref_fused_moe(**kwargs):
        seen_recipes.append(kwargs["recipe"])
        return torch.zeros((4, 64), dtype=torch.bfloat16)

    monkeypatch.setattr(fmi, "ref_fused_moe", fake_ref_fused_moe)

    num_experts, inter_size, hidden_size = 2, 32, 64
    w13 = torch.zeros((num_experts, 2 * inter_size, hidden_size // 2),
                      dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    w2 = torch.zeros((num_experts, hidden_size, inter_size // 2),
                     dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    w13_scales = torch.ones((num_experts, 2 * inter_size, hidden_size // 32),
                            dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w2_scales = torch.ones((num_experts, hidden_size, inter_size // 32),
                           dtype=torch.uint8).view(torch.float8_e8m0fnu)

    moe = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=None,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=None,
        n_experts_per_token=2,
        activation="silu",
        num_experts=num_experts,
    )
    out = torch.zeros((4, hidden_size), dtype=torch.bfloat16)
    topk_weights = torch.ones((4, 2), dtype=torch.float32)
    topk_ids = torch.zeros((4, 2), dtype=torch.int32)
    a1q_scale = torch.ones((4, hidden_size // 32),
                           dtype=torch.uint8).view(torch.float8_e8m0fnu)

    x_fp8 = torch.zeros((4, hidden_size), dtype=torch.float8_e4m3fn)
    moe.apply(out, x_fp8, topk_weights, topk_ids, a1q_scale=a1q_scale)

    x_fp4 = torch.zeros((4, hidden_size // 2),
                        dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    moe.apply(out, x_fp4, topk_weights, topk_ids, a1q_scale=a1q_scale)

    assert seen_recipes == ["mxfp4_fp8", "mxfp4"]


def test_apply_kernel_uses_runtime_hidden_states_dtype(monkeypatch):
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: False)

    seen_gemm_k = []
    seen_act_recipes = []

    monkeypatch.setattr(torch.ops._moe_C,
                        "remap_hidden_states",
                        lambda **kwargs: None,
                        raising=False)
    monkeypatch.setattr(torch.ops._moe_C,
                        "moe_gather",
                        lambda *args, **kwargs: None,
                        raising=False)

    def fake_grouped_gemm(**kwargs):
        seen_gemm_k.append(kwargs["K"])

    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_interface",
                        fake_grouped_gemm,
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_w2_interface",
                        fake_grouped_gemm,
                        raising=False)

    def fake_fused_act_quant(activation, gemm1_output, recipe, *args,
                             **kwargs):
        seen_act_recipes.append(recipe)
        out_rows = gemm1_output.shape[0]
        inter = gemm1_output.shape[1] // 2
        if recipe == "mxfp4":
            act = torch.zeros((out_rows, inter // 2),
                              dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        else:
            act = torch.zeros((out_rows, inter), dtype=torch.float8_e4m3fn)
        scale = torch.ones((out_rows, inter // 32),
                           dtype=torch.uint8).view(torch.float8_e8m0fnu)
        return act, scale

    monkeypatch.setattr(fmi, "fused_act_quant_xpu", fake_fused_act_quant)

    num_experts, inter_size, hidden_size = 2, 32, 64
    w13 = torch.zeros((num_experts, 2 * inter_size, hidden_size // 2),
                      dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    w2 = torch.zeros((num_experts, hidden_size, inter_size // 2),
                     dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    w13_scales = torch.ones((num_experts, 2 * inter_size, hidden_size // 32),
                            dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w2_scales = torch.ones((num_experts, hidden_size, inter_size // 32),
                           dtype=torch.uint8).view(torch.float8_e8m0fnu)

    moe = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=None,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=None,
        n_experts_per_token=2,
        activation="silu",
        num_experts=num_experts,
    )
    out = torch.zeros((4, hidden_size), dtype=torch.bfloat16)
    topk_weights = torch.ones((4, 2), dtype=torch.float32)
    topk_ids = torch.zeros((4, 2), dtype=torch.int32)
    a1q_scale = torch.ones((4, hidden_size // 32),
                           dtype=torch.uint8).view(torch.float8_e8m0fnu)

    # W4A8 runtime activation on default-initialized MXFP4 weights
    x_fp8 = torch.zeros((4, hidden_size), dtype=torch.float8_e4m3fn)
    moe.apply(out, x_fp8, topk_weights, topk_ids, a1q_scale=a1q_scale)

    # W4A4 runtime activation
    x_fp4 = torch.zeros((4, hidden_size // 2),
                        dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    moe.apply(out, x_fp4, topk_weights, topk_ids, a1q_scale=a1q_scale)

    assert seen_act_recipes == ["mxfp4_fp8", "mxfp4"]
    assert seen_gemm_k == [hidden_size, inter_size, hidden_size, inter_size]


def test_apply_kernel_rejects_recipe_other_than_prepacked(monkeypatch):
    # MXFP4 and W4A8 weights are prepacked into different images, so fp8
    # activations can't run on weights prepacked for MXFP4.
    monkeypatch.setattr(fmi, "_uses_xe2_grouped_gemm", lambda _: False)
    monkeypatch.setattr(fmi, "xe3_grouped_gemm_b_prepack_group", lambda _: 1)

    fp4 = torch.float4_e2m1fn_x2
    num_experts, inter_size, hidden_size = 2, 64, 128
    moe = XpuFusedMoe(
        w13=torch.randint(0, 256,
                          (num_experts, 2 * inter_size, hidden_size // 2),
                          dtype=torch.uint8).view(fp4),
        w13_scales=torch.randint(
            1, 128, (num_experts, 2 * inter_size, hidden_size // 32),
            dtype=torch.uint8),
        w13_bias=None,
        w2=torch.randint(0, 256, (num_experts, hidden_size, inter_size // 2),
                         dtype=torch.uint8).view(fp4),
        w2_scales=torch.randint(1, 128,
                                (num_experts, hidden_size, inter_size // 32),
                                dtype=torch.uint8),
        w2_bias=None,
        n_experts_per_token=1,
        activation="silu",
        num_experts=num_experts,
    )
    moe.prepack_weights()
    assert moe.recipe == "mxfp4" and moe.b_prepacked is True

    x_fp8 = torch.zeros((4, hidden_size), dtype=torch.float8_e4m3fn)
    a1q_scale = torch.ones((4, hidden_size // 32),
                           dtype=torch.uint8).view(torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="prepacked for mxfp4"):
        moe.apply(torch.zeros((4, hidden_size), dtype=torch.bfloat16),
                  x_fp8,
                  torch.ones((4, 1), dtype=torch.float32),
                  torch.zeros((4, 1), dtype=torch.int32),
                  a1q_scale=a1q_scale)
