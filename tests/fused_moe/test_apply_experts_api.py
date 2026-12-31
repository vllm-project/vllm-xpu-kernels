# SPDX-License-Identifier: Apache-2.0
"""Unit tests for XpuFusedMoe.apply_experts and its modular sub-methods."""
import importlib
import sys
import types
from unittest.mock import MagicMock

import pytest
import torch


def _import_fused_moe_interface():
    """Import fused_moe_interface, stubbing missing C extensions on CPU-only
    hosts where native XPU shared objects are not built."""
    try:
        import vllm_xpu_kernels.fused_moe_interface as fmi
        return fmi
    except ImportError:
        pkg = sys.modules.get("vllm_xpu_kernels")
        if pkg is None:
            pkg = types.ModuleType("vllm_xpu_kernels")
            pkg.__path__ = [
                str(
                    importlib.util.find_spec(
                        "vllm_xpu_kernels").submodule_search_locations[0])
            ]
            sys.modules["vllm_xpu_kernels"] = pkg
        for ext in ("_C", "_xpu_C", "_moe_C"):
            fqn = f"vllm_xpu_kernels.{ext}"
            if fqn not in sys.modules:
                mod = types.ModuleType(fqn)
                sys.modules[fqn] = mod
                setattr(pkg, ext, mod)
        for op_name in (
                "silu_and_mul",
                "gelu_and_mul",
                "gelu_tanh_and_mul",
                "swigluoai_and_mul",
                "relu2_no_mul",
                "swiglustep_and_mul",
                "situ_and_mul",
        ):
            if not hasattr(torch.ops._C, op_name):
                setattr(torch.ops._C, op_name, MagicMock())
        return importlib.import_module("vllm_xpu_kernels.fused_moe_interface")


fmi = _import_fused_moe_interface()


def _make_moe(
    recipe="bf16",
    num_experts=4,
    inter_size=64,
    hidden_size=32,
    n_experts_per_token=2,
    activation="silu",
    ep_size=1,
    expert_map=None,
    use_ref=False,
    uses_xe2=False,
    int4_fp8=False,
    gemm1_clamp_limit=None,
    w13_bias=None,
    w2_bias=None,
    b_prepacked=False,
    scheduler="default",
    use_gate_up=False,
    gate_up_quant=False,
    gate_up_quant_reg=False,
):
    """Construct an XpuFusedMoe instance without invoking XPU init ops."""
    moe = object.__new__(fmi.XpuFusedMoe)
    moe._use_ref = use_ref
    moe._uses_xe2 = uses_xe2
    moe._int4_fp8 = int4_fp8
    moe.b_prepacked = b_prepacked
    moe.scheduler = scheduler
    moe._gate_up_activation_id = fmi._gate_up_activation_id(activation)
    moe._gate_up_clamp = (gemm1_clamp_limit is not None
                          and gemm1_clamp_limit > 0)
    moe._use_gate_up = use_gate_up
    moe._gate_up_quant = gate_up_quant
    moe._gate_up_quant_reg = gate_up_quant_reg
    moe.inter_size = inter_size
    if recipe == "mxfp4":
        moe.w13 = torch.zeros((num_experts, 2 * inter_size, hidden_size // 2),
                              dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        moe.w2 = torch.zeros((num_experts, hidden_size, inter_size // 2),
                             dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        moe.gemm1_wei_scales = torch.ones(
            (num_experts, 2 * inter_size, hidden_size // 32),
            dtype=torch.uint8).view(torch.float8_e8m0fnu)
        moe.gemm2_wei_scales = torch.ones(
            (num_experts, hidden_size, inter_size // 32),
            dtype=torch.uint8).view(torch.float8_e8m0fnu)
    elif recipe in ("mxfp8", "mxfp4_fp8"):
        moe.w13 = torch.zeros((num_experts, hidden_size, 2 * inter_size),
                              dtype=torch.float8_e4m3fn)
        moe.w2 = torch.zeros((num_experts, inter_size, hidden_size),
                             dtype=torch.float8_e4m3fn)
        moe.gemm1_wei_scales = torch.ones(
            (num_experts, 2 * inter_size, hidden_size // 32),
            dtype=torch.uint8).view(torch.float8_e8m0fnu)
        moe.gemm2_wei_scales = torch.ones(
            (num_experts, hidden_size, inter_size // 32),
            dtype=torch.uint8).view(torch.float8_e8m0fnu)
    elif recipe == "fp8":
        moe.w13 = torch.zeros((num_experts, hidden_size, 2 * inter_size),
                              dtype=torch.float8_e4m3fn)
        moe.w2 = torch.zeros((num_experts, inter_size, hidden_size),
                             dtype=torch.float8_e4m3fn)
        moe.gemm1_wei_scales = torch.ones((num_experts, ), dtype=torch.float32)
        moe.gemm2_wei_scales = torch.ones((num_experts, ), dtype=torch.float32)
    else:
        moe.w13 = torch.zeros((num_experts, hidden_size, 2 * inter_size),
                              dtype=torch.bfloat16)
        moe.w2 = torch.zeros((num_experts, inter_size, hidden_size),
                             dtype=torch.bfloat16)
        moe.gemm1_wei_scales = None
        moe.gemm2_wei_scales = None

    moe.w13_bias = w13_bias
    moe.w2_bias = w2_bias
    moe.n_experts_per_token = n_experts_per_token
    moe.activation = activation
    moe.inter_size_scale = 2 if activation == "relu2_no_mul" else 1
    moe.num_experts = num_experts
    moe.ep_rank = 0
    moe.ep_size = ep_size
    moe.gemm1_clamp_limit = gemm1_clamp_limit
    moe.recipe = recipe
    moe.act_func = MagicMock()
    moe.expert_map = expert_map
    moe.total_experts_num = (expert_map.shape[0] if expert_map is not None else
                             num_experts * ep_size)
    moe.local_experts_num = num_experts
    return moe


def test_apply_experts_raises_when_use_ref():
    moe = _make_moe(use_ref=True)
    x = torch.zeros((8, 32), dtype=torch.bfloat16)
    out = torch.zeros((8, 32), dtype=torch.bfloat16)
    rows = torch.tensor([2, 2, 2, 2], dtype=torch.int32)
    with pytest.raises(NotImplementedError):
        moe.apply_experts(out, x, rows, num_tokens=4)


def test_forward_gemm_l1_and_l2_arguments(monkeypatch):
    gemm1_mock = MagicMock()
    gemm2_mock = MagicMock()
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_interface",
                        gemm1_mock,
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_w2_interface",
                        gemm2_mock,
                        raising=False)

    # Packed MXFP4 doubles hidden_size for gemm1 K.
    moe = _make_moe(recipe="mxfp4",
                    num_experts=4,
                    inter_size=64,
                    hidden_size=64,
                    b_prepacked=True,
                    scheduler="dynamic")
    x = torch.zeros((8, 32), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    a1_scale = torch.ones((16, 2),
                          dtype=torch.uint8).view(torch.float8_e8m0fnu)
    gemm1_out = torch.empty((8, 128), dtype=torch.bfloat16)
    rows = torch.tensor([2, 2, 2, 2], dtype=torch.int32)
    plan = torch.zeros((20, ), dtype=torch.int32)

    moe.forward_gemm_l1(gemm1_out,
                        x,
                        rows,
                        num_tokens=4,
                        gemm1_act_scale=a1_scale,
                        expert_plan=plan,
                        plan_from_remap=True)
    assert gemm1_mock.call_count == 1
    kw1 = gemm1_mock.call_args.kwargs
    assert kw1["N"] == 128
    assert kw1["K"] == 64
    assert kw1["ptr_A"] is x
    assert kw1["ptr_A_scale"] is a1_scale
    assert kw1["ptr_B"] is moe.w13
    assert kw1["ptr_D"] is gemm1_out
    assert kw1["num_experts"] == 4
    assert kw1["scheduler"] == "dynamic"
    assert kw1["num_tokens"] == 4
    assert kw1["b_prepacked"] is True
    assert kw1["expert_plan"] is plan
    assert kw1["expert_plan_ready"] is True

    act_out = torch.zeros((8, 32),
                          dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    a2_scale = torch.ones((16, 2),
                          dtype=torch.uint8).view(torch.float8_e8m0fnu)
    out = torch.empty((8, 64), dtype=torch.bfloat16)
    moe.forward_gemm_l2(out,
                        act_out,
                        rows,
                        num_tokens=4,
                        gemm2_act_scale=a2_scale,
                        expert_plan=plan)
    assert gemm2_mock.call_count == 1
    kw2 = gemm2_mock.call_args.kwargs
    assert kw2["N"] == 64
    assert kw2["K"] == 64
    assert kw2["ptr_A"] is act_out
    assert kw2["ptr_A_scale"] is a2_scale
    assert kw2["ptr_B"] is moe.w2
    assert kw2["ptr_D"] is out
    assert kw2["num_experts"] == 4
    assert kw2["scheduler"] == "dynamic"
    assert kw2["num_tokens"] == 4
    assert kw2["b_prepacked"] is True
    assert kw2["expert_plan"] is plan


def test_forward_act_quant_paths(monkeypatch):
    # 1. Unquantized -> clamps and calls act_func.
    moe = _make_moe(recipe="bf16", inter_size=32, gemm1_clamp_limit=3.0)
    g1 = torch.full((6, 64), 10.0, dtype=torch.bfloat16)
    rows = torch.tensor([2, 2, 1, 1], dtype=torch.int32)
    act_out, scale = moe.forward_act_quant(g1, rows, act_quant=False)
    assert scale is None
    assert act_out.shape == (6, 32)
    assert g1.max().item() == pytest.approx(3.0)
    moe.act_func.assert_called_once()

    # 2. Quantized fused path -> fused_act_quant_xpu short-circuits act+quant.
    fake_q = torch.zeros((6, 32), dtype=torch.float8_e4m3fn)
    fake_s = torch.ones((16, 1), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    fused_mock = MagicMock(return_value=(fake_q, fake_s))
    monkeypatch.setattr(fmi, "fused_act_quant_xpu", fused_mock)
    moe_mx = _make_moe(recipe="mxfp8", inter_size=32)
    desc = torch.zeros((2, 5), dtype=torch.int32)
    act_q, scale_q = moe_mx.forward_act_quant(g1,
                                              rows,
                                              act_quant=True,
                                              expert_scale_desc=desc,
                                              padded_scale_rows=16)
    assert act_q is fake_q
    assert scale_q is fake_s
    fused_mock.assert_called_once()

    # 3. Fallback quant path when fused_act_quant_xpu returns None.
    monkeypatch.setattr(fmi, "fused_act_quant_xpu",
                        MagicMock(return_value=None))
    quant_mock = MagicMock(return_value=(fake_q, fake_s))
    monkeypatch.setattr(fmi, "quant_act_xpu", quant_mock)
    act_fb, scale_fb = moe_mx.forward_act_quant(g1,
                                                rows,
                                                act_quant=True,
                                                expert_scale_desc=desc,
                                                padded_scale_rows=16)
    assert act_fb is fake_q
    assert scale_fb is fake_s
    moe_mx.act_func.assert_called_once()
    quant_mock.assert_called_once()


def test_apply_experts_output_dtype_cast(monkeypatch):
    call_idx = [0]

    def fake_gemm(**kwargs):
        call_idx[0] += 1
        kwargs["ptr_D"].fill_(1.0 if call_idx[0] % 2 == 1 else 2.5)

    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_interface",
                        fake_gemm,
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_w2_interface",
                        fake_gemm,
                        raising=False)

    moe = _make_moe(recipe="bf16",
                    num_experts=2,
                    inter_size=16,
                    hidden_size=32)
    x = torch.zeros((4, 32), dtype=torch.bfloat16)
    rows = torch.tensor([2, 2], dtype=torch.int32)

    # float32 output triggers a bf16 scratch buffer + copy back.
    out_fp32 = torch.zeros((4, 32), dtype=torch.float32)
    moe.apply_experts(out_fp32, x, rows, num_tokens=2)
    assert torch.allclose(out_fp32, torch.full_like(out_fp32, 2.5))

    # float16 output runs directly in float16.
    out_fp16 = torch.zeros((4, 32), dtype=torch.float16)
    moe.apply_experts(out_fp16, x.to(torch.float16), rows, num_tokens=2)
    assert torch.allclose(out_fp16, torch.full_like(out_fp16, 2.5))


def test_apply_experts_0d_a1q_scale_reshaped(monkeypatch):
    gemm1_mock = MagicMock()
    gemm2_mock = MagicMock()
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_interface",
                        gemm1_mock,
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_w2_interface",
                        gemm2_mock,
                        raising=False)
    fake_q = torch.zeros((4, 16), dtype=torch.float8_e4m3fn)
    fake_s = torch.ones((1, ), dtype=torch.float32)
    monkeypatch.setattr(fmi, "fused_act_quant_xpu",
                        MagicMock(return_value=(fake_q, fake_s)))

    moe = _make_moe(recipe="fp8", num_experts=2, inter_size=16, hidden_size=32)
    x = torch.zeros((4, 32), dtype=torch.float8_e4m3fn)
    out = torch.empty((4, 32), dtype=torch.bfloat16)
    rows = torch.tensor([2, 2], dtype=torch.int32)
    a1q_scale_0d = torch.tensor(0.5, dtype=torch.float32)
    assert a1q_scale_0d.ndim == 0

    moe.apply_experts(out, x, rows, num_tokens=2, a1q_scale=a1q_scale_0d)
    passed_scale = gemm1_mock.call_args_list[0].kwargs["ptr_A_scale"]
    assert passed_scale.shape == (1, )
    assert passed_scale.item() == pytest.approx(0.5)


def test_apply_experts_mxfp4_reorders_scales(monkeypatch):
    reordered = torch.ones((16, 2),
                           dtype=torch.uint8).view(torch.float8_e8m0fnu)
    reorder_mock = MagicMock(return_value=reordered)
    gemm1_mock = MagicMock()
    gemm2_mock = MagicMock()
    monkeypatch.setattr(torch.ops._moe_C,
                        "reorder_mxfp_scales",
                        reorder_mock,
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_interface",
                        gemm1_mock,
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_w2_interface",
                        gemm2_mock,
                        raising=False)
    fake_act = torch.zeros((8, 32),
                           dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fake_s2 = torch.ones((16, 2), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    fused_mock = MagicMock(return_value=(fake_act, fake_s2))
    monkeypatch.setattr(fmi, "fused_act_quant_xpu", fused_mock)

    moe = _make_moe(recipe="mxfp4",
                    num_experts=4,
                    inter_size=64,
                    hidden_size=64)
    x = torch.zeros((8, 32), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    raw_scale = torch.ones((8, 2),
                           dtype=torch.uint8).view(torch.float8_e8m0fnu)
    out = torch.empty((8, 64), dtype=torch.bfloat16)
    rows = torch.tensor([2, 2, 2, 2], dtype=torch.int32)

    # expert_scale_desc=None: allocated internally and scales reordered.
    moe.apply_experts(out,
                      x,
                      rows,
                      num_tokens=4,
                      a1q_scale=raw_scale,
                      plan_from_remap=True)
    reorder_mock.assert_called_once()
    r_args = reorder_mock.call_args.args
    assert r_args[0] is raw_scale
    assert r_args[1] is rows
    assert r_args[3].shape == (2, 5)
    assert r_args[3].dtype == torch.int32

    kw1 = gemm1_mock.call_args_list[0].kwargs
    kw2 = gemm2_mock.call_args_list[0].kwargs
    assert kw1["ptr_A_scale"] is reordered
    assert fused_mock.call_args.args[3] is r_args[3]
    assert kw2["ptr_A"] is fake_act
    assert kw2["ptr_A_scale"] is fake_s2

    # When expert_scale_desc IS provided, reorder_mxfp_scales is skipped.
    reorder_mock.reset_mock()
    existing_desc = torch.zeros((2, 5), dtype=torch.int32)
    moe.apply_experts(out,
                      x,
                      rows,
                      num_tokens=4,
                      a1q_scale=reordered,
                      expert_scale_desc=existing_desc,
                      plan_from_remap=True)
    reorder_mock.assert_not_called()


def test_apply_experts_xe2_dequants_block_scaled_activations(monkeypatch):
    gemm1_mock = MagicMock()
    gemm2_mock = MagicMock()
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_interface",
                        gemm1_mock,
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_w2_interface",
                        gemm2_mock,
                        raising=False)
    dequant_calls = []

    def fake_dequant_mxfp8(x, scales):
        dequant_calls.append((x, scales))
        return torch.zeros_like(x, dtype=torch.float32)

    monkeypatch.setattr(fmi, "dequant_mxfp8", fake_dequant_mxfp8)
    fake_act_q = torch.zeros((4, 32), dtype=torch.float8_e4m3fn)
    fake_act_s = torch.ones((4, 1),
                            dtype=torch.uint8).view(torch.float8_e8m0fnu)
    monkeypatch.setattr(fmi, "fused_act_quant_xpu",
                        MagicMock(return_value=(fake_act_q, fake_act_s)))

    moe = _make_moe(recipe="mxfp8",
                    num_experts=2,
                    inter_size=32,
                    hidden_size=32,
                    uses_xe2=True)
    x = torch.zeros((4, 32), dtype=torch.float8_e4m3fn)
    a1_scale = torch.ones((4, 1), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    out = torch.empty((4, 32), dtype=torch.bfloat16)
    rows = torch.tensor([2, 2], dtype=torch.int32)

    moe.apply_experts(out, x, rows, num_tokens=2, a1q_scale=a1_scale)
    assert len(dequant_calls) == 2
    kw1 = gemm1_mock.call_args_list[0].kwargs
    kw2 = gemm2_mock.call_args_list[0].kwargs
    assert kw1["ptr_A"].dtype == torch.bfloat16
    assert kw1["ptr_A_scale"] is None
    assert kw2["ptr_A"].dtype == torch.bfloat16
    assert kw2["ptr_A_scale"] is None


def test_apply_experts_hooks(monkeypatch):
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_interface",
                        MagicMock(),
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_w2_interface",
                        MagicMock(),
                        raising=False)

    moe = _make_moe(recipe="bf16",
                    num_experts=2,
                    inter_size=16,
                    hidden_size=32)
    x = torch.zeros((4, 32), dtype=torch.bfloat16)
    out = torch.empty((4, 32), dtype=torch.bfloat16)
    rows = torch.tensor([2, 2], dtype=torch.int32)
    row_map = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    act_hook = MagicMock()
    out_hook = MagicMock()

    moe.apply_experts(out,
                      x,
                      rows,
                      num_tokens=2,
                      activation_hook=act_hook,
                      output_hook=out_hook,
                      row_map=row_map)
    act_hook.assert_called_once()
    assert act_hook.call_args.args[1] is row_map
    out_hook.assert_called_once()
    assert out_hook.call_args.args[0] is out
    assert out_hook.call_args.args[2] is row_map


def test_apply_kernel_delegates_to_apply_experts(monkeypatch):
    remap_mock = MagicMock()
    gather_mock = MagicMock()
    monkeypatch.setattr(torch.ops._moe_C,
                        "remap_hidden_states",
                        remap_mock,
                        raising=False)
    monkeypatch.setattr(torch.ops._moe_C,
                        "moe_gather",
                        gather_mock,
                        raising=False)

    moe = _make_moe(recipe="bf16",
                    num_experts=4,
                    inter_size=32,
                    hidden_size=16,
                    n_experts_per_token=2)
    apply_experts_spy = MagicMock()
    monkeypatch.setattr(moe, "apply_experts", apply_experts_spy)

    hidden = torch.zeros((3, 16), dtype=torch.bfloat16)
    output = torch.zeros((3, 16), dtype=torch.float32)
    topk_weights = torch.ones((3, 2), dtype=torch.float32)
    topk_ids = torch.zeros((3, 2), dtype=torch.int32)

    moe._apply_kernel(output, hidden, topk_weights, topk_ids)

    remap_mock.assert_called_once()
    apply_experts_spy.assert_called_once()
    ae_kw = apply_experts_spy.call_args.kwargs
    assert ae_kw["output"].shape == (6, 16)
    assert ae_kw["output"].dtype == torch.bfloat16
    assert ae_kw["num_tokens"] == 3
    assert ae_kw["remapped_hidden_states"].shape == (6, 16)
    assert ae_kw["rows_per_expert"].shape == (4, )
    assert "activation_hook" not in ae_kw
    assert "output_hook" not in ae_kw
    # output is float32 != gemm2_output (bfloat16), so moe_gather writes to a
    # bf16 buffer and copies into output.
    gather_mock.assert_called_once()
    assert gather_mock.call_args.args[0].dtype == torch.bfloat16
    assert gather_mock.call_args.args[1] is ae_kw["output"]


def test_apply_experts_fused_gate_up_path(monkeypatch):
    gate_up_mock = MagicMock()
    gemm1_mock = MagicMock()
    gemm2_mock = MagicMock()
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_gate_up_interface",
                        gate_up_mock,
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_interface",
                        gemm1_mock,
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C,
                        "cutlass_grouped_gemm_w2_interface",
                        gemm2_mock,
                        raising=False)

    moe = _make_moe(recipe="bf16",
                    num_experts=2,
                    inter_size=16,
                    hidden_size=32,
                    use_gate_up=True,
                    b_prepacked=True,
                    scheduler="static")
    x = torch.zeros((4, 32), dtype=torch.bfloat16)
    out = torch.empty((4, 32), dtype=torch.bfloat16)
    rows = torch.tensor([2, 2], dtype=torch.int32)

    moe.apply_experts(out, x, rows, num_tokens=fmi.GATE_UP_MIN_ROWS)
    gate_up_mock.assert_called_once()
    gemm1_mock.assert_not_called()
    gemm2_mock.assert_called_once()
    gu_kw = gate_up_mock.call_args.kwargs
    assert gu_kw["inter"] == 16
    assert gu_kw["K"] == 32
    assert gu_kw["num_tokens"] == fmi.GATE_UP_MIN_ROWS
    assert gu_kw["b_prepacked"] is True
    assert gu_kw["scheduler"] == "static"
    assert gemm2_mock.call_args.kwargs["ptr_A"] is gu_kw["ptr_D"]


def test_apply_experts_rejects_mismatched_prepacked_recipe():
    moe = _make_moe(recipe="mxfp4",
                    num_experts=2,
                    inter_size=64,
                    hidden_size=64,
                    b_prepacked=True)
    x_fp8 = torch.zeros((4, 64), dtype=torch.float8_e4m3fn)
    a1_scale = torch.ones((4, 2), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    out = torch.empty((4, 64), dtype=torch.bfloat16)
    rows = torch.tensor([2, 2], dtype=torch.int32)
    with pytest.raises(ValueError, match="prepacked for mxfp4"):
        moe.apply_experts(out, x_fp8, rows, num_tokens=2, a1q_scale=a1_scale)


@pytest.mark.parametrize("m,tiles",
                         [(1, 1), (2, 3), (11, 5), (12, 4), (15, 4),
                          (16, 4), (31, 5), (32, 5)])
def test_int4_shares_tile_plan_between_projections(monkeypatch, m, tiles):
    moe = _make_moe(recipe="int4", num_experts=4, int4_fp8=True)
    first, second = MagicMock(), MagicMock()
    monkeypatch.setattr(torch.ops._xpu_C, "cutlass_grouped_gemm_interface",
                        first, raising=False)
    monkeypatch.setattr(torch.ops._xpu_C, "cutlass_grouped_gemm_w2_interface",
                        second, raising=False)
    quant = MagicMock()
    monkeypatch.setattr(torch.ops._C, "per_token_group_fp8_quant", quant,
                        raising=False)
    x = torch.ones(m, 32, dtype=torch.bfloat16)
    rows = torch.tensor([0, m, 0, 0], dtype=torch.int32)
    moe.apply_experts(torch.empty_like(x), x, rows, num_tokens=m)
    plan = first.call_args.kwargs["expert_plan"]
    assert plan.shape == (tiles, 3) and plan.dtype == torch.int64
    assert first.call_args.kwargs["expert_plan_ready"] is False
    assert second.call_args.kwargs["expert_plan"] is plan
    assert second.call_args.kwargs["expert_plan_ready"] is True
    assert quant.call_count == 2
    for gemm in (first, second):
        kw = gemm.call_args.kwargs
        assert kw["ptr_A"].dtype == torch.float8_e4m3fn
        assert kw["ptr_A_scale"].dtype == torch.float32
        assert kw["ptr_A_scale"].shape == (m, kw["K"] // 32)


@pytest.mark.parametrize("topk", [1, 2, 8])
def test_int4_fp8_quantizes_source_tokens_once(monkeypatch, topk):
    moe = _make_moe(recipe="int4", num_experts=8, int4_fp8=True,
                    n_experts_per_token=topk)
    quant, remap, first = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setattr(torch.ops._C, "per_token_group_fp8_quant", quant,
                        raising=False)
    monkeypatch.setattr(torch.ops._moe_C, "remap_hidden_states", remap,
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C, "cutlass_grouped_gemm_interface",
                        first, raising=False)
    monkeypatch.setattr(torch.ops._xpu_C, "cutlass_grouped_gemm_w2_interface",
                        MagicMock(), raising=False)
    x = torch.ones(3, 32, dtype=torch.bfloat16)
    ids = torch.zeros(3, topk, dtype=torch.int32)
    moe._apply_kernel(torch.empty_like(x), x, torch.ones(3, topk), ids,
                      finalize=False)
    assert [call.args[0].shape for call in quant.call_args_list] == [
        (3, 32), (3 * topk, 64)
    ]
    routed = remap.call_args.kwargs
    if topk > 1:
        assert routed["hidden_states"].dtype == torch.float8_e4m3fn
        assert routed["hidden_states_scales"].shape == (3, 1)
        assert first.call_args.kwargs["ptr_A_scale"] is routed[
            "remapped_hidden_states_scales"]
    else:
        assert routed["hidden_states"] is x


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("invalid", [
    "missing", "scalar", "vector", "dtype", "rows", "groups", "strides"
])
def test_int4_fp8_scale_validation(direct, invalid):
    moe = _make_moe(recipe="int4", int4_fp8=True)
    x = torch.zeros(2, 64, dtype=torch.float8_e4m3fn)
    out = torch.empty(2, 64, dtype=torch.bfloat16)
    scale = {
        "missing": None,
        "scalar": torch.ones(()),
        "vector": torch.ones(1),
        "dtype": torch.ones(2, 2, dtype=torch.bfloat16),
        "rows": torch.ones(3, 2),
        "groups": torch.ones(2, 1),
        "strides": torch.ones(2, 2).t(),
    }[invalid]
    with pytest.raises(ValueError, match="contiguous FP32 a1q_scale"):
        if direct:
            moe.apply_experts(out, x, torch.tensor([2, 0, 0, 0]), 2,
                              a1q_scale=scale)
        else:
            moe.apply(out, x, torch.ones(2, 2),
                      torch.zeros(2, 2, dtype=torch.int32), a1q_scale=scale)


def test_int4_fp8_requires_opt_in():
    moe = _make_moe(recipe="int4")
    x = torch.zeros(2, 32, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="VLLM_XPU_INT4_USE_FP8=1"):
        moe.apply_experts(torch.empty(2, 32), x, torch.tensor([2, 0, 0, 0]),
                          2, a1q_scale=torch.ones(2, 1))


@pytest.mark.parametrize("hidden,inter", [(48, 64), (64, 48)])
@pytest.mark.parametrize("fp8", [False, True])
def test_int4_rejects_unaligned_inputs(hidden, inter, fp8):
    moe = _make_moe(recipe="int4", inter_size=inter, hidden_size=hidden,
                    int4_fp8=fp8)
    x = torch.zeros(2, hidden, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="divisible by 32"):
        moe.apply_experts(torch.empty_like(x), x, torch.tensor([2, 0, 0, 0]),
                          2)


def test_int4_accepts_prequantized_input(monkeypatch):
    moe = _make_moe(recipe="int4", int4_fp8=True)
    x = torch.zeros(2, 32, dtype=torch.float8_e4m3fn)
    scales = torch.ones(2, 1)
    quant, first = MagicMock(), MagicMock()
    monkeypatch.setattr(torch.ops._C, "per_token_group_fp8_quant", quant,
                        raising=False)
    monkeypatch.setattr(torch.ops._xpu_C, "cutlass_grouped_gemm_interface",
                        first, raising=False)
    monkeypatch.setattr(torch.ops._xpu_C, "cutlass_grouped_gemm_w2_interface",
                        MagicMock(), raising=False)
    moe.apply_experts(torch.empty(2, 32, dtype=torch.bfloat16), x,
                      torch.tensor([2, 0, 0, 0]), 2, a1q_scale=scales)
    assert first.call_args.kwargs["ptr_A"] is x
    assert first.call_args.kwargs["ptr_A_scale"] is scales
    # Only the input of the second projection needs quantization.
    assert quant.call_count == 1
