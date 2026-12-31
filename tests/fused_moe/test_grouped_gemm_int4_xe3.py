# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n,k,w2", [(1408, 2816, False), (2816, 704, True)])
@pytest.mark.parametrize("group_size", [32, 64])
def test_int4_xe3(dtype, n, k, w2, group_size):
    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    torch.manual_seed(92)
    counts = torch.tensor([2, 0, 1], device="xpu", dtype=torch.int32)
    a = torch.randn(3, k, dtype=dtype)
    q = torch.randint(-8, 8, (3, n, k), dtype=torch.int8)
    packed = (q[..., ::2] & 15) | (q[..., 1::2] << 4)
    scales = torch.rand(3, n, k // group_size, dtype=dtype)
    bias = torch.randn(3, n, dtype=dtype) if w2 else None
    out = torch.empty(3, n, device="xpu", dtype=dtype)
    op = (torch.ops._xpu_C.cutlass_grouped_gemm_w2_interface if w2 else
          torch.ops._xpu_C.cutlass_grouped_gemm_interface)
    op(a.xpu(), None, packed.xpu(), scales.xpu(),
       bias.xpu() if w2 else None, out, counts, n, k, 3)
    weights = q.float() * scales.float().repeat_interleave(group_size, -1)
    ref = torch.cat([a[:2].float() @ weights[0].T,
                     a[2:].float() @ weights[2].T])
    if w2:
        ref += bias[[0, 0, 2]].float()
    torch.testing.assert_close(out.cpu().float(), ref, rtol=0.005, atol=0.002)


def test_int4_xe3_rejects_unpacked_weight():
    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    a = torch.ones(1, 32, dtype=torch.bfloat16, device="xpu")
    counts = torch.ones(1, dtype=torch.int32, device="xpu")
    b = torch.zeros(1, 32, 32, dtype=torch.int8, device="xpu")
    with pytest.raises(RuntimeError, match="INT4 expected contiguous"):
        torch.ops._xpu_C.cutlass_grouped_gemm_interface(
            a, None, b, a.view(1, 32, 1), None, torch.empty_like(a), counts,
            32, 32, 1)


@pytest.mark.parametrize("m", [0, 1, 17, 64])
def test_int4_xe3_partial_tiles(m):
    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    # Leave unused rows at the end, like a rank with non-local experts.
    counts = torch.tensor([m, 0, 3, 9], device="xpu", dtype=torch.int32)
    a = torch.ones(m + 14, 32, device="xpu", dtype=torch.bfloat16)
    s = torch.ones(4, 8, 1, device="xpu", dtype=a.dtype)
    b = torch.arange(4, device="xpu", dtype=torch.int8)
    b = (b * 17).view(4, 1, 1).expand(4, 8, 16).contiguous()
    out = a.new_full((m + 14, 8), -1)
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(
        a, None, b, s, None, out, counts, 8, 32, 4)
    expected = [0] * m + [64] * 3 + [96] * 9 + [-1] * 2
    assert out.cpu().tolist() == [[v] * 8 for v in expected]


@pytest.mark.parametrize("invalid", ["no_scales", "quantized_a", "prepacked"])
def test_int4_xe3_rejects_invalid_recipe(invalid):
    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    a = torch.ones(1, 32, dtype=torch.bfloat16, device="xpu")
    counts = torch.ones(1, dtype=torch.int32, device="xpu")
    b = torch.zeros(1, 32, 16, dtype=torch.int8, device="xpu")
    scales = None if invalid == "no_scales" else a.view(1, 32, 1)
    a_scale = a.new_ones(1) if invalid == "quantized_a" else None
    error = ("activation scales" if invalid == "quantized_a" else
             "INT4 prepack" if invalid == "prepacked" else
             "INT4 requires weight scales")
    with pytest.raises(RuntimeError, match=error):
        torch.ops._xpu_C.cutlass_grouped_gemm_interface(
            a, a_scale, b, scales, None, torch.empty_like(a), counts, 32, 32,
            1, b_prepacked=invalid == "prepacked")


@pytest.mark.parametrize("counts,expected", [
    ([5], [32] * 4),
    ([8, 1], [32] * 8),
    ([3, 8], [32] * 3 + [64] * 5),
    ([-1, 3], [-1] * 3),
    ([2, -1, 3], [32, 32, -1, -1]),
])
@pytest.mark.parametrize("fp8", [False, True])
def test_int4_xe3_count_bounds(counts, expected, fp8):
    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    m, e = len(expected), len(counts)
    # Keep guard rows on both sides of the views to detect stray writes.
    a = torch.ones(m + 16, 32, device="xpu", dtype=torch.bfloat16)
    out = a.new_full((m + 16, 8), -1)
    b = torch.arange(1, e + 1, device="xpu", dtype=torch.int8)
    b = (b * 17).view(e, 1, 1).expand(e, 8, 16).contiguous()
    rows = torch.tensor(counts, device="xpu", dtype=torch.int32)
    x, sx = a[8:-8], None
    if fp8:
        x = x.to(torch.float8_e4m3fn)
        sx = torch.ones(m, 1, device="xpu")
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(
        x, sx, b, a.new_ones((e, 8, 1)), None, out[8:-8], rows, 8,
        32, e)
    assert out.cpu().tolist() == [[v] * 8
                                  for v in [-1] * 8 + expected + [-1] * 8]


@pytest.mark.parametrize("tokens", [1, 3, 9, 16])
@pytest.mark.parametrize("fp8", [False, True])
def test_int4_xe3_fused_moe(monkeypatch, tokens, fp8):
    from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe

    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    torch.manual_seed(92)
    dtype = torch.bfloat16
    if fp8:
        monkeypatch.setenv("VLLM_XPU_INT4_USE_FP8", "1")
    else:
        monkeypatch.delenv("VLLM_XPU_INT4_USE_FP8", raising=False)
    experts, hidden, inter = 4, 256, 128

    def checkpoint(n, k):
        q = torch.randint(0, 16, (experts, n, k), dtype=torch.uint8)
        packed = q[..., ::2] | (q[..., 1::2] << 4)
        scales = torch.rand(experts, n, k // 32, dtype=dtype) / 32
        ref = (q.float() - 8) * scales.float().repeat_interleave(32, -1)
        return packed.xpu(), scales.xpu(), ref

    w13, s13, ref13 = checkpoint(2 * inter, hidden)
    w2, s2, ref2 = checkpoint(hidden, inter)
    moe = XpuFusedMoe(w13, s13, None, w2, s2, None, 2, "silu", experts)
    moe.prepack_weights()
    assert not moe._use_ref and not moe._uses_xe2
    assert moe.b_prepacked is fp8
    assert w13.dtype == w2.dtype == torch.int8
    # A second wrapper must reuse both the packed weights and their scales.
    moe = XpuFusedMoe(w13, s13, None, w2, s2, None, 2, "silu", experts)
    assert moe.b_prepacked is fp8
    moe.prepack_weights()
    # The existing layer keeps its precision when the environment changes.
    if fp8:
        monkeypatch.setenv("VLLM_XPU_INT4_USE_FP8", "0")
        with pytest.raises(ValueError, match="prepacked for FP8"):
            XpuFusedMoe(w13, s13, None, w2, s2, None, 2, "silu", experts)
    else:
        monkeypatch.setenv("VLLM_XPU_INT4_USE_FP8", "1")

    # Skewed top-2 routing with one empty expert.
    ids = torch.tensor([[0, 2], [3, 0], [0, 3]] * 6, dtype=torch.int32)[:tokens]
    weights = torch.tensor([[0.75, 0.25]] * len(ids))
    x = torch.randn(len(ids), hidden, dtype=dtype)
    out = torch.empty_like(x, device="xpu")
    moe.apply(out, x.xpu(), weights.xpu(), ids.xpu())

    def activation(v):
        if not fp8:
            return v.float()
        groups = v.float().reshape(-1, 32)
        scales = groups.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.
        q = (groups / scales).clamp(-448, 448).to(torch.float8_e4m3fn)
        return (q.float() * scales).reshape_as(v)

    ref = torch.zeros_like(x, dtype=torch.float32)
    for i, pair in enumerate(ids.tolist()):
        for j, expert in enumerate(pair):
            proj = (ref13[expert] @ activation(x[i])).to(dtype)
            gate, up = proj.float().chunk(2)
            act = (torch.nn.functional.silu(gate) * up).to(dtype)
            down = (ref2[expert] @ activation(act)).to(dtype)
            ref[i] += weights[i, j] * down.float()
    actual = out.cpu().float()
    # CPU and XPU can round a group differently near an E4M3 midpoint.
    # Check the combined error here and each GEMM elementwise below.
    assert (actual - ref).norm() < 0.02 * ref.norm()


@pytest.mark.parametrize("m,tiles",
                         [(3, 3), (4, 4), (15, 6), (16, 4), (32, 5)])
@pytest.mark.parametrize("k", [32, 64, 128])
def test_int4_xe3_shared_plan(m, tiles, k):
    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    a = torch.ones(m, k, device="xpu", dtype=torch.bfloat16)
    b = torch.arange(1, 5, device="xpu", dtype=torch.int8)
    b = (b * 17).view(4, 1, 1).expand(4, 8, k // 2).contiguous()
    scales = a.new_ones((4, 8, 1))
    plan = torch.empty((tiles, 3), device="xpu", dtype=torch.int64)
    first = a.new_empty((m, 8))
    second = torch.empty_like(first)
    rows = torch.tensor([m - 1, 0, 0, 1], device="xpu", dtype=torch.int32)

    def run():
        first.fill_(-1)
        second.fill_(-1)
        torch.ops._xpu_C.cutlass_grouped_gemm_interface(
            a, None, b, scales, None, first, rows, 8, k, 4, expert_plan=plan)
        torch.ops._xpu_C.cutlass_grouped_gemm_w2_interface(
            a, None, b, scales, None, second, rows, 8, k, 4,
            expert_plan=plan, expert_plan_ready=True)

    run()
    expected = [[k] * 8] * (m - 1) + [[4 * k] * 8]
    assert first.cpu().tolist() == second.cpu().tolist() == expected

    # Reusing the allocation must invalidate tiles left over from the last run.
    rows.copy_(rows.new_tensor([0, 0, 1, 0]))
    run()
    expected = [[3 * k] * 8] + [[-1] * 8] * (m - 1)
    assert first.cpu().tolist() == second.cpu().tolist() == expected
    assert plan[1:, 0].cpu().tolist() == [-1] * (tiles - 1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n,k,group_size", [
    (8, 160, 32),
    (24, 256, 64),
    (40, 256, 32),
    (56, 256, 128),
    (48, 96, 32),
    (1408, 2816, 32),
    (2816, 704, 32),
    (128, 256, 64),
    (128, 512, 128),
    (128, 512, 256),
])
@pytest.mark.parametrize("fp8", [False, True])
def test_int4_xe3_tiles(dtype, n, k, group_size, fp8):
    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    torch.manual_seed(42)
    # Include full and partial DPAS tiles, an empty expert and unused EP rows.
    counts = {
        8: [0, 0, 1, 0],
        24: [1, 0, 5, 2],
        40: [1, 0, 8, 9],
        56: [0, 1, 8, 1],
    }.get(n, [1, 0, 18, 35])
    rows = torch.tensor(counts, dtype=torch.int32, device="xpu")
    m = sum(counts)
    capacity = m if m == 1 else m + 2
    a = torch.randn(capacity, k, dtype=dtype)
    q = torch.randint(-8, 8, (4, n, k), dtype=torch.int8)
    packed = (q[..., ::2] & 15) | (q[..., 1::2] << 4)
    scales = torch.rand(4, n, k // group_size, dtype=dtype)
    bias = torch.randn(4, n, dtype=dtype)
    out = torch.full((capacity, n), -1, dtype=dtype, device="xpu")
    x, sx = a.xpu(), None
    if fp8:
        from vllm_xpu_kernels.fused_moe_interface import (
            _quant_int4_fp8_activation)
        x, sx = _quant_int4_fp8_activation(x)
        a = x.cpu().float() * sx.cpu().repeat_interleave(32, -1)
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(
        x, sx, packed.xpu(), scales.xpu(), bias.xpu(), out, rows,
        n, k, 4)
    weights = q.float() * scales.float().repeat_interleave(group_size, -1)
    ref = torch.cat([
        x.float() @ weights[e].T + bias[e].float()
        for e, x in enumerate(a[:m].split(counts))
    ])
    actual = out.cpu().float()
    torch.testing.assert_close(actual[:m], ref, rtol=0.005, atol=0.002)
    assert (actual[m:] == -1).all()


def test_int4_fp8_empty():
    from vllm_xpu_kernels.fused_moe_interface import _quant_int4_fp8_activation

    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    out = torch.empty(0, 32, dtype=torch.bfloat16, device="xpu")
    x, sx = _quant_int4_fp8_activation(out)
    assert x.shape == out.shape and sx.shape == (0, 1)
    b = torch.empty(1, 32, 16, dtype=torch.int8, device="xpu")
    rows = torch.zeros(1, dtype=torch.int32, device="xpu")
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(
        x, sx, b, out.new_ones((1, 32, 1)), None, out, rows, 32, 32, 1)


@pytest.mark.parametrize("invalid", ["missing", "dtype", "shape"])
def test_int4_fp8_rejects_invalid_input(invalid):
    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    m = 3
    a = torch.empty(m, 32, dtype=torch.float8_e4m3fn, device="xpu")
    s = torch.ones(m, 1, dtype=torch.float32, device="xpu")
    if invalid == "missing":
        s = None
    elif invalid == "dtype":
        s = s.bfloat16()
    elif invalid == "shape":
        s = s.T
    b = torch.zeros(1, 16, 16, dtype=torch.int8, device="xpu")
    out = torch.empty(m, 16, dtype=torch.bfloat16, device="xpu")
    rows = torch.tensor([m], dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError, match="INT4"):
        torch.ops._xpu_C.cutlass_grouped_gemm_interface(
            a, s, b, out.new_ones((1, 16, 1)), None, out, rows, 16, 32, 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
@pytest.mark.parametrize("m", [1, 7, 26])
def test_int4_fp8_prepack_matches_original(dtype, group_size, m):
    from vllm_xpu_kernels.fused_moe_interface import (
        _prepack_int4_fp8, _quant_int4_fp8_activation, implement_zp)

    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    torch.manual_seed(92)
    e, n, k = 4, 48, 512
    checkpoint = torch.randint(256, (e, n, k // 2), dtype=torch.uint8,
                               device="xpu")
    scales = torch.rand(e, n, k // group_size, dtype=dtype, device="xpu")
    bias = torch.randn(e, n, dtype=dtype, device="xpu")
    a, sx = _quant_int4_fp8_activation(
        torch.randn(m, k, dtype=dtype, device="xpu"))
    counts = torch.tensor([m // 3, 0, m - m // 3, 0], dtype=torch.int32,
                          device="xpu")
    original = implement_zp(checkpoint).view(torch.int8)
    packed, sw = _prepack_int4_fp8(checkpoint, scales)

    def run(b, s, prepacked):
        out = torch.empty(m, n, device="xpu", dtype=dtype)
        torch.ops._xpu_C.cutlass_grouped_gemm_interface(
            a, sx, b, s, bias, out, counts, n, k, e, b_prepacked=prepacked)
        return out

    assert torch.equal(run(original, scales, False), run(packed, sw, True))


def test_int4_fp8_all_packed_bytes():
    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    # Identity input exposes each decoded nibble, including both signs and
    # all adjacent pairs, without rounding from scales or summation.
    b = torch.arange(-128, 128, dtype=torch.int8).reshape(1, 16, 16)
    lo = (b << 4) >> 4
    hi = b >> 4
    expected = torch.stack((lo, hi), dim=-1).reshape(16, 32).T
    a = torch.eye(32).to(torch.float8_e4m3fn).xpu()
    sx = torch.ones(32, 1, device="xpu")
    out = torch.empty(32, 16, device="xpu", dtype=torch.bfloat16)
    counts = torch.tensor([32], device="xpu", dtype=torch.int32)
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(
        a, sx, b.xpu(), out.new_ones((1, 16, 1)), None, out, counts, 16, 32, 1)
    assert torch.equal(out.cpu(), expected.bfloat16())


@pytest.mark.parametrize("fp8", [False, True])
def test_int4_ep_graph_replay(monkeypatch, fp8):
    """Reuse a captured plan while the number of local rows changes."""
    from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe

    if not torch.ops._xpu_C.is_xe3p_arch():
        pytest.skip("requires Xe3P")
    monkeypatch.setenv("VLLM_XPU_INT4_USE_FP8", "1" if fp8 else "0")
    torch.manual_seed(92)
    e, h, inter = 4, 256, 128

    def checkpoint(n, k):
        w = torch.randint(256, (e, n, k // 2), dtype=torch.uint8, device="xpu")
        s = torch.rand(e, n, k // 32, dtype=torch.bfloat16, device="xpu")
        return w, s / 32

    w13, s13 = checkpoint(2 * inter, h)
    w2, s2 = checkpoint(h, inter)
    expert_map = torch.tensor([0, -1, 1, -1, 2, -1, 3, -1],
                              dtype=torch.int32, device="xpu")
    moe = XpuFusedMoe(w13, s13, None, w2, s2, None, 2, "silu", e,
                      ep_size=2, expert_map=expert_map)
    moe.prepack_weights()
    local = XpuFusedMoe(w13, s13, None, w2, s2, None, 2, "silu", e)
    x = torch.randn(17, h, dtype=torch.bfloat16, device="xpu")
    weights = torch.tensor([[0.75, 0.25]] * len(x), device="xpu")
    ids = torch.tensor([[0, 2]] * len(x), dtype=torch.int32, device="xpu")
    out = torch.empty_like(x)
    ref = torch.empty_like(x)
    moe.apply(out, x, weights, ids)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        moe.apply(out, x, weights, ids)

    for pair in ([2, 5], [1, 3], [6, 0]):
        ids.copy_(torch.tensor([pair] * len(x), device="xpu"))
        graph.replay()
        # Simulate non-local routes by zeroing their gather weights.
        mapped = expert_map[ids.long()]
        local.apply(ref, x, weights * (mapped >= 0), mapped.clamp_min(0))
        torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)
        if pair == [1, 3]:
            assert torch.count_nonzero(out) == 0
