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
    with pytest.raises(RuntimeError, match="W4A16 expected contiguous"):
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
    with pytest.raises(RuntimeError, match="W4A16 requires weight scales"):
        torch.ops._xpu_C.cutlass_grouped_gemm_interface(
            a, a_scale, b, scales, None, torch.empty_like(a), counts, 32, 32,
            1, b_prepacked=invalid == "prepacked")
