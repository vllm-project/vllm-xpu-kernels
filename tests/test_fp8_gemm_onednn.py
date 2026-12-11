# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
import sys

import pytest
import torch

from tests.ops.fp8_quant_op import (fp8_block_dequant_2d, fp8_block_quant_2d,
                                    per_token_group_dequant_fp8,
                                    per_token_group_quant_fp8,
                                    scaled_fp8_quant)
from tests.ops.mx_utils import from_blocked_format, to_mxfp
from tests.register_ops import (fp8_bmm, fp8_gemm, fp8_gemm_out,
                                fp8_gemm_w8a16, onednn_available)

pytestmark = pytest.mark.skipif(
    not onednn_available(),
    reason="oneDNN kernels are not built "
    "(rebuild with VLLM_XPU_ENABLE_ONEDNN=ON)")

BATCHES = [1, 2, 8]
OUT_DTYPES = [torch.float16, torch.bfloat16]
MNK_FACTORS = [
    (1, 32, 1024),
    (1, 32, 2048),
    (1, 32, 5120),
    (8, 512, 2048),
    (512, 1024, 2048),
    (1024, 2048, 2048),
]
# MXFP8 with K == 32 (a single MX block): e8m0 scales [M, 1] and [1, N].
MX_SINGLE_K_BLOCK_FACTORS = [
    (1, 64, 32),
    (32, 64, 32),
]

MINI_MNK_FACTORS = [
    (1, 4, 8),
    (2, 4, 8),
    (4, 32, 16),
]

GROUP_SIZE = [128, 256]
# K == 256 with group_size 256 is a single K block: activation scale [M, 1],
# weight scale [1, N / 256].
MNK_BLOCK_FACTORS = [
    (1, 256, 1024),
    (4, 256, 1024),
    (8, 256, 1024),
    (8, 512, 1024),
    (4, 2560, 256),
    (2048, 2560, 256),
]

MINI_MNK_BLOCK_FACTORS = [
    (1, 256, 256),
    (1, 512, 256),
]

MNK_W8A16_BLOCK_FACTORS = [
    # (1, 256, 256),
    (4, 256, 512),
    # (2, 256, 1024),
    # (4, 256, 512),
    (4, 2560, 256),
    (2048, 2560, 256),
]

# (block_k, block_n). At K=256, N=2560 the two non-square shapes give scales
# [1, 20] and [2, 10]: same numel, different groups.
W8A16_BLOCK_SHAPES = [(128, 128), (256, 256), (256, 128), (128, 256)]

MINI_MX_MNK_FACTORS = [
    (1, 32, 32),
    (1, 64, 32),
    (32, 32, 32),
    (32, 64, 32),
]

# override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "test_fp8_gemm_w8a16": {
        "batch": [1],
        "mnk_factors": MINI_MNK_FACTORS[:1],
    },
    "test_fp8_bmm_batched_weight_per_block": {
        "batch": [1],
        "mnk_factors": MINI_MNK_FACTORS,
    },
    "test_fp8_gemm_per_tensor": {
        "mnk_factors": MINI_MNK_FACTORS,
    },
    "test_fp8_gemm_per_channel": {
        "mnk_factors": MINI_MNK_FACTORS,
    },
    "test_fp8_gemm_w8a16_per_channel": {
        "mnk_factors": MINI_MNK_FACTORS[:1],
    },
    "test_mxfp8_gemm": {
        "mnk_factors": MINI_MX_MNK_FACTORS,
    },
    "test_fp8_gemm_per_block": {
        "mnk_factors": MINI_MNK_BLOCK_FACTORS,
    },
    "test_fp8_gemm_w8a16_block": {
        "mnk_factors": MINI_MNK_BLOCK_FACTORS,
    },
}


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
@pytest.mark.parametrize("trans_wei", [True, False])
@pytest.mark.parametrize("is_mbk", [True, False])
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("mnk_factors", MNK_FACTORS)
def test_fp8_gemm_w8a16(fp8_dtype, out_dtype, trans_wei, is_mbk, batch,
                        mnk_factors):
    seed = 1234
    torch.manual_seed(seed)

    m, n, k = mnk_factors

    input = torch.randn(
        [batch, m, k], dtype=out_dtype, device=torch.device("xpu")) / 10.0
    if trans_wei:
        weight = torch.ones([n, k], dtype=out_dtype).xpu()
    else:
        weight = torch.ones([k, n], dtype=out_dtype).xpu()
    scale_wei = torch.tensor(4.0).xpu()

    weight_fp8, _ = scaled_fp8_quant(weight,
                                     scale_wei,
                                     fp8_dtype=fp8_dtype,
                                     group_shape=(-1, 1))
    weight_fp8_hp = weight_fp8.to(out_dtype) * scale_wei.to(out_dtype)

    # reference fp16 gemm
    if trans_wei:
        output_ref = torch.matmul(input, weight_fp8_hp.t())
    else:
        output_ref = torch.matmul(input, weight_fp8_hp)

    # onednn fp8 gemm
    if is_mbk:
        input = input.transpose(0, 1)
    output_fp8 = fp8_gemm_w8a16(
        input,
        weight_fp8.transpose(0, 1) if trans_wei else weight_fp8,
        scale_wei,
        torch.Tensor(),
    )
    output_fp8 = output_fp8.transpose(0, 1) if is_mbk else output_fp8

    torch.testing.assert_close(output_fp8, output_ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
@pytest.mark.parametrize("is_nt", [True, False])
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("mnk_factors", MNK_FACTORS)
def test_fp8_gemm_per_tensor(fp8_dtype, out_dtype, is_nt, batch, mnk_factors):
    seed = 1234
    torch.manual_seed(seed)

    m, n, k = mnk_factors

    input = torch.randn(
        [batch, m, k], dtype=out_dtype, device=torch.device("xpu")) / 10.0
    weight = torch.randn([n, k], dtype=out_dtype).xpu() / 10.0

    scale_src = torch.tensor(4.0).xpu()
    scale_wei = torch.tensor(4.0).xpu()

    input_fp8, _ = scaled_fp8_quant(input.reshape(-1, k),
                                    scale_src,
                                    fp8_dtype=fp8_dtype)
    weight_fp8, _ = scaled_fp8_quant(weight, scale_wei, fp8_dtype=fp8_dtype)

    input_fp8_hp = input_fp8.to(out_dtype) * scale_src.to(out_dtype)
    weight_fp8_hp = weight_fp8.to(out_dtype) * scale_wei.to(out_dtype)

    # reference fp16 gemm
    output_ref = torch.matmul(input_fp8_hp, weight_fp8_hp.t())

    weight_fp8 = weight_fp8.transpose(0, 1)
    if is_nt:
        weight_fp8 = weight_fp8.contiguous()

    output_fp8 = fp8_gemm(
        input_fp8,
        weight_fp8,
        out_dtype,
        scale_src,
        scale_wei,
        torch.Tensor(),
    )

    torch.testing.assert_close(output_fp8, output_ref, atol=6e-2, rtol=6e-2)


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
@pytest.mark.parametrize("is_nt", [True, False])
@pytest.mark.parametrize("batch", [1])
@pytest.mark.parametrize("mnk_factors", MINI_MNK_FACTORS)
def test_fp8_gemm_out_arg_per_tensor(fp8_dtype, out_dtype, is_nt, batch,
                                     mnk_factors):
    seed = 1234
    torch.manual_seed(seed)

    m, n, k = mnk_factors

    input = torch.randn(
        [batch, m, k], dtype=out_dtype, device=torch.device("xpu")) / 10.0
    weight = torch.randn([n, k], dtype=out_dtype).xpu() / 10.0

    scale_src = torch.tensor(4.0).xpu()
    scale_wei = torch.tensor(4.0).xpu()

    input_fp8, _ = scaled_fp8_quant(input.reshape(-1, k),
                                    scale_src,
                                    fp8_dtype=fp8_dtype)
    weight_fp8, _ = scaled_fp8_quant(weight, scale_wei, fp8_dtype=fp8_dtype)

    weight_fp8 = weight_fp8.transpose(0, 1)
    if is_nt:
        weight_fp8 = weight_fp8.contiguous()

    output = torch.empty((batch * m, n), dtype=out_dtype, device="xpu")
    returned = fp8_gemm_out(output, input_fp8, weight_fp8, out_dtype,
                            scale_src, scale_wei, torch.Tensor())

    output_ref = fp8_gemm(input_fp8, weight_fp8, out_dtype, scale_src,
                          scale_wei, torch.Tensor())
    assert returned.data_ptr() == output.data_ptr()
    torch.testing.assert_close(output, output_ref, atol=0, rtol=0)


def test_fp8_gemm_out_arg_validates_out():
    """`out` must match the expected result shape and dtype.

    oneDNN derives `n` from `out.sizes()`, so an unvalidated `out` would
    silently configure the matmul with the wrong problem size.
    """
    torch.manual_seed(1234)
    out_dtype = torch.float16
    m, n, k = 32, 64, 128

    input = torch.randn([m, k], dtype=out_dtype, device="xpu") / 10.0
    weight = torch.randn([n, k], dtype=out_dtype, device="xpu") / 10.0

    scale_src = torch.tensor(4.0).xpu()
    scale_wei = torch.tensor(4.0).xpu()

    input_fp8, _ = scaled_fp8_quant(input, scale_src)
    weight_fp8, _ = scaled_fp8_quant(weight, scale_wei)
    weight_fp8 = weight_fp8.transpose(0, 1)

    def run(out, dtype=out_dtype):
        fp8_gemm_out(out, input_fp8, weight_fp8, dtype, scale_src, scale_wei,
                     torch.Tensor())

    with pytest.raises(RuntimeError, match="shape"):
        run(torch.empty((m, n * 2), dtype=out_dtype, device="xpu"))

    with pytest.raises(RuntimeError, match="shape"):
        run(torch.empty((m, n, 1), dtype=out_dtype, device="xpu"))

    with pytest.raises(RuntimeError, match="dtype"):
        run(torch.empty((m, n), dtype=torch.bfloat16, device="xpu"))

    with pytest.raises(RuntimeError, match="device"):
        run(torch.empty((m, n), dtype=out_dtype, device="cpu"))


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
@pytest.mark.parametrize("is_nt", [True, False])
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("mnk_factors", MNK_FACTORS)
def test_fp8_gemm_per_channel(fp8_dtype, out_dtype, is_nt, batch, mnk_factors):
    seed = 1234
    torch.manual_seed(seed)

    m, n, k = mnk_factors

    input = torch.randn(
        [batch, m, k], dtype=out_dtype, device=torch.device("xpu")) / 10.0
    weight = torch.randn([n, k], dtype=out_dtype).xpu() / 10.0

    input_fp8, scale_src_fp8 = scaled_fp8_quant(input.reshape(-1, k),
                                                use_per_token_if_dynamic=True,
                                                fp8_dtype=fp8_dtype)
    weight_fp8, scale_wei_fp8 = scaled_fp8_quant(weight,
                                                 use_per_token_if_dynamic=True,
                                                 fp8_dtype=fp8_dtype)

    # reference fp16 gemm
    input_fp8_hp = input_fp8.to(out_dtype) * scale_src_fp8.to(out_dtype)
    weight_fp8_hp = weight_fp8.to(out_dtype) * scale_wei_fp8.to(out_dtype)
    output_ref = torch.matmul(input_fp8_hp, weight_fp8_hp.t())

    weight_fp8 = weight_fp8.transpose(0, 1)
    if is_nt:
        weight_fp8 = weight_fp8.contiguous()

    output_fp8 = fp8_gemm(
        input_fp8,
        weight_fp8,
        out_dtype,
        scale_src_fp8,
        scale_wei_fp8,
        torch.Tensor(),
    )

    torch.testing.assert_close(output_fp8, output_ref, atol=6e-2, rtol=6e-2)


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
@pytest.mark.parametrize("is_nt", [True, False])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("group_size", [32, 128])
@pytest.mark.parametrize("mnk_factors", [(32, 128, 256), (16, 128, 256)])
def test_fp8_bmm_batched_weight_per_block(fp8_dtype, out_dtype, is_nt, batch,
                                          group_size, mnk_factors):
    seed = 1234
    torch.manual_seed(seed)

    m, n, k = mnk_factors
    assert n % group_size == 0 and k % group_size == 0

    input = torch.randn([batch, m, k], dtype=out_dtype,
                        device=torch.device("xpu")) / 10.0
    weight = torch.randn([batch, n, k], dtype=out_dtype).xpu() / 10.0

    input_fp8, scale_src_fp8 = per_token_group_quant_fp8(input.reshape(-1, k),
                                                         group_size,
                                                         dtype=fp8_dtype)
    input_fp8 = input_fp8.reshape(batch, m, k)
    scale_src_fp8 = scale_src_fp8.reshape(batch, m, -1)
    input_fp8_hp = per_token_group_dequant_fp8(
        input_fp8.reshape(-1, k),
        scale_src_fp8.reshape(batch * m, -1),
        group_size,
        out_dtype).reshape(batch, m, k)

    weight_fp8_list = []
    weight_scales_kn_list = []
    weight_deq_list = []
    for b in range(batch):
        weight_fp8_b, weight_scales_nk_b = fp8_block_quant_2d(
            weight[b],
            group_size,
            group_size,
            fp8_dtype=fp8_dtype)
        weight_fp8_list.append(weight_fp8_b)
        weight_scales_kn_list.append(
            weight_scales_nk_b.transpose(0, 1).contiguous())
        weight_deq_list.append(
            fp8_block_dequant_2d(
                weight_fp8_b,
                weight_scales_nk_b,
                group_size,
                group_size,
                out_dtype))

    weight_fp8 = torch.stack(weight_fp8_list, dim=0)
    scale_wei_fp8 = torch.stack(weight_scales_kn_list, dim=0)
    weight_fp8_hp = torch.stack(weight_deq_list, dim=0)

    output_ref = torch.matmul(input_fp8_hp, weight_fp8_hp.transpose(-1, -2))

    weight_fp8 = weight_fp8.transpose(1, 2)
    if is_nt:
        weight_fp8 = weight_fp8.contiguous()

    output_fp8 = fp8_bmm(
        input_fp8,
        weight_fp8,
        out_dtype,
        scale_src_fp8,
        scale_wei_fp8,
        torch.Tensor(),
    )

    torch.testing.assert_close(output_fp8, output_ref, atol=6e-2, rtol=6e-2)


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
@pytest.mark.parametrize("is_nt", [True, False])
@pytest.mark.parametrize("is_mbk", [True, False])
@pytest.mark.parametrize("scale_layout", ["flat_1d", "row_2d"])
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("mnk_factors", MNK_FACTORS)
def test_fp8_gemm_w8a16_per_channel(fp8_dtype, out_dtype, is_nt, is_mbk,
                                    scale_layout, batch, mnk_factors):
    seed = 1234
    torch.manual_seed(seed)

    m, n, k = mnk_factors

    input = torch.randn(
        [batch, m, k], dtype=out_dtype, device=torch.device("xpu")) / 10.0
    weight = torch.randn([n, k], dtype=out_dtype).xpu() / 10.0

    weight_fp8, scale_wei_fp8 = scaled_fp8_quant(weight,
                                                 use_per_token_if_dynamic=True,
                                                 fp8_dtype=fp8_dtype)
    if scale_layout == "flat_1d":
        scale_wei = scale_wei_fp8.flatten()
    else:
        scale_wei = scale_wei_fp8.t().contiguous()

    # reference: dequantize weight then fp16/bf16 matmul
    weight_dequant = weight_fp8.to(out_dtype) * scale_wei_fp8.to(out_dtype)
    output_ref = torch.matmul(input, weight_dequant.t())

    weight_fp8_t = weight_fp8.transpose(0, 1)
    if is_nt:
        weight_fp8_t = weight_fp8_t.contiguous()

    if is_mbk:
        input = input.transpose(0, 1)
    output_fp8 = fp8_gemm_w8a16(
        input,
        weight_fp8_t,
        scale_wei,
        torch.Tensor(),
    )
    output_fp8 = output_fp8.transpose(0, 1) if is_mbk else output_fp8

    torch.testing.assert_close(
        output_fp8,
        output_ref,
        atol=5e-2,
        rtol=5e-2,
        msg=f"scale_layout={scale_layout}",
    )


def _convert_to_mxfp8_with_hp_ref(t):
    # Convert a tensor to mxfp8, returning:
    #   t_hp : reconstructed bf16 version of t_lp
    #   t_lp : fp8_e4m3 tensor
    #   t_scale: fp8_e8m0 block-wise scaling factors (non-swizzled)
    t_scale, t_lp = to_mxfp(t, format="mxfp8")
    t_hp = from_blocked_format(t_lp, t_scale, blocksize=32)

    return t_hp, t_lp, t_scale


@pytest.mark.parametrize("mnk_factors",
                         MNK_FACTORS + MX_SINGLE_K_BLOCK_FACTORS)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
def test_mxfp8_gemm(mnk_factors, out_dtype):
    m, n, k = mnk_factors
    inputs = torch.randn((m, k), dtype=out_dtype).xpu() / 10.0
    weights = torch.randn((n, k), dtype=out_dtype).xpu() / 10.0

    # Reference: to_mxfp operates on float32 or bfloat16.
    if out_dtype == torch.half:
        inputs = inputs.to(torch.float32)
        weights = weights.to(torch.float32)

    inputs_hp, inputs_lp, inputs_scale = _convert_to_mxfp8_with_hp_ref(inputs)
    weights_hp, weights_lp, weights_scale = _convert_to_mxfp8_with_hp_ref(
        weights)

    output = fp8_gemm(
        inputs_lp,
        weights_lp.transpose(0, 1),
        out_dtype,
        inputs_scale,
        weights_scale.t().contiguous(),
        torch.Tensor(),
    )

    output_ref = torch.matmul(inputs_hp.to(out_dtype),
                              weights_hp.to(out_dtype).t())
    torch.testing.assert_close(output, output_ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_nt", [True, False])
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("group_size", GROUP_SIZE)
@pytest.mark.parametrize("use_ue8m0", [False, True])
@pytest.mark.parametrize("mnk_factors", MNK_BLOCK_FACTORS)
def test_fp8_gemm_per_block(fp8_dtype, dtype, is_nt, batch, group_size,
                            use_ue8m0, mnk_factors):
    seed = 1234
    torch.manual_seed(seed)

    m, n, k = mnk_factors

    input = torch.randn(
        [batch * m, k], dtype=dtype, device=torch.device("xpu")) / 10.0
    weight = torch.randn([n, k], dtype=dtype).xpu() / 10.0

    input_fp8, scale_src_fp8 = per_token_group_quant_fp8(input.reshape(-1, k),
                                                         group_size,
                                                         dtype=fp8_dtype,
                                                         use_ue8m0=use_ue8m0)
    weight_fp8, scale_wei_fp8 = fp8_block_quant_2d(weight,
                                                   group_size,
                                                   group_size,
                                                   use_ue8m0=use_ue8m0)

    # reference: dequantize FP8 data, then multiply
    input_deq = per_token_group_dequant_fp8(input_fp8, scale_src_fp8,
                                            group_size, dtype)
    weight_deq = fp8_block_dequant_2d(weight_fp8, scale_wei_fp8, group_size,
                                      group_size, dtype)
    output_ref = torch.matmul(input_deq, weight_deq.t())

    weight_fp8 = weight_fp8.transpose(0, 1)
    if is_nt:
        weight_fp8 = weight_fp8.contiguous()

    output_fp8 = fp8_gemm(
        input_fp8,
        weight_fp8,
        dtype,
        scale_src_fp8,
        scale_wei_fp8.t().contiguous(),
        torch.Tensor(),
    )

    torch.testing.assert_close(output_fp8, output_ref, atol=6e-2, rtol=6e-2)


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_nt", [True, False])
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("block_shape", W8A16_BLOCK_SHAPES)
@pytest.mark.parametrize("mnk_factors", MNK_W8A16_BLOCK_FACTORS)
def test_fp8_gemm_w8a16_block(fp8_dtype, dtype, is_nt, batch, block_shape,
                              mnk_factors):
    """Test fp8 w8a16 block quantization GEMM.

    The weight is fp8 with per-block scale of shape [k/block_k, n/block_n].
    The activation is fp16/bf16 (not quantized).
    """
    seed = 1234
    torch.manual_seed(seed)

    m, n, k = mnk_factors
    block_k, block_n = block_shape

    # fp16/bf16 activation (not quantized)
    input = torch.randn(
        [batch * m, k], dtype=dtype, device=torch.device("xpu")) / 10.0
    # fp16/bf16 weight (to be quantized to fp8 with block scale)
    weight = torch.randn([n, k], dtype=dtype).xpu() / 10.0

    # Block quantize weight: [n, k] -> fp8 [n, k], scale [n/bn, k/bk]
    weight_fp8, scale_wei_fp8 = fp8_block_quant_2d(weight,
                                                   block_n,
                                                   block_k,
                                                   fp8_dtype=fp8_dtype)

    # Reference: dequantize FP8 weight, then multiply with fp16/bf16 input
    weight_deq = fp8_block_dequant_2d(weight_fp8, scale_wei_fp8, block_n,
                                      block_k, dtype)
    output_ref = torch.matmul(input, weight_deq.t())

    # Transpose weight for gemm: [n, k] -> [k, n]
    weight_fp8 = weight_fp8.transpose(0, 1)
    if is_nt:
        weight_fp8 = weight_fp8.contiguous()

    output_fp8 = fp8_gemm_w8a16(
        input,
        weight_fp8,
        scale_wei_fp8.t().contiguous(),
        torch.Tensor(),
    )

    # bf16 has lower mantissa precision (7-bit vs 10-bit for f16), which causes
    # larger accumulated error in the bf16+fp8 block matmul kernel.
    torch.testing.assert_close(output_fp8, output_ref, atol=6e-2, rtol=6e-2)


def test_fp8_gemm_w8a16_deterministic():
    """Verify oneDNN matmul honors torch.use_deterministic_algorithms()."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.manual_seed(1234)
        m, n, k = 256, 2560, 2560
        block_k, block_n = 128, 128
        x = torch.randn([m, k], dtype=torch.bfloat16, device="xpu") / 10.0
        w = torch.randn([n, k], dtype=torch.bfloat16, device="xpu") / 10.0
        w_fp8, scale_w = fp8_block_quant_2d(
            w, block_n, block_k, fp8_dtype=torch.float8_e4m3fn)
        w_fp8 = w_fp8.transpose(0, 1)
        scale_w = scale_w.t().contiguous()

        torch.use_deterministic_algorithms(True)
        ref = fp8_gemm_w8a16(x, w_fp8, scale_w, torch.Tensor())
        for _ in range(20):
            out = fp8_gemm_w8a16(x, w_fp8, scale_w, torch.Tensor())
            assert torch.equal(out, ref)
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)

    # Verify primitive cache separates deterministic=False/True and sets
    # attr-deterministic:1 in oneDNN when enabled.
    code = """
import torch
from tests.register_ops import fp8_gemm_w8a16

torch.manual_seed(0)
x = torch.randn(64, 256, dtype=torch.bfloat16, device="xpu")
w = torch.randn(256, 256, dtype=torch.bfloat16, device="xpu").to(
    torch.float8_e4m3fn).t()
s = torch.ones(2, 2, dtype=torch.float32, device="xpu")

for det in (False, True):
    torch.use_deterministic_algorithms(det)
    print(f"DET_MARKER={det}", flush=True)
    _ = fp8_gemm_w8a16(x, w, s, torch.Tensor())
    torch.xpu.synchronize()
"""
    env = os.environ.copy()
    env["ONEDNN_VERBOSE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    combined = proc.stdout + proc.stderr
    exec_lines = [
        line for line in combined.splitlines()
        if "onednn_verbose" in line and ",primitive,exec," in line
        and ",matmul," in line
    ]
    assert len(exec_lines) >= 2, f"Unexpected verbose output:\n{combined}"
    assert "attr-deterministic:1" not in exec_lines[0], exec_lines[0]
    assert "attr-deterministic:1" in exec_lines[-1], exec_lines[-1]
