"""Fixed-capacity BF16/FP16 MoE on the Xe3 grouped GEMM backend."""

import torch
import triton
import triton.language as tl
import vllm_xpu_kernels._xpu_C  # noqa: F401
from vllm_xpu_kernels.fused_moe_interface import (
    prepack_xe3_grouped_gemm_weight, xe3_grouped_gemm_b_prepack_group,
)


def _recipe(dtype):
    return {torch.float16: "fp16", torch.bfloat16: "bf16"}[dtype]


def prepare_batched_moe_weight(weight_kn):
    return prepack_xe3_grouped_gemm_weight(weight_kn.contiguous(),
                                           _recipe(weight_kn.dtype))


@triton.jit
def _batched_pointwise(src, dst, bias, counts, capacity: tl.constexpr,
                       width: tl.constexpr, gated: tl.constexpr,
                       has_bias: tl.constexpr, stripes: tl.constexpr):
    expert = tl.program_id(0)
    col = tl.program_id(2) * 128 + tl.arange(0, 128)
    count = tl.minimum(tl.load(counts + expert), capacity)
    stride: tl.constexpr = width * (2 if gated else 1)
    for block in range(tl.program_id(1), tl.cdiv(count, 4), stripes):
        row = block * 4 + tl.arange(0, 4)
        mask = (row[:, None] < count) & (col[None, :] < width)
        slot = expert.to(tl.int64) * capacity + row
        offsets = slot[:, None] * stride + col[None, :]
        value = tl.load(src + offsets, mask, 0).to(tl.float32)
        if has_bias:
            value += tl.load(bias + expert * stride + col, col < width, 0)[None, :]
            value = value.to(src.dtype.element_ty).to(tl.float32)
        if gated:
            up = tl.load(src + offsets + width, mask, 0).to(tl.float32)
            if has_bias:
                up += tl.load(bias + expert * stride + width + col, col < width, 0)[None, :]
                up = up.to(src.dtype.element_ty).to(tl.float32)
            value = (value * tl.sigmoid(value)).to(src.dtype.element_ty).to(tl.float32) * up
        tl.store(dst + slot[:, None] * width + col[None, :], value, mask)


def _pointwise(src, dst, bias, counts, gated):
    experts, capacity, width = dst.shape
    stripes = min(4, triton.cdiv(capacity, 4))
    _batched_pointwise[(experts, stripes, triton.cdiv(width, 128))](
        src, dst, src if bias is None else bias, counts, capacity, width,
        gated, bias is not None, stripes)


def batched_moe(output, inputs, up_kn, down_kn, counts, up_bias=None,
                down_bias=None):
    """Use prepared [experts, padded K, N] weights; preserve invalid rows."""
    experts, capacity, hidden = inputs.shape
    if not capacity or not experts:
        return
    if inputs.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("unsupported Xe3 batched MoE dtype")
    group = xe3_grouped_gemm_b_prepack_group(_recipe(inputs.dtype))
    align = max(1, 16 * group)

    def padded(size):
        return (size + align - 1) // align * align

    if (output.dtype != inputs.dtype or up_kn.dtype != inputs.dtype
            or down_kn.dtype != inputs.dtype or counts.dtype != torch.int32
            or counts.shape != (experts,) or not up_kn.is_contiguous()
            or not down_kn.is_contiguous() or up_kn.shape[:2] != (experts, padded(hidden))
            or up_kn.shape[2] % 2 or padded(up_kn.shape[2] // 2) != down_kn.shape[1]
            or down_kn.shape[0] != experts
            or output.shape != (experts, capacity, down_kn.shape[2])):
        raise ValueError("incompatible Xe3 batched MoE tensors")
    if (inputs.is_contiguous() and output.is_contiguous() and counts.is_contiguous()
            and all(bias is None or (bias.is_contiguous() and bias.shape == (experts, width))
                    for bias, width in ((up_bias, up_kn.shape[2]), (down_bias, down_kn.shape[2])))):
        project = torch.ops._xpu_C.cri_batched_w16
        mid = inputs.new_empty((experts, capacity, up_kn.shape[2] // 2))
        up = inputs.new_empty((experts, capacity, up_kn.shape[2]))
        project(inputs, up_kn, counts, up)
        _pointwise(up, mid, up_bias, counts, True)
        project(mid, down_kn, counts, output)
        if down_bias is not None:
            _pointwise(output, output, down_bias, counts, False)
        return
    ends = counts.cumsum(0)
    starts = ends - counts
    rows = torch.arange(experts * capacity, device=inputs.device)
    owner = torch.searchsorted(ends, rows, right=True).clamp_max_(experts - 1)
    gather = (owner * capacity + rows - starts[owner]).clamp_(0, rows.numel() - 1)
    packed = inputs.reshape(-1, hidden).index_select(0, gather)

    def project(activations, weight, op):
        width = weight.shape[2]
        result = activations.new_empty((rows.numel(), width))
        op(activations, None, weight, None, None, result, counts,
           width, activations.shape[1], experts, b_prepacked=group > 0)
        return result

    ops = torch.ops._xpu_C
    up = project(packed, up_kn, ops.cutlass_grouped_gemm_interface)
    if up_bias is not None:
        up = up + up_bias[owner]
    gate, value = up.chunk(2, dim=-1)
    mid = torch.nn.functional.silu(gate) * value
    down = project(mid, down_kn, ops.cutlass_grouped_gemm_w2_interface)
    if down_bias is not None:
        down = down + down_bias[owner]
    slots = torch.arange(capacity, device=inputs.device)
    packed_rows = (starts[:, None] + slots).clamp_max_(rows.numel() - 1)
    valid = slots < counts[:, None]
    torch.where(valid.unsqueeze(-1), down[packed_rows], output, out=output)