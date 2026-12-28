# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from typing import Optional
import vllm_xpu_kernels._C  # noqa: F401
import vllm_xpu_kernels._moe_C  # noqa: F401
import vllm_xpu_kernels._xpu_C  # noqa: F401


# layer norm ops
def rms_norm(out: torch.Tensor, input: torch.Tensor,
             weight: Optional[torch.Tensor], epsilon: float) -> None:
    # TODO: Remove this contiguous call when the kernel is updated to support
    # non-contiguous input
    input_contiguous = input.contiguous()
    torch.ops._C.rms_norm(out, input_contiguous, weight, epsilon)


def fused_add_rms_norm(input: torch.Tensor, residual: torch.Tensor,
                       weight: Optional[torch.Tensor],
                       epsilon: float) -> None:
    torch.ops._C.fused_add_rms_norm(input, residual, weight, epsilon)


def fused_input_norm(out: torch.Tensor, input: torch.Tensor,
                     weight: torch.Tensor, bias: torch.Tensor) -> None:
    torch.ops._xpu_C.fused_input_norm(out, input, weight, bias)


def gemma_rms_norm(out: torch.Tensor, input: torch.Tensor,
                   weight: torch.Tensor, epsilon: float) -> None:
    torch.ops._C.gemma_rms_norm(out, input, weight, epsilon)


def fused_add_gemma_rms_norm(input: torch.Tensor, residual: torch.Tensor,
                             weight: torch.Tensor, epsilon: float) -> None:
    torch.ops._C.fused_add_gemma_rms_norm(input, residual, weight, epsilon)


def layer_norm(out: torch.Tensor, input: torch.Tensor,
               weight: Optional[torch.Tensor], bias: Optional[torch.Tensor],
               epsilon: float) -> None:
    # Mirrors rms_norm's own .contiguous() call above; the kernel already
    # handles this internally, kept here for parity.
    input_contiguous = input.contiguous()
    torch.ops._C.layer_norm(out, input_contiguous, weight, bias, epsilon)


def fused_add_layer_norm(input: torch.Tensor, residual: torch.Tensor,
                         weight: Optional[torch.Tensor],
                         bias: Optional[torch.Tensor],
                         epsilon: float) -> None:
    torch.ops._C.fused_add_layer_norm(input, residual, weight, bias, epsilon)


def nemotron_layer_norm(out: torch.Tensor, input: torch.Tensor,
                        weight: torch.Tensor,
                        bias: Optional[torch.Tensor], epsilon: float) -> None:
    input_contiguous = input.contiguous()
    torch.ops._C.nemotron_layer_norm(out, input_contiguous, weight, bias,
                                     epsilon)


def fused_add_nemotron_layer_norm(input: torch.Tensor, residual: torch.Tensor,
                                  weight: torch.Tensor,
                                  bias: Optional[torch.Tensor],
                                  epsilon: float) -> None:
    torch.ops._C.fused_add_nemotron_layer_norm(input, residual, weight, bias,
                                               epsilon)


def silu_and_mul(out: torch.Tensor, input: torch.Tensor) -> None:
    torch.ops._C.silu_and_mul(out, input)


def silu_and_mul_quant(
        out: torch.Tensor,
        input: torch.Tensor,
        scale: torch.Tensor,
        num_valid_tokens: Optional[torch.Tensor] = None) -> None:
    if num_valid_tokens is None:
        torch.ops._C.silu_and_mul_quant(out, input, scale)
    else:
        torch.ops._C.masked_silu_and_mul_quant(out, input, scale,
                                               num_valid_tokens)


def silu_and_mul_per_block_quant(
    input: torch.Tensor,
    group_size: int,
    quant_dtype: torch.dtype,
    scale_ub: Optional[torch.Tensor] = None,
    is_scale_transposed: bool = False,
    num_valid_tokens: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SiLU+Mul + per-group dynamic quantization.

    Args:
        input: [num_tokens, hidden_size * 2]  (gate || up layout)
        group_size: column group size (64 or 128)
        quant_dtype: output dtype (float8_e4m3fn, float8_e5m2, or int8)
        scale_ub: optional scale upper-bound for FP8 output
        is_scale_transposed: if True, scales are stored as
            [num_groups, num_tokens] (column-major) rather than row-major
        num_valid_tokens: optional one-element int32 tensor; when set, the
            masked op writes only the first num_valid_tokens rows. The outputs
            then start out filled with 7 (out bytes) and -1.0 (scales) so
            tests can check the remaining rows stay untouched.

    Returns:
        (out, scales): out [num_tokens, hidden_size] in quant_dtype,
                       scales [num_tokens, num_groups] (logical shape)
    """
    assert input.ndim == 2
    num_tokens = input.shape[0]
    hidden_size = input.shape[-1] // 2
    num_groups = hidden_size // group_size

    out = torch.empty((num_tokens, hidden_size),
                      device=input.device,
                      dtype=quant_dtype)
    if is_scale_transposed:
        scales = torch.empty((num_groups, num_tokens),
                             device=input.device,
                             dtype=torch.float32).t()
    else:
        scales = torch.empty((num_tokens, num_groups),
                             device=input.device,
                             dtype=torch.float32)
    if num_valid_tokens is not None:
        out.view(torch.uint8).fill_(7)
        scales.fill_(-1.0)
        torch.ops._C.masked_silu_and_mul_per_block_quant(
            out, input, scales, group_size, num_valid_tokens, scale_ub,
            is_scale_transposed)
        return out, scales

    torch.ops._C.silu_and_mul_per_block_quant(out, input, scales, group_size,
                                              scale_ub, is_scale_transposed)
    return out, scales


def gelu_fast(out: torch.Tensor, input: torch.Tensor) -> None:
    torch.ops._C.gelu_fast(out, input)


def gelu_new(out: torch.Tensor, input: torch.Tensor) -> None:
    torch.ops._C.gelu_new(out, input)


def gelu_quick(out: torch.Tensor, input: torch.Tensor) -> None:
    torch.ops._C.gelu_quick(out, input)


def mul_and_silu(out: torch.Tensor, input: torch.Tensor) -> None:
    torch.ops._C.mul_and_silu(out, input)


def gelu_and_mul(out: torch.Tensor, input: torch.Tensor) -> None:
    torch.ops._C.gelu_and_mul(out, input)


def gelu_tanh_and_mul(out: torch.Tensor, input: torch.Tensor) -> None:
    torch.ops._C.gelu_tanh_and_mul(out, input)


def situ_and_mul(
    out: torch.Tensor,
    input: torch.Tensor,
    beta: float = 1.0,
    linear_beta: float = -1.0,
) -> None:
    torch.ops._C.situ_and_mul(out, input, beta, linear_beta)


def fused_gelu_mxfp8_quant(
    input: torch.Tensor,
    quant_dtype: torch.dtype = torch.float8_e4m3fn,
    approximate: str = "none",
    is_scale_transposed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense GELU + 32-element-group MXFP8 quantization.

    input/out: [num_tokens, hidden_size]
    scales: logical [num_tokens, hidden_size // 32], float8_e8m0fnu
    """
    assert input.ndim == 2
    num_tokens, hidden_size = input.shape
    assert hidden_size % 32 == 0
    num_groups = hidden_size // 32

    out = torch.empty((num_tokens, hidden_size),
                      device=input.device,
                      dtype=quant_dtype)
    if is_scale_transposed:
        scales = torch.empty((num_groups, num_tokens),
                             device=input.device,
                             dtype=torch.float8_e8m0fnu).t()
    else:
        scales = torch.empty((num_tokens, num_groups),
                             device=input.device,
                             dtype=torch.float8_e8m0fnu)

    torch.ops._C.fused_gelu_mxfp8_quant(
        out, input, scales, 32, approximate, is_scale_transposed)
    return out, scales


def fatrelu_and_mul(out: torch.Tensor, input: torch.Tensor,
                    threshold: float) -> None:
    torch.ops._C.fatrelu_and_mul(out, input, threshold)


def rotary_embedding(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: Optional[torch.Tensor],
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
) -> None:
    torch.ops._C.rotary_embedding(positions, query, key, head_size,
                                  cos_sin_cache, is_neox)


def multimodal_rotary_embedding(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: Optional[torch.Tensor],
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    mrope_section: list[int],
    mrope_interleaved: bool = False,
) -> None:
    torch.ops._xpu_C.multimodal_rotary_embedding(positions, query, key,
                                                 head_size, cos_sin_cache,
                                                 is_neox, mrope_section,
                                                 mrope_interleaved)


def deepseek_scaling_rope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    offsets_opt: Optional[torch.Tensor],
    cos_sin_cache: Optional[torch.Tensor],
    rotary_dim: int,
    is_neox_style: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops._xpu_C.deepseek_scaling_rope(positions, query, key,
                                                  offsets_opt, cos_sin_cache,
                                                  rotary_dim, is_neox_style)


# merge attn states ops
def merge_attn_states(
    output: torch.Tensor,
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output_lse: torch.Tensor | None = None,
    prefill_tokens_with_context: int | None = None,
    output_scale: torch.Tensor | None = None,
) -> None:
    torch.ops._C.merge_attn_states(output, output_lse, prefix_output,
                                   prefix_lse, suffix_output, suffix_lse,
                                   prefill_tokens_with_context, output_scale)


def reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    torch.ops._C_cache_ops.reshape_and_cache(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )


def reshape_and_cache_flash(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )


def concat_and_cache_mla(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    scale: torch.Tensor,
    skip_scale: bool = False,
) -> None:
    torch.ops._C_cache_ops.concat_and_cache_mla(kv_c, k_pe, kv_cache,
                                                slot_mapping, kv_cache_dtype,
                                                scale, skip_scale)


def gather_cache(src_cache: torch.Tensor,
                 dst: torch.Tensor,
                 block_table: torch.Tensor,
                 cu_seq_lens: torch.Tensor,
                 batch_size: int,
                 seq_starts: Optional[torch.Tensor] = None) -> None:
    torch.ops._C_cache_ops.gather_cache(src_cache, dst, block_table,
                                        cu_seq_lens, batch_size, seq_starts)


def cp_gather_cache(src_cache: torch.Tensor,
                    dst: torch.Tensor,
                    block_table: torch.Tensor,
                    cu_seq_lens: torch.Tensor,
                    batch_size: int,
                    seq_starts: Optional[torch.Tensor] = None) -> None:
    torch.ops._C_cache_ops.cp_gather_cache(src_cache, dst, block_table,
                                          cu_seq_lens, batch_size, seq_starts)


def cp_gather_and_upconvert_fp8_kv_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    workspace_starts: torch.Tensor,
    batch_size: int,
    seq_starts: Optional[torch.Tensor] = None,
) -> None:
    torch.ops._C_cache_ops.cp_gather_and_upconvert_fp8_kv_cache(
        src_cache, dst, block_table, workspace_starts, batch_size, seq_starts)


def dequantize_and_gather_k_cache(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: Optional[torch.Tensor],
    block_table: torch.Tensor,
    block_size: int,
    offset: int,
    bytes_per_token: int = -1,
) -> None:
    torch.ops._C_cache_ops.dequantize_and_gather_k_cache(
        out,
        k_cache,
        seq_lens,
        gather_lens,
        block_table,
        block_size,
        offset,
        bytes_per_token,
    )


def indexer_k_quant_and_cache(k: torch.Tensor, kv_cache: torch.Tensor,
                              slot_mapping: torch.Tensor,
                              quant_block_size: int, scale_fmt: str) -> None:
    torch.ops._C_cache_ops.indexer_k_quant_and_cache(k, kv_cache, slot_mapping,
                                                     quant_block_size,
                                                     scale_fmt)


def gather_and_maybe_dequant_cache(
        src_cache: torch.Tensor,
        dst: torch.Tensor,
        block_table: torch.Tensor,
        cu_seq_lens: torch.Tensor,
        token_to_seq: torch.Tensor,
        num_tokens: int,
        kv_cache_dtype: str,
        scale: torch.Tensor,
        seq_starts: Optional[torch.Tensor] = None) -> None:
    torch.ops._C_cache_ops.gather_and_maybe_dequant_cache(
        src_cache, dst, block_table, cu_seq_lens, token_to_seq, num_tokens,
        kv_cache_dtype, scale, seq_starts)


def xpu_memcpy_sync(dst_ptr: int,
                    src_ptr: int,
                    n_bytes: int,
                    kind: int,
                    device: int = -1) -> None:
    """Pointer-based synchronous memcpy op.

    kind: 0=H2D, 1=D2H, 2=D2D.
    """

    def _to_i64_ptr(ptr: int) -> int:
        return ptr if ptr < (1 << 63) else ptr - (1 << 64)

    torch.ops._C.xpu_memcpy_sync(
        _to_i64_ptr(dst_ptr),
        _to_i64_ptr(src_ptr),
        n_bytes,
        kind,
        device,
    )


def cp_gather_indexer_k_quant_cache(kv_cache: torch.Tensor,
                                    dst_k: torch.Tensor,
                                    dst_scale: torch.Tensor,
                                    block_table: torch.Tensor,
                                    cu_seq_lens: torch.Tensor) -> None:
    torch.ops._C_cache_ops.cp_gather_indexer_k_quant_cache(
        kv_cache, dst_k, dst_scale, block_table, cu_seq_lens)


def convert_fp8(
    dst_cache: torch.Tensor,
    src_cache: torch.Tensor,
    scale: float,
    kv_dtype: str = "fp8",
) -> None:
    """Convert between FP8 and FP16/BF16/FP32 formats with scaling.

    Args:
        dst_cache: Destination tensor for converted data
        src_cache: Source tensor to convert
        scale: Scaling factor for conversion
        kv_dtype: Data type string ("fp8", "fp8_e4m3", "fp8_e5m2", or "auto")
    """
    torch.ops._C_cache_ops.convert_fp8(dst_cache, src_cache, scale, kv_dtype)


def static_scaled_fp8_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scale: torch.Tensor,
    group_shape: tuple[int, int] | None = None,
) -> None:
    torch.ops._C.static_scaled_fp8_quant(out, input, scale, group_shape)


def dynamic_scaled_fp8_quant(out: torch.Tensor, input: torch.Tensor,
                             scale: torch.Tensor) -> None:
    torch.ops._C.dynamic_scaled_fp8_quant(out, input, scale)


def dynamic_per_token_scaled_fp8_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scales: torch.Tensor,
    scale_ub: Optional[torch.Tensor] = None,
) -> None:
    torch.ops._C.dynamic_per_token_scaled_fp8_quant(out, input, scales,
                                                    scale_ub)


def per_token_group_fp8_quant(input: torch.Tensor,
                              output_q: torch.Tensor,
                              output_s: torch.Tensor,
                              group_size: int = 128,
                              eps: float = 1e-10,
                              fp8_min: float = -448.0,
                              fp8_max: float = 448.0,
                              scale_ue8m0: bool = False) -> None:
    torch.ops._C.per_token_group_fp8_quant(input, output_q, output_s,
                                           group_size, eps, fp8_min, fp8_max,
                                           scale_ue8m0)


def per_token_group_quant_mxfp4(input: torch.Tensor,
                                output_q: torch.Tensor,
                                output_s: torch.Tensor,
                                group_size: int = 32,
                                eps: float = 1e-10) -> None:
    torch.ops._C.per_token_group_quant_mxfp4(input, output_q, output_s,
                                             group_size, eps)


def silu_and_mul_per_token_group_quant_mxfp4(
        input: torch.Tensor,
        output_q: torch.Tensor,
        output_s: torch.Tensor,
        group_size: int = 32,
        eps: float = 1e-10,
        expert_scale_desc: Optional[torch.Tensor] = None,
        swiglu_limit: Optional[float] = None) -> None:
    torch.ops._C.silu_and_mul_per_token_group_quant_mxfp4(
        input, output_q, output_s, group_size, eps, expert_scale_desc,
        swiglu_limit)


def swigluoai_and_mul(
    out: torch.Tensor,
    input: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> None:
    """SwigluOAI and Mul activation function."""
    torch.ops._C.swigluoai_and_mul(out, input, alpha, limit)


def relu2_no_mul(out: torch.Tensor, input: torch.Tensor) -> None:
    """Relu2 (squared ReLU) activation function without mul."""
    torch.ops._C.relu2_no_mul(out, input)


def swiglustep_and_mul(
    out: torch.Tensor,
    input: torch.Tensor,
    limit: float = 7.0,
) -> None:
    """SwiGLU-step and Mul activation function."""
    torch.ops._C.swiglustep_and_mul(out, input, limit)


def silu_and_mul_with_clamp(
    out: torch.Tensor,
    input: torch.Tensor,
    limit: float,
    alpha: float = 1.0,
    beta: float = 0.0,
) -> None:
    """Clamped SwiGLU over the split layout gate=input[..., :d],
    up=input[..., d:]."""
    torch.ops._C.silu_and_mul_with_clamp(out, input, limit, alpha, beta)


# onednn gemm
def int4_gemm_w4a16(input: torch.Tensor, weight: torch.Tensor,
                    bias: Optional[torch.Tensor], scales: torch.Tensor,
                    zero_points: torch.Tensor, group_size: int,
                    g_idx: Optional[torch.Tensor]):
    return torch.ops._xpu_C.int4_gemm_w4a16(input, weight, bias, scales,
                                            zero_points, group_size, g_idx)


def int4_gemm_w4a8(input: torch.Tensor,
                   input_scales: torch.Tensor,
                   input_zero_points: torch.Tensor,
                   weight: torch.Tensor,
                   wei_scales: torch.Tensor,
                   wei_zero_points: torch.Tensor,
                   group_size: int,
                   g_idx: Optional[torch.Tensor],
                   bias: Optional[torch.Tensor] = None):
    return torch.ops._xpu_C.int4_gemm_w4a8(input, input_scales,
                                           input_zero_points, weight,
                                           wei_scales, wei_zero_points,
                                           group_size, g_idx, bias)


def fp8_gemm(input: torch.Tensor, weight: torch.Tensor,
             out_dtype: Optional[torch.dtype],
             scale_act: Optional[torch.Tensor],
             scale_wei: Optional[torch.Tensor],
             bias: Optional[torch.Tensor] = None):
    """fp8 (w8a8) GEMM, allocating the output using `out_dtype`.

    This functional variant carries no mutable argument, which is what keeps
    it usable under torch.compile. Use `fp8_gemm_out` to write into a
    caller-provided buffer.
    """
    return torch.ops._xpu_C.fp8_gemm(input, weight, out_dtype, scale_act,
                                     scale_wei, bias)


def fp8_gemm_out(out: torch.Tensor, input: torch.Tensor,
                 weight: torch.Tensor,
                 out_dtype: Optional[torch.dtype],
                 scale_act: Optional[torch.Tensor],
                 scale_wei: Optional[torch.Tensor],
                 bias: Optional[torch.Tensor] = None):
    """fp8 (w8a8) GEMM writing in place into `out`.

    `out` must already match the expected dtype, shape and device; it is
    returned unchanged.
    """
    return torch.ops._xpu_C.fp8_gemm_out(out, input, weight, out_dtype,
                                         scale_act, scale_wei, bias)


def fp8_bmm(input: torch.Tensor, weight: torch.Tensor,
            out_dtype: Optional[torch.dtype],
            scale_act: Optional[torch.Tensor],
            scale_wei: Optional[torch.Tensor],
            bias: Optional[torch.Tensor] = None):
    return torch.ops._xpu_C.fp8_bmm(input, weight, out_dtype, scale_act,
                                    scale_wei, bias)


def fp4_gemm(
    input: torch.Tensor,
    weight: torch.Tensor,
    scale_act: torch.Tensor,
    scale_wei: torch.Tensor,
    out_dtype: Optional[torch.dtype],
    bias: Optional[torch.Tensor] = None,
):
    return torch.ops._xpu_C.fp4_gemm(input, weight, scale_act, scale_wei,
                                     out_dtype, bias)


def fp8_gemm_w8a16(input: torch.Tensor, weight: torch.Tensor,
                   scale_wei: Optional[torch.Tensor],
                   scale_act: Optional[torch.Tensor]):
    return torch.ops._xpu_C.fp8_gemm_w8a16(input, weight, scale_wei, scale_act)


def get_onednn_version() -> str:
    return torch.ops._xpu_C.get_onednn_version()


def onednn_available() -> bool:
    """Return True if the _xpu_C extension was built with oneDNN support.

    When built with VLLM_XPU_ENABLE_ONEDNN=OFF the oneDNN ops are still
    registered but raise a runtime error when invoked, so we probe the
    lightweight `get_onednn_version` op to decide.
    """
    try:
        get_onednn_version()
    except Exception:
        return False
    return True


# moe
def moe_sum(
    input: torch.Tensor,
    output: torch.Tensor,
    topk_ids: Optional[torch.Tensor] = None,
    expert_map: Optional[torch.Tensor] = None,
) -> None:
    torch.ops._moe_C.moe_sum(input, output, topk_ids, expert_map)


def moe_lora_align_block_size(
    topk_ids: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    num_experts: int,
    block_size: int,
    max_loras: int,
    max_num_tokens_padded: int,
    max_num_m_blocks: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    adapter_enabled: torch.Tensor,
    lora_ids: torch.Tensor,
    expert_map: torch.Tensor | None = None,
) -> None:
    torch.ops._moe_C.moe_lora_align_block_size(
        topk_ids,
        token_lora_mapping,
        num_experts,
        block_size,
        max_loras,
        max_num_tokens_padded,
        max_num_m_blocks,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        adapter_enabled,
        lora_ids,
        expert_map,
    )


def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    expert_map: torch.Tensor | None = None,
    scatter_idx: torch.Tensor | None = None,
) -> None:
    torch.ops._moe_C.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        expert_map,
        scatter_idx,
    )


def batched_moe_align_block_size(
    max_tokens_per_batch: int,
    block_size: int,
    expert_num_tokens: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
    torch.ops._moe_C.batched_moe_align_block_size(
        max_tokens_per_batch,
        block_size,
        expert_num_tokens,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
    )


def grouped_topk(scores: torch.Tensor, n_group: int, topk_group: int,
                 topk: int, renormalize: bool, routed_scaling_factor: float,
                 bias: torch.Tensor, scoring_func: int):
    return torch.ops._moe_C.grouped_topk(scores, n_group, topk_group, topk,
                                         renormalize, routed_scaling_factor,
                                         bias, scoring_func)


def topk_softmax(topk_weights: torch.Tensor, topk_ids: torch.Tensor,
                 token_expert_indices: torch.Tensor,
                 gating_output: torch.Tensor, renormalize: bool,
                 bias: Optional[torch.Tensor],
                 is_padding: Optional[torch.Tensor] = None) -> None:
    torch.ops._moe_C.topk_softmax(topk_weights, topk_ids, token_expert_indices,
                                  gating_output, renormalize, bias,
                                  is_padding)


def swap_blocks(
    src: torch.Tensor,
    dst: torch.Tensor,
    block_size_in_bytes: int,
    block_mapping: torch.Tensor,
) -> None:
    """
    Copy specific blocks from one tensor to another.

    This method assumes each of the two input tensors is composed of
    consecutive contiguous blocks, of size block_size_in_bytes.
    i.e. the memory layout for each tensor is:
    [block0] [block1] ... [block N]

    block_mapping determines the subset of blocks to copy of the source tensor,
    and their matching destination block number on the destination tensor.
    block_mapping is expected to be a tensor of shape (num_blocks_to_copy, 2)
    where each block_mapping[i] represents a single copy operation, copying
    block #block_mapping[i][0] from the source tensor
    to block #block_mapping[i][1] on the destination tensor.
    block_mapping should have dtype int64.

    The source and the destination tensors can be either on CPU or GPU,
    but not both on CPU.
    The block mapping tensor must be on CPU.
    """
    torch.ops._C_cache_ops.swap_blocks(src, dst, block_size_in_bytes,
                                       block_mapping)


def swap_blocks_batch(
    src_ptrs: torch.Tensor,
    dst_ptrs: torch.Tensor,
    sizes: torch.Tensor,
    snapshot_src: bool = True,
) -> None:
    """Batch version of swap_blocks: copies N independent (src, dst, size)
    triples in a single call. The target XPU device is auto-inferred from the
    device-side pointers in src_ptrs/dst_ptrs.

    H2D sources are snapshotted at call time by default. With
    snapshot_src=False, pinned sources are copied directly in stream order
    and must not be modified until the copies have completed. A source in
    xpu_host_register'd memory counts as pinned only if the whole source lies
    inside one registered range, and that range must stay registered until
    the copies have completed. Nothing is retained for the caller: until
    then the caller must not modify, free, reuse, unregister or unmap a
    directly copied source. D2H into a registered range is asynchronous and
    the same rule applies to the destination."""
    torch.ops._C_cache_ops.swap_blocks_batch(src_ptrs, dst_ptrs, sizes,
                                             snapshot_src)


def memcpy_batch_async(
    dst_ptrs: torch.Tensor,
    src_ptrs: torch.Tensor,
    sizes: torch.Tensor,
    src_access_order: int = 1,
) -> tuple[int, int]:
    """cuMemcpyBatchAsync counterpart: copies N independent (src, dst, size)
    triples in a single call on the current XPU stream. All entries must
    share the same copy direction (auto-detected from the first non-zero
    entry). Errors raise instead of being reported via the return value, so
    this always returns (0, 0) on success."""
    return torch.ops._C.memcpy_batch_async(dst_ptrs, src_ptrs, sizes,
                                           src_access_order)


def xpu_host_register(ptr: int, n_bytes: int) -> bool:
    """Page-lock a host range and import it into the device context so
    transfers use direct DMA. Intended for host memory that cannot come from
    the caching host allocator, such as a shared mmap region. Returns False if
    registration is unsupported; transfers stay correct but slower.

    ptr is a single-element uint64 tensor holding the raw address rather than
    a plain Python int: a scalar int64 op argument cannot losslessly carry
    every 64-bit pointer bit pattern (addresses with bit 63 set, as seen with
    USM-mapped host allocations on XPU, overflow the signed range and fail to
    cast from Python), so the address is passed via a uint64 tensor instead,
    matching the pattern used by swap_blocks_batch."""
    return torch.ops._C.xpu_host_register(ptr, n_bytes)


def xpu_host_unregister(ptr: int) -> bool:
    """Release a host range previously passed to xpu_host_register.

    ptr is a single-element uint64 tensor holding the raw address; see
    xpu_host_register for why."""
    return torch.ops._C.xpu_host_unregister(ptr)


def xpu_host_alloc(n_bytes: int) -> torch.Tensor:
    """Allocate exactly n_bytes of USM host memory as a uint8 CPU tensor.

    Kernels can read it directly. It is freed, after waiting for the device,
    when the last tensor referencing it goes away."""
    return torch.ops._C.xpu_host_alloc(n_bytes)


def topk_sigmoid(topk_weights: torch.Tensor, topk_ids: torch.Tensor,
                 token_expert_indices: torch.Tensor,
                 gating_output: torch.Tensor, renormalize: bool,
                 bias: Optional[torch.Tensor],
                 routed_scaling_factor: float = 1.0,
                 is_padding: Optional[torch.Tensor] = None) -> None:
    torch.ops._moe_C.topk_sigmoid(topk_weights, topk_ids, token_expert_indices,
                                  gating_output, renormalize, bias,
                                  routed_scaling_factor, is_padding)


def topk_softplus_sqrt(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool,
    routed_scaling_factor: float,
    correction_bias: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    tid2eid: Optional[torch.Tensor] = None,
    is_padding: Optional[torch.Tensor] = None,
    bias_vl: Optional[torch.Tensor] = None,
    image_sentinel_lo: int = 0,
) -> None:
    torch.ops._moe_C.topk_softplus_sqrt(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        renormalize,
        routed_scaling_factor,
        correction_bias,
        input_ids,
        tid2eid,
        is_padding,
        bias_vl,
        image_sentinel_lo,
    )


def topk_per_row_prefill(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    num_rows: int,
    top_k: int,
) -> None:
    torch.ops._C.top_k_per_row_prefill(
        logits,
        row_starts,
        row_ends,
        indices,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        top_k,
    )


def topk_per_row_decode(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    num_rows: int,
    top_k: int,
) -> None:
    torch.ops._C.top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        indices,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        top_k,
    )


def ngram_compute_n_gram_ids(
    ne_n: int,
    ne_k: int,
    ne_weights: torch.Tensor,
    ne_mods: torch.Tensor,
    exclusive_ne_embedder_size_sums: torch.Tensor,
    exclusive_req_len_sums: torch.Tensor,
    ne_token_table: torch.Tensor,
    row_indices: torch.Tensor,
    column_starts: torch.Tensor,
    n_gram_ids: torch.Tensor,
) -> None:
    torch.ops._C.ngram_compute_n_gram_ids(
        ne_n,
        ne_k,
        ne_weights,
        ne_mods,
        exclusive_ne_embedder_size_sums,
        exclusive_req_len_sums,
        ne_token_table,
        row_indices,
        column_starts,
        n_gram_ids,
    )


def persistent_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    k: int,
    max_seq_len: int,
) -> None:
    torch.ops._C.persistent_topk(
        logits,
        lengths,
        output,
        workspace,
        k,
        max_seq_len,
    )


def topk_transform_ragged(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    out_indices: torch.Tensor,
    out_offsets: torch.Tensor,
    row_starts=None,
) -> None:
    torch.ops._C.topk_transform_ragged(
        scores, seq_lens, out_indices, out_offsets, row_starts
    )


def topk_transform_paged(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table,
    out_indices: torch.Tensor,
    page_size: int,
    out_raw_indices=None,
) -> None:
    torch.ops._C.topk_transform_paged(
        scores, seq_lens, page_table, out_indices, page_size, out_raw_indices
    )


def topk_transform_sparse(
    logits: torch.Tensor,
    valid_lens: torch.Tensor,
    blocks: torch.Tensor,
    out_indices: torch.Tensor,
    block_size: int,
) -> None:
    torch.ops._C.topk_transform_sparse(
        logits, valid_lens, blocks, out_indices, block_size
    )


def dsa_topk_paged(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table,
    out_indices: torch.Tensor,
    page_size: int,
    out_raw_indices=None,
) -> None:
    torch.ops._C.dsa_topk_paged(
        scores, seq_lens, page_table, out_indices, page_size, out_raw_indices
    )


def dsa_topk_ragged(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    out_indices: torch.Tensor,
    out_offsets: torch.Tensor,
    row_starts=None,
) -> None:
    torch.ops._C.dsa_topk_ragged(
        scores, seq_lens, out_indices, out_offsets, row_starts
    )


def dsa_topk_sparse(
    logits: torch.Tensor,
    valid_lens: torch.Tensor,
    blocks: torch.Tensor,
    out_indices: torch.Tensor,
    block_size: int,
) -> None:
    torch.ops._C.dsa_topk_sparse(
        logits, valid_lens, blocks, out_indices, block_size
    )
