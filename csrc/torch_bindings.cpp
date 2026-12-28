#include "core/registration.h"
#include "ops.h"

#include <torch/library.h>
#include <torch/version.h>
// Note on op signatures:
// The X_meta signatures are for the meta functions corresponding to op X.
// They must be kept in sync with the signature for X. Generally, only
// functions that return Tensors require a meta function.
//
// See the following links for detailed docs on op registration and function
// schemas.
// https://docs.google.com/document/d/1_W62p8WJOQQUzPsJYa7s701JXt0qf2OfLub2sbkHOaU/edit#heading=h.ptttacy8y1u9
// https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#annotations

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  at::Tag stride_tag = at::Tag::needs_fixed_stride_order;

  ops.def("weak_ref_tensor(Tensor input) -> Tensor");
  ops.impl("weak_ref_tensor", torch::kXPU, &weak_ref_tensor);

  // Layernorm
  // Apply Root Mean Square (RMS) Normalization to the input tensor.
  // FIXME: torch op check consider input & weight is mutable in some ut
  // cases. so we make it mutable here.
  ops.def(
      "rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) "
      "-> "
      "()");
  ops.impl("rms_norm", torch::kXPU, &rms_norm);

  // In-place fused Add and RMS Normalization.
  ops.def(
      "fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, "
      "float epsilon) -> ()");
  ops.impl("fused_add_rms_norm", torch::kXPU, &fused_add_rms_norm);

  // Gemma RMS Normalization: out = (x / rms(x)) * (1 + weight), folding the
  // Gemma unit-offset and fp32 weighted multiply into the kernel.
  ops.def(
      "gemma_rms_norm(Tensor! result, Tensor! input, Tensor! weight, "
      "float epsilon) -> ()");
  ops.impl("gemma_rms_norm", torch::kXPU, &gemma_rms_norm);

  // In-place fused Add and Gemma RMS Normalization.
  ops.def(
      "fused_add_gemma_rms_norm(Tensor! input, Tensor! residual, "
      "Tensor! weight, float epsilon) -> ()");
  ops.impl("fused_add_gemma_rms_norm", torch::kXPU, &fused_add_gemma_rms_norm);

  // Standard (non-RMS) LayerNorm: mean-centered, optional weight and bias.
  ops.def(
      "layer_norm(Tensor! result, Tensor input, Tensor? weight, Tensor? bias, "
      "float epsilon) -> ()");
  ops.impl("layer_norm", torch::kXPU, &layer_norm);

  // In-place fused Add and LayerNorm.
  ops.def(
      "fused_add_layer_norm(Tensor! input, Tensor! residual, Tensor? weight, "
      "Tensor? bias, float epsilon) -> ()");
  ops.impl("fused_add_layer_norm", torch::kXPU, &fused_add_layer_norm);

  // Nemotron LayerNorm: out = layer_norm(x) * (1 + weight) + bias, folding
  // the +1 weight offset into the kernel (same trick as gemma_rms_norm).
  ops.def(
      "nemotron_layer_norm(Tensor! result, Tensor input, Tensor weight, "
      "Tensor? bias, float epsilon) -> ()");
  ops.impl("nemotron_layer_norm", torch::kXPU, &nemotron_layer_norm);

  // In-place fused Add and Nemotron LayerNorm.
  ops.def(
      "fused_add_nemotron_layer_norm(Tensor! input, Tensor! residual, "
      "Tensor weight, Tensor? bias, float epsilon) -> ()");
  ops.impl(
      "fused_add_nemotron_layer_norm",
      torch::kXPU,
      &fused_add_nemotron_layer_norm);

  // Fused RMSNorm + dynamic per-token quantization (FP8 or INT8).
  ops.def(
      "rms_norm_dynamic_per_token_quant(Tensor! result, Tensor input, "
      "Tensor weight, Tensor! scale, float epsilon, "
      "Tensor? scale_ub, Tensor!? residual) -> ()");
  ops.impl(
      "rms_norm_dynamic_per_token_quant",
      torch::kXPU,
      &rms_norm_dynamic_per_token_quant);

  // Fused RMSNorm + per-column-block quantization (FP8 or INT8).
  ops.def(
      "rms_norm_per_block_quant(Tensor! result, Tensor input, "
      "Tensor weight, Tensor! scale, float epsilon, "
      "Tensor? scale_ub, Tensor!? residual, int group_size, "
      "bool is_scale_transposed, bool scale_ue8m0=False) -> ()");
  ops.impl("rms_norm_per_block_quant", torch::kXPU, &rms_norm_per_block_quant);

  ops.def(
      "rms_norm_mxfp4_quant(Tensor! result, Tensor input, Tensor weight, "
      "Tensor! scale, float epsilon, Tensor!? residual, int group_size) "
      "-> ()");
  ops.impl("rms_norm_mxfp4_quant", torch::kXPU, &rms_norm_mxfp4_quant);

  // Fused RMSNorm + static FP8 quantization.
  ops.def(
      "rms_norm_static_fp8_quant(Tensor! result, Tensor input, Tensor weight, "
      "Tensor scale, float epsilon) -> ()");
  ops.impl(
      "rms_norm_static_fp8_quant", torch::kXPU, &rms_norm_static_fp8_quant);

  // In-place fused Add + RMSNorm + static FP8 quantization.
  ops.def(
      "fused_add_rms_norm_static_fp8_quant(Tensor! result, Tensor input, "
      "Tensor! residual, Tensor weight, "
      "Tensor scale, float epsilon) -> ()");
  ops.impl(
      "fused_add_rms_norm_static_fp8_quant",
      torch::kXPU,
      &fused_add_rms_norm_static_fp8_quant);

  // activation ops
  ops.def("silu_and_mul(Tensor! result, Tensor input) -> ()");
  ops.impl("silu_and_mul", torch::kXPU, &silu_and_mul);

  // Fused SiLU + Mul + FP8 Quantization
  ops.def(
      "silu_and_mul_quant(Tensor! result, Tensor input, Tensor scale) -> ()");
  ops.impl("silu_and_mul_quant", torch::kXPU, &silu_and_mul_quant);

  // silu_and_mul_quant over the leading valid_token_counts[0] rows only.
  ops.def(
      "masked_silu_and_mul_quant(Tensor! result, Tensor input, Tensor scale, "
      "Tensor valid_token_counts) -> ()");
  ops.impl(
      "masked_silu_and_mul_quant", torch::kXPU, &masked_silu_and_mul_quant);

  // Fused SiLU + Mul + per-block dynamic quantization (FP8 or INT8).
  ops.def(
      "silu_and_mul_per_block_quant("
      "Tensor! out, "
      "Tensor input, "
      "Tensor! scales, "
      "int group_size, "
      "Tensor? scale_ub=None, "
      "bool is_scale_transposed=False, "
      "bool scale_ue8m0=False, "
      "Tensor? expert_scale_desc=None, "
      "float? swiglu_limit=None) -> ()");
  ops.impl(
      "silu_and_mul_per_block_quant",
      torch::kXPU,
      &silu_and_mul_per_block_quant);

  // silu_and_mul_per_block_quant over the leading valid_token_counts[0] rows
  // only.
  ops.def(
      "masked_silu_and_mul_per_block_quant("
      "Tensor! out, "
      "Tensor input, "
      "Tensor! scales, "
      "int group_size, "
      "Tensor valid_token_counts, "
      "Tensor? scale_ub=None, "
      "bool is_scale_transposed=False, "
      "bool scale_ue8m0=False, "
      "float? swiglu_limit=None) -> ()");
  ops.impl(
      "masked_silu_and_mul_per_block_quant",
      torch::kXPU,
      &masked_silu_and_mul_per_block_quant);

  ops.def(
      "silu_and_mul_mxfp4_quant("
      "Tensor! out, Tensor input, Tensor! scales, "
      "int group_size, float eps=1e-10, float? swiglu_limit=None) -> ()");
  ops.impl("silu_and_mul_mxfp4_quant", torch::kXPU, &silu_and_mul_mxfp4_quant);

  ops.def(
      "sigmoid_and_mul_per_block_quant("
      "Tensor! out, Tensor input, Tensor gate, Tensor! scales, "
      "int group_size=32, bool is_scale_transposed=False, "
      "bool scale_ue8m0=True) -> ()");
  ops.impl(
      "sigmoid_and_mul_per_block_quant",
      torch::kXPU,
      &sigmoid_and_mul_per_block_quant);

  ops.def("mul_and_silu(Tensor! out, Tensor input) -> ()");
  ops.impl("mul_and_silu", torch::kXPU, &mul_and_silu);

  ops.def("gelu_and_mul(Tensor! out, Tensor input) -> ()");
  ops.impl("gelu_and_mul", torch::kXPU, &gelu_and_mul);

  ops.def("gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()");
  ops.impl("gelu_tanh_and_mul", torch::kXPU, &gelu_tanh_and_mul);

  ops.def(
      "situ_and_mul(Tensor! out, Tensor input, float beta=1.0, float "
      "linear_beta=-1.0) -> ()");
  ops.impl("situ_and_mul", torch::kXPU, &situ_and_mul);

  // Dense GELU + MXFP8 quantization; group_size must be 32.
  ops.def(
      "fused_gelu_mxfp8_quant("
      "Tensor! out, Tensor input, Tensor! scales, "
      "int group_size, str approximate='none', "
      "bool is_scale_transposed=False) -> ()");
  ops.impl("fused_gelu_mxfp8_quant", torch::kXPU, &fused_gelu_mxfp8_quant);

  ops.def("fatrelu_and_mul(Tensor! out, Tensor! input, float threshold) -> ()");
  ops.impl("fatrelu_and_mul", torch::kXPU, &fatrelu_and_mul);

  ops.def("gelu_fast(Tensor! out, Tensor input) -> ()");
  ops.impl("gelu_fast", torch::kXPU, &gelu_fast);

  ops.def("gelu_new(Tensor! out, Tensor input) -> ()");
  ops.impl("gelu_new", torch::kXPU, &gelu_new);

  ops.def("gelu_quick(Tensor! out, Tensor input) -> ()");
  ops.impl("gelu_quick", torch::kXPU, &gelu_quick);

  // pos_embedding
  ops.def(
      "rotary_embedding(Tensor positions, Tensor! query,"
      "                 Tensor!? key, int head_size,"
      "                 Tensor cos_sin_cache, bool is_neox) -> ()");
  ops.impl("rotary_embedding", torch::kXPU, &rotary_embedding);

  // Fused QK RMSNorm + RoPE
  ops.def(
      "fused_qk_norm_rope(Tensor! qkv, int num_heads_q, "
      "int num_heads_k, int num_heads_v, int head_dim, float eps, "
      "Tensor q_weight, Tensor k_weight, Tensor cos_sin_cache, "
      "bool is_neox, Tensor position_ids, "
      "int forced_token_heads_per_warp=-1) -> ()");
  ops.impl("fused_qk_norm_rope", torch::kXPU, &fused_qk_norm_rope);

  // Compute FP8 quantized tensor for given scaling factor.
  ops.def(
      "static_scaled_fp8_quant(Tensor! result, Tensor input, Tensor scale, "
      "(int, int)? group_shape=None) -> ()");
  ops.impl("static_scaled_fp8_quant", torch::kXPU, &static_scaled_fp8_quant);

  // Compute dynamic-per-tensor FP8 quantized tensor and scaling factor.
  ops.def(
      "dynamic_scaled_fp8_quant(Tensor! result, Tensor input, Tensor! scale) "
      "-> "
      "()");
  ops.impl("dynamic_scaled_fp8_quant", torch::kXPU, &dynamic_scaled_fp8_quant);

  // Compute dynamic-per-token FP8 quantized tensor and scaling factor.
  ops.def(
      "dynamic_per_token_scaled_fp8_quant(Tensor! result, Tensor input, "
      "Tensor! scale, Tensor? scale_ub) -> "
      "()");
  ops.impl(
      "dynamic_per_token_scaled_fp8_quant",
      torch::kXPU,
      &dynamic_per_token_scaled_fp8_quant);

  // Compute per-token-group FP8 quantized tensor and scaling factor.
  ops.def(
      "per_token_group_fp8_quant(Tensor input, Tensor! output_q, Tensor! "
      "output_s, "
      "int group_size, float eps, float fp8_min, float fp8_max, bool "
      "scale_ue8m0, bool dummy_is_scale_transposed, bool dummy_is_tma_aligned, "
      "Tensor? expert_scale_desc=None"
      ") -> ()");
  ops.impl(
      "per_token_group_fp8_quant", torch::kXPU, &per_token_group_quant_fp8);

  // Compute per-token-group MXFP4 quantized tensor and scaling factor.
  ops.def(
      "per_token_group_quant_mxfp4(Tensor input, Tensor! output_q, Tensor! "
      "output_s, int group_size, float eps, Tensor? expert_scale_desc=None) "
      "-> ()");
  ops.impl(
      "per_token_group_quant_mxfp4", torch::kXPU, &per_token_group_quant_mxfp4);

  // As above, but folds silu_and_mul over a [M, 2N] gate/up input into the
  // quantiser so the bf16 activation is never materialised.
  ops.def(
      "silu_and_mul_per_token_group_quant_mxfp4(Tensor input, Tensor! "
      "output_q, Tensor! output_s, int group_size, float eps, "
      "Tensor? expert_scale_desc=None, float? swiglu_limit=None) -> ()");
  ops.impl(
      "silu_and_mul_per_token_group_quant_mxfp4",
      torch::kXPU,
      &silu_and_mul_per_token_group_quant_mxfp4);

  // swigluoai_and_mul
  ops.def(
      "swigluoai_and_mul(Tensor! out, Tensor input, float alpha=1.702, float "
      "limit=7.0) "
      "-> ()");
  ops.impl("swigluoai_and_mul", torch::kXPU, &swigluoai_and_mul);

  // relu2_no_mul
  ops.def("relu2_no_mul(Tensor! out, Tensor! input) -> ()");
  ops.impl("relu2_no_mul", torch::kXPU, &relu2_no_mul);

  // swiglustep_and_mul
  ops.def(
      "swiglustep_and_mul(Tensor! out, Tensor input, float limit=7.0) "
      "-> ()");
  ops.impl("swiglustep_and_mul", torch::kXPU, &swiglustep_and_mul);

  // MoE activation over each expert's valid token prefix only;
  ops.def(
      "masked_moe_activation(Tensor! out, Tensor input, "
      "Tensor valid_token_counts, str activation, float clamp_limit=0.0, "
      "float alpha=1.0, float beta=0.0, float situ_beta=1.0, "
      "float situ_linear_beta=-1.0) -> ()");
  ops.impl("masked_moe_activation", torch::kXPU, &masked_moe_activation);

  // silu_and_mul_with_clamp
  ops.def(
      "silu_and_mul_with_clamp(Tensor! out, Tensor input, float limit, "
      "float alpha=1.0, float beta=0.0) -> ()");
  ops.impl("silu_and_mul_with_clamp", torch::kXPU, &silu_and_mul_with_clamp);

  ops.def(
      "get_xpu_view_from_cpu_tensor(Tensor cpu_tensor) -> "
      "Tensor");
  ops.impl(
      "get_xpu_view_from_cpu_tensor",
      torch::kCPU,
      &get_xpu_view_from_cpu_tensor);

  ops.def(
      "top_k_per_row_prefill(Tensor logits, Tensor rowStarts, Tensor rowEnds, "
      "Tensor! indices, int numRows, int stride0, "
      "int stride1, int topK) -> ()");
  ops.impl("top_k_per_row_prefill", torch::kXPU, &top_k_per_row_prefill);

  ops.def(
      "top_k_per_row_decode(Tensor logits, int next_n, "
      "Tensor seq_lens, Tensor! indices, "
      "int numRows, int stride0, int stride1, int topK) -> ()");
  ops.impl("top_k_per_row_decode", torch::kXPU, &top_k_per_row_decode);

  ops.def(
      "persistent_topk(Tensor logits, Tensor lengths, Tensor! output, "
      "Tensor! workspace, int k, int max_seq_len) -> ()");
  ops.impl("persistent_topk", torch::kXPU, &persistent_topk);

  // DeepSeek-V4 DSA fused top-k transform ops (port of sglang CUDA kernels).
  // Arg order mirrors sglang's XPU dispatch (dsv4/topk.py).
  ops.def(
      "topk_transform_ragged(Tensor! scores, Tensor seq_lens, "
      "Tensor! out_indices, Tensor out_offsets, Tensor? row_starts) -> ()");
  ops.impl("topk_transform_ragged", torch::kXPU, &topk_transform_ragged);

  ops.def(
      "topk_transform_paged(Tensor scores, Tensor seq_lens, "
      "Tensor? page_table, Tensor! out_indices, int page_size, "
      "Tensor!? out_raw_indices) -> ()");
  ops.impl("topk_transform_paged", torch::kXPU, &topk_transform_paged);

  ops.def(
      "topk_transform_sparse(Tensor logits, Tensor valid_lens, "
      "Tensor blocks, Tensor! out_indices, int block_size) -> ()");
  ops.impl("topk_transform_sparse", torch::kXPU, &topk_transform_sparse);

  // DSA top-k v2 (direct SYCL port of sglang CUDA kernels, csrc/dsa_topk/).
  ops.def(
      "dsa_topk_paged(Tensor scores, Tensor seq_lens, Tensor? page_table, "
      "Tensor! out_indices, int page_size, Tensor!? out_raw_indices) -> ()");
  ops.impl("dsa_topk_paged", torch::kXPU, &dsa_topk_paged);

  ops.def(
      "dsa_topk_ragged(Tensor! scores, Tensor seq_lens, Tensor! out_indices, "
      "Tensor out_offsets, Tensor? row_starts) -> ()");
  ops.impl("dsa_topk_ragged", torch::kXPU, &dsa_topk_ragged);

  ops.def(
      "dsa_topk_sparse(Tensor logits, Tensor valid_lens, Tensor blocks, "
      "Tensor! out_indices, int block_size) -> ()");
  ops.impl("dsa_topk_sparse", torch::kXPU, &dsa_topk_sparse);

  // Synchronous raw-pointer memcpy helper (0=H2D, 1=D2H, 2=D2D).
  // This is intentionally pointer-based to support allocator-managed buffers.
  ops.def(
      "xpu_memcpy_sync(int dst_ptr, int src_ptr, int n_bytes, int kind, "
      "int device=-1) -> ()");
  ops.impl("xpu_memcpy_sync", &xpu_memcpy_sync);

  // Page-lock an existing host range and import it into the device context so
  // transfers can use direct DMA instead of staged/synchronous copies. Host
  // memory outside the caching host allocator (e.g. a shared mmap region) has
  // no other way to become pinned. Returns false if registration is
  // unsupported, in which case transfers remain correct but slower.
  ops.def("xpu_host_register(int ptr, int n_bytes) -> bool");
  ops.impl("xpu_host_register", &xpu_host_register);
  ops.def("xpu_host_unregister(int ptr) -> bool");
  ops.impl("xpu_host_unregister", &xpu_host_unregister);

  // Allocate exactly n_bytes of USM host memory as a uint8 CPU tensor.
  ops.def("xpu_host_alloc(int n_bytes) -> Tensor");
  ops.impl("xpu_host_alloc", &xpu_host_alloc);

  // Merge attn states
  // Implements section 2.2 of https://www.arxiv.org/pdf/2501.01005
  // can be used to combine partial attention results (in the split-KV case)
  ops.def(
      "merge_attn_states("
      "    Tensor! output,"
      "    Tensor!? output_lse,"
      "    Tensor prefix_output,"
      "    Tensor prefix_lse,"
      "    Tensor suffix_output,"
      "    Tensor suffix_lse,"
      "    int? prefill_tokens_with_context=None,"
      "    Tensor? output_scale=None) -> ()");
  ops.impl("merge_attn_states", torch::kXPU, &merge_attn_states);

  // LongCat n-gram embedding index kernel. Schema mirrors upstream vLLM.
  ops.def(
      "ngram_compute_n_gram_ids(int ne_n, int ne_k, Tensor(a!) ne_weights, "
      "Tensor(b!) ne_mods, Tensor(c!) exclusive_ne_embedder_size_sums, "
      "Tensor(d!) exclusive_req_len_sums, Tensor(e!) ne_token_table, "
      "Tensor(f!) row_indices, Tensor(g!) column_starts, "
      "Tensor(h!) n_gram_ids) -> ()");
  ops.impl("ngram_compute_n_gram_ids", torch::kXPU, &ngram_compute_n_gram_ids);

  // cuMemcpyBatchAsync counterpart for vLLM's CPU KV offload paths. The
  // target XPU device is auto-inferred from the batch's device pointer.
  ops.def(
      "memcpy_batch_async(Tensor dst_ptrs, Tensor src_ptrs,"
      "                   Tensor sizes, int src_access_order=1)"
      " -> (int, int)");
  ops.impl("memcpy_batch_async", torch::kCPU, &memcpy_batch_async);
}

TORCH_LIBRARY_EXPAND(CONCAT(TORCH_EXTENSION_NAME, _cache_ops), cache_ops) {
  // Reshape the key and value tensors and cache them.
  cache_ops.def(
      "reshape_and_cache(Tensor key, Tensor value,"
      "                  Tensor! key_cache, Tensor! value_cache,"
      "                  Tensor slot_mapping,"
      "                  str kv_cache_dtype,"
      "                  Tensor k_scale, Tensor v_scale) -> ()");
  cache_ops.impl("reshape_and_cache", torch::kXPU, &reshape_and_cache);

  // Reshape the key and value tensors and cache them.
  cache_ops.def(
      "reshape_and_cache_flash(Tensor key, Tensor value,"
      "                        Tensor! key_cache,"
      "                        Tensor! value_cache,"
      "                        Tensor slot_mapping,"
      "                        str kv_cache_dtype,"
      "                        Tensor k_scale, Tensor v_scale) -> ()");
  cache_ops.impl(
      "reshape_and_cache_flash", torch::kXPU, &reshape_and_cache_flash);

  // Concat kv_c and k_pe and cache them.
  cache_ops.def(
      "concat_and_cache_mla(Tensor kv_c, Tensor k_pe,"
      "                     Tensor! kv_cache,"
      "                     Tensor slot_mapping,"
      "                     str kv_cache_dtype,"
      "                     Tensor scale,"
      "                     bool skip_scale=False) -> ()");
  cache_ops.impl("concat_and_cache_mla", torch::kXPU, &concat_and_cache_mla);

  cache_ops.def(
      "mla_norm_rope_cache(Tensor kv_c, Tensor weight, Tensor(a!) norm_out, "
      "Tensor(b!) query, Tensor(c!) key, Tensor positions, Tensor cos_sin, "
      "Tensor(d!) kv_cache, Tensor slot_mapping, float epsilon, "
      "str cache_dtype) -> ()");
  cache_ops.impl("mla_norm_rope_cache", torch::kXPU, &mla_norm_rope_cache);

  // Gather cache blocks from src_cache to dst.
  cache_ops.def(
      "gather_cache(Tensor src_cache, Tensor! dst, Tensor block_table, "
      "Tensor cu_seq_lens, int batch_size, Tensor? seq_starts) -> ()");
  cache_ops.impl("gather_cache", torch::kXPU, &gather_cache);

  cache_ops.def(
      "cp_gather_cache(Tensor src_cache, Tensor! dst, Tensor block_table, "
      "Tensor cu_seq_lens, int batch_size, Tensor? seq_starts=None) -> ()");
  cache_ops.impl("cp_gather_cache", torch::kXPU, &cp_gather_cache);

  // Gather DSV3.2 packed fp8_ds_mla entries into a dense BF16 workspace.
  cache_ops.def(
      "cp_gather_and_upconvert_fp8_kv_cache(Tensor src_cache, Tensor! dst, "
      "Tensor block_table, Tensor workspace_starts, int batch_size, "
      "Tensor? seq_starts, Tensor? host_cache=None, Tensor? host_row_ids=None, "
      "Tensor? device_row_ids=None) -> ()");
  cache_ops.impl(
      "cp_gather_and_upconvert_fp8_kv_cache",
      torch::kXPU,
      &cp_gather_and_upconvert_fp8_kv_cache);
  cache_ops.def(
      "dequantize_and_gather_k_cache(Tensor! out,"
      "                              Tensor k_cache,"
      "                              Tensor seq_lens,"
      "                              Tensor? gather_lens,"
      "                              Tensor block_table,"
      "                              int block_size,"
      "                              int offset,"
      "                              int bytes_per_token=-1) -> ()");
  cache_ops.impl(
      "dequantize_and_gather_k_cache",
      torch::kXPU,
      &dequantize_and_gather_k_cache);

  // Convert between FP8 and FP16/BF16/FP32 formats with scaling
  cache_ops.def(
      "convert_fp8(Tensor! dst, Tensor src, "
      "            float scale, str kv_cache_dtype) -> ()");
  cache_ops.impl("convert_fp8", torch::kXPU, &convert_fp8);

  // Cache ops
  // Swap in (out) the cache blocks from src to dst.
  cache_ops.def(
      "swap_blocks(Tensor src, Tensor! dst,"
      "            int block_size_in_bytes, Tensor block_mapping) -> ()");
  cache_ops.impl("swap_blocks", torch::kXPU, &swap_blocks);
  // Batch swap: copies N (src_ptr, dst_ptr, size) triples in one call.
  // The target XPU device is auto-inferred from the device pointer.
  cache_ops.def(
      "swap_blocks_batch(Tensor src_ptrs, Tensor dst_ptrs,"
      "                  Tensor sizes, bool snapshot_src=True) -> ()");
  cache_ops.impl("swap_blocks_batch", torch::kCPU, &swap_blocks_batch);

  // HiSparse decode hot-buffer ops; schemas match vLLM's CUDA kernels.
  cache_ops.def(
      "hisparse_resolve_residency(Tensor host_cache, Tensor! hot_cache, "
      "Tensor hot_block_table, Tensor global_indices, Tensor! hot_indices, "
      "Tensor! device_global_indices, Tensor! lru_slots, "
      "Tensor? request_state_indices, int region_stride, "
      "int max_union_rows, Tensor(a!)? stats=None, "
      "Tensor(b!)? attention_indices=None, int attention_block_stride=0, "
      "Tensor? request_ids=None, Tensor? source_block_table=None, "
      "int source_block_size=0, Tensor(c!)? valid_counts=None, "
      "Tensor(d!)? swap_host_physical_rows=None, "
      "Tensor(e!)? swap_device_physical_rows=None, "
      "Tensor(f!)? swap_counts=None, Tensor? resident_block_table=None, "
      "int resident_block_size=0, Tensor? num_valid_rows=None) -> ()");
  cache_ops.impl(
      "hisparse_resolve_residency", torch::kXPU, &hisparse_resolve_residency);
  cache_ops.def(
      "hisparse_invalidate_written_slots(Tensor device_global_indices_ptrs, "
      "Tensor request_state_indices, Tensor req_id_per_token, "
      "Tensor written_slots, int num_state_rows, int region_stride) -> ()");
  cache_ops.impl(
      "hisparse_invalidate_written_slots",
      torch::kXPU,
      &hisparse_invalidate_written_slots);
  cache_ops.def(
      "hisparse_gather_plan(Tensor host_cache, Tensor! hot_cache, "
      "Tensor global_indices, Tensor hot_indices, Tensor miss_mask) -> ()");
  cache_ops.impl("hisparse_gather_plan", torch::kXPU, &hisparse_gather_plan);
  cache_ops.def(
      "hisparse_gather_compact(Tensor host_cache, Tensor! hot_cache, "
      "Tensor miss_global_indices, Tensor miss_hot_indices, "
      "Tensor miss_counts) -> ()");
  cache_ops.impl(
      "hisparse_gather_compact", torch::kXPU, &hisparse_gather_compact);
  cache_ops.def(
      "indexer_k_quant_and_cache(Tensor k, Tensor! kv_cache,"
      "Tensor slot_mapping, int quant_block_size, str scale_fmt) -> ()");
  cache_ops.impl(
      "indexer_k_quant_and_cache", torch::kXPU, &indexer_k_quant_and_cache);
  cache_ops.def(
      "cp_gather_indexer_k_quant_cache(Tensor kv_cache, Tensor! dst_k, "
      "Tensor! dst_scale, Tensor block_table, Tensor cu_seq_lens) -> ()");
  cache_ops.impl(
      "cp_gather_indexer_k_quant_cache",
      torch::kXPU,
      &cp_gather_indexer_k_quant_cache);

  // Gather cache blocks with optional FP8 dequantization.
  cache_ops.def(
      "gather_and_maybe_dequant_cache(Tensor src_cache, Tensor! dst, "
      "Tensor block_table, Tensor cu_seq_lens, Tensor token_to_seq, "
      "int num_tokens, str kv_cache_dtype, Tensor scale, "
      "Tensor? seq_starts) -> ()");
  cache_ops.impl(
      "gather_and_maybe_dequant_cache",
      torch::kXPU,
      &gather_and_maybe_dequant_cache);

  cache_ops.def("getMemoryInfo(int device_index) -> (int, int)");
  cache_ops.impl("getMemoryInfo", &getMemoryInfo);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
