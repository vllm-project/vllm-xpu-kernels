#pragma once

#include <optional>
#include <torch/all.h>

torch::Tensor weak_ref_tensor(torch::Tensor& tensor);

void rms_norm(
    torch::Tensor& out,
    torch::Tensor& input,
    std::optional<torch::Tensor> weight,
    double epsilon);

void fused_add_rms_norm(
    torch::Tensor& input,
    torch::Tensor& residual,
    std::optional<torch::Tensor> weight,
    double epsilon);

void gemma_rms_norm(
    torch::Tensor& out,
    torch::Tensor& input,
    torch::Tensor& weight,
    double epsilon);

void fused_add_gemma_rms_norm(
    torch::Tensor& input,
    torch::Tensor& residual,
    torch::Tensor& weight,
    double epsilon);

void layer_norm(
    torch::Tensor& out,
    torch::Tensor& input,
    std::optional<torch::Tensor> weight,
    std::optional<torch::Tensor> bias,
    double epsilon);

void fused_add_layer_norm(
    torch::Tensor& input,
    torch::Tensor& residual,
    std::optional<torch::Tensor> weight,
    std::optional<torch::Tensor> bias,
    double epsilon);

void nemotron_layer_norm(
    torch::Tensor& out,
    torch::Tensor& input,
    torch::Tensor& weight,
    std::optional<torch::Tensor> bias,
    double epsilon);

void fused_add_nemotron_layer_norm(
    torch::Tensor& input,
    torch::Tensor& residual,
    torch::Tensor& weight,
    std::optional<torch::Tensor> bias,
    double epsilon);

// Fused RMSNorm + dynamic per-token quantization (FP8 or INT8 output).
void rms_norm_dynamic_per_token_quant(
    torch::Tensor& out,
    torch::Tensor const& input,
    torch::Tensor const& weight,
    torch::Tensor& scales,
    double const epsilon,
    std::optional<torch::Tensor> scale_ub,
    std::optional<torch::Tensor> residual);

// Fused RMSNorm + per-column-block quantization (FP8 or INT8 output).
void rms_norm_per_block_quant(
    torch::Tensor& out,
    torch::Tensor const& input,
    torch::Tensor const& weight,
    torch::Tensor& scales,
    double const epsilon,
    std::optional<torch::Tensor> scale_ub,
    std::optional<torch::Tensor> residual,
    int64_t group_size,
    bool is_scale_transposed,
    bool scale_ue8m0);

void rms_norm_mxfp4_quant(
    torch::Tensor& out,
    torch::Tensor const& input,
    torch::Tensor const& weight,
    torch::Tensor& scales,
    double const epsilon,
    std::optional<torch::Tensor> residual,
    int64_t group_size);

void rms_norm_static_fp8_quant(
    torch::Tensor& out,
    torch::Tensor& input,
    torch::Tensor& weight,
    torch::Tensor& scale,
    double epsilon);

void fused_add_rms_norm_static_fp8_quant(
    torch::Tensor& out,
    torch::Tensor& input,
    torch::Tensor& residual,
    torch::Tensor& weight,
    torch::Tensor& scale,
    double epsilon);

void silu_and_mul(torch::Tensor& out, torch::Tensor& input);

void silu_and_mul_quant(
    torch::Tensor& out, torch::Tensor& input, torch::Tensor& scale);

void masked_silu_and_mul_quant(
    torch::Tensor& out,
    torch::Tensor& input,
    torch::Tensor& scale,
    const torch::Tensor& valid_token_counts);

void silu_and_mul_per_block_quant(
    torch::Tensor& out,
    torch::Tensor const& input,
    torch::Tensor& scales,
    int64_t group_size,
    std::optional<torch::Tensor> scale_ub,
    bool is_scale_transposed,
    bool scale_ue8m0,
    std::optional<torch::Tensor> expert_scale_desc,
    std::optional<double> swiglu_limit);

void masked_silu_and_mul_per_block_quant(
    torch::Tensor& out,
    torch::Tensor const& input,
    torch::Tensor& scales,
    int64_t group_size,
    const torch::Tensor& valid_token_counts,
    std::optional<torch::Tensor> scale_ub,
    bool is_scale_transposed,
    bool scale_ue8m0,
    std::optional<double> swiglu_limit);

void silu_and_mul_mxfp4_quant(
    torch::Tensor& out,
    torch::Tensor const& input,
    torch::Tensor& scales,
    int64_t group_size,
    double eps,
    std::optional<double> swiglu_limit);

void sigmoid_and_mul_per_block_quant(
    torch::Tensor& out,
    torch::Tensor const& input,
    torch::Tensor const& gate,
    torch::Tensor& scales,
    int64_t group_size,
    bool is_scale_transposed,
    bool scale_ue8m0);

void mul_and_silu(torch::Tensor& out, torch::Tensor& input);

void gelu_and_mul(torch::Tensor& out, torch::Tensor& input);

void gelu_tanh_and_mul(torch::Tensor& out, torch::Tensor& input);

void situ_and_mul(
    torch::Tensor& out, torch::Tensor& input, double beta, double linear_beta);

void fused_gelu_mxfp8_quant(
    torch::Tensor& out,
    const torch::Tensor& input,
    torch::Tensor& scales,
    int64_t group_size,
    const std::string& approximate,
    bool is_scale_transposed);

void fatrelu_and_mul(
    torch::Tensor& out, torch::Tensor& input, double threshold);

void gelu_fast(torch::Tensor& out, torch::Tensor& input);

void gelu_new(torch::Tensor& out, torch::Tensor& input);

void gelu_quick(torch::Tensor& out, torch::Tensor& input);

void rotary_embedding(
    torch::Tensor& positions,
    torch::Tensor& query,
    std::optional<torch::Tensor> key,
    int64_t head_size,
    torch::Tensor& cos_sin_cache,
    bool is_neox);

void fused_qk_norm_rope(
    torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t num_heads_v,
    int64_t head_dim,
    double eps,
    torch::Tensor& q_weight,
    torch::Tensor& k_weight,
    torch::Tensor& cos_sin_cache,
    bool is_neox,
    torch::Tensor& position_ids,
    int64_t forced_token_heads_per_warp);

void reshape_and_cache(
    torch::Tensor& key,
    torch::Tensor& value,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    torch::Tensor& slot_mapping,
    const std::string& kv_cache_dtype,
    torch::Tensor& k_scale,
    torch::Tensor& v_scale);

void reshape_and_cache_flash(
    torch::Tensor& key,
    torch::Tensor& value,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    torch::Tensor& slot_mapping,
    const std::string& kv_cache_dtype,
    torch::Tensor& k_scale,
    torch::Tensor& v_scale);

void mla_norm_rope_cache(
    torch::Tensor kv_c,
    torch::Tensor weight,
    torch::Tensor norm_out,
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor positions,
    torch::Tensor cos_sin,
    torch::Tensor kv_cache,
    torch::Tensor slot_mapping,
    double epsilon,
    const std::string& cache_dtype);

void concat_and_cache_mla(
    torch::Tensor& kv_c,
    torch::Tensor& k_pe,
    torch::Tensor& kv_cache,
    torch::Tensor& slot_mapping,
    const std::string& kv_cache_dtype,
    torch::Tensor& scale,
    bool skip_scale);

void gather_cache(
    torch::Tensor const& src_cache,    // [NUM_BLOCKS, BLOCK_SIZE, ENTRIES...]
    torch::Tensor const& dst,          // [TOT_TOKENS, ENTRIES...]
    torch::Tensor const& block_table,  // [BATCH, BLOCK_INDICES]
    torch::Tensor const& cu_seq_lens,  // [BATCH+1]
    int64_t batch_size,
    std::optional<torch::Tensor> seq_starts = std::nullopt);

void cp_gather_cache(
    torch::Tensor const& src_cache,
    torch::Tensor const& dst,
    torch::Tensor const& block_table,
    torch::Tensor const& cu_seq_lens,
    int64_t batch_size,
    std::optional<torch::Tensor> seq_starts = std::nullopt);

void cp_gather_and_upconvert_fp8_kv_cache(
    torch::Tensor const& src_cache,         // [NUM_BLOCKS, BLOCK_SIZE, 656]
    torch::Tensor const& dst,               // [TOT_TOKENS, 576]
    torch::Tensor const& block_table,       // [BATCH, BLOCK_INDICES]
    torch::Tensor const& workspace_starts,  // [BATCH]
    int64_t batch_size,
    std::optional<torch::Tensor> seq_starts = std::nullopt,
    std::optional<torch::Tensor> host_cache = std::nullopt,
    std::optional<torch::Tensor> host_row_ids = std::nullopt,
    std::optional<torch::Tensor> device_row_ids = std::nullopt);
void dequantize_and_gather_k_cache(
    torch::Tensor& out,             // [batch, max_tokens, 512]
    torch::Tensor const& k_cache,   // [num_blocks, block_bytes] uint8
    torch::Tensor const& seq_lens,  // [batch]
    const std::optional<torch::Tensor>& gather_lens,  // [batch] or None
    torch::Tensor const& block_table,  // [batch, max_blocks_per_seq]
    int64_t block_size,
    int64_t offset,
    // -1 (default) auto-detects the layout from k_cache.size(1) / block_size
    // (584 = V4, 528 = V4.1 MXFP8); pass explicitly to override/validate.
    int64_t bytes_per_token = -1);

void indexer_k_quant_and_cache(
    torch::Tensor& k,             // [num_tokens, head_dim]
    torch::Tensor& kv_cache,      // [num_blocks, block_size, cache_stride]
    torch::Tensor& slot_mapping,  // [num_tokens]
    int64_t quant_block_size,     // quantization block size
    const std::string& scale_fmt);

void cp_gather_indexer_k_quant_cache(
    const torch::Tensor& kv_cache,  // [num_blocks, block_size, cache_stride]
    torch::Tensor& dst_k,           // [num_tokens, head_dim]
    torch::Tensor& dst_scale,  // [num_tokens, head_dim / quant_block_size * 4]
    const torch::Tensor& block_table,  // [batch_size, num_blocks]
    const torch::Tensor& cu_seq_lens   // [batch_size + 1]
);

void gather_and_maybe_dequant_cache(
    torch::Tensor const& src_cache,     // [NUM_BLOCKS, BLOCK_SIZE, ENTRIES...]
    torch::Tensor const& dst,           // [TOT_TOKENS, ENTRIES...]
    torch::Tensor const& block_table,   // [BATCH, BLOCK_INDICES]
    torch::Tensor const& cu_seq_lens,   // [BATCH+1]
    torch::Tensor const& token_to_seq,  // [MAX_TOKEN_ACROSS_CHUNKS]
    int64_t num_tokens,
    const std::string& kv_cache_dtype,
    torch::Tensor const& scale,
    std::optional<torch::Tensor> seq_starts = std::nullopt);

void static_scaled_fp8_quant(
    torch::Tensor& out,
    torch::Tensor const& input,
    torch::Tensor const& scale,
    std::optional<std::tuple<int64_t, int64_t>> group_shape = std::nullopt);

void dynamic_scaled_fp8_quant(
    torch::Tensor& out, torch::Tensor const& input, torch::Tensor& scale);

void dynamic_per_token_scaled_fp8_quant(
    torch::Tensor& out,
    torch::Tensor const& input,
    torch::Tensor& scales,
    std::optional<at::Tensor> const& scale_ub);

void per_token_group_quant_fp8(
    const torch::Tensor& input,
    torch::Tensor& output_q,
    torch::Tensor& output_s,
    int64_t group_size,
    double eps,
    double fp8_min,
    double fp8_max,
    bool scale_ue8m0,
    bool dummy_is_scale_transposed = false,
    bool dummy_is_tma_aligned = false,
    const c10::optional<torch::Tensor>& expert_scale_desc = c10::nullopt);

void per_token_group_quant_mxfp4(
    const torch::Tensor& input,
    torch::Tensor& output_q,
    torch::Tensor& output_s,
    int64_t group_size,
    double eps,
    const c10::optional<torch::Tensor>& expert_scale_desc = c10::nullopt);

void silu_and_mul_per_token_group_quant_mxfp4(
    const torch::Tensor& input,
    torch::Tensor& output_q,
    torch::Tensor& output_s,
    int64_t group_size,
    double eps,
    const c10::optional<torch::Tensor>& expert_scale_desc = c10::nullopt,
    std::optional<double> swiglu_limit = std::nullopt);

void swigluoai_and_mul(
    torch::Tensor& out,
    torch::Tensor& input,
    double alpha = 1.702,
    double limit = 7.0);

void relu2_no_mul(torch::Tensor& out, torch::Tensor& input);

void swiglustep_and_mul(
    torch::Tensor& out, torch::Tensor& input, double limit = 7.0);

void masked_moe_activation(
    torch::Tensor& out,
    torch::Tensor& input,
    const torch::Tensor& valid_token_counts,
    const std::string& activation,
    double clamp_limit = 0.0,
    double alpha = 1.0,
    double beta = 0.0,
    double situ_beta = 1.0,
    double situ_linear_beta = -1.0);

void silu_and_mul_with_clamp(
    torch::Tensor& out,
    torch::Tensor& input,
    double limit,
    double alpha = 1.0,
    double beta = 0.0);

torch::Tensor get_xpu_view_from_cpu_tensor(torch::Tensor& cpu_tensor);

// Just for unittest
void convert_fp8(
    torch::Tensor& dst,
    const torch::Tensor& src,
    const double scale,
    const std::string& kv_cache_dtype);

void swap_blocks(
    torch::Tensor& src,
    torch::Tensor& dst,
    int64_t block_size_in_bytes,
    const torch::Tensor& block_mapping);

void swap_blocks_batch(
    const torch::Tensor& src_ptrs,
    const torch::Tensor& dst_ptrs,
    const torch::Tensor& sizes,
    bool snapshot_src);

std::tuple<int64_t, int64_t> memcpy_batch_async(
    const torch::Tensor& dst_ptrs,
    const torch::Tensor& src_ptrs,
    const torch::Tensor& sizes,
    int64_t src_access_order);

void hisparse_resolve_residency(
    const torch::Tensor& host_cache,
    torch::Tensor& hot_cache,
    const torch::Tensor& hot_block_table,
    const torch::Tensor& global_indices,
    torch::Tensor& hot_indices,
    torch::Tensor& device_global_indices,
    torch::Tensor& lru_slots,
    const std::optional<torch::Tensor>& request_state_indices,
    int64_t region_stride,
    int64_t max_union_rows,
    const std::optional<torch::Tensor>& stats,
    const std::optional<torch::Tensor>& attention_indices,
    int64_t attention_block_stride,
    const std::optional<torch::Tensor>& request_ids,
    const std::optional<torch::Tensor>& source_block_table,
    int64_t source_block_size,
    const std::optional<torch::Tensor>& valid_counts,
    const std::optional<torch::Tensor>& swap_host_physical_rows,
    const std::optional<torch::Tensor>& swap_device_physical_rows,
    const std::optional<torch::Tensor>& swap_counts,
    const std::optional<torch::Tensor>& resident_block_table,
    int64_t resident_block_size,
    const std::optional<torch::Tensor>& num_valid_rows);

void hisparse_invalidate_written_slots(
    const torch::Tensor& device_global_indices_ptrs,
    const torch::Tensor& request_state_indices,
    const torch::Tensor& req_id_per_token,
    const torch::Tensor& written_slots,
    int64_t num_state_rows,
    int64_t region_stride);

void hisparse_gather_plan(
    const torch::Tensor& host_cache,
    torch::Tensor& hot_cache,
    const torch::Tensor& global_indices,
    const torch::Tensor& hot_indices,
    const torch::Tensor& miss_mask);

void hisparse_gather_compact(
    const torch::Tensor& host_cache,
    torch::Tensor& hot_cache,
    const torch::Tensor& miss_global_indices,
    const torch::Tensor& miss_hot_indices,
    const torch::Tensor& miss_counts);

void top_k_per_row_decode(
    const torch::Tensor& logits,
    int64_t next_n,
    const torch::Tensor& seqLens,
    torch::Tensor& indices,
    int64_t numRows,
    int64_t stride0,
    int64_t stride1,
    int64_t topK);

void persistent_topk(
    const torch::Tensor& logits,
    const torch::Tensor& lengths,
    torch::Tensor& output,
    torch::Tensor& workspace,
    int64_t topK,
    int64_t maxSeqLen);

void top_k_per_row_prefill(
    const torch::Tensor& logits,
    const torch::Tensor& rowStarts,
    const torch::Tensor& rowEnds,
    torch::Tensor& indices,
    int64_t numRows,
    int64_t stride0,
    int64_t stride1,
    int64_t topK);

// DeepSeek-V4 DSA fused top-k transform ops (port of sglang CUDA kernels).
void topk_transform_ragged(
    torch::Tensor& scores,
    const torch::Tensor& seq_lens,
    torch::Tensor& out_indices,
    const torch::Tensor& out_offsets,
    const std::optional<torch::Tensor>& row_starts);

void topk_transform_paged(
    const torch::Tensor& scores,
    const torch::Tensor& seq_lens,
    const std::optional<torch::Tensor>& page_table,
    torch::Tensor& out_indices,
    int64_t page_size,
    const std::optional<torch::Tensor>& out_raw_indices);

void topk_transform_sparse(
    const torch::Tensor& logits,
    const torch::Tensor& valid_lens,
    const torch::Tensor& blocks,
    torch::Tensor& out_indices,
    int64_t block_size);

// DSA top-k v2: direct SYCL port of sglang CUDA kernels (csrc/dsa_topk/).
void dsa_topk_paged(
    const torch::Tensor& scores,
    const torch::Tensor& seq_lens,
    const std::optional<torch::Tensor>& page_table,
    torch::Tensor& out_indices,
    int64_t page_size,
    const std::optional<torch::Tensor>& out_raw_indices);

void dsa_topk_ragged(
    torch::Tensor& scores,
    const torch::Tensor& seq_lens,
    torch::Tensor& out_indices,
    const torch::Tensor& out_offsets,
    const std::optional<torch::Tensor>& row_starts);

void dsa_topk_sparse(
    const torch::Tensor& logits,
    const torch::Tensor& valid_lens,
    const torch::Tensor& blocks,
    torch::Tensor& out_indices,
    int64_t block_size);

void xpu_memcpy_sync(
    int64_t dst_ptr,
    int64_t src_ptr,
    int64_t n_bytes,
    int64_t kind,
    int64_t device = -1);

bool xpu_host_register(int64_t ptr, int64_t n_bytes);

bool xpu_host_unregister(int64_t ptr);

torch::Tensor xpu_host_alloc(int64_t n_bytes);

void merge_attn_states(
    torch::Tensor& output,
    std::optional<torch::Tensor> output_lse,
    const torch::Tensor& prefix_output,
    const torch::Tensor& prefix_lse,
    const torch::Tensor& suffix_output,
    const torch::Tensor& suffix_lse,
    std::optional<int64_t> prefill_tokens_with_context = std::nullopt,
    const std::optional<torch::Tensor>& output_scale = std::nullopt);

// LongCat n-gram embedding index kernel (see ngram_embedding_kernels.cpp).
void ngram_compute_n_gram_ids(
    int64_t ne_n,
    int64_t ne_k,
    torch::Tensor& ne_weights,
    torch::Tensor& ne_mods,
    torch::Tensor& exclusive_ne_embedder_size_sums,
    torch::Tensor& exclusive_req_len_sums,
    torch::Tensor& ne_token_table,
    torch::Tensor& row_indices,
    torch::Tensor& column_starts,
    torch::Tensor& n_gram_ids);

std::tuple<int64_t, int64_t> getMemoryInfo(int64_t device_index);
