#pragma once

#include <torch/all.h>

/**
 * Make sure the shape of A and B is correctly setting before calling below gemm
 * method implemented with OneDNN.
 *  A should be one of [b, m, k] and [m, k] or [m, k//2] in fp4 precision
 *  B should be [k, n] or [k//8, n] in int4 precision, where [k//8, n] indicates
 * a packed representation with 8 int4 values packed into one byte along the k
 * dimension.
 */
// Computes A @ B into a newly allocated output tensor using `out_dtype`
// (defaulting to fp16).
torch::Tensor fp8_gemm(
    const torch::Tensor& A,
    const torch::Tensor& B,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& A_scale_,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_);

// Same as fp8_gemm, but writes the result in place into `out` (its dtype,
// shape and device must already match A/B) and returns `out` itself.
torch::Tensor fp8_gemm_out(
    torch::Tensor out,
    const torch::Tensor& A,
    const torch::Tensor& B,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& A_scale_,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_);

torch::Tensor fp8_bmm(
    const torch::Tensor& A,
    const torch::Tensor& B,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& A_scale_,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_);

torch::Tensor fp8_gemm_w8a16(
    const torch::Tensor& A,
    const torch::Tensor& B,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_);

torch::Tensor fp4_gemm(
    const torch::Tensor& A,
    const torch::Tensor& B,
    const torch::Tensor& A_scale,
    const torch::Tensor& B_scale,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& bias);

torch::Tensor int4_gemm_w4a16(
    const torch::Tensor& A_,
    const torch::Tensor& B,
    const std::optional<torch::Tensor>& bias,
    const torch::Tensor& B_scale,
    const torch::Tensor& B_zp,
    int64_t group_size,
    const std::optional<torch::Tensor>& g_idx);

torch::Tensor int4_gemm_w4a8(
    const torch::Tensor& A_,
    const torch::Tensor& A_scale,
    const torch::Tensor& A_zp,
    const torch::Tensor& B,
    const torch::Tensor& B_scale,
    const torch::Tensor& B_zp,
    int64_t group_size,
    const std::optional<torch::Tensor>& g_idx,
    const std::optional<torch::Tensor>& bias);

#ifdef VLLM_MOE_ENABLED
torch::Tensor cutlass_grouped_gemm_interface(
    torch::Tensor ptr_A,
    const c10::optional<at::Tensor>& ptr_A_scale,
    torch::Tensor ptr_B,
    const c10::optional<at::Tensor>& ptr_B_scale,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    const std::string& scheduler,
    int64_t num_tokens,
    bool b_prepacked,
    const c10::optional<at::Tensor>& expert_plan,
    bool expert_plan_ready);

void moe_shared_fused_decode_interface(
    torch::Tensor& output,
    const torch::Tensor& x,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& w13,
    const torch::Tensor& w13_scale,
    const torch::Tensor& w2,
    const torch::Tensor& w2_scale,
    const torch::Tensor& shared_w13,
    const torch::Tensor& shared_w13_scale,
    const torch::Tensor& shared_w2,
    const torch::Tensor& shared_w2_scale,
    const torch::Tensor& shared_gate,
    torch::Tensor& ws,
    int64_t tile_m);
#endif

std::tuple<at::Tensor, at::Tensor> deepseek_scaling_rope(
    const at::Tensor& positions,
    const at::Tensor& query,
    const at::Tensor& key,
    const c10::optional<at::Tensor>& offsets_opt,
    const at::Tensor& cos_sin_cache,
    int64_t rotary_dim,
    bool is_neox);

void fused_kv_compress_norm_rope_insert_sparse_attn(
    const torch::Tensor& state_cache,
    const torch::Tensor& token_to_req_indices,
    const torch::Tensor& positions,
    const torch::Tensor& slot_mapping,
    const torch::Tensor& block_table,
    const torch::Tensor& rms_norm_weight,
    double rms_norm_eps,
    const torch::Tensor& cos_sin_cache,
    torch::Tensor& k_cache,
    const torch::Tensor& kv_slot_mapping,
    int64_t kv_cache_block_size,
    int64_t compress_ratio,
    int64_t overlap,
    int64_t rope_head_dim,
    int64_t token_stride,
    int64_t scale_dim,
    int64_t kv_block_stride);
torch::Tensor fused_rope_norm_store_kv_fp8(
    const torch::Tensor& qkv,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    const torch::Tensor& slot_mapping,
    torch::Tensor& out_q,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    const torch::Tensor& k_scale,
    const torch::Tensor& v_scale,
    std::optional<torch::Tensor> q_norm_weight,
    std::optional<torch::Tensor> k_norm_weight,
    int64_t qk_norm_policy,
    bool use_fp8);

void multimodal_rotary_embedding(
    torch::Tensor& positions,  // [num_mrope_sections, num_tokens]
    torch::Tensor& query,
    std::optional<torch::Tensor> key,
    int64_t head_size,
    torch::Tensor& cos_sin_cache,  // [max_position, rot_dim]
    bool is_neox,
    std::vector<int64_t> mrope_section,  // host int list [num_mrope_sections]
    bool mrope_interleaved);

void apply_rotary_emb(
    torch::Tensor& output,  // [num_tokens, num_heads, head_size]
    torch::Tensor& input,   // [num_tokens, num_heads, head_size]
    torch::Tensor& cos,     // [num_tokens, rot_dim/2]
    torch::Tensor& sin,     // [num_tokens, rot_dim/2]
    bool is_neox);

void deepseek_qnorm_rope_kv_insert(
    torch::Tensor& q,
    const torch::Tensor& kv,
    torch::Tensor& cache,
    const torch::Tensor& slot_mapping,
    const torch::Tensor& position_ids,
    const torch::Tensor& cos_sin_cache,
    double eps,
    int64_t block_size,
    const std::string& kv_cache_dtype);

torch::Tensor deepseek_inv_rope_bf16(
    const torch::Tensor& attn_output,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    int64_t n_groups,
    int64_t heads_per_group,
    int64_t nope_dim,
    int64_t rope_dim);

std::tuple<torch::Tensor, torch::Tensor> deepseek_inv_rope_fp8_quant(
    const torch::Tensor& attn_output,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    int64_t n_groups,
    int64_t heads_per_group,
    int64_t nope_dim,
    int64_t rope_dim,
    bool use_mxfp8);

#ifdef VLLM_MHC_ENABLED
std::tuple<at::Tensor, at::Tensor, at::Tensor> mhc_pre(
    const at::Tensor& residual,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat);

at::Tensor mhc_post(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_layer_mix,
    const at::Tensor& comb_res_mix);

void hc_head_fused(
    const at::Tensor& hs_flat,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    at::Tensor& out,
    double rms_eps,
    double hc_eps);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mhc_fused_post_pre(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_layer_mix,
    const at::Tensor& comb_res_mix,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat);
#endif

#ifdef VLLM_GDN_ENABLED
std::vector<torch::Tensor> causal_conv1d_spec(
    torch::Tensor& z,
    const torch::Tensor& projected_states_qkvz,
    const torch::Tensor& projected_states_ba,
    const int64_t num_k_heads,
    const int64_t num_v_heads,
    const int64_t head_k_dim,
    const int64_t head_v_dim,
    torch::Tensor& conv_state,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    const std::string& activation,
    const int64_t num_prefills,
    const int64_t num_decodes,
    const int64_t num_spec_decodes,
    const torch::Tensor& spec_query_start_loc,
    const torch::Tensor& spec_token_indx,
    const torch::Tensor& spec_state_indices_tensor,
    const torch::Tensor& num_accepted_tokens,
    const int64_t num_actual_tokens,
    const int64_t tp_size,
    const bool reorder_input);

std::vector<torch::Tensor> causal_conv1d_non_spec(
    torch::Tensor& z,
    const torch::Tensor& projected_states_qkvz,
    const torch::Tensor& projected_states_ba,
    const int64_t num_k_heads,
    const int64_t num_v_heads,
    const int64_t head_k_dim,
    const int64_t head_v_dim,
    torch::Tensor& conv_state,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    const std::string& activation,
    const int64_t num_prefills,
    const int64_t num_decodes,
    const int64_t num_spec_decodes,
    const std::optional<torch::Tensor>& has_initial_state,
    const torch::Tensor& non_spec_query_start_loc,
    const std::optional<torch::Tensor>& non_spec_token_indx,
    const torch::Tensor& non_spec_state_indices_tensor,
    const int64_t num_actual_tokens,
    const int64_t tp_size,
    const bool reorder_input,
    const std::optional<torch::Tensor>& checkpoint_offsets,
    const std::optional<torch::Tensor>& checkpoint_state_indices);

void gated_delta_rule_spec(
    torch::Tensor& core_attn_out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const int64_t num_v_heads,
    const int64_t head_v_dim,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const int64_t num_prefills,
    const int64_t num_decodes,
    const int64_t num_spec_decodes,
    const torch::Tensor& spec_query_start_loc,
    const torch::Tensor& spec_token_indx,
    const torch::Tensor& spec_state_indices_tensor,
    const torch::Tensor& num_accepted_tokens,
    const int64_t num_actual_tokens,
    const int64_t tp_size);

void gated_delta_rule_spec_recoverssm(
    torch::Tensor& core_attn_out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const int64_t num_v_heads,
    const int64_t head_v_dim,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& ssm_state,
    torch::Tensor& replay_state,
    const int64_t num_spec_decodes,
    const torch::Tensor& spec_query_start_loc,
    const std::optional<torch::Tensor>& spec_token_indx,
    const torch::Tensor& spec_state_indices_tensor,
    const int64_t null_block_id,
    const int64_t num_actual_tokens,
    const int64_t tp_size);

void gated_delta_rule_non_spec(
    torch::Tensor& core_attn_out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const int64_t num_v_heads,
    const int64_t head_v_dim,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const int64_t num_prefills,
    const int64_t num_decodes,
    const int64_t num_spec_decodes,
    const std::optional<torch::Tensor>& has_initial_state,
    const torch::Tensor& non_spec_query_start_loc,
    const std::optional<torch::Tensor>& non_spec_token_indx,
    const torch::Tensor& non_spec_state_indices_tensor,
    const int64_t num_actual_tokens,
    const int64_t tp_size,
    const std::optional<torch::Tensor>& checkpoint_offsets,
    const std::optional<torch::Tensor>& checkpoint_state_indices);

std::vector<torch::Tensor> kda_causal_conv1d(
    const torch::Tensor& q_proj,
    const torch::Tensor& k_proj,
    const torch::Tensor& v_proj,
    torch::Tensor& conv_state,
    const torch::Tensor& q_conv_weight,
    const torch::Tensor& k_conv_weight,
    const torch::Tensor& v_conv_weight,
    const int64_t num_prefills,
    const int64_t num_decodes,
    const int64_t num_spec_decodes,
    const std::optional<torch::Tensor>& has_initial_state,
    const std::optional<torch::Tensor>& non_spec_query_start_loc,
    const std::optional<torch::Tensor>& non_spec_token_indx,
    const std::optional<torch::Tensor>& non_spec_state_indices,
    const std::optional<torch::Tensor>& spec_query_start_loc,
    const std::optional<torch::Tensor>& spec_token_indx,
    const std::optional<torch::Tensor>& spec_state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int64_t num_actual_tokens);

void kda_gated_delta_rule(
    torch::Tensor& core_attn_out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_gate,
    const torch::Tensor& raw_beta,
    torch::Tensor& recurrent_state,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const int64_t num_prefills,
    const int64_t num_decodes,
    const int64_t num_spec_decodes,
    const std::optional<torch::Tensor>& has_initial_state,
    const std::optional<torch::Tensor>& non_spec_query_start_loc,
    const std::optional<torch::Tensor>& non_spec_token_indx,
    const std::optional<torch::Tensor>& non_spec_state_indices,
    const std::optional<torch::Tensor>& spec_query_start_loc,
    const std::optional<torch::Tensor>& spec_token_indx,
    const std::optional<torch::Tensor>& spec_state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int64_t num_actual_tokens,
    const std::optional<double>& gate_lower_bound);

void kda_attention(
    torch::Tensor& core_attn_out,
    const torch::Tensor& q_proj,
    const torch::Tensor& k_proj,
    const torch::Tensor& v_proj,
    const torch::Tensor& raw_gate,
    const torch::Tensor& raw_beta,
    torch::Tensor& conv_state,
    torch::Tensor& recurrent_state,
    const torch::Tensor& q_conv_weight,
    const torch::Tensor& k_conv_weight,
    const torch::Tensor& v_conv_weight,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const int64_t num_prefills,
    const int64_t num_decodes,
    const int64_t num_spec_decodes,
    const std::optional<torch::Tensor>& has_initial_state,
    const std::optional<torch::Tensor>& non_spec_query_start_loc,
    const std::optional<torch::Tensor>& non_spec_token_indx,
    const std::optional<torch::Tensor>& non_spec_state_indices,
    const std::optional<torch::Tensor>& spec_query_start_loc,
    const std::optional<torch::Tensor>& spec_token_indx,
    const std::optional<torch::Tensor>& spec_state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int64_t num_actual_tokens,
    const std::optional<double>& gate_lower_bound);

// Legacy fused entry point kept for API backward compatibility. Internally
// chains causal_conv1d and gated_delta_rule to reproduce the original
// gdn_attention behavior.
void gdn_attention(
    torch::Tensor& core_attn_out,
    torch::Tensor& z,
    const torch::Tensor& projected_states_qkvz,
    const torch::Tensor& projected_states_ba,
    const int64_t num_k_heads,
    const int64_t num_v_heads,
    const int64_t head_k_dim,
    const int64_t head_v_dim,
    torch::Tensor& conv_state,
    torch::Tensor& ssm_state,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    const std::string& activation,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const int64_t num_prefills,
    const int64_t num_decodes,
    const int64_t num_spec_decodes,
    const std::optional<torch::Tensor>& has_initial_state,
    const std::optional<torch::Tensor>& non_spec_query_start_loc,
    const std::optional<torch::Tensor>& non_spec_token_indx,
    const std::optional<torch::Tensor>& non_spec_state_indices_tensor,
    const std::optional<torch::Tensor>& spec_query_start_loc,
    const std::optional<torch::Tensor>& spec_token_indx,
    const std::optional<torch::Tensor>& spec_state_indices_tensor,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const int64_t num_actual_tokens,
    const int64_t tp_size,
    const bool reorder_input,
    const std::optional<torch::Tensor>& checkpoint_offsets,
    const std::optional<torch::Tensor>& checkpoint_state_indices);
#endif

bool is_bmg_g21(int64_t device_index);

bool is_bmg_g31(int64_t device_index);

bool is_bmg(int64_t device_index);

bool is_pvc(int64_t device_index);

bool is_xe2_arch(int64_t device_index);

bool is_xe3_arch(int64_t device_index);

bool is_xe3p_arch(int64_t device_index);

bool is_cri(int64_t device_index);

bool is_nvl_p(int64_t device_index);

void exponential_2d_(
    torch::Tensor& tensor,
    torch::Tensor& seeds,  // CPU [2] shared
    const double lambda);

void topk_topp_sampler(
    torch::Tensor& random_sampled,
    const std::optional<torch::Tensor>& logits_to_return,
    torch::Tensor& logits,
    const std::optional<torch::Tensor>& k,
    const std::optional<torch::Tensor>& p,
    const std::string& logprobs_mode,
    torch::Tensor& seeds,  // CPU [2] shared or XPU [batch_size, 2] per-row
    const double lambda);

#ifdef VLLM_MQA_LOGITS_ENABLED
torch::Tensor fp8_mqa_logits(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& kv_scales,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke);

torch::Tensor fp8_paged_mqa_logits(
    const torch::Tensor& q_fp8,
    const torch::Tensor& kv_cache_fp8,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_tables,
    const c10::optional<at::Tensor>& schedule_metadata,
    int64_t max_model_len);
#endif

std::string get_onednn_version();

void deepseek_fused_indexer_q_rope_fp8(
    const torch::Tensor& q,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& index_weights,
    double softmax_scale,
    double head_scale,
    torch::Tensor& q_fp8,
    torch::Tensor& weights_out);

void deepseek_fused_indexer_q_rope_mxfp4(
    const torch::Tensor& q,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& index_weights,
    double softmax_scale,
    double head_scale,
    torch::Tensor& packed_out,
    torch::Tensor& scales_out,
    torch::Tensor& weights_out);

void fused_input_norm(
    torch::Tensor& out,
    torch::Tensor& input,
    torch::Tensor& weight,
    torch::Tensor& bias);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compact_sampling_mask(
    const torch::Tensor& logits,
    const torch::Tensor& cu_num_logits,
    const torch::Tensor& num_sampled_tokens,
    int64_t max_num_kept,
    int64_t max_compact_support,
    int64_t rows_per_request);

int64_t vmm_granularity(int64_t device_index, bool exportable);
int64_t vmm_reserve(int64_t size);
void vmm_free_reserved(int64_t ptr, int64_t size);
int64_t vmm_create(int64_t size, int64_t device_index, bool exportable);
int64_t vmm_export_fd(int64_t handle);
int64_t vmm_import_fd(int64_t fd, int64_t size, int64_t device_index);
void vmm_map(int64_t ptr, int64_t size, int64_t handle);
void vmm_set_access(int64_t ptr, int64_t size, int64_t device_index);
void vmm_unmap(int64_t ptr, int64_t size);
void vmm_release(int64_t handle);
torch::Tensor
vmm_tensor_from_ptr(int64_t ptr, int64_t num_bytes, int64_t device_index);
torch::Tensor vmm_owning_tensor(
    int64_t ptr, int64_t size, int64_t device_index, int64_t handle);
