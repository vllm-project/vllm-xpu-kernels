#include "core/registration.h"
#include "xpu/ops.h"
#ifdef VLLM_MOE_ENABLED
  #include "xpu/grouped_gemm/grouped_gemm_interface.h"
  #include "xpu/grouped_gemm/moe_shared_fused_interface.h"
#endif
#include "xpu/qwen4_exp/qwen4_exp_ops.h"
#include "xpu/lora/lora_ops.h"

#include <torch/library.h>
#include <torch/version.h>

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, xpu_ops) {
  at::Tag stride_tag = at::Tag::needs_fixed_stride_order;

  // fp8_gemm is exposed as two schemas sharing one C++ implementation:
  // a pure functional variant, and an explicit out-variant. Keeping the
  // mutable `out` out of the functional schema is required for
  // torch.compile: a `Tensor(a!)?` argument makes functionalization wrap
  // every call in `auto_functionalized`, which Inductor cannot decompose
  // for optional mutable tensors.
  xpu_ops.def(
      "fp8_gemm(Tensor A, Tensor B, ScalarType? out_dtype, Tensor? A_scale_, "
      "Tensor? B_scale_, Tensor? bias_) -> Tensor");
  xpu_ops.impl("fp8_gemm", torch::kXPU, &fp8_gemm);

  // Writes the result in place into `out` (whose shape and device must
  // already match A/B) and returns it.
  xpu_ops.def(
      "fp8_gemm_out(Tensor(a!) out, Tensor A, Tensor B, ScalarType? out_dtype, "
      "Tensor? A_scale_, Tensor? B_scale_, Tensor? bias_) -> Tensor");
  xpu_ops.impl("fp8_gemm_out", torch::kXPU, &fp8_gemm_out);

  xpu_ops.def(
      "fp8_bmm(Tensor A, Tensor B, ScalarType? out_dtype, Tensor? A_scale_, "
      "Tensor? B_scale_, Tensor? bias_) -> Tensor");
  xpu_ops.impl("fp8_bmm", torch::kXPU, &fp8_bmm);

  xpu_ops.def(
      "fp8_gemm_w8a16(Tensor A, Tensor B, Tensor? B_scale_, "
      "Tensor? bias_) -> Tensor");
  xpu_ops.impl("fp8_gemm_w8a16", torch::kXPU, &fp8_gemm_w8a16);

  xpu_ops.def(
      "fp4_gemm(Tensor A, Tensor B, Tensor A_scale, Tensor B_scale, "
      "ScalarType? out_dtype, Tensor? bias_) -> Tensor");
  xpu_ops.impl("fp4_gemm", torch::kXPU, &fp4_gemm);

  xpu_ops.def(
      "int4_gemm_w4a16(Tensor A, Tensor B, Tensor? bias, Tensor B_scale, "
      "Tensor B_zp, int group_size, Tensor? g_idx) -> Tensor");
  xpu_ops.impl("int4_gemm_w4a16", torch::kXPU, &int4_gemm_w4a16);

  xpu_ops.def(
      "int4_gemm_w4a8(Tensor A_, Tensor A_scale, Tensor A_zp, Tensor B, "
      "Tensor B_scale, Tensor B_zp, int group_size, Tensor? g_idx, Tensor? "
      "bias) -> Tensor");
  xpu_ops.impl("int4_gemm_w4a8", torch::kXPU, &int4_gemm_w4a8);

#ifdef VLLM_MOE_ENABLED
  xpu_ops.def(
      "cutlass_grouped_gemm_interface(Tensor ptr_A, Tensor? ptr_A_scale, "
      "Tensor ptr_B, Tensor? ptr_B_scale, Tensor? ptr_bias, Tensor(a!) "
      "ptr_D, Tensor rows_per_expert, int N, int K, int num_experts, str "
      "scheduler=\"default\", int num_tokens=0, bool b_prepacked=False, "
      "Tensor(b!)? expert_plan=None, bool expert_plan_ready=False) -> "
      "Tensor(a)");
  xpu_ops.impl(
      "cutlass_grouped_gemm_interface",
      torch::kXPU,
      &cutlass_grouped_gemm_interface);

  // The MoE down projection (w2): same signature, its own kernels.
  xpu_ops.def(
      "cutlass_grouped_gemm_w2_interface(Tensor ptr_A, Tensor? ptr_A_scale, "
      "Tensor ptr_B, Tensor? ptr_B_scale, Tensor? ptr_bias, Tensor(a!) "
      "ptr_D, Tensor rows_per_expert, int N, int K, int num_experts, str "
      "scheduler=\"default\", int num_tokens=0, bool b_prepacked=False, "
      "Tensor(b!)? expert_plan=None, bool expert_plan_ready=False) -> "
      "Tensor(a)");
  xpu_ops.impl(
      "cutlass_grouped_gemm_w2_interface",
      torch::kXPU,
      &cutlass_grouped_gemm_w2_interface);

  // K atoms per prepack group of the Xe3P grouped GEMM weights of a dtype, 0
  // when the kernel reads them unpacked (or Xe3P is not built).
  xpu_ops.def("xe3_grouped_gemm_b_prepack_group(str dtype) -> int");
  xpu_ops.impl(
      "xe3_grouped_gemm_b_prepack_group", &xe3_grouped_gemm_b_prepack_group);

  // Fused gate/up: grouped gemm1 (w13 = gate+up, 2*inter-wide) with the
  // gate/up activation folded into the epilogue; writes the activated
  // inter-wide output. Xe3P only; `activation` is the MoEActivationKind enum
  // (0 silu, 1 gelu, 2 gelu_tanh, 3 swigluoai, 4 relu2_no_mul, 5 swiglustep).
  xpu_ops.def(
      "cutlass_grouped_gemm_gate_up_interface(Tensor ptr_A, Tensor? "
      "ptr_A_scale, Tensor ptr_B, Tensor? ptr_B_scale, Tensor? ptr_bias, "
      "Tensor(a!) ptr_D, Tensor rows_per_expert, int inter, int K, int "
      "num_experts, int activation, float clamp_limit=0.0, str "
      "scheduler=\"default\", int num_tokens=0, bool b_prepacked=False, "
      "Tensor(b!)? ptr_D_scale=None, int routed_rows=0) -> Tensor(a)");
  xpu_ops.impl(
      "cutlass_grouped_gemm_gate_up_interface",
      torch::kXPU,
      &cutlass_grouped_gemm_gate_up_interface);

  // Comma-separated "dtype:activation:clamp" list of the fused gate/up kernels
  // this build compiled (empty on non-Xe3P builds). dtype is the recipe
  // string, activation the MoEActivationKind int, clamp 0|1. The Python fused
  // path uses it to fall back to the non-fused kernel for triples not in the
  // whitelist.
  xpu_ops.def("cutlass_grouped_gemm_gate_up_supported() -> str");
  xpu_ops.impl(
      "cutlass_grouped_gemm_gate_up_supported",
      &cutlass_grouped_gemm_gate_up_supported_interface);

  #ifdef VLLM_XPU_ENABLE_XE2
  // Fused routed + shared-expert MoE for small-M decode (fp16/bf16 activations,
  // fp8-e4m3 per-tensor weights). tile_m = 0 selects the tile by M.
  xpu_ops.def(
      "moe_shared_fused_decode_interface(Tensor(a!) output, Tensor x, "
      "Tensor topk_ids, Tensor topk_weights, Tensor w13, Tensor w13_scale, "
      "Tensor w2, Tensor w2_scale, Tensor shared_w13, Tensor "
      "shared_w13_scale, Tensor shared_w2, Tensor shared_w2_scale, Tensor "
      "shared_gate, Tensor(b!) ws, int tile_m=0) -> ()");
  xpu_ops.impl(
      "moe_shared_fused_decode_interface",
      torch::kXPU,
      &moe_shared_fused_decode_interface);
  #endif
#endif

  xpu_ops.def(
      "deepseek_scaling_rope(Tensor! positions, Tensor! query, Tensor! key, "
      "Tensor? offsets_opt, Tensor! cos_sin_cache, int rotary_dim, bool "
      "is_neox_style) "
      "-> (Tensor, Tensor)");
  xpu_ops.impl("deepseek_scaling_rope", torch::kXPU, &deepseek_scaling_rope);

  xpu_ops.def(
      "fused_kv_compress_norm_rope_insert_sparse_attn(Tensor state_cache, "
      "Tensor token_to_req_indices, "
      "Tensor positions, Tensor slot_mapping, Tensor block_table, "
      "Tensor rms_norm_weight, float rms_norm_eps, Tensor cos_sin_cache, "
      "Tensor! k_cache, Tensor kv_slot_mapping, int kv_cache_block_size, "
      "int compress_ratio, int overlap, int rope_head_dim, int token_stride, "
      "int scale_dim, int kv_block_stride) -> ()");
  xpu_ops.impl(
      "fused_kv_compress_norm_rope_insert_sparse_attn",
      torch::kXPU,
      &fused_kv_compress_norm_rope_insert_sparse_attn);
  // Fused QK-Norm + RoPE + KV-Cache-Write + FP8 Q Quantization.
  // Returns q_scale: [num_tokens, num_q_heads] (per-token-per-head).
  xpu_ops.def(
      "fused_rope_norm_store_kv_fp8(Tensor qkv, Tensor cos_sin_cache, "
      "Tensor positions, Tensor! key_cache, Tensor! value_cache, "
      "Tensor slot_mapping, "
      "Tensor! out_q, int num_q_heads, int num_kv_heads, int head_dim, "
      "Tensor k_scale, Tensor v_scale, Tensor? q_norm_weight, "
      "Tensor? k_norm_weight, int qk_norm_policy, bool use_fp8) "
      "-> Tensor");
  xpu_ops.impl(
      "fused_rope_norm_store_kv_fp8",
      torch::kXPU,
      &fused_rope_norm_store_kv_fp8);

  // Multi-modal Rotary Embedding (M-RoPE) — used by e.g. Qwen2-VL.
  // positions has shape [num_mrope_sections, num_tokens]; mrope_section is
  // an int32 device tensor of length num_mrope_sections that partitions the
  // rotation dimensions across positional axes (e.g. time / height / width).
  xpu_ops.def(
      "multimodal_rotary_embedding(Tensor positions, Tensor! query,"
      "                            Tensor!? key, int head_size,"
      "                            Tensor cos_sin_cache, bool is_neox,"
      "                            int[] mrope_section,"
      "                            bool mrope_interleaved=False) -> ()");
  xpu_ops.impl(
      "multimodal_rotary_embedding", torch::kXPU, &multimodal_rotary_embedding);

  // Apply rotary embedding taking cos/sin directly (flash_attn style).
  // For diffusion models where cos/sin are pre-computed externally.
  xpu_ops.def(
      "apply_rotary_emb(Tensor! output, Tensor input,"
      "                 Tensor cos, Tensor sin, bool is_neox) -> ()");
  xpu_ops.impl("apply_rotary_emb", torch::kXPU, &apply_rotary_emb);

  // DeepSeek-V4 fused Q-RMSNorm + GPT-J RoPE + KV cache insert.
  // kv_cache_dtype: "bf16" or "fp8_ds_mla"
  xpu_ops.def(
      "deepseek_qnorm_rope_kv_insert(Tensor! q, Tensor kv,"
      "                              Tensor! cache,"
      "                              Tensor slot_mapping,"
      "                              Tensor position_ids,"
      "                              Tensor cos_sin_cache,"
      "                              float eps, int block_size,"
      "                              str kv_cache_dtype) -> ()");
  xpu_ops.impl(
      "deepseek_qnorm_rope_kv_insert",
      torch::kXPU,
      &deepseek_qnorm_rope_kv_insert);

  // DeepSeek-V4 inverse RoPE (bf16): fused inv GPT-J rotation + group-major
  // layout transform.
  xpu_ops.def(
      "deepseek_inv_rope_bf16(Tensor attn_output, Tensor positions,"
      "                       Tensor cos_sin_cache, int n_groups,"
      "                       int heads_per_group, int nope_dim,"
      "                       int rope_dim) -> Tensor");
  xpu_ops.impl("deepseek_inv_rope_bf16", torch::kXPU, &deepseek_inv_rope_bf16);

  // DeepSeek-V4 fused inverse RoPE + FP8 quantization: inv GPT-J rotation +
  // block-scaled FP8 E4M3 quantization + group-major layout transform.
  // use_mxfp8=False: per-128-block UE8M0 scales as float32.
  // use_mxfp8=True:  per-32-block raw E8M0 scales (float8_e8m0fnu).
  xpu_ops.def(
      "deepseek_inv_rope_fp8_quant(Tensor attn_output, Tensor positions,"
      "                            Tensor cos_sin_cache, int n_groups,"
      "                            int heads_per_group, int nope_dim,"
      "                            int rope_dim, bool use_mxfp8=False)"
      "                            -> (Tensor, Tensor)");
  xpu_ops.impl(
      "deepseek_inv_rope_fp8_quant", torch::kXPU, &deepseek_inv_rope_fp8_quant);

#ifdef VLLM_MHC_ENABLED
  xpu_ops.def(
      "mhc_pre(Tensor residual, Tensor fn, Tensor hc_scale, Tensor hc_base,"
      "        float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,"
      "        float hc_post_mult_value, int sinkhorn_repeat)"
      "        -> (Tensor, Tensor, Tensor)");
  xpu_ops.impl("mhc_pre", torch::kXPU, &mhc_pre);

  xpu_ops.def(
      "mhc_post(Tensor x, Tensor residual, Tensor post_layer_mix,"
      "         Tensor comb_res_mix) -> Tensor");
  xpu_ops.impl("mhc_post", torch::kXPU, &mhc_post);

  xpu_ops.def(
      "hc_head_fused(Tensor hs_flat, Tensor fn, Tensor hc_scale,"
      "              Tensor hc_base, Tensor! out, float rms_eps,"
      "              float hc_eps) -> ()");
  xpu_ops.impl("hc_head_fused", torch::kXPU, &hc_head_fused);

  xpu_ops.def(
      "mhc_fused_post_pre(Tensor x, Tensor residual, Tensor post_layer_mix,"
      "                   Tensor comb_res_mix, Tensor fn, Tensor hc_scale,"
      "                   Tensor hc_base, float rms_eps, float hc_pre_eps,"
      "                   float hc_sinkhorn_eps, float hc_post_mult_value,"
      "                   int sinkhorn_repeat)"
      "                   -> (Tensor, Tensor, Tensor, Tensor)");
  xpu_ops.impl("mhc_fused_post_pre", torch::kXPU, &mhc_fused_post_pre);
#endif

  xpu_ops.def(
      "bgmv_shrink(Tensor! outputs, Tensor inputs, Tensor weights, Tensor "
      "indices, float scale) -> ()");
  xpu_ops.impl("bgmv_shrink", torch::kXPU, &bgmv_shrink);

  xpu_ops.def(
      "bgmv_expand(Tensor! outputs, Tensor inputs, Tensor weights, Tensor "
      "indices, bool add_to_output) -> ()");
  xpu_ops.impl("bgmv_expand", torch::kXPU, &bgmv_expand);

  xpu_ops.def(
      "bgmv_expand_slice(Tensor! outputs, Tensor inputs, Tensor weights, "
      "Tensor indices, int slice_offset, int slice_size, bool add_to_output) "
      "-> ()");
  xpu_ops.impl("bgmv_expand_slice", torch::kXPU, &bgmv_expand_slice);

  xpu_ops.def(
      "lora_shrink(Tensor inputs, Tensor[] lora_a_weights, "
      "Tensor! output_tensor, Tensor lora_indices, float scaling) -> ()");
  xpu_ops.impl("lora_shrink", torch::kXPU, &lora_shrink);

  xpu_ops.def(
      "lora_expand(Tensor inputs, Tensor[] lora_b_weights, "
      "Tensor! output_tensor, Tensor lora_indices, int offset_start, "
      "bool add_inputs) -> ()");
  xpu_ops.impl("lora_expand", torch::kXPU, &lora_expand);

#ifdef VLLM_GDN_ENABLED
  xpu_ops.def(
      "causal_conv1d_spec(Tensor! z, Tensor "
      "projected_states_qkvz, Tensor projected_states_ba,"
      "int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim,"
      "Tensor! conv_state, Tensor conv_weights, Tensor? "
      "conv_bias, str activation,"
      "int num_prefills, int num_decodes, int num_spec_decodes,"
      "Tensor spec_query_start_loc, Tensor spec_token_indx, "
      "Tensor spec_state_indices_tensor, Tensor num_accepted_tokens,"
      "int num_actual_tokens, int tp_size, bool reorder_input) -> Tensor[]");
  xpu_ops.impl("causal_conv1d_spec", torch::kXPU, &causal_conv1d_spec);

  xpu_ops.def(
      "causal_conv1d_non_spec(Tensor! z, Tensor "
      "projected_states_qkvz, Tensor projected_states_ba,"
      "int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim,"
      "Tensor! conv_state, Tensor conv_weights, Tensor? "
      "conv_bias, str activation,"
      "int num_prefills, int num_decodes, int num_spec_decodes, Tensor? "
      "has_initial_state, Tensor non_spec_query_start_loc, Tensor? "
      "non_spec_token_indx, Tensor non_spec_state_indices_tensor,"
      "int num_actual_tokens, int tp_size, bool reorder_input, "
      "Tensor? checkpoint_offsets=None, Tensor? checkpoint_state_indices=None) "
      "-> Tensor[]");
  xpu_ops.impl("causal_conv1d_non_spec", torch::kXPU, &causal_conv1d_non_spec);

  xpu_ops.def(
      "gated_delta_rule_spec(Tensor! core_attn_out,"
      "Tensor q, Tensor k, Tensor v, Tensor b, Tensor a,"
      "int num_v_heads, int head_v_dim,"
      "Tensor A_log, Tensor dt_bias, Tensor! ssm_state,"
      "int num_prefills, int num_decodes, int num_spec_decodes,"
      "Tensor spec_query_start_loc, Tensor spec_token_indx, "
      "Tensor spec_state_indices_tensor, Tensor num_accepted_tokens,"
      "int num_actual_tokens, int tp_size) -> ()");
  xpu_ops.impl("gated_delta_rule_spec", torch::kXPU, &gated_delta_rule_spec);

  xpu_ops.def(
      "gated_delta_rule_spec_recoverssm(Tensor! core_attn_out,"
      "Tensor q, Tensor k, Tensor v, Tensor b, Tensor a,"
      "int num_v_heads, int head_v_dim,"
      "Tensor A_log, Tensor dt_bias, Tensor ssm_state, Tensor! replay_state,"
      "int num_spec_decodes, Tensor spec_query_start_loc, "
      "Tensor? spec_token_indx, Tensor spec_state_indices_tensor,"
      "int null_block_id, int num_actual_tokens, int tp_size) -> ()");
  xpu_ops.impl(
      "gated_delta_rule_spec_recoverssm",
      torch::kXPU,
      &gated_delta_rule_spec_recoverssm);

  xpu_ops.def(
      "gated_delta_rule_non_spec(Tensor! core_attn_out,"
      "Tensor q, Tensor k, Tensor v, Tensor b, Tensor a,"
      "int num_v_heads, int head_v_dim,"
      "Tensor A_log, Tensor dt_bias, Tensor! ssm_state,"
      "int num_prefills, int num_decodes, int num_spec_decodes, Tensor? "
      "has_initial_state, Tensor non_spec_query_start_loc, Tensor? "
      "non_spec_token_indx, Tensor non_spec_state_indices_tensor,"
      "int num_actual_tokens, int tp_size, "
      "Tensor? checkpoint_offsets=None, Tensor? checkpoint_state_indices=None) "
      "-> ()");
  xpu_ops.impl(
      "gated_delta_rule_non_spec", torch::kXPU, &gated_delta_rule_non_spec);

  xpu_ops.def(
      "kda_causal_conv1d(Tensor q_proj, Tensor k_proj, Tensor v_proj, "
      "Tensor! conv_state, Tensor q_conv_weight, Tensor k_conv_weight, "
      "Tensor v_conv_weight, int num_prefills, int num_decodes, int "
      "num_spec_decodes, Tensor? has_initial_state, Tensor? "
      "non_spec_query_start_loc, Tensor? non_spec_token_indx, Tensor? "
      "non_spec_state_indices, Tensor? spec_query_start_loc, Tensor? "
      "spec_token_indx, Tensor? spec_state_indices, Tensor? "
      "num_accepted_tokens, int num_actual_tokens) -> Tensor[]");
  xpu_ops.impl("kda_causal_conv1d", torch::kXPU, &kda_causal_conv1d);

  // `raw_gate` and `raw_beta` are both raw projection outputs; the kernels
  // apply the gate activation and sigmoid(raw_beta) themselves.
  xpu_ops.def(
      "kda_gated_delta_rule(Tensor! core_attn_out, Tensor q, Tensor k, "
      "Tensor v, Tensor raw_gate, Tensor raw_beta, Tensor! recurrent_state, "
      "Tensor A_log, Tensor dt_bias, int num_prefills, int num_decodes, int "
      "num_spec_decodes, Tensor? has_initial_state, Tensor? "
      "non_spec_query_start_loc, Tensor? non_spec_token_indx, Tensor? "
      "non_spec_state_indices, Tensor? spec_query_start_loc, Tensor? "
      "spec_token_indx, Tensor? spec_state_indices, Tensor? "
      "num_accepted_tokens, int num_actual_tokens, float? gate_lower_bound="
      "None) -> ()");
  xpu_ops.impl("kda_gated_delta_rule", torch::kXPU, &kda_gated_delta_rule);

  xpu_ops.def(
      "kda_attention(Tensor! core_attn_out, Tensor q_proj, Tensor k_proj, "
      "Tensor v_proj, Tensor raw_gate, Tensor raw_beta, Tensor! conv_state, "
      "Tensor! recurrent_state, Tensor q_conv_weight, Tensor k_conv_weight, "
      "Tensor v_conv_weight, Tensor A_log, Tensor dt_bias, int num_prefills, "
      "int num_decodes, int num_spec_decodes, Tensor? has_initial_state, "
      "Tensor? non_spec_query_start_loc, Tensor? non_spec_token_indx, Tensor? "
      "non_spec_state_indices, Tensor? spec_query_start_loc, Tensor? "
      "spec_token_indx, Tensor? spec_state_indices, Tensor? "
      "num_accepted_tokens, int num_actual_tokens, float? gate_lower_bound="
      "None) -> ()");
  xpu_ops.impl("kda_attention", torch::kXPU, &kda_attention);

  xpu_ops.def(
      "gdn_attention(Tensor! core_attn_out, Tensor! z, Tensor "
      "projected_states_qkvz, Tensor projected_states_ba,"
      "int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim,"
      "Tensor! conv_state, Tensor! ssm_state, Tensor conv_weights, Tensor? "
      "conv_bias, str activation, Tensor A_log, Tensor dt_bias,"
      "int num_prefills, int num_decodes, int num_spec_decodes, Tensor? "
      "has_initial_state, Tensor? "
      "non_spec_query_start_loc,  Tensor? non_spec_token_indx,"
      "Tensor? non_spec_state_indices_tensor, Tensor? spec_query_start_loc, "
      "Tensor? spec_token_indx, Tensor? spec_state_indices_tensor, Tensor? "
      "num_accepted_tokens, int num_actual_tokens, int "
      "tp_size, bool reorder_input, "
      "Tensor? checkpoint_offsets=None, Tensor? checkpoint_state_indices=None) "
      "-> ()");
  xpu_ops.impl("gdn_attention", torch::kXPU, &gdn_attention);
#endif

  // for empty tensor functions, we don't need dispatch key like torch::kXPU
  xpu_ops.def("is_bmg_g21(int device_index) -> bool");
  xpu_ops.impl("is_bmg_g21", &is_bmg_g21);

  xpu_ops.def("is_bmg_g31(int device_index) -> bool");
  xpu_ops.impl("is_bmg_g31", &is_bmg_g31);

  xpu_ops.def("is_bmg(int device_index) -> bool");
  xpu_ops.impl("is_bmg", &is_bmg);

  xpu_ops.def("is_pvc(int device_index) -> bool");
  xpu_ops.impl("is_pvc", &is_pvc);

  xpu_ops.def("is_xe2_arch(int device_index=-1) -> bool");
  xpu_ops.impl("is_xe2_arch", &is_xe2_arch);

  xpu_ops.def("is_xe3_arch(int device_index=-1) -> bool");
  xpu_ops.impl("is_xe3_arch", &is_xe3_arch);

  xpu_ops.def("is_xe3p_arch(int device_index=-1) -> bool");
  xpu_ops.impl("is_xe3p_arch", &is_xe3p_arch);

  xpu_ops.def("is_cri(int device_index=-1) -> bool");
  xpu_ops.impl("is_cri", &is_cri);

  xpu_ops.def("is_nvl_p(int device_index=-1) -> bool");
  xpu_ops.impl("is_nvl_p", &is_nvl_p);

  // test only, will not use in vllm
  xpu_ops.def(
      "exponential_2d_(Tensor! tensor, Tensor! seeds, float lambda) -> ()");
  xpu_ops.impl("exponential_2d_", torch::kXPU, &exponential_2d_);

  xpu_ops.def(
      "topk_topp_sampler(Tensor! random_sampled, Tensor? logits_to_return,"
      "Tensor! logits, Tensor? k, Tensor? p, str logprobs_mode, Tensor! seeds, "
      "float lambda) -> ()");
  xpu_ops.impl("topk_topp_sampler", torch::kXPU, &topk_topp_sampler);

#ifdef VLLM_MQA_LOGITS_ENABLED
  xpu_ops.def(
      "fp8_mqa_logits(Tensor q, Tensor kv, Tensor kv_scales, Tensor weights, "
      "Tensor cu_seqlen_ks, Tensor cu_seqlen_ke) -> Tensor");
  xpu_ops.impl("fp8_mqa_logits", torch::kXPU, &fp8_mqa_logits);

  xpu_ops.def(
      "fp8_paged_mqa_logits(Tensor q_fp8, Tensor kv_cache_fp8, Tensor "
      "weights, Tensor context_lens, Tensor block_tables, Tensor? "
      "schedule_metadata, int max_model_len) -> Tensor");
  xpu_ops.impl("fp8_paged_mqa_logits", torch::kXPU, &fp8_paged_mqa_logits);
#endif

  xpu_ops.def("get_onednn_version() -> str");
  xpu_ops.impl("get_onednn_version", &get_onednn_version);

  xpu_ops.def(
      "deepseek_fused_indexer_q_rope_fp8(Tensor q, Tensor positions, "
      "Tensor cos_sin_cache, Tensor index_weights, float softmax_scale, "
      "float head_scale, Tensor! q_fp8, Tensor! weights_out) -> ()");
  xpu_ops.impl(
      "deepseek_fused_indexer_q_rope_fp8",
      torch::kXPU,
      &deepseek_fused_indexer_q_rope_fp8);

  xpu_ops.def(
      "deepseek_fused_indexer_q_rope_mxfp4(Tensor q, Tensor positions, "
      "Tensor cos_sin_cache, Tensor index_weights, float softmax_scale, "
      "float head_scale, Tensor! packed_out, Tensor! scales_out, "
      "Tensor! weights_out) -> ()");
  xpu_ops.impl(
      "deepseek_fused_indexer_q_rope_mxfp4",
      torch::kXPU,
      &deepseek_fused_indexer_q_rope_mxfp4);

  xpu_ops.def(
      "fused_input_norm(Tensor! out, Tensor input, Tensor weight, "
      "Tensor bias) -> ()");
  xpu_ops.impl("fused_input_norm", torch::kXPU, &fused_input_norm);

  xpu_ops.def(
      "compact_sampling_mask(Tensor logits, Tensor cu_num_logits, "
      "Tensor num_sampled_tokens, int max_num_kept, int max_compact_support, "
      "int rows_per_request) -> (Tensor, Tensor, Tensor)");
  xpu_ops.impl("compact_sampling_mask", torch::kXPU, &compact_sampling_mask);

  xpu_ops.def(
      "qwen4_exp_ple_ngram_ids(Tensor input_ids, Tensor query_start_loc, "
      "Tensor ngram_context, Tensor layer_multipliers, "
      "Tensor ngram_heads_vocab_sizes, Tensor ngram_heads_offsets, "
      "int eos_token_id, int heads_per_ngram) -> Tensor");
  xpu_ops.impl(
      "qwen4_exp_ple_ngram_ids", torch::kXPU, &qwen4_exp_ple_ngram_ids);

  xpu_ops.def(
      "qwen4_exp_ple_conv(Tensor inputs, Tensor! output, "
      "Tensor! conv_state, Tensor conv_weights, Tensor state_indices, "
      "str mode, int dilation, Tensor? query_start_loc, "
      "Tensor? num_accepted_tokens, Tensor? has_initial_states, "
      "int spec_query_len, Tensor? token_indices) -> ()");
  xpu_ops.impl("qwen4_exp_ple_conv", torch::kXPU, &qwen4_exp_ple_conv);

  xpu_ops.def(
      "qwen4_exp_qsa_visible_blocks(Tensor query_positions, "
      "Tensor sequence_lengths, Tensor token_to_request, "
      "int compress_ratio) -> Tensor");
  xpu_ops.impl(
      "qwen4_exp_qsa_visible_blocks",
      torch::kXPU,
      &qwen4_exp_qsa_visible_blocks);

  xpu_ops.def(
      "qwen4_exp_qsa_expand_block_indices(Tensor block_indices, "
      "Tensor query_positions, Tensor sequence_lengths, "
      "Tensor token_to_request, int compress_ratio, int token_topk) "
      "-> Tensor");
  xpu_ops.impl(
      "qwen4_exp_qsa_expand_block_indices",
      torch::kXPU,
      &qwen4_exp_qsa_expand_block_indices);

  xpu_ops.def(
      "qwen4_exp_qsa_store_cache_rows(Tensor! cache, "
      "Tensor slot_mapping, Tensor rows) -> ()");
  xpu_ops.impl(
      "qwen4_exp_qsa_store_cache_rows",
      torch::kXPU,
      &qwen4_exp_qsa_store_cache_rows);

  xpu_ops.def(
      "qwen4_exp_qsa_compress_groups(Tensor raw_keys, "
      "Tensor raw_positions, Tensor compressor_state_cache, "
      "Tensor compressor_state_block_table, Tensor token_to_request, "
      "Tensor query_start_loc, Tensor logical_positions, "
      "Tensor compressed_slots, int compress_ratio, Tensor? rope_cache) "
      "-> (Tensor, Tensor)");
  xpu_ops.impl(
      "qwen4_exp_qsa_compress_groups",
      torch::kXPU,
      &qwen4_exp_qsa_compress_groups);
  // Virtual memory management on PyTorch's SYCL context, mirroring cuMem*:
  // reserve an address range, then map physical memory into it on demand.
  xpu_ops.def(
      "vmm_granularity(int device_index, bool exportable=False) -> int");
  xpu_ops.impl("vmm_granularity", &vmm_granularity);
  xpu_ops.def("vmm_reserve(int size) -> int");
  xpu_ops.impl("vmm_reserve", &vmm_reserve);
  xpu_ops.def("vmm_free_reserved(int ptr, int size) -> ()");
  xpu_ops.impl("vmm_free_reserved", &vmm_free_reserved);
  xpu_ops.def(
      "vmm_create(int size, int device_index, bool exportable=False) -> int");
  xpu_ops.impl("vmm_create", &vmm_create);
  xpu_ops.def("vmm_export_fd(int handle) -> int");
  xpu_ops.impl("vmm_export_fd", &vmm_export_fd);
  xpu_ops.def("vmm_import_fd(int fd, int size, int device_index) -> int");
  xpu_ops.impl("vmm_import_fd", &vmm_import_fd);
  xpu_ops.def("vmm_map(int ptr, int size, int handle) -> ()");
  xpu_ops.impl("vmm_map", &vmm_map);
  xpu_ops.def("vmm_set_access(int ptr, int size, int device_index) -> ()");
  xpu_ops.impl("vmm_set_access", &vmm_set_access);
  xpu_ops.def("vmm_unmap(int ptr, int size) -> ()");
  xpu_ops.impl("vmm_unmap", &vmm_unmap);
  xpu_ops.def("vmm_release(int handle) -> ()");
  xpu_ops.impl("vmm_release", &vmm_release);
  xpu_ops.def(
      "vmm_tensor_from_ptr(int ptr, int num_bytes, int device_index) -> "
      "Tensor");
  xpu_ops.impl("vmm_tensor_from_ptr", &vmm_tensor_from_ptr);
  xpu_ops.def(
      "vmm_owning_tensor(int ptr, int size, int device_index, int handle) -> "
      "Tensor");
  xpu_ops.impl("vmm_owning_tensor", &vmm_owning_tensor);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
