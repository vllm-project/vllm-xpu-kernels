#pragma once

// Declarations shared by the bf16/fp16 (chunk_prefill.hpp) and full-fp8
// (chunk_prefill_fp8.hpp) chunk-prefill paths. Kept free of any kernel headers
// so the generated *_fp8_* translation units never pull in the bf16/fp16
// mainloop/epilogue/kernel/scheduler, and vice versa.

#include <sycl/sycl.hpp>
#include <cute/tensor.hpp>

#include "csrc/xpu/attn/fmha_utils.hpp"

// See chunk_prefill.hpp for why everything stays in vllm::xpu::xe3.
namespace vllm::xpu::xe3 {
using namespace cute;

struct chunk_prefill_args_t {
  void* query;
  void* key;
  void* value;
  void* out;
  void* block_table;
  void* cu_seqlens_q;
  void* cu_seqlens_k;
  int max_queries;
  int max_keys;
  int total_seqlen_q;
  int total_seqlen_k;
  void* q_scale;
  void* k_scale;
  void* v_scale;
  float sm_scale;
  void* sm_sink;
  int batch_size;
  int num_heads_q;
  int num_heads_k;
  int head_size;
  int max_blocks_per_seq;
  int block_size;
  int window_size_left = -1;
  int window_size_right = -1;
  bool is_varlen = false;
  bool is_paged = false;
  bool is_causal = false;
  bool is_local = false;
  bool is_sink = false;
  // softmax_lse output (nullptr when not requested)
  float* softmax_lse = nullptr;
  int lse_stride = 0;  // stride along head dim (= total_seqlen_q)
  // Q/O strides in CUTLASS order: (seq, head_size=1, heads, batch)
  int q_stride_seq = 0;
  int q_stride_heads = 0;
  int q_stride_batch = 0;
  // K strides in CUTLASS order: (seq, head_size=1, heads, batch)
  int k_stride_seq = 0;
  int k_stride_heads = 0;
  int k_stride_batch = 0;
  // V strides in CUTLASS order: (head_size=1, seq, heads, batch)
  int v_stride_seq = 0;
  int v_stride_heads = 0;
  int v_stride_batch = 0;
  // O strides in CUTLASS order: (seq, head_size=1, heads, batch)
  int o_stride_seq = 0;
  int o_stride_heads = 0;
  int o_stride_batch = 0;
  // per-batch mask: true = prefill, false = decode; nullptr = process all
  void* is_prefill = nullptr;
  int page_stride_elements = 0;
  // Local mask only: [total_q, 2] key range of each query token, or (-1, -1).
  const int* bidir_range = nullptr;
  // Keep the bidirectional ranges inside the sliding window.
  bool bidir_clamp = false;
};

template <typename Policy, bool Causal, typename = void>
struct chunk_policy_dispatch_shapes {
  using ShapeQK = typename Policy::ShapeQK;
  using ShapePV = typename Policy::ShapePV;
  using ShapeOut = typename Policy::ShapeOut;
  using SubgroupLayoutQK = typename Policy::SubgroupLayoutQK;
};

template <typename Policy>
struct chunk_policy_dispatch_shapes<
    Policy,
    true,
    cute::void_t<typename Policy::ShapeQK_Causal>> {
  using ShapeQK = typename Policy::ShapeQK_Causal;
  using ShapePV = typename Policy::ShapePV_Causal;
  using ShapeOut = typename Policy::ShapeOut_Causal;
  using SubgroupLayoutQK = typename Policy::SubgroupLayoutQK_Causal;
};

// Smaller causal tile for short queries, if the policy defines one.
template <typename Policy, typename = void>
struct chunk_policy_small_q_shapes {
  static constexpr bool enabled = false;
};

template <typename Policy>
struct chunk_policy_small_q_shapes<
    Policy,
    cute::void_t<typename Policy::ShapeQK_CausalSmallQ>> {
  static constexpr bool enabled = true;
  using ShapeQK = typename Policy::ShapeQK_CausalSmallQ;
  using ShapePV = typename Policy::ShapePV_CausalSmallQ;
  using ShapeOut = typename Policy::ShapeOut_CausalSmallQ;
  using SubgroupLayoutQK = typename Policy::SubgroupLayoutQK_CausalSmallQ;
};

// 128-row causal tile, if the policy defines one.
template <typename Policy, typename = void>
struct chunk_policy_mid_q_shapes {
  static constexpr bool enabled = false;
};

template <typename Policy>
struct chunk_policy_mid_q_shapes<
    Policy,
    cute::void_t<typename Policy::ShapeQK_CausalMidQ>> {
  static constexpr bool enabled = true;
  using ShapeQK = typename Policy::ShapeQK_CausalMidQ;
  using ShapePV = typename Policy::ShapePV_CausalMidQ;
  using ShapeOut = typename Policy::ShapeOut_CausalMidQ;
  using SubgroupLayoutQK = typename Policy::SubgroupLayoutQK_CausalMidQ;
};

// Non-causal tile for long K/V, if the policy defines one.
template <typename Policy, typename = void>
struct chunk_policy_long_kv_shapes {
  static constexpr bool enabled = false;
};

template <typename Policy>
struct chunk_policy_long_kv_shapes<
    Policy,
    cute::void_t<typename Policy::ShapeQK_LongKV>> {
  static constexpr bool enabled = true;
  using ShapeQK = typename Policy::ShapeQK_LongKV;
  using ShapePV = typename Policy::ShapePV_LongKV;
  using ShapeOut = typename Policy::ShapeOut_LongKV;
  using SubgroupLayoutQK = typename Policy::SubgroupLayoutQK_LongKV;
};

// GQA fusion of the causal tile, if the policy enables it.
template <typename Policy, typename = void>
struct chunk_policy_gqa_fusion : std::false_type {};

template <typename Policy>
struct chunk_policy_gqa_fusion<
    Policy,
    cute::void_t<decltype(Policy::GqaFusion)>>
    : std::bool_constant<Policy::GqaFusion> {};

// bf16/fp16 Q (including fp8 KV-cache); defined in chunk_prefill.hpp.
template <
    typename chunk_policy,
    bool Paged,
    bool Causal,
    bool Local,
    bool Sink,
    bool SoftmaxLSE>
__attribute__((visibility("hidden"))) void policy_dispatch_impl(
    sycl::queue& queue,
    CutlassQKType& cuQKType,
    const chunk_prefill_args_t& args);

// Full-fp8 (fp8 Q/K/V); defined in chunk_prefill_fp8.hpp.
template <
    typename chunk_policy,
    bool Paged,
    bool Causal,
    bool Local,
    bool Sink,
    bool SoftmaxLSE>
__attribute__((visibility("hidden"))) void fp8_policy_dispatch_impl(
    sycl::queue& queue,
    CutlassQKType& cuQKType,
    const chunk_prefill_args_t& args);

}  // namespace vllm::xpu::xe3
