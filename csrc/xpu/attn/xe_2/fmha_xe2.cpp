#include "fmha_xe2.h"
#include "chunk_prefill_utils.hpp"
// Use the generated extern header (only declares enabled policies)
#if __has_include("chunk_prefill_extern_gen.hpp")
  #include "chunk_prefill_extern_gen.hpp"
#else
  #include "chunk_prefill_extern.hpp"
#endif

namespace vllm::xpu::xe2 {
using namespace cute;

void cutlass_chunk_prefill_xe2(
    sycl::queue& queue,
    const at::Tensor& query,      // [seq_q, heads, head_size]
    const at::Tensor& key_cache,  // [num_block, block_size, heads, head_size]
    const at::Tensor& value_cache,
    at::Tensor& out,
    const at::Tensor& block_table,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    int max_seqlen_q,
    int max_seqlen_k,
    std::optional<const at::Tensor>& k_scale,
    std::optional<const at::Tensor>& v_scale,
    double sm_scale,
    std::optional<const at::Tensor>& sm_sink_,
    int window_size_left,
    int window_size_right,
    bool is_varlen,
    bool is_paged,
    bool is_causal,
    bool is_local,
    bool is_sink,
    std::optional<at::Tensor>& softmax_lse,
    std::optional<const at::Tensor>& is_prefill,
    std::optional<const at::Tensor>& dynamic_causal,
    std::optional<const at::Tensor>& bidir_range,
    bool bidir_clamp) {
  cutlass_chunk_prefill_impl(
      queue,
      query,
      key_cache,
      value_cache,
      out,
      block_table,
      cu_seqlens_q,
      cu_seqlens_k,
      max_seqlen_q,
      max_seqlen_k,
      k_scale,
      v_scale,
      sm_scale,
      sm_sink_,
      window_size_left,
      window_size_right,
      is_varlen,
      is_paged,
      is_causal,
      is_local,
      is_sink,
      softmax_lse,
      is_prefill,
      dynamic_causal,
      bidir_range,
      bidir_clamp);
}

void cutlass_chunk_prefill_impl(
    sycl::queue& queue,
    const at::Tensor& query,      // [seq_q, heads, head_size]
    const at::Tensor& key_cache,  // [num_block, block_size, heads, head_size]
    const at::Tensor& value_cache,
    at::Tensor& out,
    const at::Tensor& block_table,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    int max_seqlen_q,
    int max_seqlen_k,
    std::optional<const at::Tensor>& k_scale,
    std::optional<const at::Tensor>& v_scale,
    double sm_scale,
    std::optional<const at::Tensor>& sm_sink_,
    int window_size_left,
    int window_size_right,
    bool is_varlen,
    bool is_paged,
    bool is_causal,
    bool is_local,
    bool is_sink,
    std::optional<at::Tensor>& softmax_lse,
    std::optional<const at::Tensor>& is_prefill,
    std::optional<const at::Tensor>& dynamic_causal,
    std::optional<const at::Tensor>& bidir_range,
    bool bidir_clamp) {
  // general params
  int batch_size, num_heads_q, num_heads_kv, head_size;
  // additional params
  int total_seqlen_q, total_seqlen_k;
  int num_blocks, block_size, max_blocks_per_seq;
  if (is_varlen) {
    // query: [total_seq, num_heads, head_size]
    batch_size = cu_seqlens_q.numel() - 1;
    num_heads_q = query.size(1);
    num_heads_kv = key_cache.size(1);
    head_size = query.size(2);
    total_seqlen_q = query.size(0);
    total_seqlen_k = key_cache.size(0);
  } else {
    // query: [batch, num_heads, seq, head_size]
    batch_size = query.size(0);
    num_heads_q = query.size(1);
    num_heads_kv = is_paged ? key_cache.size(2) : key_cache.size(1);
    head_size = query.size(3);
    max_seqlen_q = query.size(2);
    max_seqlen_k = is_paged ? max_seqlen_q : key_cache.size(2);
  }

  if (is_paged) {
    num_blocks = key_cache.size(0);
    block_size = key_cache.size(1);
    num_heads_kv = key_cache.size(2);
    max_blocks_per_seq = block_table.size(1);
    total_seqlen_k = num_blocks * block_size;
  }

  // Causal attention with ranges runs on the local-mask kernels: the causal
  // fold below sets window_size_right = 0 and the ranges widen each row.
  const bool is_bidir = bidir_range.has_value();
  if (is_bidir) {
    TORCH_CHECK(
        is_varlen && is_causal,
        "chunk prefill bidir_range requires varlen causal attention");
    TORCH_CHECK(
        !dynamic_causal.has_value(),
        "chunk prefill bidir_range does not support dynamic_causal");
    if (!is_local) {
      is_local = true;
      window_size_left = -1;  // unbounded
      window_size_right = -1;
    }
  }

  if (is_local) {
    window_size_left = window_size_left == -1 ? max_seqlen_k : window_size_left;
    window_size_right =
        window_size_right == -1 ? max_seqlen_k : window_size_right;
    if (dynamic_causal.has_value() && window_size_right == 0) {
      window_size_right = window_size_left;
    } else if (is_causal && !dynamic_causal.has_value()) {
      window_size_right = 0;
      is_causal = false;
    }
  }

  // A dynamic batch may contain causal sequences even when the global flag is
  // false. Select the causal-capable specialization and let each sequence's
  // tensor value control whether triangular masking is applied.
  if (dynamic_causal.has_value()) {
    is_causal = true;
  }

  bool is_fp8_kv =
      (key_cache.scalar_type() == at::ScalarType::Float8_e5m2 ||
       key_cache.scalar_type() == at::ScalarType::Float8_e4m3fn);

  chunk_prefill_args_t args = {
      query.data_ptr(),
      key_cache.data_ptr(),
      value_cache.data_ptr(),
      out.data_ptr(),
      is_paged ? block_table.data_ptr() : nullptr,
      cu_seqlens_q.data_ptr(),
      cu_seqlens_k.data_ptr(),
      max_seqlen_q,
      max_seqlen_k,
      total_seqlen_q,
      total_seqlen_k,
      is_fp8_kv ? k_scale.value().data_ptr() : nullptr,
      is_fp8_kv ? v_scale.value().data_ptr() : nullptr,
      static_cast<float>(sm_scale),
      is_sink ? sm_sink_.value().data_ptr() : nullptr,
      batch_size,
      num_heads_q,
      num_heads_kv,
      head_size,
      max_blocks_per_seq,
      block_size,
      window_size_left,
      window_size_right,
      is_varlen,  // varlen
      is_paged,   // paged
      is_causal,
      is_local,
      is_sink};

  // Populate softmax_lse output pointer if requested
  if (softmax_lse.has_value()) {
    args.softmax_lse = softmax_lse.value().data_ptr<float>();
    // softmax_lse is allocated as (num_heads_q, total_seqlen_q); stride
    // along the query-row dimension is total_seqlen_q.
    args.lse_stride = total_seqlen_q;
  }
  // Per-batch prefill/decode mask (nullptr -> process all batches)
  args.is_prefill =
      is_prefill.has_value() ? is_prefill.value().data_ptr() : nullptr;
  args.dynamic_causal = dynamic_causal.has_value()
                            ? dynamic_causal.value().data_ptr<int>()
                            : nullptr;
  args.bidir_range = is_bidir ? bidir_range.value().data_ptr<int>() : nullptr;
  args.bidir_clamp = bidir_clamp;
  // Extract Q, K, V, O strides from tensors
  if (is_varlen) {
    // Q/O: [total_seq, num_heads, head_size]
    args.q_stride_seq = query.stride(0);
    args.q_stride_heads = query.stride(1);
    args.q_stride_batch = 0;
    args.o_stride_seq = out.stride(0);
    args.o_stride_heads = out.stride(1);
    args.o_stride_batch = 0;
    if (is_paged) {
      // K/V: [num_blocks, block_size, num_heads_kv, head_size]
      args.k_stride_seq = key_cache.stride(1);
      args.k_stride_heads = key_cache.stride(2);
      args.k_stride_batch = 0;
      args.v_stride_seq = value_cache.stride(1);
      args.v_stride_heads = value_cache.stride(2);
      args.v_stride_batch = 0;
    } else {
      // K/V: [total_seq_k, num_heads_kv, head_size]
      args.k_stride_seq = key_cache.stride(0);
      args.k_stride_heads = key_cache.stride(1);
      args.k_stride_batch = 0;
      args.v_stride_seq = value_cache.stride(0);
      args.v_stride_heads = value_cache.stride(1);
      args.v_stride_batch = 0;
    }
  } else {
    // Q/O: [batch, num_heads, seq, head_size]
    args.q_stride_seq = query.stride(2);
    args.q_stride_heads = query.stride(1);
    args.q_stride_batch = query.stride(0);
    args.o_stride_seq = out.stride(2);
    args.o_stride_heads = out.stride(1);
    args.o_stride_batch = out.stride(0);
    if (is_paged) {
      // K/V: [num_blocks, block_size, num_heads_kv, head_size]
      args.k_stride_seq = key_cache.stride(1);
      args.k_stride_heads = key_cache.stride(2);
      args.k_stride_batch = 0;
      args.v_stride_seq = value_cache.stride(1);
      args.v_stride_heads = value_cache.stride(2);
      args.v_stride_batch = 0;
    } else {
      // K/V: [batch, num_heads_kv, seq, head_size]
      args.k_stride_seq = key_cache.stride(2);
      args.k_stride_heads = key_cache.stride(1);
      args.k_stride_batch = key_cache.stride(0);
      args.v_stride_seq = value_cache.stride(2);
      args.v_stride_heads = value_cache.stride(1);
      args.v_stride_batch = value_cache.stride(0);
    }
  }

  // For non-contiguous paged KV (e.g., cross-layer KV cache), enlarge
  // total_seqlen_k to cover the full physical extent for the 2D block
  // load surface descriptor. Without this, block loads for blocks at
  // higher physical addresses would return zeros.
  if (is_paged) {
    args.page_stride_elements =
        static_cast<int>(get_paged_kv_cache_page_stride_elements(key_cache));
    int64_t effective_total =
        get_paged_kv_cache_effective_total_seqlen(key_cache);
    if (effective_total > args.total_seqlen_k) {
      args.total_seqlen_k = static_cast<int>(effective_total);
    }
  }

  CutlassQKType cuQKType = aten_to_Cutlass_qk_dtype(query, key_cache);

  static constexpr int max_head_size = 512;
  TORCH_CHECK(
      head_size <= max_head_size,
      "FMHA forward only supports head dimension at most " +
          std::to_string(max_head_size));

  // Paged and non-paged chunk prefill support LSE for global attention
  // without sinks. Local/Sink specializations remain disabled to keep the
  // kernel matrix bounded.
  bool is_lse = softmax_lse.has_value();
  TORCH_CHECK(
      !is_lse || (!is_local && !is_sink),
      "chunk prefill softmax_lse output is only supported when "
      "is_local=false and is_sink=false");

  // Validate block_size: any positive multiple of 16. Non-paged mode does not
  // use block_size, so only enforce the check when paged.
  if (is_paged) {
    TORCH_CHECK(
        block_size > 0 && (block_size % 16) == 0,
        "chunk_prefill: unsupported block_size=",
        block_size,
        " (supported: any positive multiple of 16)");
  }

  // Policy selection takes the wider tile whenever it divides the page size
  // exactly, so that tiles_per_page = page_size / TileShapeQK[1] is an integer
  // at the greatest available width. Any multiple of 32 divides the default
  // chunk_policy_head* set (TileShapeQK[1] = 32); everything else that is a
  // multiple of 16 (16, 48, 80, 112, 240, ...) needs the *_b16 policies
  // (TileShapeQK[1] = 16). Routing for every size the pre-relaxation rule
  // accepted is unchanged: 16 -> b16, 32 and 64*n -> default.
  //
  // Note this deliberately differs from paged_decode_utils.hpp, which keeps a
  // page size that is a multiple of 32 but not 64 on the 16-wide tile. The two
  // dispatches serve different call shapes and measure differently: on
  // chunk-prefill the wider tile is 21-35% faster for this class, while on
  // paged decode the narrower one is ~4% faster.
  const bool use_b16_policy = is_paged && (block_size % 32) != 0;

  if (use_b16_policy) {
    if (args.head_size <= HEAD_SIZE_LIMIT_0) {
      policy_dispatch_func<chunk_policy_head64_b16>(
          queue,
          cuQKType,
          args,
          is_paged,
          is_causal,
          is_local,
          is_sink,
          is_lse);
    } else if (args.head_size <= HEAD_SIZE_LIMIT_1) {
      policy_dispatch_func<chunk_policy_head80_b16>(
          queue,
          cuQKType,
          args,
          is_paged,
          is_causal,
          is_local,
          is_sink,
          is_lse);
    } else if (args.head_size <= HEAD_SIZE_LIMIT_2) {
      policy_dispatch_func<chunk_policy_head96_b16>(
          queue,
          cuQKType,
          args,
          is_paged,
          is_causal,
          is_local,
          is_sink,
          is_lse);
    } else if (args.head_size <= HEAD_SIZE_LIMIT_3) {
      policy_dispatch_func<chunk_policy_head128_b16>(
          queue,
          cuQKType,
          args,
          is_paged,
          is_causal,
          is_local,
          is_sink,
          is_lse);
    } else if (args.head_size <= HEAD_SIZE_LIMIT_4) {
      policy_dispatch_func<chunk_policy_head192_b16>(
          queue,
          cuQKType,
          args,
          is_paged,
          is_causal,
          is_local,
          is_sink,
          is_lse);
    } else if (args.head_size <= HEAD_SIZE_LIMIT_5) {
      policy_dispatch_func<chunk_policy_head256_b16>(
          queue,
          cuQKType,
          args,
          is_paged,
          is_causal,
          is_local,
          is_sink,
          is_lse);
    } else if (args.head_size <= HEAD_SIZE_LIMIT_6) {
      policy_dispatch_func<chunk_policy_head512_b16>(
          queue,
          cuQKType,
          args,
          is_paged,
          is_causal,
          is_local,
          is_sink,
          is_lse);
    } else {
      TORCH_CHECK(false, "Unsupported head size for fmha");
    }
  } else if (args.head_size <= HEAD_SIZE_LIMIT_0) {
    policy_dispatch_func<chunk_policy_head64>(
        queue, cuQKType, args, is_paged, is_causal, is_local, is_sink, is_lse);
  } else if (args.head_size <= HEAD_SIZE_LIMIT_1) {
    policy_dispatch_func<chunk_policy_head80>(
        queue, cuQKType, args, is_paged, is_causal, is_local, is_sink, is_lse);
  } else if (args.head_size <= HEAD_SIZE_LIMIT_2) {
    policy_dispatch_func<chunk_policy_head96>(
        queue, cuQKType, args, is_paged, is_causal, is_local, is_sink, is_lse);
  } else if (args.head_size <= HEAD_SIZE_LIMIT_3) {
    policy_dispatch_func<chunk_policy_head128>(
        queue, cuQKType, args, is_paged, is_causal, is_local, is_sink, is_lse);
  } else if (args.head_size <= HEAD_SIZE_LIMIT_4) {
    policy_dispatch_func<chunk_policy_head192>(
        queue, cuQKType, args, is_paged, is_causal, is_local, is_sink, is_lse);
  } else if (args.head_size <= HEAD_SIZE_LIMIT_5) {
    policy_dispatch_func<chunk_policy_head256>(
        queue, cuQKType, args, is_paged, is_causal, is_local, is_sink, is_lse);
  } else if (args.head_size <= HEAD_SIZE_LIMIT_6) {
    policy_dispatch_func<chunk_policy_head512>(
        queue, cuQKType, args, is_paged, is_causal, is_local, is_sink, is_lse);
  } else {
    TORCH_CHECK(false, "Unsupported head size for fmha");
  }
}

}  // namespace vllm::xpu::xe2
