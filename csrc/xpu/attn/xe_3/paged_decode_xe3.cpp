#include <cstdlib>
#include <cstring>
#include "paged_decode_xe3.h"
#include "csrc/xpu/attn/xe_3/paged_decode_utils.hpp"
#include "csrc/xpu/attn/xe_3/paged_decode_extern.hpp"
#include "csrc/xpu/attn/paged_kv_utils.h"

namespace vllm::xpu::xe3 {
using namespace cute;

namespace {

bool use_q32_q64_tiles() {
  static const bool enabled = [] {
    const char* e = std::getenv("VLLM_XPU_DECODE_Q32");
    return !(
        e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
              std::strcmp(e, "False") == 0));
  }();
  return enabled;
}

// head_dim 128 (head_case == 2) with 17..32 / 33..64 rows per KV head (packed
// speculative decode at GQA ratio >= 6, e.g. 64 Q / 8 KV heads verifying 3-4
// tokens -> 24-32 rows, or 80 Q / 8 KV heads verifying 4 tokens -> 40 rows):
// decode_policy_q32_h128_p64 (32 KB SLM) and decode_policy_q64_h128_p64 (0 KB
// SLM) stream K/V once per work-group instead of ceil(rows / 16) 16-row
// work-groups re-reading DRAM (16-bit Q and full fp8 alike; fp16 Q with an fp8
// KV cache keeps the 8-row tile, and tiny full-fp8 grids with batch * Hkv <= 2
// at >= 32K tokens keep 16-row tiles so the 32-split cap does not starve Xe
// cores). Set VLLM_XPU_DECODE_Q32=0 (or false) to keep the 16-row tile.
bool q32_q64_tile_eligible(
    int batch_size,
    int num_heads_kv,
    int max_seqlen_k,
    int head_size,
    int num_q_group_size,
    int block_size,
    bool is_fp8_q,
    bool fp16_q_fp8_kv,
    bool is_causal,
    bool is_local,
    bool is_sink) {
  constexpr bool q32_h128_tile_built = is_decode_policy_tuple_enabled<
      decode_policy_q32_h128_p64,
      false,
      false,
      false>::value;
  constexpr bool q64_h128_tile_built = is_decode_policy_tuple_enabled<
      decode_policy_q64_h128_p64,
      false,
      false,
      false>::value;
  const bool fp8_split_cap_starved = is_fp8_q &&
                                     int64_t{batch_size} * num_heads_kv <= 2 &&
                                     max_seqlen_k >= 32768;
  return use_q32_q64_tiles() && head_size > HEAD_SIZE_LIMIT_2 &&
         head_size <= HEAD_SIZE_LIMIT_3 && num_q_group_size > 16 &&
         num_q_group_size <= 64 && block_size % 64 == 0 && !fp16_q_fp8_kv &&
         !fp8_split_cap_starved && !is_causal && !is_local && !is_sink &&
         (num_q_group_size <= 32 ? q32_h128_tile_built : q64_h128_tile_built);
}

bool is_fp8_dtype(at::ScalarType t) {
  return t == at::ScalarType::Float8_e5m2 || t == at::ScalarType::Float8_e4m3fn;
}

// Rows per work-group of the tile cutlass_paged_decode_impl runs for head_dim
// 129..256 (head_case 4): the single source for the dispatch below and for
// paged_decode_tile_rows (tests, split heuristic).
//
// 17..32 / 33..64 rows per KV head (packed speculative decode, e.g. Qwen3.8
// 24/4 q_len 3..4 or Qwen3.5/3.6 16/2 q_len 3..8) use
// decode_policy_q32_h256_p64 / decode_policy_q64_h256_p64 (16-bit Q and full
// fp8): one work-group reads K/V once for all rows instead of ceil(rows / 16)
// 16-row work-groups each streaming it. With per-a_tile multi-pass SLM
// reduction, full fp8 on q32_h256_p64 runs 8-SG (4x2) at <= 17 KiB SLM (2
// WGs/Xe-core). Full fp8 on q64_h256_p64 (8 x 1 subgroups, ReduceK = 1, no SLM
// reduction) avoids reading K/V 3-4 times for q_len 5-8: Qwen3.6 at 32 x
// 8K-62K tokens is 1.5-4.6x faster than on the 16-row tile on CRI. Like
// head_dim 128, tiny full-fp8 grids (batch * Hkv <= 2 at >= 32K tokens) keep
// the 16-row tile for 33..64 rows, so the split cap does not starve Xe cores.
// Only the plain (non-causal, no sliding window, no sink) tuples are
// reachable, so anything else, or a build whose config lacks the 32,256,64 /
// 64,256,64 tuples, falls through to the 16-row tile. VLLM_XPU_DECODE_Q32=0
// (or false) disables both.
//
// More than 8 rows otherwise use decode_policy_q16_h256_p64 (see the dispatch
// comment), except full fp8 with an attention sink and fp16 Q with an fp8 KV
// cache, which keep the 8-row tile.
int h256_decode_tile_rows(
    int batch_size,
    int num_heads_kv,
    int max_seqlen_k,
    int num_q_group_size,
    int block_size,
    bool is_fp8_q,
    bool fp16_q_fp8_kv,
    bool is_causal,
    bool is_local,
    bool is_sink) {
  constexpr bool q32_h256_tile_built = is_decode_policy_tuple_enabled<
      decode_policy_q32_h256_p64,
      false,
      false,
      false>::value;
  constexpr bool q64_h256_tile_built = is_decode_policy_tuple_enabled<
      decode_policy_q64_h256_p64,
      false,
      false,
      false>::value;
  const bool fp8_q64_split_cap_starved =
      is_fp8_q && int64_t{batch_size} * num_heads_kv <= 2 &&
      max_seqlen_k >= 32768;
  if (use_q32_q64_tiles() && num_q_group_size > 16 && num_q_group_size <= 64 &&
      block_size % 64 == 0 && !fp16_q_fp8_kv && !is_causal && !is_local &&
      !is_sink) {
    if (num_q_group_size <= 32 && q32_h256_tile_built) return 32;
    if (num_q_group_size > 32 && q64_h256_tile_built &&
        !fp8_q64_split_cap_starved) {
      return 64;
    }
  }
  if (num_q_group_size > 8 && block_size % 64 == 0 && !(is_fp8_q && is_sink) &&
      !fp16_q_fp8_kv) {
    return 16;
  }
  return 8;
}

}  // namespace

bool paged_decode_uses_q32_q64_tile(
    const at::Tensor& query,
    const at::Tensor& key_cache,
    int max_seqlen_k,
    bool is_causal,
    bool is_local,
    bool is_sink,
    int spec_q_len,
    int batch_size) {
  // Paged decode: query [tokens, heads, head_size], key_cache [num_blocks,
  // block_size, num_heads_kv, head_size]. When spec_q_len > 1 on native
  // unpacked query [total_q, num_heads_q, head_size], each KV head packs up to
  // (num_heads_q / num_heads_kv) * spec_q_len query rows per sequence.
  const int64_t num_heads_kv = key_cache.size(2);
  if (num_heads_kv <= 0) return false;
  const int eff_spec = std::max(1, spec_q_len);
  const int eff_batch =
      batch_size > 0 ? batch_size
                     : std::max(1, static_cast<int>(query.size(0) / eff_spec));
  const bool is_fp8_q = is_fp8_dtype(query.scalar_type());
  const bool fp16_q_fp8_kv = is_fp8_dtype(key_cache.scalar_type()) &&
                             query.scalar_type() == at::ScalarType::Half;
  return q32_q64_tile_eligible(
      eff_batch,
      static_cast<int>(num_heads_kv),
      max_seqlen_k,
      static_cast<int>(query.size(-1)),
      static_cast<int>((query.size(1) * eff_spec) / num_heads_kv),
      static_cast<int>(key_cache.size(1)),
      is_fp8_q,
      fp16_q_fp8_kv,
      is_causal,
      is_local,
      is_sink);
}

int paged_decode_tile_rows(
    const at::Tensor& query,
    const at::Tensor& key_cache,
    int max_seqlen_k,
    bool is_causal,
    bool is_local,
    bool is_sink,
    int spec_q_len,
    int batch_size) {
  // Packed query [batch, heads, head_size], or (spec_q_len > 1) native
  // unpacked [total_q, num_heads_q, head_size], as in
  // paged_decode_uses_q32_q64_tile.
  const int64_t num_heads_kv = key_cache.size(2);
  if (num_heads_kv <= 0) return 0;
  const int eff_spec = std::max(1, spec_q_len);
  const int eff_batch =
      batch_size > 0 ? batch_size
                     : std::max(1, static_cast<int>(query.size(0) / eff_spec));
  const int64_t head_size = query.size(-1);
  if (head_size <= HEAD_SIZE_LIMIT_4 || head_size > HEAD_SIZE_LIMIT_5) {
    return 0;  // only head_dim 129..256 is modelled here
  }
  const bool fp16_q_fp8_kv = is_fp8_dtype(key_cache.scalar_type()) &&
                             query.scalar_type() == at::ScalarType::Half;
  return h256_decode_tile_rows(
      eff_batch,
      static_cast<int>(num_heads_kv),
      max_seqlen_k,
      static_cast<int>((query.size(1) * eff_spec) / num_heads_kv),
      static_cast<int>(key_cache.size(1)),
      is_fp8_dtype(query.scalar_type()),
      fp16_q_fp8_kv,
      is_causal,
      is_local,
      is_sink);
}

void cutlass_paged_decode_xe3(
    sycl::queue& queue,
    const at::Tensor& query,      // [seq_q, heads, head_size]
    const at::Tensor& key_cache,  // [num_block, block_size, heads, head_size]
    const at::Tensor& value_cache,
    at::Tensor& out,
    at::Tensor&
        temp_out,  // [batch, num_head_q, seq_q, head_size, num_kv_splits]
    at::Tensor& softmax_lse_accum,  // [batch, num_head_q, seq_q, num_kv_splits]
    const at::Tensor& block_table,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    int max_seqlen_q,
    int max_seqlen_k,
    std::optional<const at::Tensor>& q_scale,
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
    int num_kv_splits,
    std::optional<const at::Tensor>& is_prefill,
    std::optional<at::Tensor>& splits_per_seq,
    std::optional<at::Tensor>& work_list,
    std::optional<at::Tensor>& softmax_lse,
    int spec_q_len,
    int num_sink_tokens,
    bool split_seq_major,
    const at::Tensor* q_prepacked) {
  cutlass_paged_decode_impl(
      queue,
      query,
      key_cache,
      value_cache,
      out,
      temp_out,
      softmax_lse_accum,
      block_table,
      cu_seqlens_q,
      cu_seqlens_k,
      max_seqlen_q,
      max_seqlen_k,
      q_scale,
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
      num_kv_splits,
      is_prefill,
      splits_per_seq,
      work_list,
      softmax_lse,
      spec_q_len,
      num_sink_tokens,
      split_seq_major,
      q_prepacked);
}

void cutlass_paged_decode_impl(
    sycl::queue& queue,
    const at::Tensor& query,      // [seq_q, heads, head_size]
    const at::Tensor& key_cache,  // [num_block, block_size, heads, head_size]
    const at::Tensor& value_cache,
    at::Tensor& out,
    at::Tensor&
        temp_out,  // [batch, num_head_q, seq_q, head_size, num_kv_splits]
    at::Tensor& softmax_lse_accum,  // [batch, num_head_q, seq_q, num_kv_splits]
    const at::Tensor& block_table,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    int max_seqlen_q,
    int max_seqlen_k,
    std::optional<const at::Tensor>& q_scale,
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
    int num_kv_splits,
    std::optional<const at::Tensor>& is_prefill,
    std::optional<at::Tensor>& splits_per_seq,
    std::optional<at::Tensor>& work_list,
    std::optional<at::Tensor>& softmax_lse,
    int spec_q_len,
    int num_sink_tokens,
    bool split_seq_major,
    const at::Tensor* q_prepacked) {
  bool is_fp8_kv = key_cache.scalar_type() == at::ScalarType::Float8_e5m2 ||
                   key_cache.scalar_type() == at::ScalarType::Float8_e4m3fn;
  bool is_fp8_q = query.scalar_type() == at::ScalarType::Float8_e5m2 ||
                  query.scalar_type() == at::ScalarType::Float8_e4m3fn;
  if (is_fp8_kv) {
    TORCH_CHECK(
        k_scale.has_value() && v_scale.has_value(),
        "FP8 KV cache requires both k_scale and v_scale tensors to be "
        "provided.");
  }
  // general params
  int batch_size, num_heads_q, num_heads_kv, head_size, v_head_size;
  // additional params
  int total_seqlen_q, total_seqlen_k;
  int num_blocks, block_size, max_blocks_per_seq;
  if (is_varlen) {
    // query: [total_seq, num_heads, head_size]
    batch_size = cu_seqlens_q.numel() - 1;
    num_heads_q = query.size(1);
    num_heads_kv = key_cache.size(1);
    head_size = query.size(2);
    v_head_size = value_cache.size(-1);
    total_seqlen_q = query.size(0);
    total_seqlen_k = key_cache.size(0);
  } else {
    // query: [batch, num_heads, seq, head_size]
    batch_size = query.size(0);
    num_heads_q = query.size(1);
    num_heads_kv = key_cache.size(1);
    head_size = query.size(3);
    v_head_size = value_cache.size(-1);
    max_seqlen_q = query.size(2);
    max_seqlen_k = key_cache.size(2);
  }
  if (is_paged) {
    // num_blocks is used to build total_seqlen_k for shape_K in kernels
    // it is not just the meaning of used blocks for kv.
    num_blocks = key_cache.size(0);
    block_size = key_cache.size(1);
    num_heads_kv = key_cache.size(2);
    max_blocks_per_seq = block_table.size(1);
    total_seqlen_k = num_blocks * block_size;
  }

  if (is_local) {
    window_size_left = window_size_left == -1 ? max_seqlen_k : window_size_left;
    window_size_right =
        window_size_right == -1 ? max_seqlen_k : window_size_right;
  }

  int page_stride_elements = 0;
  if (is_paged) {
    page_stride_elements =
        static_cast<int>(get_paged_kv_cache_page_stride_elements(key_cache));
  }

  paged_decode_args_t args = {
      query.data_ptr(),
      key_cache.data_ptr(),
      value_cache.data_ptr(),
      out.data_ptr(),
      temp_out.data_ptr(),
      softmax_lse_accum.defined() ? softmax_lse_accum.data_ptr() : nullptr,
      block_table.data_ptr(),
      cu_seqlens_q.data_ptr(),
      cu_seqlens_k.data_ptr(),
      max_seqlen_q,
      max_seqlen_k,
      total_seqlen_q,
      total_seqlen_k,
      (is_fp8_q && q_scale.has_value()) ? q_scale.value().data_ptr() : nullptr,
      is_fp8_kv ? k_scale.value().data_ptr() : nullptr,
      is_fp8_kv ? v_scale.value().data_ptr() : nullptr,
      static_cast<float>(sm_scale),
      is_sink ? sm_sink_.value().data_ptr() : nullptr,
      batch_size,
      num_heads_q,
      num_heads_kv,
      head_size,
      v_head_size,
      max_blocks_per_seq,
      block_size,
      window_size_left,
      window_size_right,
      is_varlen,  // varlen
      is_paged,   // paged
      is_causal,
      is_local,
      is_sink,
      num_kv_splits,
      nullptr,  // splits_per_seq
      nullptr,  // work_list
      0,        // total_wgs
      // KV cache strides
      key_cache.stride(0),
      key_cache.stride(1),
      key_cache.stride(2),
      value_cache.stride(0),
      value_cache.stride(1),
      value_cache.stride(2),
      is_prefill.has_value() ? is_prefill.value().data_ptr() : nullptr,
      // Q strides
      is_varlen ? query.stride(0) : query.stride(2),
      is_varlen ? query.stride(1) : query.stride(1),
      is_varlen ? int64_t{0} : query.stride(0),
      page_stride_elements};
  args.spec_q_len = spec_q_len;
  // Native unpacked speculative decode: query/out are ragged
  // [total_q, num_heads_q, D] with max_seqlen_q == spec_q_len > 1 and
  // per-request query lengths read directly from device cu_seqlens_q.
  if (is_varlen && spec_q_len > 1 && max_seqlen_q == spec_q_len) {
    num_heads_q *= spec_q_len;
    args.unpacked_spec_q = true;
    args.num_heads_q = num_heads_q;
    args.max_queries = 1;
    args.o_stride_seq = out.stride(0);
    args.o_stride_heads = out.stride(1);
    if (q_prepacked != nullptr) {
      // Q was gathered on device into the packed per-sequence layout
      // [batch, num_heads_kv * spec_q_len * hg, D]; the kernel reads it with
      // plain block loads and keeps native output addressing.
      args.query = q_prepacked->data_ptr();
      args.q_stride_seq = q_prepacked->stride(0);
      args.q_stride_heads = q_prepacked->stride(1);
      args.q_prepacked = true;
    }
  }
  // Attention-sink tokens only change what a sliding window can see; without
  // a window every token is visible already.
  TORCH_CHECK(num_sink_tokens >= 0, "num_sink_tokens must be >= 0");
  args.num_sink_tokens = is_local ? num_sink_tokens : 0;
  args.split_seq_major = split_seq_major;

  // For non-contiguous paged KV (e.g., cross-layer KV cache), enlarge
  // total_seqlen_k to cover the full physical extent for the 2D block
  // load surface descriptor. Without this, block loads for blocks at
  // higher physical addresses would return zeros.
  if (is_paged) {
    int64_t effective_total =
        get_paged_kv_cache_effective_total_seqlen(key_cache);
    if (effective_total > args.total_seqlen_k) {
      args.total_seqlen_k = static_cast<int>(effective_total);
    }
  }

  // Per-sequence adaptive split-K: use pre-computed splits_per_seq from Python
  // if available. This avoids GPU->CPU sync and extra computation here.
  if (splits_per_seq.has_value() && splits_per_seq->numel() > 0) {
    args.splits_per_seq = splits_per_seq->data_ptr<int>();
  }

  // Per-sequence work_list for compact grid scheduling.
  if (work_list.has_value() && work_list->numel() > 0) {
    args.work_list = work_list->data_ptr<int>();
    args.total_wgs = work_list->size(0);  // [total_wgs, 4]
  }

  // Optional softmax_lse output, laid out as (num_heads_q, total_seqlen_q)
  // to match the CUDA/upstream FlashAttention convention (and the layout
  // chunk_prefill writes), so callers need no transpose.
  if (softmax_lse.has_value()) {
    const at::Tensor& lse = softmax_lse.value();
    TORCH_CHECK(
        lse.scalar_type() == at::ScalarType::Float,
        "paged_decode_xe3: softmax_lse must be float32");
    TORCH_CHECK(
        lse.dim() == 2 && lse.size(0) == num_heads_q,
        "paged_decode_xe3: softmax_lse must be (num_heads_q, total_seqlen_q)");
    TORCH_CHECK(
        lse.is_contiguous(),
        "paged_decode_xe3: softmax_lse must be contiguous");
    args.softmax_lse = lse.data_ptr<float>();
    args.lse_stride = static_cast<int>(lse.size(1));
  }

  CutlassQKType cuQKType = aten_to_Cutlass_qk_dtype(query, key_cache);

  // Full fp8 attention: when the query itself is fp8, Q/K/V all flow through
  // the fp8 MMAs. The output (temp_out/out) precision is independent of the fp8
  // inputs, so carry it explicitly. q_scale/k_scale/v_scale are passed as
  // device pointers and fused inside the kernel (q_scale and k_scale into the
  // softmax scale, v_scale as a post-loop output rescale), so the caller passes
  // raw per-tensor scales.
  if (is_fp8_q) {
    TORCH_CHECK(
        head_size == 128 || head_size == 256,
        "Full fp8 paged_decode only supports head dimension 128 or 256, got ",
        head_size,
        ".");
    TORCH_CHECK(
        is_fp8_kv && cuQKType.q_type == cuQKType.k_type,
        "Full fp8 paged_decode requires Q and K/V cache to share the same fp8 "
        "type (both e4m3 or both e5m2).");
    TORCH_CHECK(
        out.scalar_type() == at::ScalarType::Half ||
            out.scalar_type() == at::ScalarType::BFloat16,
        "Full fp8 paged_decode output must be half or bfloat16.");
    cuQKType.o_type = aten_to_dtype(out);
  }

  static constexpr int max_head_size = 576;
  TORCH_CHECK(
      head_size <= max_head_size,
      "FMHA forward only supports head dimension at most " +
          std::to_string(max_head_size));

  // XE3 has no head-size-80 decode policy, so head sizes in (64, 96] use the
  // head-96 bucket (HEAD_SIZE_LIMIT_1 is skipped).
  auto get_head_size_case = [](int head_size) -> int {
    if (head_size <= HEAD_SIZE_LIMIT_0) return 0;
    if (head_size <= HEAD_SIZE_LIMIT_2) return 1;
    if (head_size <= HEAD_SIZE_LIMIT_3) return 2;
    if (head_size <= HEAD_SIZE_LIMIT_4) return 3;
    if (head_size <= HEAD_SIZE_LIMIT_5) return 4;
    if (head_size <= HEAD_SIZE_LIMIT_6) return 5;
    if (head_size <= HEAD_SIZE_LIMIT_7) return 6;
    return -1;
  };

  int head_case = get_head_size_case(args.head_size);
  int num_q_group_size = num_heads_q / num_heads_kv;

  // The decode kernel tiles the GQA head-group across the grid's Q dimension
  // (see DecodeTileScheduler::to_underlying_arguments), so the qgroup bucket is
  // a packed-Q tile size rather than a hard cap on the GQA ratio. Ratios <= 8
  // fit a single _8 tile; larger ratios (e.g. falcon-7b's 71 query heads / 1 KV
  // head) are processed by ceil(ratio / qgroup) work-groups using the _16 tile.
  //
  // Head sizes above 128 use the _8 tile. The _16 tile's cross-SG
  // reduction (chunk_prefill_epilogue.hpp::reduce_A) needs q_packed * head_dim
  // * 4 B * ReduceK of SLM, which reaches 64 KB at head_size=256 and hangs on
  // XE3 (bf16/fp16 and fp8 alike). Two _8 tiles per KV head re-read K/V once
  // but keep the reduction at 32 KB.
  //
  // Exception: head_dim 256 with more than 8 rows per KV head and a block size
  // that is a multiple of 64 uses decode_policy_q16_h256_p64 (an 8 x 256
  // accumulator per subgroup), whose work-groups each read K/V once for 16
  // rows; its 16,256,64 tuples must be compiled. The rows are the GQA ratio,
  // times spec_q_len for packed speculative decode: e.g. Qwen3.8 (24 Q / 4 KV
  // heads) verifying 3 tokens packs 18 rows, which two 16-row work-groups
  // decode 1.4-1.6x faster on average (up to 2.7x) than three 8-row ones on
  // CRI. Full fp8 with an attention sink (bf16 output) keeps the
  // 8-row tile: that 16-row kernel hangs the GPU. fp16 Q with an fp8 KV cache
  // hangs on every 16-row tile, so it always uses the 8-row tile.
  const bool fp16_q_fp8_kv =
      is_fp8_kv && query.scalar_type() == at::ScalarType::Half;
  // Packed 32/64-row head_dim-128 tiles; see q32_q64_tile_eligible.
  if (q32_q64_tile_eligible(
          batch_size,
          num_heads_kv,
          max_seqlen_k,
          args.head_size,
          num_q_group_size,
          block_size,
          is_fp8_q,
          fp16_q_fp8_kv,
          args.is_causal,
          args.is_local,
          args.is_sink)) {
    if (num_q_group_size <= 32) {
      decode_policy_dispatch_func<
          decode_policy_q32_h128_p64,
          false,
          false,
          false>(queue, cuQKType, args);
    } else {
      decode_policy_dispatch_func<
          decode_policy_q64_h128_p64,
          false,
          false,
          false>(queue, cuQKType, args);
    }
    return;
  }
  // head_dim 129..256: see h256_decode_tile_rows.
  if (head_case == 4) {
    switch (h256_decode_tile_rows(
        args.batch_size,
        args.num_heads_k,
        args.max_keys,
        num_q_group_size,
        block_size,
        is_fp8_q,
        fp16_q_fp8_kv,
        args.is_causal,
        args.is_local,
        args.is_sink)) {
      case 32:
        decode_policy_dispatch_func<
            decode_policy_q32_h256_p64,
            false,
            false,
            false>(queue, cuQKType, args);
        return;
      case 64:
        decode_policy_dispatch_func<
            decode_policy_q64_h256_p64,
            false,
            false,
            false>(queue, cuQKType, args);
        return;
      case 16:
        dispatch_by_page_size<_16>(
            block_size, head_case, queue, cuQKType, args);
        return;
      default:
        dispatch_by_page_size<_8>(block_size, head_case, queue, cuQKType, args);
        return;
    }
  }
  if (num_q_group_size <= 8 || args.head_size > HEAD_SIZE_LIMIT_3 ||
      fp16_q_fp8_kv) {
    dispatch_by_page_size<_8>(block_size, head_case, queue, cuQKType, args);
  } else {
    dispatch_by_page_size<_16>(block_size, head_case, queue, cuQKType, args);
  }
}

}  // namespace vllm::xpu::xe3
