// DeepSeek-V4 (DSA indexer) fused top-k transform kernels for Intel XPU.
//
// Port of sglang's CUDA kernels
//   topk_transform_ragged_v2  (prefill, contiguous-KV)
//   topk_transform_paged_v2   (decode, paged-KV + page-table transform)
//   topk_transform_sparse     (V4.1 sparse indexer, bf16 small rows)
// from
//   sglang/python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh
//   sglang/python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh
//   sglang/python/sglang/kernels/jit/csrc/deepseek_v4/topk_bf16_small.cuh
//
// The algorithm matches the CUDA path logically (order-preserving float->uint
// key, radix select of the k-th largest key as the threshold, then collect the
// strictly-above set and pad the k-th-value ties), but uses the project's
// existing work-group radix primitive (radix_select::select) instead of the
// CUDA fp16-histogram/fp32-refine fused kernel, and omits the CUDA PDL and
// cluster paths (PDL only overlaps with the producer kernel; cluster large-row
// cooperation is a later optimization -- one work-group owns one row here).
//
// Each kernel selects the top-k of a per-row window and, as it emits each
// selected column, applies a per-op transform:
//   ragged : out[pos] = selected_col + out_offsets[row]
//   paged  : out[pos] = page_table[row, i>>page_bits]<<page_bits | (i & mask)
//            (or the raw index, or both, chosen by the output pointers)
//   sparse : out[pos] = blocks[row, j>>3]<<3 | (j & 7)
// Unfilled slots and col<0 are written as -1. Ties at the k-th value fill
// arbitrary remaining slots, matching the CUDA "FAST" contract.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "dispatch_utils.h"
#include "utils.h"
#include "sycl_launch.h"
#include "radix_select.hpp"

namespace vllm {
namespace topk_transform {

namespace rs = radix_select;

// ===========================================================================
// Order-preserving key extraction (larger float -> larger key), matching
// topk_impl.cuh::extract_exact_bin and radix_select::order_key.
// ===========================================================================

// bf16 bits -> order-preserving 32-bit key. A bf16 value shares the top 16 bits
// of the fp32 with the same sign/exponent/mantissa prefix, so widening to fp32
// and reusing order_key is bit-exact with sglang's bf16 radix on raw bytes.
inline uint32_t order_key_bf16(uint16_t bits) {
  return rs::order_key(
      sycl::bit_cast<float>(static_cast<uint32_t>(bits) << 16));
}

constexpr int kThreads = 512;

// SLM layout for radix_select::select plus two collect-pass cursors:
//   hist[kBins], misc[8], small[kSmall], cursor[2] (above, tie)
constexpr int kSlmInts = rs::kBins + 8 + rs::kSmall + 2;
constexpr size_t kSlmBytes = kSlmInts * sizeof(int32_t);

// ---------------------------------------------------------------------------
// Shared selection + collect body. read_key(col) returns the order key of a
// valid column in [0, n); emit(slot, col) writes the transformed column into
// output slot `slot` (col<0 -> write -1). Caller guarantees n > topk.
// Returns the number of slots filled with real selections (<= topk).
// ---------------------------------------------------------------------------
template <typename ReadKey, typename Emit>
inline void select_and_collect(
    const sycl::nd_item<1>& item,
    int32_t* slm,
    int n,
    int topk,
    ReadKey&& read_key,
    Emit&& emit) {
  auto group = item.get_group();
  const int lid = static_cast<int>(item.get_local_linear_id());

  int32_t* hist = slm;
  int32_t* misc = hist + rs::kBins;
  int32_t* small = misc + 8;
  int32_t* cursor = small + rs::kSmall;  // [0] above cursor, [1] tie cursor

  auto for_keys = [&](auto&& fn) {
    for (int i = lid; i < n; i += kThreads)
      fn(read_key(i));
  };

  // Threshold = the topk-th largest key (order-key domain).
  const uint32_t threshold =
      rs::select<false, kThreads>(item, hist, misc, small, topk, for_keys);

  if (lid == 0) {
    cursor[0] = 0;
    cursor[1] = 0;
  }
  sycl::group_barrier(group);

  // Pass 1: emit everything strictly above the threshold.
  {
    rs::LocalAtomic above(cursor[0]);
    for (int i = lid; i < n; i += kThreads) {
      if (read_key(i) > threshold) {
        const int slot = above.fetch_add(1);
        if (slot < topk) emit(slot, i);
      }
    }
  }
  sycl::group_barrier(group);

  const int above_count = sycl::min(cursor[0], topk);

  // Pass 2: fill remaining slots from the k-th-value ties (arbitrary subset).
  if (above_count < topk) {
    rs::LocalAtomic tie(cursor[1]);
    for (int i = lid; i < n; i += kThreads) {
      if (read_key(i) == threshold) {
        const int slot = above_count + tie.fetch_add(1);
        if (slot < topk) emit(slot, i);
      }
    }
    sycl::group_barrier(group);
  }

  // Pad slots past the filled range with -1.
  const int filled = sycl::min(topk, above_count + sycl::max(0, cursor[1]));
  for (int s = filled + lid; s < topk; s += kThreads)
    emit(s, -1);
}

// Trivial path (n <= topk): emit columns 0..n-1 transformed, then -1.
template <typename Emit>
inline void
trivial_fill(const sycl::nd_item<1>& item, int n, int topk, Emit&& emit) {
  const int lid = static_cast<int>(item.get_local_linear_id());
  for (int s = lid; s < topk; s += kThreads)
    emit(s, s < n ? s : -1);
}

// ===========================================================================
// (a) ragged: prefill contiguous-KV.
//   row b selects top-k of scores[b][row_start : row_start + seq_len]; emits
//   selected_col + out_offset. scores is written in place: the <= (align-1)
//   columns ahead of an unaligned window base are masked to padding first (they
//   belong to a preceding request and would otherwise win selection).
// ===========================================================================
struct RaggedKernel : vllm::xpu::SyclKernelConfigConvention {
  sycl::local_accessor<int32_t, 1> slm_;
  float* scores_;
  const int32_t* seq_lens_;
  const int32_t* row_starts_;  // may be null
  const int32_t* out_offsets_;
  int32_t* out_;
  int64_t score_stride_;
  int topk_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_ = sycl::local_accessor<int32_t, 1>(sycl::range<1>(kSlmInts), cgh);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int b = static_cast<int>(item.get_group(0));
    const int lid = static_cast<int>(item.get_local_linear_id());
    const int n = seq_lens_[b];
    const int row_start = row_starts_ ? row_starts_[b] : 0;
    const int offset = out_offsets_[b];
    float* row = scores_ + static_cast<int64_t>(b) * score_stride_ + row_start;
    int32_t* out = out_ + static_cast<int64_t>(b) * topk_;

    auto emit = [&](int slot, int col) {
      out[slot] = col >= 0 ? col + offset : -1;
    };

    if (n <= topk_) {
      trivial_fill(item, n, topk_, emit);
      return;
    }

    auto read_key = [&](int i) { return rs::order_key(row[i]); };

    int32_t* slm = &slm_[0];
    select_and_collect(item, slm, n, topk_, read_key, emit);
  }
};

// ===========================================================================
// (b) paged: decode paged-KV + page-table transform.
//   row b selects top-k of scores[b][:seq_len]; output mode by pointers:
//     page_table == null             -> raw index
//     page_table given, raw == null  -> page-table index
//     both                           -> page index into out_, raw into raw_
// ===========================================================================
struct PagedKernel : vllm::xpu::SyclKernelConfigConvention {
  sycl::local_accessor<int32_t, 1> slm_;
  const float* scores_;
  const int32_t* seq_lens_;
  const int32_t* page_table_;  // may be null
  int32_t* out_;
  int32_t* raw_out_;  // may be null
  int64_t score_stride_;
  int64_t page_table_stride_;
  int topk_;
  int page_bits_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_ = sycl::local_accessor<int32_t, 1>(sycl::range<1>(kSlmInts), cgh);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int b = static_cast<int>(item.get_group(0));
    const int n = seq_lens_[b];
    const float* row = scores_ + static_cast<int64_t>(b) * score_stride_;
    int32_t* out = out_ + static_cast<int64_t>(b) * topk_;
    int32_t* raw =
        raw_out_ ? raw_out_ + static_cast<int64_t>(b) * topk_ : nullptr;
    const int32_t* ptab =
        page_table_ ? page_table_ + static_cast<int64_t>(b) * page_table_stride_
                    : nullptr;
    const uint32_t pmask = (1u << page_bits_) - 1u;

    auto transform = [&](int col) -> int32_t {
      if (col < 0) return -1;
      if (!ptab) return col;
      const uint32_t i = static_cast<uint32_t>(col);
      return (ptab[i >> page_bits_] << page_bits_) |
             static_cast<int32_t>(i & pmask);
    };
    auto emit = [&](int slot, int col) {
      out[slot] = transform(col);
      if (raw) raw[slot] = col >= 0 ? col : -1;
    };

    if (n <= topk_) {
      trivial_fill(item, n, topk_, emit);
      return;
    }

    auto read_key = [&](int i) { return rs::order_key(row[i]); };
    int32_t* slm = &slm_[0];
    select_and_collect(item, slm, n, topk_, read_key, emit);
  }
};

// ===========================================================================
// (c) sparse: V4.1 bf16 small rows + block transform.
//   row b selects top-k of bf16 logits[b][:valid_len]; emits
//   blocks[b, j>>3]<<3 | (j & 7). page_size (block size) is 8.
// ===========================================================================
struct SparseKernel : vllm::xpu::SyclKernelConfigConvention {
  sycl::local_accessor<int32_t, 1> slm_;
  const uint16_t* logits_;  // bf16 raw bits
  const int32_t* valid_lens_;
  const int32_t* blocks_;
  int32_t* out_;
  int64_t logit_stride_;
  int64_t block_stride_;
  int topk_;
  int block_bits_;  // log2(block size); 3 for size 8

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm_ = sycl::local_accessor<int32_t, 1>(sycl::range<1>(kSlmInts), cgh);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int b = static_cast<int>(item.get_group(0));
    const int n = valid_lens_[b];
    const uint16_t* row = logits_ + static_cast<int64_t>(b) * logit_stride_;
    int32_t* out = out_ + static_cast<int64_t>(b) * topk_;
    const int32_t* blk = blocks_ + static_cast<int64_t>(b) * block_stride_;
    const uint32_t bmask = (1u << block_bits_) - 1u;

    auto emit = [&](int slot, int col) {
      if (col < 0) {
        out[slot] = -1;
        return;
      }
      const uint32_t j = static_cast<uint32_t>(col);
      out[slot] = (blk[j >> block_bits_] << block_bits_) |
                  static_cast<int32_t>(j & bmask);
    };

    if (n <= topk_) {
      trivial_fill(item, n, topk_, emit);
      return;
    }

    auto read_key = [&](int i) { return order_key_bf16(row[i]); };
    int32_t* slm = &slm_[0];
    select_and_collect(item, slm, n, topk_, read_key, emit);
  }
};

}  // namespace topk_transform
}  // namespace vllm

// ===========================================================================
// Host entry points (global namespace, like top_k_per_row_*). Signatures
// mirror sglang's XPU dispatch (topk.py).
// ===========================================================================

void topk_transform_ragged(
    torch::Tensor& scores,             // [B, *] fp32, written in place
    const torch::Tensor& seq_lens,     // [B] int32
    torch::Tensor& out_indices,        // [B, topk] int32
    const torch::Tensor& out_offsets,  // [B] int32
    const std::optional<torch::Tensor>& row_starts) {  // [B] int32 or none
  TORCH_CHECK(scores.scalar_type() == at::kFloat, "ragged scores must be fp32");
  TORCH_CHECK(out_indices.scalar_type() == at::kInt);
  const int B = static_cast<int>(scores.size(0));
  const int topk = static_cast<int>(out_indices.size(1));
  if (B == 0 || topk == 0) return;

  const at::DeviceGuard device_guard(scores.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  vllm::topk_transform::RaggedKernel k;
  k.scores_ = scores.data_ptr<float>();
  k.seq_lens_ = seq_lens.data_ptr<int32_t>();
  k.row_starts_ =
      row_starts.has_value() ? row_starts->data_ptr<int32_t>() : nullptr;
  k.out_offsets_ = out_offsets.data_ptr<int32_t>();
  k.out_ = out_indices.data_ptr<int32_t>();
  k.score_stride_ = scores.stride(0);
  k.topk_ = topk;

  vllm::xpu::sycl_kernel_submit(
      queue,
      sycl::range<1>(static_cast<size_t>(B) * vllm::topk_transform::kThreads),
      sycl::range<1>(vllm::topk_transform::kThreads),
      k);
}

void topk_transform_paged(
    const torch::Tensor& scores,                     // [B, *] fp32
    const torch::Tensor& seq_lens,                   // [B] int32
    const std::optional<torch::Tensor>& page_table,  // [B, *] int32 or none
    torch::Tensor& out_indices,                      // [B, topk] int32
    int64_t page_size,
    const std::optional<torch::Tensor>& out_raw_indices) {  // [B, topk] or none
  TORCH_CHECK(scores.scalar_type() == at::kFloat, "paged scores must be fp32");
  TORCH_CHECK(out_indices.scalar_type() == at::kInt);
  TORCH_CHECK(
      (page_size & (page_size - 1)) == 0 && page_size >= 1,
      "page_size must be a power of two");
  const int B = static_cast<int>(scores.size(0));
  const int topk = static_cast<int>(out_indices.size(1));
  if (B == 0 || topk == 0) return;

  const at::DeviceGuard device_guard(scores.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  vllm::topk_transform::PagedKernel k;
  k.scores_ = scores.data_ptr<float>();
  k.seq_lens_ = seq_lens.data_ptr<int32_t>();
  k.page_table_ =
      page_table.has_value() ? page_table->data_ptr<int32_t>() : nullptr;
  k.out_ = out_indices.data_ptr<int32_t>();
  k.raw_out_ = out_raw_indices.has_value()
                   ? out_raw_indices->data_ptr<int32_t>()
                   : nullptr;
  k.score_stride_ = scores.stride(0);
  k.page_table_stride_ = page_table.has_value() ? page_table->stride(0) : 0;
  k.topk_ = topk;
  k.page_bits_ = static_cast<int>(std::log2(static_cast<double>(page_size)));

  vllm::xpu::sycl_kernel_submit(
      queue,
      sycl::range<1>(static_cast<size_t>(B) * vllm::topk_transform::kThreads),
      sycl::range<1>(vllm::topk_transform::kThreads),
      k);
}

void topk_transform_sparse(
    const torch::Tensor& logits,      // [B, *] bf16
    const torch::Tensor& valid_lens,  // [B] int32
    const torch::Tensor& blocks,      // [B, *] int32
    torch::Tensor& out_indices,       // [B, topk] int32
    int64_t block_size) {
  TORCH_CHECK(
      logits.scalar_type() == at::kBFloat16, "sparse logits must be bf16");
  TORCH_CHECK(out_indices.scalar_type() == at::kInt);
  TORCH_CHECK(
      (block_size & (block_size - 1)) == 0 && block_size >= 1,
      "block_size must be a power of two");
  const int B = static_cast<int>(logits.size(0));
  const int topk = static_cast<int>(out_indices.size(1));
  if (B == 0 || topk == 0) return;

  const at::DeviceGuard device_guard(logits.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  vllm::topk_transform::SparseKernel k;
  k.logits_ = reinterpret_cast<const uint16_t*>(logits.data_ptr());
  k.valid_lens_ = valid_lens.data_ptr<int32_t>();
  k.blocks_ = blocks.data_ptr<int32_t>();
  k.out_ = out_indices.data_ptr<int32_t>();
  k.logit_stride_ = logits.stride(0);
  k.block_stride_ = blocks.stride(0);
  k.topk_ = topk;
  k.block_bits_ = static_cast<int>(std::log2(static_cast<double>(block_size)));

  vllm::xpu::sycl_kernel_submit(
      queue,
      sycl::range<1>(static_cast<size_t>(B) * vllm::topk_transform::kThreads),
      sycl::range<1>(vllm::topk_transform::kThreads),
      k);
}
