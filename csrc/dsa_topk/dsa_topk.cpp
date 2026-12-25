// DeepSeek-V4 (DSA indexer) top-k v2: direct SYCL port of sglang's CUDA
// kernels.
//
// Stage 1: paged kernel (register-resident, seq_len <= 16384).
// Stage 3: streaming path (long rows) + ragged kernel (prefill).
// FAST/EXACT/DETERMINISTIC selectable by DSA_TOPK_MODE. bf16 sparse and the
// cluster replacement land in later stages.
//
// Port of:
//   sglang .../deepseek_v4/topk_v2.cuh         (kernels + transform + dispatch)
//   sglang .../deepseek_v4/topk_impl.cuh (TopKRegister/Streaming/radix/tie)

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "dispatch_utils.h"
#include "utils.h"
#include "sycl_launch.h"

#include "dsa_topk/topk_config.hpp"
#include "dsa_topk/topk_register.hpp"
#include "dsa_topk/topk_streaming.hpp"
#include "dsa_topk/topk_coop.hpp"
#include "dsa_topk/topk_capture.hpp"
#include "dsa_topk/dsa_topk_ragged_wg.h"
#include "dsa_topk/topk_bf16_small.hpp"

namespace vllm {
namespace dsa_topk {

using Register2 = TopKRegister<2>;  // <= 8192
using Register4 = TopKRegister<4>;  // <= 16384

// Shared storage: the largest Smem of all three paths.
union AllSmem {
  Register2::Smem r2;
  Register4::Smem r4;
  TopKStreaming::Smem st;
};

struct PageTransform {
  const int32_t* page_table;
  uint32_t page_bits;
  inline int32_t operator()(uint32_t i) const {
    const uint32_t mask = (1u << page_bits) - 1u;
    return (page_table[i >> page_bits] << page_bits) |
           static_cast<int32_t>(i & mask);
  }
};

// Decode streaming levels (histogram copies, see TopKStreamingHC): 3 uses
// eight copies, 4 uses four for devices with at most 128 KB of SLM.
template <int kLevel>
inline constexpr bool is_decode_level = kLevel == 3 || kLevel == 4;

template <int kLevel>
using DecodeStreaming = std::
    conditional_t<kLevel == 3, TopKStreamingDecode, TopKStreamingDecodeSlm128K>;

// SLM bytes a level needs (levels 3/4 add the histogram copies).
template <int kLevel>
inline constexpr size_t smem_bytes() {
  if constexpr (is_decode_level<kLevel>)
    return sizeof(typename DecodeStreaming<kLevel>::SmemT);
  else
    return sizeof(AllSmem);
}

// Dispatch one row's selection by level (0/1=register, 2=streaming,
// 3/4=decode streaming: histogram copies, see TopKStreamingHC).
template <int kLevel>
inline void run_forward(
    const sycl::nd_item<1>& item, const TopKProblem& problem, void* sm) {
  if constexpr (kLevel == 0) {
    Register2::forward(item, problem, sm);
  } else if constexpr (kLevel == 1) {
    Register4::forward(item, problem, sm);
  } else if constexpr (is_decode_level<kLevel>) {
    DecodeStreaming<kLevel>::forward(item, problem, sm);
  } else {
    TopKStreaming::forward(item, problem, sm);
  }
}

// ===========================================================================
// Paged decode kernel. kPaged: page-table transform vs raw indices.
// ===========================================================================
template <int kLevel, bool kPaged>
struct PagedKernel : vllm::xpu::SyclKernelScratchConvention {
  static_assert(
      kLevel != 2, "paged long rows use level 3/4 (decode streaming)");
  using Smem = std::conditional_t<
      is_decode_level<kLevel>,
      typename DecodeStreaming<kLevel>::SmemT,
      AllSmem>;
  static_assert(sizeof(Smem) == smem_bytes<kLevel>());
  const float* scores_;
  const int32_t* seq_lens_;
  const int32_t* page_table_;
  int32_t* out_;
  int64_t score_stride_;
  int64_t page_table_stride_;
  uint32_t topk_;
  uint32_t page_bits_;

  // The level's Smem at offset 0, the int32 stage right after it.
  struct ScratchLayout {
    size_t stage_off;
    size_t total;
  };
  static constexpr ScratchLayout scratch_layout() {
    vllm::xpu::ScratchPlan plan;
    plan.add<Smem>(1);
    const size_t stage_off =
        plan.add<int32_t>(kPaged ? TopKConfig::kMaxTopK : 1);
    return {stage_off, plan.bytes()};
  }

  size_t sycl_ker_scratch_bytes() const { return scratch_layout().total; }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(32)};
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t bx = item.get_group(0);
    const uint32_t tx = item.get_local_linear_id();
    const uint32_t topk = topk_;
    const uint32_t seq_len = static_cast<uint32_t>(seq_lens_[bx]);
    int32_t* out = out_ + static_cast<int64_t>(bx) * topk;

    PageTransform xform{
        kPaged ? page_table_ + static_cast<int64_t>(bx) * page_table_stride_
               : nullptr,
        page_bits_};

    if (seq_len <= topk) {
      for (uint32_t t = tx; t < topk; t += TopKConfig::kBlockSize) {
        int32_t val;
        if (t < seq_len)
          val = kPaged ? xform(t) : static_cast<int32_t>(t);
        else
          val = -1;
        out[t] = val;
      }
      return;
    }

    TopKProblem problem{
        scores_ + static_cast<int64_t>(bx) * score_stride_, out, topk, seq_len};
    int32_t* stage =
        kPaged ? vllm::xpu::scratch_ptr<int32_t>(scratch_layout().stage_off)
               : out;
    if constexpr (kPaged) problem.out = stage;
    // Decode streaming: row bx starts both passes (bx % 16) / 16 into the
    // row. Rows are 512 KB apart at 128K; reading the same offsets in
    // lockstep cost DRAM efficiency once phase 1 was fast (32 rows x 128K,
    // cold: 45.6 -> 35.6 us).
    if constexpr (is_decode_level<kLevel>)
      problem.rot = (bx % 16) * (seq_len / 4 / 16);

    run_forward<kLevel>(item, problem, vllm::xpu::scratch_ptr<char>());

    if constexpr (kPaged) {
      sycl::group_barrier(item.get_group());
      for (uint32_t t = tx; t < topk; t += TopKConfig::kBlockSize) {
        const int32_t raw = stage[t];
        out[t] = raw >= 0 ? xform(static_cast<uint32_t>(raw)) : -1;
      }
    }
  }
};

// ===========================================================================
// Ragged (prefill) kernel. Row b selects top-k of
// scores[b][row_start : row_start + seq_len] and emits
// selected_position + out_offset, -1 padded. No page table, no plan.
// (In-place head mask of the unaligned window is unnecessary here: the scan is
//  scalar from row_start, so columns before the window are never read.)
// ===========================================================================
template <int kLevel>
struct RaggedKernel : vllm::xpu::SyclKernelScratchConvention {
  float* scores_;
  const int32_t* seq_lens_;
  const int32_t* row_starts_;  // may be null
  const int32_t* out_offsets_;
  int32_t* out_;
  int64_t score_stride_;
  uint32_t topk_;

  size_t sycl_ker_scratch_bytes() const { return sizeof(AllSmem); }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(32)};
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t bx = item.get_group(0);
    const uint32_t tx = item.get_local_linear_id();
    const uint32_t topk = topk_;
    const uint32_t seq_len = static_cast<uint32_t>(seq_lens_[bx]);
    const int32_t row_start = row_starts_ ? row_starts_[bx] : 0;
    const int32_t offset = out_offsets_[bx];
    int32_t* out = out_ + static_cast<int64_t>(bx) * topk;
    const float* in =
        scores_ + static_cast<int64_t>(bx) * score_stride_ + row_start;

    if (seq_len <= topk) {
      for (uint32_t t = tx; t < topk; t += TopKConfig::kBlockSize)
        out[t] = t < seq_len ? static_cast<int32_t>(t) + offset : -1;
      return;
    }

    TopKProblem problem{in, out, topk, seq_len, offset, 0};
    run_forward<kLevel>(item, problem, vllm::xpu::scratch_ptr<char>());
  }
};

// ===========================================================================
// Ragged (prefill) sampled-capture path for medium rows (see
// topk_capture.hpp): 128 threads a row, single streaming pass. A row the
// capture cannot finish (prediction miss, too short to sample, too long to
// address) is appended to a fail list ws[1 + i] (count in ws[0]) and redone
// exactly by RaggedFallbackKernel. Output contract identical to RaggedKernel.
// ===========================================================================
struct RaggedCaptureKernel : vllm::xpu::SyclKernelScratchConvention {
  const float* scores_;
  const int32_t* seq_lens_;
  const int32_t* row_starts_;  // may be null
  const int32_t* out_offsets_;
  int32_t* out_;
  int32_t* ws_;  // [0] fail count, [1 + i] failed row ids
  int64_t score_stride_;
  uint32_t topk_;

  size_t sycl_ker_scratch_bytes() const { return sizeof(cap::CaptureSmem); }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(32)};
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t bx = item.get_group(0);
    const uint32_t tx = item.get_local_linear_id();
    const uint32_t topk = topk_;
    const uint32_t seq_len = static_cast<uint32_t>(seq_lens_[bx]);
    const int32_t row_start = row_starts_ ? row_starts_[bx] : 0;
    const int32_t offset = out_offsets_[bx];
    int32_t* out = out_ + static_cast<int64_t>(bx) * topk;
    const float* in =
        scores_ + static_cast<int64_t>(bx) * score_stride_ + row_start;

    if (seq_len <= topk) {
      for (uint32_t t = tx; t < topk; t += cap::kThreads)
        out[t] = t < seq_len ? static_cast<int32_t>(t) + offset : -1;
      return;
    }
    // Uniform per row: every thread reads the same seq_len / result.
    bool done = false;
    if (seq_len >= static_cast<uint32_t>(cap::kCapMinRow) &&
        seq_len <= static_cast<uint32_t>(cap::kMaxRow)) {
      auto& f =
          *reinterpret_cast<cap::CaptureSmem*>(vllm::xpu::scratch_ptr<char>());
      done = cap::captureRow(
          item,
          f,
          in,
          static_cast<int>(seq_len),
          out,
          static_cast<int>(topk),
          offset);
    }
    if (!done && tx == 0) {
      const int32_t i = GAtomic(ws_[0]).fetch_add(1);
      ws_[1 + i] = static_cast<int32_t>(bx);
    }
  }
};

// Exact redo of the rows a capture path listed, on the existing 1024-thread
// path. Fixed grid; each work-group walks the list with a grid stride, so an
// empty list costs one read a group. Every listed row has seq_len > topk.
template <int kLevel>
struct RaggedFallbackKernel : vllm::xpu::SyclKernelScratchConvention {
  float* scores_;
  const int32_t* seq_lens_;
  const int32_t* row_starts_;  // may be null
  const int32_t* out_offsets_;
  int32_t* out_;
  const int32_t* fail_count_;
  const int32_t* fail_list_;
  int64_t score_stride_;
  uint32_t topk_;

  size_t sycl_ker_scratch_bytes() const { return sizeof(AllSmem); }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(32)};
  }

  void operator()(sycl::nd_item<1> item) const {
    const int32_t n = fail_count_[0];
    const int32_t grid = static_cast<int32_t>(item.get_group_range(0));
    for (int32_t i = static_cast<int32_t>(item.get_group(0)); i < n;
         i += grid) {
      const uint32_t bx = static_cast<uint32_t>(fail_list_[i]);
      const uint32_t seq_len = static_cast<uint32_t>(seq_lens_[bx]);
      const int32_t row_start = row_starts_ ? row_starts_[bx] : 0;
      const float* in =
          scores_ + static_cast<int64_t>(bx) * score_stride_ + row_start;
      int32_t* out = out_ + static_cast<int64_t>(bx) * topk_;
      TopKProblem problem{in, out, topk_, seq_len, out_offsets_[bx], 0};
      run_forward<kLevel>(item, problem, vllm::xpu::scratch_ptr<char>());
      sycl::group_barrier(item.get_group());  // SLM reused by the next row
    }
  }
};

// ===========================================================================
// Ragged long rows (16384 < width <= 65536): segmented single-pass capture,
// K0 plan / K1 capture per kLongSeg-column segment / K2 select
// (topk_capture.hpp), rows given up on redone by RaggedFallbackKernel<2>
// (streaming). 128 threads.
// ===========================================================================
struct RaggedLongArgs {
  const float* scores;
  const int32_t* seq_lens;
  const int32_t* row_starts;  // may be null
  const int32_t* out_offsets;
  int32_t* out;
  int64_t score_stride;
  uint32_t topk;
  cap::LongWs ws;

  inline const float* row(uint32_t bx) const {
    return scores + static_cast<int64_t>(bx) * score_stride +
           (row_starts ? row_starts[bx] : 0);
  }
};

struct RaggedLongPlanKernel : vllm::xpu::SyclKernelScratchConvention {
  RaggedLongArgs a_;

  size_t sycl_ker_scratch_bytes() const { return sizeof(cap::LongPlanSmem); }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(32)};
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t bx = item.get_group(0);
    const uint32_t tx = item.get_local_linear_id();
    const int length = a_.seq_lens[bx];
    // K2 (a later launch) is the first to append; reset its count here.
    if (bx == 0 && tx == 0) a_.ws.failCount[0] = 0;
    if (length <= static_cast<int>(a_.topk) || length > cap::kMaxRow) {
      // trivial rows: K2 writes them; too-long rows: fail -> exact redo
      if (tx == 0) {
        a_.ws.cutKey[bx] = -1;
        a_.ws.count[bx] = 0;
        a_.ws.fail[bx] = length > cap::kMaxRow ? 1 : 0;
      }
      return;
    }
    auto& s =
        *reinterpret_cast<cap::LongPlanSmem*>(vllm::xpu::scratch_ptr<char>());
    cap::longPlan(
        item,
        s,
        a_.row(bx),
        length,
        static_cast<int>(a_.topk),
        static_cast<int>(bx),
        a_.ws);
  }
};

struct RaggedLongCaptureKernel : vllm::xpu::SyclKernelScratchConvention {
  RaggedLongArgs a_;
  int nseg_;

  size_t sycl_ker_scratch_bytes() const { return sizeof(cap::LongCaptureSmem); }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(32)};
  }

  void operator()(sycl::nd_item<1> item) const {
    const int g = item.get_group(0);
    const uint32_t bx = static_cast<uint32_t>(g / nseg_);
    const int segStart = (g % nseg_) * cap::kLongSeg;
    const int length = a_.seq_lens[bx];
    const int cutKey = a_.ws.cutKey[bx];
    if (length <= static_cast<int>(a_.topk) || cutKey < 0 || segStart >= length)
      return;
    auto& s = *reinterpret_cast<cap::LongCaptureSmem*>(
        vllm::xpu::scratch_ptr<char>());
    cap::longCapture(
        item,
        s,
        a_.row(bx),
        segStart,
        sycl::min(cap::kLongSeg, length - segStart),
        cutKey,
        static_cast<int>(bx),
        a_.ws);
  }
};

struct RaggedLongSelectKernel : vllm::xpu::SyclKernelScratchConvention {
  RaggedLongArgs a_;

  size_t sycl_ker_scratch_bytes() const { return sizeof(cap::LongSelectSmem); }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(32)};
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t bx = item.get_group(0);
    const uint32_t tx = item.get_local_linear_id();
    const uint32_t topk = a_.topk;
    const uint32_t length = static_cast<uint32_t>(a_.seq_lens[bx]);
    const int32_t offset = a_.out_offsets[bx];
    int32_t* out = a_.out + static_cast<int64_t>(bx) * topk;
    if (length <= topk) {
      for (uint32_t t = tx; t < topk; t += cap::kThreads)
        out[t] = t < length ? static_cast<int32_t>(t) + offset : -1;
      return;
    }
    auto& s =
        *reinterpret_cast<cap::LongSelectSmem*>(vllm::xpu::scratch_ptr<char>());
    const bool done = cap::longSelect(
        item,
        s,
        a_.row(bx),
        out,
        static_cast<int>(topk),
        offset,
        static_cast<int>(bx),
        a_.ws);
    if (!done && tx == 0) {
      const int32_t i = GAtomic(a_.ws.failCount[0]).fetch_add(1);
      a_.ws.failList[i] = static_cast<int32_t>(bx);
    }
  }
};

// ===========================================================================
// Sparse (cand) kernel: bf16 logits, select top-k of the first valid_len
// columns, emit blocks[b, j>>block_bits]<<block_bits | (j & mask). Reuses the
// register-resident pipeline by widening bf16 -> fp32 on load.
// ===========================================================================
template <int kLevel>
struct SparseKernel : vllm::xpu::SyclKernelScratchConvention {
  const sycl::ext::oneapi::bfloat16* logits_;
  const int32_t* valid_lens_;
  const int32_t* blocks_;
  int32_t* out_;
  int64_t logit_stride_;
  int64_t block_stride_;
  uint32_t topk_;
  uint32_t block_bits_;

  // AllSmem at offset 0, the int32 stage right after it.
  struct ScratchLayout {
    size_t stage_off;
    size_t total;
  };
  static constexpr ScratchLayout scratch_layout() {
    vllm::xpu::ScratchPlan plan;
    plan.add<AllSmem>(1);
    const size_t stage_off = plan.add<int32_t>(TopKConfig::kMaxTopK);
    return {stage_off, plan.bytes()};
  }

  size_t sycl_ker_scratch_bytes() const { return scratch_layout().total; }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(32)};
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t bx = item.get_group(0);
    const uint32_t tx = item.get_local_linear_id();
    const uint32_t topk = topk_;
    const uint32_t n = static_cast<uint32_t>(valid_lens_[bx]);
    int32_t* out = out_ + static_cast<int64_t>(bx) * topk;
    const int32_t* blk = blocks_ + static_cast<int64_t>(bx) * block_stride_;
    const uint32_t bmask = (1u << block_bits_) - 1u;
    const auto xform = [&](uint32_t j) -> int32_t {
      return (blk[j >> block_bits_] << block_bits_) |
             static_cast<int32_t>(j & bmask);
    };

    if (n <= topk) {
      for (uint32_t t = tx; t < topk; t += TopKConfig::kBlockSize)
        out[t] = t < n ? xform(t) : -1;
      return;
    }

    int32_t* stage =
        vllm::xpu::scratch_ptr<int32_t>(scratch_layout().stage_off);
    TopKProblem problem{nullptr, stage, topk, n};
    const sycl::ext::oneapi::bfloat16* in =
        logits_ + static_cast<int64_t>(bx) * logit_stride_;

    if constexpr (kLevel == 0)
      Register2::forward_in(item, problem, in, vllm::xpu::scratch_ptr<char>());
    else
      Register4::forward_in(item, problem, in, vllm::xpu::scratch_ptr<char>());

    sycl::group_barrier(item.get_group());
    for (uint32_t t = tx; t < topk; t += TopKConfig::kBlockSize) {
      const int32_t raw = stage[t];
      out[t] = raw >= 0 ? xform(static_cast<uint32_t>(raw)) : -1;
    }
  }
};

// ===========================================================================
// Sparse (cand) kernel, bf16-native: exact two-pass 8-bit radix select on
// ordered 16-bit bf16 keys (port of sglang topk_bf16_small.cuh, adapted for
// Xe; see topk_bf16_small.hpp). Same interface and output as SparseKernel.
// Requires 16 B aligned rows; otherwise (or DSA_TOPK_SPARSE_LEGACY=1) the
// fp32 register path SparseKernel is used.
// ===========================================================================
struct SparseBF16Kernel : vllm::xpu::SyclKernelScratchConvention {
  using C = bf16s::Config;
  const uint16_t* logits_;
  const int32_t* valid_lens_;
  const int32_t* blocks_;
  int32_t* out_;
  int64_t logit_stride_;
  int64_t block_stride_;
  uint32_t topk_;
  uint32_t block_bits_;

  size_t sycl_ker_scratch_bytes() const {
    return static_cast<size_t>(C::kSmemWords) * sizeof(uint32_t);
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(C::kSG)};
  }

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t bx = item.get_group(0);
    const uint32_t tx = item.get_local_linear_id();
    const uint32_t topk = topk_;
    const uint32_t n = static_cast<uint32_t>(valid_lens_[bx]);
    int32_t* out = out_ + static_cast<int64_t>(bx) * topk;
    const int32_t* blk = blocks_ + static_cast<int64_t>(bx) * block_stride_;
    const uint32_t bmask = (1u << block_bits_) - 1u;
    const auto xform = [&](uint32_t j) -> int32_t {
      return (blk[j >> block_bits_] << block_bits_) |
             static_cast<int32_t>(j & bmask);
    };

    if (n <= topk) {
      for (uint32_t t = tx; t < topk; t += C::kBlockSize)
        out[t] = t < n ? xform(t) : -1;
      return;
    }

    uint32_t* smem = vllm::xpu::scratch_ptr<uint32_t>();
    const uint16_t* row = logits_ + static_cast<int64_t>(bx) * logit_stride_;
    const uint32_t num_staged =
        bf16s::select_row<C::kSG>(item, row, n, topk, smem);
    const uint32_t* stage = smem + C::kUnion;
    for (uint32_t t = tx; t < topk; t += C::kBlockSize)
      out[t] = t < num_staged ? xform(stage[t]) : -1;
  }
};

// ---------------------------------------------------------------------------
template <int kLevel>
static void launch_paged(
    sycl::queue& queue,
    const float* scores,
    const int32_t* seq_lens,
    const int32_t* page_table,
    int32_t* out,
    uint32_t B,
    int64_t score_stride,
    int64_t page_table_stride,
    uint32_t topk,
    uint32_t page_bits,
    bool paged) {
  const sycl::range<1> global(static_cast<size_t>(B) * TopKConfig::kBlockSize);
  const sycl::range<1> local(TopKConfig::kBlockSize);
  if (paged) {
    PagedKernel<kLevel, true> k;
    k.scores_ = scores;
    k.seq_lens_ = seq_lens;
    k.page_table_ = page_table;
    k.out_ = out;
    k.score_stride_ = score_stride;
    k.page_table_stride_ = page_table_stride;
    k.topk_ = topk;
    k.page_bits_ = page_bits;
    vllm::xpu::sycl_kernel_submit(queue, global, local, k);
  } else {
    PagedKernel<kLevel, false> k;
    k.scores_ = scores;
    k.seq_lens_ = seq_lens;
    k.page_table_ = nullptr;
    k.out_ = out;
    k.score_stride_ = score_stride;
    k.page_table_stride_ = 0;
    k.topk_ = topk;
    k.page_bits_ = page_bits;
    vllm::xpu::sycl_kernel_submit(queue, global, local, k);
  }
}

template <int kLevel>
static void launch_ragged(
    sycl::queue& queue,
    float* scores,
    const int32_t* seq_lens,
    const int32_t* row_starts,
    const int32_t* out_offsets,
    int32_t* out,
    uint32_t B,
    int64_t score_stride,
    uint32_t topk) {
  const sycl::range<1> global(static_cast<size_t>(B) * TopKConfig::kBlockSize);
  const sycl::range<1> local(TopKConfig::kBlockSize);
  RaggedKernel<kLevel> k;
  k.scores_ = scores;
  k.seq_lens_ = seq_lens;
  k.row_starts_ = row_starts;
  k.out_offsets_ = out_offsets;
  k.out_ = out;
  k.score_stride_ = score_stride;
  k.topk_ = topk;
  vllm::xpu::sycl_kernel_submit(queue, global, local, k);
}

// Level from the row width: 0 (<=8192), 1 (<=16384), 2 (streaming).
inline int level_for(int64_t max_seq) {
  if (max_seq <= (int64_t)Register2::kMaxSeqLen) return 0;
  if (max_seq <= (int64_t)Register4::kMaxSeqLen) return 1;
  return 2;
}

template <int kLevel>
static void launch_sparse(
    sycl::queue& queue,
    const sycl::ext::oneapi::bfloat16* logits,
    const int32_t* valid_lens,
    const int32_t* blocks,
    int32_t* out,
    uint32_t B,
    int64_t logit_stride,
    int64_t block_stride,
    uint32_t topk,
    uint32_t block_bits) {
  const sycl::range<1> global(static_cast<size_t>(B) * TopKConfig::kBlockSize);
  const sycl::range<1> local(TopKConfig::kBlockSize);
  SparseKernel<kLevel> k;
  k.logits_ = logits;
  k.valid_lens_ = valid_lens;
  k.blocks_ = blocks;
  k.out_ = out;
  k.logit_stride_ = logit_stride;
  k.block_stride_ = block_stride;
  k.topk_ = topk;
  k.block_bits_ = block_bits;
  vllm::xpu::sycl_kernel_submit(queue, global, local, k);
}

// Probe XeCore count (gpu_slices * subslices_per_slice).
static int probe_xe_cores(sycl::queue& queue) {
  const auto& d = queue.get_device();
  int c = d.get_info<sycl::ext::intel::info::device::gpu_slices>() *
          d.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
  return c > 0 ? c : 1;
}

// Cooperative multi-WG launch for long single rows. Returns false if the shape
// does not warrant it (caller falls back to single-WG streaming).
static bool launch_coop(
    sycl::queue& queue,
    const float* scores,
    const int32_t* seq_lens,
    const int32_t* page_table,
    int32_t* out,
    uint32_t B,
    int64_t score_stride,
    int64_t page_table_stride,
    uint32_t topk,
    uint32_t page_bits,
    bool paged,
    const at::Device& device) {
  if ((int64_t)score_stride <= (int64_t)Register4::kMaxSeqLen) return false;
  if (std::getenv("DSA_NO_COOP")) return false;
  const int xeCores = probe_xe_cores(queue);
  if ((int)B >= xeCores) return false;

  int numGroups = (int)B;
  if (numGroups > xeCores) numGroups = xeCores;
  if (numGroups < 1) numGroups = 1;
  int ctasPerGroup = xeCores / numGroups;
  if (numGroups * ctasPerGroup > xeCores) ctasPerGroup = xeCores / numGroups;
  // Cooperation pays off while each row gets enough WGs; otherwise the
  // single-WG streaming path (many rows in parallel) is faster. Measured
  // (kernel us, cold, torch.rand, topk 512, coop vs decode streaming):
  //   64K : 4 rows (8 WGs) 17.8 vs 18.6, 8 rows (4 WGs) 20.1 vs 19.1;
  //   128K: 8 rows (4 WGs) 25.0 vs 29.3, 16 rows (2 WGs) 32.0 vs 29.9.
  // So >= 8 WGs a row up to 64K columns, >= 4 beyond.
  const int minCtas = score_stride > 65536 ? 4 : 8;
  if (ctasPerGroup < minCtas) return false;

  const int64_t stateInts = (int64_t)numGroups * CoopBase::kStateInts;
  auto opts = at::TensorOptions().dtype(at::kInt).device(device);
  at::Tensor workspace = at::zeros({stateInts}, opts);

  const sycl::range<1> global(
      static_cast<size_t>(numGroups) * ctasPerGroup * TopKConfig::kBlockSize);
  const sycl::range<1> local(TopKConfig::kBlockSize);
  CoopKernel k;
  k.scores_ = scores;
  k.seq_lens_ = seq_lens;
  k.page_table_ = paged ? page_table : nullptr;
  k.out_ = out;
  k.state_ = workspace.data_ptr<int32_t>();
  k.score_stride_ = score_stride;
  k.page_table_stride_ = page_table_stride;
  k.topk_ = topk;
  k.page_bits_ = page_bits;
  k.num_rows_ = (int)B;
  k.num_groups_ = numGroups;
  k.ctas_per_group_ = ctasPerGroup;
  vllm::xpu::sycl_kernel_submit(queue, global, local, k);
  return true;
}

// Whether PagedKernel<kLevel> fits the device's SLM. Level 3 needs about
// 146 KB, more than devices such as BMG (128 KB) provide.
template <int kLevel>
static bool decode_fits_slm(const sycl::queue& queue, bool paged) {
  const size_t need = paged
                          ? PagedKernel<kLevel, true>::scratch_layout().total
                          : PagedKernel<kLevel, false>::scratch_layout().total;
  // Keep 4 KB back: BMG (128 KB) rejects requests close to the full size.
  return need + 4096 <=
         queue.get_device().get_info<sycl::info::device::local_mem_size>();
}

}  // namespace dsa_topk
}  // namespace vllm

// ===========================================================================
// Host entry points (global namespace). Signatures mirror sglang XPU dispatch.
// ===========================================================================
void dsa_topk_paged(
    const torch::Tensor& scores,
    const torch::Tensor& seq_lens,
    const std::optional<torch::Tensor>& page_table,
    torch::Tensor& out_indices,
    int64_t page_size,
    const std::optional<torch::Tensor>& out_raw_indices) {
  using namespace vllm::dsa_topk;
  TORCH_CHECK(scores.scalar_type() == at::kFloat, "scores must be fp32");
  TORCH_CHECK(out_indices.scalar_type() == at::kInt);
  TORCH_CHECK(
      !out_raw_indices.has_value(),
      "dsa_topk_paged dual output not yet supported (stage 2+)");
  TORCH_CHECK(
      (page_size & (page_size - 1)) == 0 && page_size >= 1,
      "page_size must be a power of two");
  const uint32_t B = static_cast<uint32_t>(scores.size(0));
  const uint32_t topk = static_cast<uint32_t>(out_indices.size(1));
  if (B == 0 || topk == 0) return;
  TORCH_CHECK(topk <= TopKConfig::kMaxTopK, "topk exceeds kMaxTopK");

  const at::DeviceGuard device_guard(scores.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  const bool paged = page_table.has_value();
  const uint32_t page_bits =
      static_cast<uint32_t>(std::log2(static_cast<double>(page_size)));
  const int32_t* pt = paged ? page_table->data_ptr<int32_t>() : nullptr;
  const int64_t pt_stride = paged ? page_table->stride(0) : 0;
  const float* s = scores.data_ptr<float>();
  const int32_t* sl = seq_lens.data_ptr<int32_t>();
  int32_t* o = out_indices.data_ptr<int32_t>();
  const int64_t sstride = scores.stride(0);
  const int level = level_for(scores.size(1));

  if (level == 0)
    launch_paged<0>(
        queue, s, sl, pt, o, B, sstride, pt_stride, topk, page_bits, paged);
  else if (level == 1)
    launch_paged<1>(
        queue, s, sl, pt, o, B, sstride, pt_stride, topk, page_bits, paged);
  else {
    // Long rows: try the cooperative multi-WG path (few rows), else single-WG.
    if (!launch_coop(
            queue,
            s,
            sl,
            pt,
            o,
            B,
            sstride,
            pt_stride,
            topk,
            page_bits,
            paged,
            scores.device())) {
      if (decode_fits_slm<3>(queue, paged))
        launch_paged<3>(
            queue, s, sl, pt, o, B, sstride, pt_stride, topk, page_bits, paged);
      else
        launch_paged<4>(
            queue, s, sl, pt, o, B, sstride, pt_stride, topk, page_bits, paged);
    }
  }
}

void dsa_topk_ragged(
    torch::Tensor& scores,
    const torch::Tensor& seq_lens,
    torch::Tensor& out_indices,
    const torch::Tensor& out_offsets,
    const std::optional<torch::Tensor>& row_starts) {
  using namespace vllm::dsa_topk;
  TORCH_CHECK(scores.scalar_type() == at::kFloat, "scores must be fp32");
  TORCH_CHECK(out_indices.scalar_type() == at::kInt);
  const uint32_t B = static_cast<uint32_t>(scores.size(0));
  const uint32_t topk = static_cast<uint32_t>(out_indices.size(1));
  if (B == 0 || topk == 0) return;
  TORCH_CHECK(topk <= TopKConfig::kMaxTopK, "topk exceeds kMaxTopK");

  const at::DeviceGuard device_guard(scores.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  const int32_t* rs =
      row_starts.has_value() ? row_starts->data_ptr<int32_t>() : nullptr;
  float* s = scores.data_ptr<float>();
  const int32_t* sl = seq_lens.data_ptr<int32_t>();
  const int32_t* off = out_offsets.data_ptr<int32_t>();
  int32_t* o = out_indices.data_ptr<int32_t>();
  const int64_t sstride = scores.stride(0);
  const int level = level_for(scores.size(1));

  // Sampled single-pass capture paths (128 threads), with the rows they give
  // up on redone exactly by the existing 1024-thread path:
  //   4096 < width <= 16384, topk <= 1024 : one capture group a row;
  //   16384 < width <= 65536, topk <= 512 : K0 plan / K1 segment capture /
  //                                         K2 select (reads the row ~once).
  // DSA_TOPK_NO_CAPTURE forces the old paths (A/B and debugging).
  const int64_t width = scores.size(1);
  static const bool kNoCapture = std::getenv("DSA_TOPK_NO_CAPTURE") != nullptr;
  const bool medium = width > 4096 && width <= 16384 &&
                      topk <= static_cast<uint32_t>(cap::kCapMaxTopK);
  const bool lng = width > 16384 && width <= cap::kMaxRow && topk <= 512;
  if (!kNoCapture && (medium || lng)) {
    const auto iopts =
        at::TensorOptions().dtype(at::kInt).device(scores.device());
    const int64_t nb = static_cast<int64_t>(B);
    // Exact redo of listed rows: two resident 1024-thread groups per Xe core.
    const uint32_t grid = std::min<uint32_t>(
        B, 2u * static_cast<uint32_t>(probe_xe_cores(queue)));
    const sycl::range<1> fb_global(
        static_cast<size_t>(grid) * TopKConfig::kBlockSize);
    const sycl::range<1> fb_local(TopKConfig::kBlockSize);
    auto fallback = [&](auto k, const int32_t* count, const int32_t* list) {
      k.scores_ = s;
      k.seq_lens_ = sl;
      k.row_starts_ = rs;
      k.out_offsets_ = off;
      k.out_ = o;
      k.fail_count_ = count;
      k.fail_list_ = list;
      k.score_stride_ = sstride;
      k.topk_ = topk;
      vllm::xpu::sycl_kernel_submit(queue, fb_global, fb_local, k);
    };
    const sycl::range<1> cap_local(cap::kThreads);

    if (medium) {
      auto ws = at::empty({nb + 1}, iopts);  // [0] count, [1 + i] rows
      int32_t* w = ws.data_ptr<int32_t>();
      queue.memset(w, 0, sizeof(int32_t));
      RaggedCaptureKernel kc;
      kc.scores_ = s;
      kc.seq_lens_ = sl;
      kc.row_starts_ = rs;
      kc.out_offsets_ = off;
      kc.out_ = o;
      kc.ws_ = w;
      kc.score_stride_ = sstride;
      kc.topk_ = topk;
      vllm::xpu::sycl_kernel_submit(
          queue,
          sycl::range<1>(static_cast<size_t>(B) * cap::kThreads),
          cap_local,
          kc);
      if (level == 0)
        fallback(RaggedFallbackKernel<0>{}, w, w + 1);
      else
        fallback(RaggedFallbackKernel<1>{}, w, w + 1);
      return;
    }

    // Long rows. meta: cutKey[B] | count[B] | fail[B] | failList[B] | failCount
    // (all written by K0 before use, no memset); cap: B x kLongSlots.
    auto meta = at::empty({4 * nb + 1}, iopts);
    auto capbuf = at::empty({nb, static_cast<int64_t>(cap::kLongSlots)}, iopts);
    int32_t* m = meta.data_ptr<int32_t>();
    RaggedLongArgs a{
        s,
        sl,
        rs,
        off,
        o,
        sstride,
        topk,
        cap::LongWs{
            m,
            m + nb,
            m + 2 * nb,
            capbuf.data_ptr<int32_t>(),
            m + 3 * nb,
            m + 4 * nb}};
    const sycl::range<1> per_row(static_cast<size_t>(B) * cap::kThreads);
    const int nseg =
        static_cast<int>((width + cap::kLongSeg - 1) / cap::kLongSeg);
    RaggedLongPlanKernel k0;
    k0.a_ = a;
    vllm::xpu::sycl_kernel_submit(queue, per_row, cap_local, k0);
    RaggedLongCaptureKernel k1;
    k1.a_ = a;
    k1.nseg_ = nseg;
    vllm::xpu::sycl_kernel_submit(
        queue,
        sycl::range<1>(static_cast<size_t>(B) * nseg * cap::kThreads),
        cap_local,
        k1);
    RaggedLongSelectKernel k2;
    k2.a_ = a;
    vllm::xpu::sycl_kernel_submit(queue, per_row, cap_local, k2);
    fallback(RaggedFallbackKernel<2>{}, a.ws.failCount, a.ws.failList);
    return;
  }

  // Smaller work-groups: same algorithm and selection, more rows resident per
  // Xe core (1024-item groups fit 2, the rows are latency-bound). Per-width
  // best size measured on prefill rows: 8K 201 -> 131 us (256), 16K 347 ->
  // 270 (512), 32K 566 -> 415 (256), 64K 831 -> 733 (512).
  // DSA_TOPK_RAGGED_WG=1024 forces the original 1024-item kernels (A/B).
  static const bool kWg1024 = [] {
    const char* e = std::getenv("DSA_TOPK_RAGGED_WG");
    return e != nullptr && std::atoi(e) == 1024;
  }();
  if (!kWg1024) {
    if (width <= 8192)  // TopKRegister<8> x 256 items
      ragged_wg256(queue, s, sl, rs, off, o, B, sstride, topk, false);
    else if (width <= 16384)  // TopKRegister<8> x 512 items
      ragged_wg512(queue, s, sl, rs, off, o, B, sstride, topk, false);
    else if (width <= 32768)  // TopKStreaming x 256 items
      ragged_wg256(queue, s, sl, rs, off, o, B, sstride, topk, true);
    else  // TopKStreaming x 512 items
      ragged_wg512(queue, s, sl, rs, off, o, B, sstride, topk, true);
    return;
  }

  if (level == 0)
    launch_ragged<0>(queue, s, sl, rs, off, o, B, sstride, topk);
  else if (level == 1)
    launch_ragged<1>(queue, s, sl, rs, off, o, B, sstride, topk);
  else
    launch_ragged<2>(queue, s, sl, rs, off, o, B, sstride, topk);
}

void dsa_topk_sparse(
    const torch::Tensor& logits,
    const torch::Tensor& valid_lens,
    const torch::Tensor& blocks,
    torch::Tensor& out_indices,
    int64_t block_size) {
  using namespace vllm::dsa_topk;
  TORCH_CHECK(logits.scalar_type() == at::kBFloat16, "logits must be bf16");
  TORCH_CHECK(out_indices.scalar_type() == at::kInt);
  TORCH_CHECK(
      (block_size & (block_size - 1)) == 0 && block_size >= 1,
      "block_size must be a power of two");
  const uint32_t B = static_cast<uint32_t>(logits.size(0));
  const uint32_t topk = static_cast<uint32_t>(out_indices.size(1));
  if (B == 0 || topk == 0) return;
  TORCH_CHECK(topk <= TopKConfig::kMaxTopK, "topk exceeds kMaxTopK");
  TORCH_CHECK(
      logits.size(1) <= (int64_t)Register4::kMaxSeqLen,
      "sparse rows must be <= 16384 (bf16 register path)");
  TORCH_CHECK(logits.stride(1) == 1, "logits must have unit column stride");

  const at::DeviceGuard device_guard(logits.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  const auto* lg =
      reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(logits.data_ptr());
  const int32_t* vl = valid_lens.data_ptr<int32_t>();
  const int32_t* bk = blocks.data_ptr<int32_t>();
  int32_t* o = out_indices.data_ptr<int32_t>();
  const uint32_t block_bits =
      static_cast<uint32_t>(std::log2(static_cast<double>(block_size)));
  // bf16-native exact radix select; needs 16 B aligned rows.
  // DSA_TOPK_SPARSE_LEGACY=1 forces the fp32 register path.
  static const bool kSparseLegacy =
      std::getenv("DSA_TOPK_SPARSE_LEGACY") != nullptr;
  const bool aligned =
      (reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0) &&
      (logits.stride(0) % bf16s::Config::kVecSize == 0) &&
      logits.stride(1) == 1;
  if (!kSparseLegacy && aligned && topk <= bf16s::Config::kMaxTopK &&
      logits.size(1) <= (int64_t)bf16s::Config::kMaxSeqLen) {
    const sycl::range<1> global(
        static_cast<size_t>(B) * bf16s::Config::kBlockSize);
    const sycl::range<1> local(bf16s::Config::kBlockSize);
    SparseBF16Kernel k;
    k.logits_ = reinterpret_cast<const uint16_t*>(logits.data_ptr());
    k.valid_lens_ = vl;
    k.blocks_ = bk;
    k.out_ = o;
    k.logit_stride_ = logits.stride(0);
    k.block_stride_ = blocks.stride(0);
    k.topk_ = topk;
    k.block_bits_ = block_bits;
    vllm::xpu::sycl_kernel_submit(queue, global, local, k);
    return;
  }

  const int level = level_for(logits.size(1));  // 0 or 1 (<=16384)

  if (level == 0)
    launch_sparse<0>(
        queue,
        lg,
        vl,
        bk,
        o,
        B,
        logits.stride(0),
        blocks.stride(0),
        topk,
        block_bits);
  else
    launch_sparse<1>(
        queue,
        lg,
        vl,
        bk,
        o,
        B,
        logits.stride(0),
        blocks.stride(0),
        topk,
        block_bits);
}
