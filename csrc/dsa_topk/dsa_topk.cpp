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

#include <cmath>
#include <cstdint>

#include "dispatch_utils.h"
#include "utils.h"
#include "sycl_launch.h"

#include "dsa_topk/topk_config.hpp"
#include "dsa_topk/topk_register.hpp"
#include "dsa_topk/topk_streaming.hpp"
#include "dsa_topk/topk_coop.hpp"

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

// Dispatch one row's selection by level (0/1=register, 2=streaming).
template <int kLevel>
inline void run_forward(
    const sycl::nd_item<1>& item, const TopKProblem& problem, void* sm) {
  if constexpr (kLevel == 0) {
    Register2::forward(item, problem, sm);
  } else if constexpr (kLevel == 1) {
    Register4::forward(item, problem, sm);
  } else {
    TopKStreaming::forward(item, problem, sm);
  }
}

// ===========================================================================
// Paged decode kernel. kPaged: page-table transform vs raw indices.
// ===========================================================================
template <int kLevel, bool kPaged>
struct PagedKernel : vllm::xpu::SyclKernelConfigConvention {
  sycl::local_accessor<char, 1> smem_;
  sycl::local_accessor<int32_t, 1> stage_;
  const float* scores_;
  const int32_t* seq_lens_;
  const int32_t* page_table_;
  int32_t* out_;
  int64_t score_stride_;
  int64_t page_table_stride_;
  uint32_t topk_;
  uint32_t page_bits_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    smem_ = sycl::local_accessor<char, 1>(sycl::range<1>(sizeof(AllSmem)), cgh);
    stage_ = sycl::local_accessor<int32_t, 1>(
        sycl::range<1>(kPaged ? TopKConfig::kMaxTopK : 1), cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void
  operator()(sycl::nd_item<1> item) const {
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
    int32_t* stage = kPaged ? &stage_[0] : out;
    if constexpr (kPaged) problem.out = stage;

    run_forward<kLevel>(item, problem, &smem_[0]);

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
struct RaggedKernel : vllm::xpu::SyclKernelConfigConvention {
  sycl::local_accessor<char, 1> smem_;
  float* scores_;
  const int32_t* seq_lens_;
  const int32_t* row_starts_;  // may be null
  const int32_t* out_offsets_;
  int32_t* out_;
  int64_t score_stride_;
  uint32_t topk_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    smem_ = sycl::local_accessor<char, 1>(sycl::range<1>(sizeof(AllSmem)), cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void
  operator()(sycl::nd_item<1> item) const {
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
    run_forward<kLevel>(item, problem, &smem_[0]);
  }
};

// ===========================================================================
// Sparse (cand) kernel: bf16 logits, select top-k of the first valid_len
// columns, emit blocks[b, j>>block_bits]<<block_bits | (j & mask). Reuses the
// register-resident pipeline by widening bf16 -> fp32 on load.
// ===========================================================================
template <int kLevel>
struct SparseKernel : vllm::xpu::SyclKernelConfigConvention {
  sycl::local_accessor<char, 1> smem_;
  sycl::local_accessor<int32_t, 1> stage_;
  const sycl::ext::oneapi::bfloat16* logits_;
  const int32_t* valid_lens_;
  const int32_t* blocks_;
  int32_t* out_;
  int64_t logit_stride_;
  int64_t block_stride_;
  uint32_t topk_;
  uint32_t block_bits_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    smem_ = sycl::local_accessor<char, 1>(sycl::range<1>(sizeof(AllSmem)), cgh);
    stage_ = sycl::local_accessor<int32_t, 1>(
        sycl::range<1>(TopKConfig::kMaxTopK), cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void
  operator()(sycl::nd_item<1> item) const {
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

    int32_t* stage = &stage_[0];
    TopKProblem problem{nullptr, stage, topk, n};
    const sycl::ext::oneapi::bfloat16* in =
        logits_ + static_cast<int64_t>(bx) * logit_stride_;

    if constexpr (kLevel == 0)
      Register2::forward_in(item, problem, in, &smem_[0]);
    else
      Register4::forward_in(item, problem, in, &smem_[0]);

    sycl::group_barrier(item.get_group());
    for (uint32_t t = tx; t < topk; t += TopKConfig::kBlockSize) {
      const int32_t raw = stage[t];
      out[t] = raw >= 0 ? xform(static_cast<uint32_t>(raw)) : -1;
    }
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
  // Cooperation only pays off when each row gets many WGs. Below ~16 WGs/row
  // the single-WG streaming path (which runs many rows in parallel) is faster;
  // the crossover was measured at ctasPerGroup 16 (rows<=2) vs 8 (rows>=4) for
  // decode L=131072. Fall back to streaming otherwise.
  if (ctasPerGroup < 16) return false;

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
            scores.device()))
      launch_paged<2>(
          queue, s, sl, pt, o, B, sstride, pt_stride, topk, page_bits, paged);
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

  const at::DeviceGuard device_guard(logits.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  const auto* lg =
      reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(logits.data_ptr());
  const int32_t* vl = valid_lens.data_ptr<int32_t>();
  const int32_t* bk = blocks.data_ptr<int32_t>();
  int32_t* o = out_indices.data_ptr<int32_t>();
  const uint32_t block_bits =
      static_cast<uint32_t>(std::log2(static_cast<double>(block_size)));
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
