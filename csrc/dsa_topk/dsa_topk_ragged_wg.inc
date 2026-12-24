// Body of dsa_topk_ragged_wg{256,512}.cpp. The including file defines
//   DSA_TOPK_BLOCK     work-group size
//   DSA_TOPK_NS        inner namespace of the shared top-k headers (must not
//                      be dsa_topk: those types differ per work-group size)
//   DSA_TOPK_WG_ENTRY  entry point declared in dsa_topk_ragged_wg.h
#if !defined(DSA_TOPK_BLOCK) || !defined(DSA_TOPK_NS) || \
    !defined(DSA_TOPK_WG_ENTRY)
  #error "define DSA_TOPK_BLOCK, DSA_TOPK_NS and DSA_TOPK_WG_ENTRY first"
#endif

#include <sycl/sycl.hpp>

#include <cstdint>

#include "utils.h"
#include "sycl_launch.h"

#include "dsa_topk/topk_config.hpp"
#include "dsa_topk/topk_register.hpp"
#include "dsa_topk/topk_streaming.hpp"
#include "dsa_topk/dsa_topk_ragged_wg.h"

namespace vllm {
namespace DSA_TOPK_NS {

static_assert(TopKConfig::kBlockSize == DSA_TOPK_BLOCK);

// Same body as dsa_topk.cpp RaggedKernel, Algo = TopKRegister<8> or
// TopKStreaming at this work-group size.
template <typename Algo>
struct RaggedWgKernel : vllm::xpu::SyclKernelScratchConvention {
  float* scores_;
  const int32_t* seq_lens_;
  const int32_t* row_starts_;  // may be null
  const int32_t* out_offsets_;
  int32_t* out_;
  int64_t score_stride_;
  uint32_t topk_;

  size_t sycl_ker_scratch_bytes() const { return sizeof(typename Algo::Smem); }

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
    Algo::forward(item, problem, vllm::xpu::scratch_ptr<char>());
  }
};

}  // namespace DSA_TOPK_NS

namespace dsa_topk {

void DSA_TOPK_WG_ENTRY(
    sycl::queue& queue,
    float* scores,
    const int32_t* seq_lens,
    const int32_t* row_starts,
    const int32_t* out_offsets,
    int32_t* out,
    uint32_t B,
    int64_t score_stride,
    uint32_t topk,
    bool streaming) {
  namespace impl = ::vllm::DSA_TOPK_NS;
  constexpr uint32_t kBS = impl::TopKConfig::kBlockSize;
  const sycl::range<1> global(static_cast<size_t>(B) * kBS);
  const sycl::range<1> local(kBS);
  auto submit = [&](auto k) {
    k.scores_ = scores;
    k.seq_lens_ = seq_lens;
    k.row_starts_ = row_starts;
    k.out_offsets_ = out_offsets;
    k.out_ = out;
    k.score_stride_ = score_stride;
    k.topk_ = topk;
    vllm::xpu::sycl_kernel_submit(queue, global, local, k);
  };
  if (streaming)
    submit(impl::RaggedWgKernel<impl::TopKStreaming>{});
  else
    submit(impl::RaggedWgKernel<impl::TopKRegister<8>>{});
}

}  // namespace dsa_topk
}  // namespace vllm
