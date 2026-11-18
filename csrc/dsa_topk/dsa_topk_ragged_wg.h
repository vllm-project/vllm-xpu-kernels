#pragma once

// Ragged (prefill) top-k with smaller work-groups: the same algorithm and
// selection as RaggedKernel (TopKRegister / TopKStreaming, NV
// topk_ragged_kernel), instantiated at 256 / 512 work-items in their own
// translation units (dsa_topk_ragged_wg{256,512}.cpp) so more rows are
// resident per Xe core (1024-item groups: 2 per Xe core, latency-bound).

#include <sycl/sycl.hpp>

#include <cstdint>

namespace vllm {
namespace dsa_topk {

// Row b selects the top-k of scores[b][row_start : row_start + seq_lens[b]]
// and writes selected_position + out_offsets[b] (-1 padded), exactly as
// RaggedKernel. streaming: TopKStreaming, else TopKRegister<8> (rows up to
// 32 * work-group size columns).
#define DSA_TOPK_RAGGED_WG_ARGS                                            \
  sycl::queue &queue, float *scores, const int32_t *seq_lens,              \
      const int32_t *row_starts, const int32_t *out_offsets, int32_t *out, \
      uint32_t B, int64_t score_stride, uint32_t topk, bool streaming
void ragged_wg256(DSA_TOPK_RAGGED_WG_ARGS);  // register path: <= 8192
void ragged_wg512(DSA_TOPK_RAGGED_WG_ARGS);  // register path: <= 16384
#undef DSA_TOPK_RAGGED_WG_ARGS

}  // namespace dsa_topk
}  // namespace vllm
