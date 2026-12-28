#pragma once

// TopKStreaming: rows too long for the register path -- two vectorized passes
// over global memory. Direct port of topk_impl.cuh's TopKStreaming::forward.
// Stage 3 covers the FAST path; collect_overflow / refine_ties (EXACT) are
// stubbed until stage 2 lands them.

#include <sycl/sycl.hpp>

#include <cstdint>
#include <type_traits>

#include "topk_config.hpp"
#include "topk_radix_base.hpp"
#include "topk_warp.hpp"

// Inner namespace is a macro so a translation unit can instantiate these
// kernels with another work-group size (DSA_TOPK_BLOCK) without ODR
// clashes (dsa_topk_ragged_wg.inc).
#ifndef DSA_TOPK_NS
  #define DSA_TOPK_NS dsa_topk
#endif

namespace vllm {
namespace DSA_TOPK_NS {

// kCopies > 1 (decode, TopKStreamingDecode): phase 1 spreads the coarse
// histogram over kCopies SLM copies -- sub-group g adds into copy
// g % kCopies -- and every thread then sums its bins across the copies into
// smem->histogram. Xe serializes same-address SLM atomics (NV merges them),
// and the values of a row crowd into few coarse bins (torch.rand: half of
// all elements in 64 of 4096 bins): phase 1 of a 128K row took 18.7 us
// against 10.9 us for the compare-only phase 3; with 8 copies 10.3 us.
// Same histogram, same selection. kCopies 1 is the original code path.
template <uint32_t kCopies>
struct TopKStreamingHC : TopKRadixBase<12> {
  struct SmemHC {
    Smem s;
    alignas(16) uint32_t copies[kCopies > 1 ? kCopies* kHistSize : 1];
  };
  using SmemT = std::conditional_t<(kCopies > 1), SmemHC, Smem>;

  static void
  forward(const sycl::nd_item<1>& item, TopKProblem problem, void* _smem) {
    const uint32_t tx = item.get_local_linear_id();
    Smem* smem = static_cast<Smem*>(_smem);

    uint32_t* hist = smem->histogram;
    if constexpr (kCopies > 1) {
      SmemHC* hc = static_cast<SmemHC*>(_smem);
      constexpr uint32_t kItems = kCopies * kHistSize / kBlockSize;
#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i)
        hc->copies[tx * kItems + i] = 0;
      hist = hc->copies + ((tx / kWarpSize) % kCopies) * kHistSize;
    } else {
      init_histogram(item, smem->histogram);
    }
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }
    slm_barrier(item);

    // Phase 1: load and build histogram.
    for_each_input(
        item,
        problem.in,
        problem.seq_len,
        [&](float val, uint32_t) {
          slm_atomic_add(hist[extract_coarse_bin<kHistBits>(val)], 1);
        },
        problem.rot);
    if constexpr (kCopies > 1) {
      // Merge the copies into the histogram find_threshold reads.
      SmemHC* hc = static_cast<SmemHC*>(_smem);
      constexpr uint32_t kItems = kHistSize / kBlockSize;
      slm_barrier(item);
#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        const uint32_t b = tx * kItems + i;
        uint32_t sum = 0;
#pragma unroll
        for (uint32_t c = 0; c < kCopies; ++c)
          sum += hc->copies[c * kHistSize + b];
        smem->histogram[b] = sum;
      }
    }
    const uint32_t num_padding = problem.input_start;
    if (tx == 0 && num_padding != 0) {
      slm_atomic_sub(
          smem->histogram[extract_coarse_bin<kHistBits>(padding_value())],
          num_padding);
      slm_atomic_add(smem->histogram[0], num_padding);
    }
    slm_barrier(item);

    // Phase 2: find the threshold bin.
    find_threshold(
        item, problem.topk, problem.seq_len, smem, [&](uint32_t threshold_bin) {
          const auto b = coarse_bin_bounds<kHistBits>(threshold_bin);
          smem->v_lo = b[0];
          smem->v_hi = b[1];
          if constexpr (kExact)
            smem->thr_count = smem->histogram[threshold_bin];
        });

    // Phase 3: collect by the bin's two fp32 edges.
    const float v_hi = smem->v_hi;
    const float v_lo = smem->v_lo;
    const uint32_t topk = problem.topk;

    for_each_input(
        item,
        problem.in,
        problem.seq_len,
        [&](float val, uint32_t idx) {
          if (val >= v_hi) {
            const uint32_t pos = slm_atomic_add(smem->count_gt, 1);
            if (pos < topk) problem.emit(pos, idx);
          } else if (val >= v_lo) {
            const uint32_t pos = slm_atomic_add(smem->count_eq, 1);
            if (pos < kMaxNumTie) smem->tie_values[pos] = {val, idx};
          }
        },
        problem.rot);

    // Phase 4: handle ties. (EXACT refine_ties added in stage 2.)
    slm_barrier(item);
    handle_staged_ties(item, problem, smem);
  }
};

using TopKStreaming = TopKStreamingHC<1>;
using TopKStreamingDecode = TopKStreamingHC<8>;
// Four copies keep decode streaming within 128 KB of SLM (e.g. BMG); the eight
// copy variant needs about 146 KB.
using TopKStreamingDecodeSlm128K = TopKStreamingHC<4>;

}  // namespace DSA_TOPK_NS
}  // namespace vllm
