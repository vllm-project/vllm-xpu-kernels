#pragma once

// TopKRegister: register-resident top-k. Scores stay in registers across both
// passes (read once). Direct port of topk_impl.cuh's TopKRegister::forward.
// Stage 1 covers the FAST path; the EXACT refine_ties / zero_bin handling is
// compiled in once stage 2 adds refine_ties.

#include <sycl/sycl.hpp>

#include <cstdint>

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

inline uint32_t div_ceil_u(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

template <uint32_t kLocalVecs_>
struct TopKRegister : TopKRadixBase<12> {
  static constexpr uint32_t kLocalVecs = kLocalVecs_;
  static constexpr uint32_t kMaxSeqLen = kBlockSize * kVecSize * kLocalVecs;

  // Input scalar type InT (float, or bfloat16 for the sparse path which widens
  // on load). `in_ptr` overrides problem.in (whose type is fixed to float).
  template <typename InT>
  static void forward_in(
      const sycl::nd_item<1>& item,
      const TopKProblem& problem,
      const InT* in,
      void* _smem) {
    const uint32_t tx = item.get_local_linear_id();
    Smem* smem = static_cast<Smem*>(_smem);

    init_histogram(item, smem->histogram);
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }
    slm_barrier(item);

    const uint32_t num_full = div_ceil_u(problem.seq_len, kVecSize);
    const uint32_t tail_start = (problem.seq_len - 1) % kVecSize + 1;

    // Work-group-uniform choice of how many of each thread's kLocalVecs
    // vectors are known in range (kHead, loaded / scanned with no checks):
    //   full   : seq_len == kMaxSeqLen -> all kLocalVecs, no tail, no padding
    //   prefix : num_full > (kLocalVecs-1)*kBlockSize -> the first
    //            kLocalVecs-1 vectors of every thread are full vectors; only
    //            the last slot needs the bound / tail check
    //   slow   : anything else (short rows, unaligned base, ragged padding)
    // The unrolled loads of the checked-free head are issued back to back.
    // Alignment is a row property (vectors step by whole vectors).
    const bool aligned = problem.input_start == 0 && vec_t::is_vec_aligned(in);
    const bool full = aligned && problem.seq_len == kMaxSeqLen;
    const bool prefix =
        aligned && !full && num_full > (kLocalVecs - 1) * kBlockSize;

    // Phase 1: load + build histogram. The final vector may be partial
    // (seq_len not a multiple of kVecSize); load only its valid lanes so the
    // 16 B read never runs past the row, padding the rest.
    vec_t local_vecs[kLocalVecs];
    if (full)
      phase1<kLocalVecs, true>(
          item, in, num_full, tail_start, local_vecs, smem);
    else if (prefix)
      phase1<kLocalVecs - 1, true>(
          item, in, num_full, tail_start, local_vecs, smem);
    else
      phase1<0, false>(item, in, num_full, tail_start, local_vecs, smem);

    // full => tail_start == kVecSize and input_start == 0 => num_padding == 0.
    const uint32_t num_padding = kVecSize - tail_start + problem.input_start;
    if (tx == 0 && num_padding > 0) {
      slm_atomic_sub(
          smem->histogram[extract_coarse_bin<kHistBits>(padding_value())],
          num_padding);
      slm_atomic_add(smem->histogram[0], num_padding);
    }
    slm_barrier(item);

    // Phase 2: find the threshold bin.
    find_threshold(
        item,
        problem.topk,
        num_full * kVecSize,
        smem,
        [&](uint32_t threshold_bin) {
          const auto b = coarse_bin_bounds<kHistBits>(threshold_bin);
          smem->v_lo = b[0];
          smem->v_hi = b[1];
          if constexpr (kExact)
            smem->thr_count = smem->histogram[threshold_bin];
        });

    // Phase 3: collect by two fp32 boundaries (same uniform mode split).
    if (full)
      phase3<kLocalVecs>(item, problem, num_full, local_vecs, smem);
    else if (prefix)
      phase3<kLocalVecs - 1>(item, problem, num_full, local_vecs, smem);
    else
      phase3<0>(item, problem, num_full, local_vecs, smem);

    // Phase 4: handle ties. (EXACT refine_ties added in stage 2.)
    slm_barrier(item);
    handle_staged_ties(item, problem, smem);
  }

  // Phase 1 body. Vectors [0, kHead) of every thread are guaranteed full and
  // in range: loaded unconditionally (kAligned => single vector message) and
  // issued back to back. Vectors [kHead, kLocalVecs) keep the bound / tail
  // checks. kHead == 0 is the original fully-checked loop.
  template <uint32_t kHead, bool kAligned, typename InT>
  static inline void phase1(
      const sycl::nd_item<1>& item,
      const InT* in,
      uint32_t num_full,
      uint32_t tail_start,
      vec_t (&local_vecs)[kLocalVecs],
      Smem* smem) {
    const uint32_t tx = item.get_local_linear_id();
#pragma unroll
    for (uint32_t i = 0; i < kHead; ++i)
      local_vecs[i].template load_t<kAligned>(in, tx + kBlockSize * i);
#pragma unroll
    for (uint32_t i = kHead; i < kLocalVecs; ++i) {
      const uint32_t vi = tx + kBlockSize * i;
      if (vi >= num_full) break;
      if (vi == num_full - 1)
        local_vecs[i].load_n(in, vi, tail_start, padding_value());
      else if constexpr (kAligned)
        local_vecs[i].load_aligned(in, vi);
      else
        local_vecs[i].load(in, vi);
    }

#pragma unroll
    for (uint32_t i = 0; i < kHead; ++i)
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        slm_atomic_add(
            smem->histogram[extract_coarse_bin<kHistBits>(local_vecs[i][j])],
            1);
#pragma unroll
    for (uint32_t i = kHead; i < kLocalVecs; ++i) {
      const uint32_t vi = tx + kBlockSize * i;
      if (vi >= num_full) break;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        slm_atomic_add(
            smem->histogram[extract_coarse_bin<kHistBits>(local_vecs[i][j])],
            1);
    }
  }

  // Phase 3 body, same head / checked-tail split as phase1.
  //
  // Slot claiming is batched per sub-group instead of one returning SLM
  // atomic per hit: every hit used to fetch_add count_gt / count_eq, i.e.
  // ~topk + |threshold bin| returning atomics on two single addresses per
  // row, fully serialized. Now:
  //   1. each thread counts its own hits (registers only),
  //   2. one slm_atomic_add_agg2 per sub-group claims all its slots
  //      (one scan + one reduce + <= 2 atomics + one broadcast),
  //   3. each thread writes its hits at consecutive slots from its bases.
  // The loops carry no collectives (per-lane break is fine); the single
  // collective is reached by every lane (phase3 is called work-group
  // uniformly). Counter totals, the pos < topk / pos < kMaxNumTie caps and
  // therefore the selected sets are unchanged; only the slot order within
  // the unordered above / tie sets differs.
  template <uint32_t kHead>
  static inline void phase3(
      const sycl::nd_item<1>& item,
      const TopKProblem& problem,
      uint32_t num_full,
      const vec_t (&local_vecs)[kLocalVecs],
      Smem* smem) {
    const uint32_t tx = item.get_local_linear_id();
    const uint32_t topk = problem.topk;
    const float v_hi = smem->v_hi;
    const float v_lo = smem->v_lo;

    // 1. count this thread's hits
    uint32_t n_gt = 0, n_eq = 0;
    const auto count = [&](float val) {
      if (val >= v_hi)
        ++n_gt;
      else if (val >= v_lo)
        ++n_eq;
    };
#pragma unroll
    for (uint32_t i = 0; i < kHead; ++i)
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        count(local_vecs[i][j]);
#pragma unroll
    for (uint32_t i = kHead; i < kLocalVecs; ++i) {
      if (tx + kBlockSize * i >= num_full) break;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        count(local_vecs[i][j]);
    }

    // 2. one batched claim per sub-group
    const sycl::uint2 pos0 = slm_atomic_add_agg2(
        item.get_sub_group(), smem->count_gt, smem->count_eq, n_gt, n_eq);
    if (n_gt + n_eq == 0) return;

    // 3. write hits at consecutive slots
    uint32_t pos_gt = pos0[0], pos_eq = pos0[1];
    const auto write = [&](float val, uint32_t idx) {
      if (val >= v_hi) {
        if (pos_gt < topk) problem.emit(pos_gt, idx);
        ++pos_gt;
      } else if (val >= v_lo) {
        if (pos_eq < kMaxNumTie) smem->tie_values[pos_eq] = {val, idx};
        ++pos_eq;
      }
    };
#pragma unroll
    for (uint32_t i = 0; i < kHead; ++i) {
      const uint32_t base = (tx + kBlockSize * i) * kVecSize;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        write(local_vecs[i][j], base + j);
    }
#pragma unroll
    for (uint32_t i = kHead; i < kLocalVecs; ++i) {
      const uint32_t vi = tx + kBlockSize * i;
      const uint32_t base = vi * kVecSize;
      if (vi >= num_full) break;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        write(local_vecs[i][j], base + j);
    }
  }

  // fp32 entry: reads problem.in.
  static void forward(
      const sycl::nd_item<1>& item, const TopKProblem& problem, void* _smem) {
    forward_in<float>(item, problem, problem.in, _smem);
  }
};

}  // namespace DSA_TOPK_NS
}  // namespace vllm
