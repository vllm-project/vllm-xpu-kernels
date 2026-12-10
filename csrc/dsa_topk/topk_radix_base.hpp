#pragma once

// TopKRadixBase: histogram storage + vectorized input iteration + threshold-bin
// search. Direct port of topk_impl.cuh's TopKRadixBase (FAST-path members for
// stage 1; refine_ties / collect_overflow land in stage 2).

#include <sycl/sycl.hpp>

#include <cstdint>

#include "topk_config.hpp"
#include "topk_tie.hpp"
#include "topk_warp.hpp"

// Inner namespace is a macro so a translation unit can instantiate these
// kernels with another work-group size (DSA_TOPK_BLOCK) without ODR
// clashes (dsa_topk_ragged_wg.inc).
#ifndef DSA_TOPK_NS
  #define DSA_TOPK_NS dsa_topk
#endif

namespace vllm {
namespace DSA_TOPK_NS {

// Minimal AlignedVector<float,4> equivalent (vectorized load of the vi-th vec).
struct Vec4 {
  sycl::vec<float, 4> v;
  inline void load(const float* ptr, int64_t vi) {
    const float* p = ptr + vi * 4;
    // The vectorized (16 B) load needs a 16-byte-aligned address, but ragged
    // callers offset the row pointer by an arbitrary row_start, so p may be
    // unaligned. Use the single-message load only when it is safe; otherwise
    // fall back to scalar element loads (no alignment requirement).
    if ((reinterpret_cast<uintptr_t>(p) & 0xF) == 0) {
      v = *reinterpret_cast<const sycl::vec<float, 4>*>(p);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        v[j] = p[j];
    }
  }
  // Partial load of the final vector: reads only the `n` (1..4) valid elements,
  // the rest are filled with `pad`. Prevents the 4-float read from running past
  // the row when seq_len is not a multiple of 4 (e.g. [1, 513]).
  inline void load_n(const float* ptr, int64_t vi, uint32_t n, float pad) {
    const float* p = ptr + vi * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = static_cast<uint32_t>(j) < n ? p[j] : pad;
  }
  // Widening load from bf16: read 4 bf16, widen to fp32. Used by the sparse
  // (cand) path so it reuses the register-resident fp32 histogram/tie pipeline.
  inline void load(const sycl::ext::oneapi::bfloat16* ptr, int64_t vi) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(ptr) + vi * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = sycl::bit_cast<float>(static_cast<uint32_t>(p[j]) << 16);
  }
  // Partial widening bf16 load (final vector), rest filled with `pad`.
  inline void load_n(
      const sycl::ext::oneapi::bfloat16* ptr,
      int64_t vi,
      uint32_t n,
      float pad) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(ptr) + vi * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = static_cast<uint32_t>(j) < n
                 ? sycl::bit_cast<float>(static_cast<uint32_t>(p[j]) << 16)
                 : pad;
  }
  // Unchecked vector loads: caller guarantees the row base is aligned to one
  // vector (16 B fp32 / 8 B bf16), so no per-load alignment branch.
  inline void load_aligned(const float* ptr, int64_t vi) {
    v = *reinterpret_cast<const sycl::vec<float, 4>*>(ptr + vi * 4);
  }
  inline void load_aligned(const sycl::ext::oneapi::bfloat16* ptr, int64_t vi) {
    const sycl::vec<uint16_t, 4> h =
        *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(
            reinterpret_cast<const uint16_t*>(ptr) + vi * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = sycl::bit_cast<float>(static_cast<uint32_t>(h[j]) << 16);
  }
  // Scalar element loads, no alignment requirement and no alignment check.
  inline void load_scalar(const float* ptr, int64_t vi) {
    const float* p = ptr + vi * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = p[j];
  }
  inline void load_scalar(const sycl::ext::oneapi::bfloat16* ptr, int64_t vi) {
    load(ptr, vi);  // bf16 load() is already the scalar form
  }
  // Compile-time choice. ptr + vi * 4 moves by whole vectors, so whether a
  // load is vector-aligned depends only on the row base: callers test it ONCE
  // per row (is_vec_aligned) and pick the instantiation, instead of the
  // per-load runtime check in load(), which made every unrolled load site
  // carry both a vector and a scalar code path behind a branch.
  template <bool kAligned, typename T>
  inline void load_t(const T* ptr, int64_t vi) {
    if constexpr (kAligned)
      load_aligned(ptr, vi);
    else
      load_scalar(ptr, vi);
  }
  template <typename T>
  static inline bool is_vec_aligned(const T* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) % (4 * sizeof(T))) == 0;
  }
  inline float operator[](uint32_t j) const { return v[j]; }
  inline float& operator[](uint32_t j) {
    return reinterpret_cast<float*>(&v)[j];
  }
};

template <uint32_t kHistBits_>
struct TopKRadixBase : TieOps {
  static constexpr uint32_t kVecSize = 4;
  static constexpr uint32_t kHistBits = kHistBits_;
  static constexpr uint32_t kHistSize = 1 << kHistBits;
  using vec_t = Vec4;

  struct Smem {
    uint32_t count_eq;
    uint32_t count_gt;
    float v_hi;
    float v_lo;
    uint32_t thr_count;
    union {
      uint32_t warp_sum[kNumWarps];
      uint32_t tie_nonzero;
    };
    // Coarse histogram overlays the tie machinery (live in disjoint phases).
    union {
      alignas(16) uint32_t histogram[kHistSize];
      struct {
        union {
          TieValue tie_values[kMaxNumTie];
          uint32_t refine_hist[kRefineSize];
        };
        TieHandleSmem tie_handle;
      };
    };
  };

  // for_each_input: single-block vectorized scan, fn(value, index). N==1 path
  // only (cluster scan not ported in stage 1).
  //
  // Each thread walks vectors tx, tx + kBlockSize, ... . The body is batched:
  // kBatch vectors per iteration, issued back to back with no checks between
  // them (the only check is one loop condition per batch), so kBatch loads
  // are in flight at once. Alignment is a row property and is resolved once.
  static constexpr uint32_t kBatch = 4;

  //
  // rot != 0: start at full vector `rot` (< seq_len / kVecSize) and wrap; the
  // partial tail is unaffected. rot == 0 runs the unmodified row-order code
  // (the wrap costs an add and a compare a vector).
  template <typename F>
  static void for_each_input(
      const sycl::nd_item<1>& item,
      const float* in,
      uint32_t seq_len,
      F&& fn,
      uint32_t rot = 0) {
    const bool aligned = vec_t::is_vec_aligned(in);
    if (rot == 0) {
      if (aligned)
        for_each_input_impl<true, false>(item, in, seq_len, fn, 0);
      else
        for_each_input_impl<false, false>(item, in, seq_len, fn, 0);
    } else {
      if (aligned)
        for_each_input_impl<true, true>(item, in, seq_len, fn, rot);
      else
        for_each_input_impl<false, true>(item, in, seq_len, fn, rot);
    }
  }

  template <bool kAligned, bool kRot, typename F>
  static void for_each_input_impl(
      const sycl::nd_item<1>& item,
      const float* in,
      uint32_t seq_len,
      F& fn,
      uint32_t rot) {
    const uint32_t tx = item.get_local_linear_id();
    const uint32_t num_full = seq_len / kVecSize;
    constexpr uint32_t kStride = kBlockSize;
    uint32_t vi = tx;
    // Full batches: all kBatch vectors of this lane are in range.
    for (; vi + (kBatch - 1) * kStride < num_full; vi += kBatch * kStride) {
      vec_t cur[kBatch];
      uint32_t at[kBatch];
#pragma unroll
      for (uint32_t u = 0; u < kBatch; ++u) {
        at[u] = vi + u * kStride;
        if constexpr (kRot) {
          at[u] += rot;
          if (at[u] >= num_full) at[u] -= num_full;
        }
        cur[u].template load_t<kAligned>(in, at[u]);
      }
#pragma unroll
      for (uint32_t u = 0; u < kBatch; ++u) {
        const uint32_t base = at[u] * kVecSize;
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j)
          fn(cur[u][j], base + j);
      }
    }
    // Remainder: fewer than kBatch full vectors left for this lane.
    for (; vi < num_full; vi += kStride) {
      uint32_t at = vi;
      if constexpr (kRot) {
        at += rot;
        if (at >= num_full) at -= num_full;
      }
      vec_t cur;
      cur.template load_t<kAligned>(in, at);
      const uint32_t base = at * kVecSize;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        fn(cur[j], base + j);
    }
    // vi is now this lane's first vector index >= num_full; the lane whose
    // sequence lands exactly on num_full owns the partial tail (if any).
    if (vi == num_full) {
      const uint32_t base = vi * kVecSize;
      if (base == seq_len) return;
      // Final partial vector: load only the valid elements so the 16 B read
      // never runs past the row (guarding the callback alone does not).
      vec_t cur;
      cur.load_n(in, vi, seq_len - base, padding_value());
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        if (base + j < seq_len) fn(cur[j], base + j);
    }
  }

  static void init_histogram(
      const sycl::nd_item<1>& item, uint32_t (&histogram)[kHistSize]) {
    const uint32_t tx = item.get_local_linear_id();
    constexpr uint32_t kItems = kHistSize / kBlockSize;
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i)
      histogram[tx * kItems + i] = 0;
  }

  // Fills the slots after the count_gt "above" ones from the staged ties.
  static void handle_staged_ties(
      const sycl::nd_item<1>& item, const TopKProblem& problem, Smem* smem) {
    const uint32_t topk = problem.topk;
    const uint32_t count_gt = smem->count_gt;
    const uint32_t remain_topk = count_gt < topk ? topk - count_gt : 0;
    const uint32_t tie_count = sycl::min(smem->count_eq, kMaxNumTie);
    handle_tie(
        item,
        smem->tie_values,
        problem,
        count_gt,
        tie_count,
        remain_topk,
        &smem->tie_handle);
  }

  // find_threshold: the coarse bin holding the topk-th largest score; calls
  // fn(bin) on the one thread that owns it. Block-wide.
  template <typename Fn>
  static void find_threshold(
      const sycl::nd_item<1>& item,
      const uint32_t topk,
      const uint32_t seq_len,
      Smem* smem,
      Fn fn) {
    auto sg = item.get_sub_group();
    const uint32_t tx = item.get_local_linear_id();
    constexpr uint32_t kItems = kHistSize / kBlockSize;
    uint32_t local_exc_sum[kItems + 1];
    local_exc_sum[0] = 0;
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i)
      local_exc_sum[i + 1] =
          smem->histogram[tx * kItems + i] + local_exc_sum[i];

    const uint32_t local_sum = local_exc_sum[kItems];
    const uint32_t lane_id = tx % kWarpSize;
    const uint32_t warp_id = tx / kWarpSize;
    const uint32_t warp_inc_sum = warp_inclusive_sum(sg, local_sum);
    const uint32_t warp_exc_sum = warp_inc_sum - local_sum;
    if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc_sum;

    slm_barrier(item);

    const uint32_t lane_warp_sum =
        (kNumWarps == kWarpSize || lane_id < kNumWarps)
            ? smem->warp_sum[lane_id]
            : 0u;
    const uint32_t warp_prefix_sum =
        warp_reduce_sum(sg, lane_id < warp_id ? lane_warp_sum : 0u);
    const int32_t exc_sum =
        static_cast<int32_t>(warp_prefix_sum + warp_exc_sum);
    const int32_t remained = static_cast<int32_t>(seq_len - topk - exc_sum);
    if (remained >= 0 && remained < static_cast<int32_t>(local_sum)) {
      uint32_t target = 0;
#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        const int32_t prev = static_cast<int32_t>(local_exc_sum[i + 0]);
        const int32_t next = static_cast<int32_t>(local_exc_sum[i + 1]);
        if (remained >= prev && remained < next) target = tx * kItems + i;
      }
      fn(target);
    }
    slm_barrier(item);
  }
};

}  // namespace DSA_TOPK_NS
}  // namespace vllm
