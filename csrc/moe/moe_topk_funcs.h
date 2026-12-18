#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <type_traits>

namespace vllm {
namespace moe {
namespace reduce_topk {

static constexpr int kWARP_SIZE = 32;

// ---------------------------------------------------------------------------
// Warp-wide top-K selection built from 32-bit sub_group reductions only.
//
// Every round a lane offers its best remaining candidate (largest value,
// smallest index on ties). The warp winner is the largest value and, among
// the lanes holding it, the smallest index (two 32-bit reductions: fmax, then
// imin). The lane that offered the winner retires that candidate.
//
// Candidates are never packed into 64-bit keys. For small per-lane candidate
// counts (N = 1, 2, 4, 8, 12) a lane pre-sorts its candidates once with a
// 32-bit register sorting network and only looks at slot 0 each round; larger
// N scans its candidate array per round. No per-lane array is ever indexed
// dynamically.
// ---------------------------------------------------------------------------

// Warp-wide (value, smallest index) argmax of one candidate per lane. Returns
// the winning value/index in every lane.
[[intel::device_indirectly_callable]] inline void warpArgmax(
    sycl::sub_group const& sg,
    float value,
    int32_t idx,
    float& maxValue,
    int32_t& minIdx) {
  maxValue = sycl::reduce_over_group(sg, value, sycl::maximum<float>());
  // Lanes that do not hold the maximum OR their index with INT_MAX, which
  // maps it to INT_MAX; winners keep their index (idx >= 0).
  uint32_t const not_winner = (value != maxValue) ? 0x7FFFFFFFu : 0u;
  minIdx = sycl::reduce_over_group(
      sg,
      static_cast<int32_t>(static_cast<uint32_t>(idx) | not_winner),
      sycl::minimum<int>());
}

// ---------------------------------------------------------------------------
// reduceTopK: single scalar value per lane -> top-`actualK` across the warp.
// ---------------------------------------------------------------------------
template <int K>
[[intel::device_indirectly_callable]] inline void reduceTopK(
    sycl::sub_group const& sg,
    float (&out)[K],
    int32_t (&outIdx)[K],
    float value,
    int32_t idx,
    float const minValue,
    int actualK = K) {
  static_assert(K > 0, "Top K must have K > 0");
  static_assert(K < kWARP_SIZE, "Top K must have K < kWARP_SIZE");
  // fmax(NaN, minValue) == minValue: a NaN candidate can never be selected.
  float cand = sycl::fmax(value, minValue);
  int32_t candIdx = idx;
  bool won = false;
  for (int kk = 0; kk < actualK; ++kk) {
    if (won) {
      cand = minValue;
      candIdx = 0x7FFFFFFF;
    }
    float maxValue;
    int32_t minIdx;
    warpArgmax(sg, cand, candIdx, maxValue, minIdx);
    out[kk] = maxValue;
    outIdx[kk] = (minIdx < 0x7FFFFFFF) ? minIdx : 0;
    won = cand == maxValue && candIdx == minIdx;
  }
}

// ---------------------------------------------------------------------------
// reduceTop2Sum: top1 + top2 of one value per lane (a tie at the maximum
// counts twice). Two sub_group reductions and one ballot.
// ---------------------------------------------------------------------------
[[intel::device_indirectly_callable]] inline float reduceTop2Sum(
    sycl::sub_group const& sg,
    float value,
    float const minValue,
    int32_t laneIdx) {
  float const cand = sycl::fmax(value, minValue);
  float const max1 = sycl::reduce_over_group(sg, cand, sycl::maximum<float>());
  uint32_t eq_mask = 0;
  sycl::ext::oneapi::group_ballot(sg, cand == max1).extract_bits(eq_mask);
  // Only the lowest lane holding the maximum is excluded, so a tie at the
  // maximum gives max2 == max1 without a branch.
  uint32_t const win_lane = sycl::ctz(eq_mask);
  float const cand2 =
      (static_cast<uint32_t>(laneIdx) == win_lane) ? minValue : cand;
  float const max2 = sycl::reduce_over_group(sg, cand2, sycl::maximum<float>());
  return max1 + max2;
}

// ---------------------------------------------------------------------------
// Lane-owned top-K specialization range (hierarchical per-lane result path).
// ---------------------------------------------------------------------------
template <
    int NumExperts,
    int NumTopExperts,
    int MinExperts,
    int MaxExperts,
    int MinTopExperts,
    int MaxTopExperts>
struct LaneOwnedTopKRange {
  static_assert(MinExperts > 0 && MinExperts <= MaxExperts);
  static_assert(MinTopExperts > 0 && MinTopExperts <= MaxTopExperts);
  static constexpr bool kEnabled =
      NumExperts >= MinExperts && NumExperts <= MaxExperts &&
      NumTopExperts >= MinTopExperts && NumTopExperts <= MaxTopExperts;
};

static constexpr int kHIGH_EXPERT_LANE_OWNED_TOPK_MIN_EXPERTS = 512;
static constexpr int kHIGH_EXPERT_LANE_OWNED_TOPK_MAX_EXPERTS = 1024;
static constexpr int kHIGH_EXPERT_LANE_OWNED_TOPK_MIN_TOP_EXPERTS = 9;
static constexpr int kHIGH_EXPERT_LANE_OWNED_TOPK_MAX_TOP_EXPERTS = 16;

template <int NumExperts, int NumTopExperts>
using HighExpertLaneOwnedTopKRange = LaneOwnedTopKRange<
    NumExperts,
    NumTopExperts,
    kHIGH_EXPERT_LANE_OWNED_TOPK_MIN_EXPERTS,
    kHIGH_EXPERT_LANE_OWNED_TOPK_MAX_EXPERTS,
    kHIGH_EXPERT_LANE_OWNED_TOPK_MIN_TOP_EXPERTS,
    kHIGH_EXPERT_LANE_OWNED_TOPK_MAX_TOP_EXPERTS>;

namespace detail {

// Per-lane candidate scan shared by the lane-owned variants. `idx(nn)` gives
// the index of candidate `nn`; `retired` marks candidates already selected.
// Once every candidate of a lane is retired the lane offers a (minValue,
// INT_MAX) filler, which never wins a tie against a live candidate.
template <int N, typename IdxFn, typename MaskT>
[[intel::device_indirectly_callable]] inline void laneBest(
    float (&value)[N],
    IdxFn idx,
    MaskT retired,
    float const minValue,
    float& bestValue,
    int32_t& bestIdx,
    int& bestSlot) {
  bestValue = minValue;
  bestIdx = 0x7FFFFFFF;
  bestSlot = -1;
#pragma unroll
  for (int nn = 0; nn < N; ++nn) {
    bool const live = ((retired >> nn) & 1u) == 0u;
    int32_t const i = idx(nn);
    float const v = value[nn];
    if (live && (v > bestValue || (v == bestValue && i < bestIdx))) {
      bestValue = v;
      bestIdx = i;
      bestSlot = nn;
    }
  }
}

// Descending (value, then smaller index first) compare-exchange.
template <int N>
[[intel::device_indirectly_callable]] inline void
cmpSwap(float (&v)[N], int32_t (&idx)[N], int a, int b) {
  if (v[a] < v[b] || (v[a] == v[b] && idx[a] > idx[b])) {
    float const tv = v[a];
    v[a] = v[b];
    v[b] = tv;
    int32_t const ti = idx[a];
    idx[a] = idx[b];
    idx[b] = ti;
  }
}

// Sorting networks (verified with the 0-1 principle): N=2: 1 comparator,
// N=4: 5 comparators / depth 3, N=8: 19 comparators / depth 6, N=12: 39
// comparators / depth 9 (Knuth, TAOCP vol. 3; checked on all 2^12 0-1 inputs).
template <int N>
[[intel::device_indirectly_callable]] inline void
sortDesc(float (&v)[N], int32_t (&idx)[N]) {
  static_assert(N == 1 || N == 2 || N == 4 || N == 8 || N == 12);
  if constexpr (N == 2) {
    cmpSwap(v, idx, 0, 1);
  } else if constexpr (N == 4) {
    cmpSwap(v, idx, 0, 1);
    cmpSwap(v, idx, 2, 3);
    cmpSwap(v, idx, 0, 2);
    cmpSwap(v, idx, 1, 3);
    cmpSwap(v, idx, 1, 2);
  } else if constexpr (N == 8) {
    cmpSwap(v, idx, 0, 2);
    cmpSwap(v, idx, 1, 3);
    cmpSwap(v, idx, 4, 6);
    cmpSwap(v, idx, 5, 7);
    cmpSwap(v, idx, 0, 4);
    cmpSwap(v, idx, 1, 5);
    cmpSwap(v, idx, 2, 6);
    cmpSwap(v, idx, 3, 7);
    cmpSwap(v, idx, 0, 1);
    cmpSwap(v, idx, 2, 3);
    cmpSwap(v, idx, 4, 5);
    cmpSwap(v, idx, 6, 7);
    cmpSwap(v, idx, 2, 4);
    cmpSwap(v, idx, 3, 5);
    cmpSwap(v, idx, 1, 4);
    cmpSwap(v, idx, 3, 6);
    cmpSwap(v, idx, 1, 2);
    cmpSwap(v, idx, 3, 4);
    cmpSwap(v, idx, 5, 6);
  } else if constexpr (N == 12) {
    cmpSwap(v, idx, 0, 1);
    cmpSwap(v, idx, 2, 3);
    cmpSwap(v, idx, 4, 5);
    cmpSwap(v, idx, 6, 7);
    cmpSwap(v, idx, 8, 9);
    cmpSwap(v, idx, 10, 11);
    cmpSwap(v, idx, 1, 3);
    cmpSwap(v, idx, 5, 7);
    cmpSwap(v, idx, 9, 11);
    cmpSwap(v, idx, 0, 2);
    cmpSwap(v, idx, 4, 6);
    cmpSwap(v, idx, 8, 10);
    cmpSwap(v, idx, 1, 2);
    cmpSwap(v, idx, 5, 6);
    cmpSwap(v, idx, 9, 10);
    cmpSwap(v, idx, 0, 4);
    cmpSwap(v, idx, 7, 11);
    cmpSwap(v, idx, 1, 5);
    cmpSwap(v, idx, 6, 10);
    cmpSwap(v, idx, 3, 7);
    cmpSwap(v, idx, 4, 8);
    cmpSwap(v, idx, 5, 9);
    cmpSwap(v, idx, 2, 6);
    cmpSwap(v, idx, 0, 4);
    cmpSwap(v, idx, 7, 11);
    cmpSwap(v, idx, 3, 8);
    cmpSwap(v, idx, 1, 5);
    cmpSwap(v, idx, 6, 10);
    cmpSwap(v, idx, 2, 3);
    cmpSwap(v, idx, 8, 9);
    cmpSwap(v, idx, 1, 4);
    cmpSwap(v, idx, 7, 10);
    cmpSwap(v, idx, 3, 5);
    cmpSwap(v, idx, 6, 8);
    cmpSwap(v, idx, 2, 4);
    cmpSwap(v, idx, 7, 9);
    cmpSwap(v, idx, 5, 6);
    cmpSwap(v, idx, 3, 4);
    cmpSwap(v, idx, 7, 8);
  }
}

template <int N>
inline constexpr bool kUseSortedPath =
    (N == 1 || N == 2 || N == 4 || N == 8 || N == 12);

template <int N>
using RetiredMask = std::conditional_t<(N > 32), uint64_t, uint32_t>;

}  // namespace detail

// ---------------------------------------------------------------------------
// reduceTopKForLane: `N` candidates per lane (explicit indices) -> each lane
// keeps only its own rank-`laneIdx` winner (lane-owned result, no per-lane
// output array). Runs `actualK` rounds; lanes with laneIdx >= actualK return
// (minValue, -1).
// ---------------------------------------------------------------------------
template <int K, int N>
[[intel::device_indirectly_callable]] inline void reduceTopKForLane(
    sycl::sub_group const& sg,
    float& out,
    int32_t& outIdx,
    float (&value)[N],
    int32_t (&idx)[N],
    float const minValue,
    int32_t laneIdx,
    int actualK = K) {
  static_assert(K > 0, "Top K must have K > 0");
  static_assert(K <= kWARP_SIZE, "Top K must have K <= kWARP_SIZE");
  static_assert(N > 0, "Top K must have N > 0");
  static_assert(N <= 64, "Only support up to 64 candidates per lane");
  out = minValue;
  outIdx = -1;
  if constexpr (detail::kUseSortedPath<N>) {
    // Pre-sort the lane's candidates once (pure register compare-exchange),
    // then every round only looks at slot 0 and shifts on a win.
#pragma unroll
    for (int nn = 0; nn < N; ++nn) {
      value[nn] = sycl::fmax(value[nn], minValue);
    }
    detail::sortDesc<N>(value, idx);
    // A lane can win at most K rounds, so only the first K slots matter.
    constexpr int Active = (K < N) ? K : N;
    for (int kk = 0; kk < actualK; ++kk) {
      float maxValue;
      int32_t minIdx;
      warpArgmax(sg, value[0], idx[0], maxValue, minIdx);
      if (laneIdx == kk) {
        out = maxValue;
        outIdx = (minIdx < 0x7FFFFFFF) ? minIdx : 0;
      }
      bool const won = value[0] == maxValue && idx[0] == minIdx;
      if (won) {
#pragma unroll
        for (int nn = 0; nn + 1 < Active; ++nn) {
          value[nn] = value[nn + 1];
          idx[nn] = idx[nn + 1];
        }
        value[Active - 1] = minValue;
        idx[Active - 1] = 0x7FFFFFFF;
      }
    }
  } else {
    detail::RetiredMask<N> retired = 0;
    for (int kk = 0; kk < actualK; ++kk) {
      float bestValue;
      int32_t bestIdx;
      int bestSlot;
      detail::laneBest<N>(
          value,
          [&](int nn) { return idx[nn]; },
          retired,
          minValue,
          bestValue,
          bestIdx,
          bestSlot);
      float maxValue;
      int32_t minIdx;
      warpArgmax(sg, bestValue, bestIdx, maxValue, minIdx);
      if (laneIdx == kk) {
        out = maxValue;
        outIdx = (minIdx < 0x7FFFFFFF) ? minIdx : 0;
      }
      if (bestSlot >= 0 && bestValue == maxValue && bestIdx == minIdx) {
        retired |= static_cast<detail::RetiredMask<N>>(1) << bestSlot;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// reduceTopKForLaneImplicit: like reduceTopKForLane when candidate `nn` of a
// lane has the implicit index nn * kWARP_SIZE + lane. Only the values are
// kept in registers.
// ---------------------------------------------------------------------------
template <int K, int N>
[[intel::device_indirectly_callable]] inline void reduceTopKForLaneImplicit(
    sycl::sub_group const& sg,
    float& out,
    int32_t& outIdx,
    float (&value)[N],
    float const minValue,
    int32_t lane,
    int actualK = K) {
  static_assert(K > 0, "Top K must have K > 0");
  static_assert(K <= kWARP_SIZE, "Top K must have K <= kWARP_SIZE");
  static_assert(N > 0, "Top K must have N > 0");
  static_assert(N <= 64, "Only support up to 64 candidates per lane");
  if constexpr (detail::kUseSortedPath<N>) {
    int32_t idx[N];
#pragma unroll
    for (int nn = 0; nn < N; ++nn) {
      idx[nn] = nn * kWARP_SIZE + lane;
    }
    reduceTopKForLane<K, N>(
        sg, out, outIdx, value, idx, minValue, lane, actualK);
  } else {
    detail::RetiredMask<N> retired = 0;
    out = minValue;
    outIdx = -1;
    for (int kk = 0; kk < actualK; ++kk) {
      float bestValue;
      int32_t bestIdx;
      int bestSlot;
      detail::laneBest<N>(
          value,
          [&](int nn) { return nn * kWARP_SIZE + lane; },
          retired,
          minValue,
          bestValue,
          bestIdx,
          bestSlot);
      float maxValue;
      int32_t minIdx;
      warpArgmax(sg, bestValue, bestIdx, maxValue, minIdx);
      if (lane == kk) {
        out = maxValue;
        outIdx = (minIdx < 0x7FFFFFFF) ? minIdx : 0;
      }
      if (bestSlot >= 0 && bestValue == maxValue && bestIdx == minIdx) {
        retired |= static_cast<detail::RetiredMask<N>>(1) << bestSlot;
      }
    }
  }
}

}  // namespace reduce_topk
}  // namespace moe
}  // namespace vllm
