#pragma once

// Top-k MoE gating (k <= 8) with sorting networks on 32-bit keys.

#include <sycl/sycl.hpp>

#include <cstdint>
#include <limits>
#include <type_traits>

#include "sycl_launch.h"

namespace vllm {
namespace moe {
namespace topk_net {

enum class Score { SOFTMAX, SIGMOID, SOFTPLUS_SQRT };

constexpr int kSgSize = 16;
constexpr int kWgSize = 64;

template <typename T, int W>
struct alignas(sizeof(T) * W) WideVec {
  T v[W];
};

constexpr int ilog2(int n) {
  int b = 0;
  while ((1 << b) < n)
    ++b;
  return b;
}

// Monotone float -> int map with -0 == +0.
inline int ord_key(float f) {
  const int b = sycl::bit_cast<int>(f);
  const int s = b >> 31;
  return ((b & 0x7FFFFFFF) ^ s) - s;
}

inline void ce(unsigned& a, unsigned& b) {
  const unsigned hi = sycl::max(a, b);
  const unsigned lo = sycl::min(a, b);
  a = hi;
  b = lo;
}

// clang-format off
// Descending; optimal 19-comparator network.
inline void sort8(unsigned (&a)[8]) {
  ce(a[0], a[2]); ce(a[1], a[3]); ce(a[4], a[6]); ce(a[5], a[7]);
  ce(a[0], a[4]); ce(a[1], a[5]); ce(a[2], a[6]); ce(a[3], a[7]);
  ce(a[0], a[1]); ce(a[2], a[3]); ce(a[4], a[5]); ce(a[6], a[7]);
  ce(a[2], a[4]); ce(a[3], a[5]);
  ce(a[1], a[4]); ce(a[3], a[6]);
  ce(a[1], a[2]); ce(a[3], a[4]); ce(a[5], a[6]);
}
// clang-format on

// clang-format off
inline void bitonic8(unsigned (&a)[8]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) ce(a[i], a[i + 4]);
  ce(a[0], a[2]); ce(a[1], a[3]); ce(a[4], a[6]); ce(a[5], a[7]);
  ce(a[0], a[1]); ce(a[2], a[3]); ce(a[4], a[5]); ce(a[6], a[7]);
}
// clang-format on

// a <- top 8 of (a, b); r <- max(r, 9th).
inline void merge_top(unsigned (&a)[8], const unsigned (&b)[8], unsigned& r) {
  unsigned lo = sycl::min(a[0], b[7]);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned x = a[i], y = b[7 - i];
    a[i] = sycl::max(x, y);
    if (i) lo = sycl::max(lo, sycl::min(x, y));
  }
  r = sycl::max(r, lo);
  bitonic8(a);
}

// Sorted top-8 of keys[0..n); r: max rejected key.
template <int n>
inline void local_top8(const unsigned* keys, unsigned (&top)[8], unsigned& r) {
  r = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    top[i] = i < n ? keys[i] : 0u;
  // clang-format off
  if constexpr (n == 2) {
    ce(top[0], top[1]);
  } else if constexpr (n == 4) {
    ce(top[0], top[1]); ce(top[2], top[3]);
    ce(top[0], top[2]); ce(top[1], top[3]);
    ce(top[1], top[2]);
  } else if constexpr (n > 1) {
    sort8(top);
  }
  // clang-format on
#pragma unroll
  for (int g = 8; g < n; g += 8) {
    unsigned b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      b[i] = g + i < n ? keys[g + i] : 0u;
    sort8(b);
    merge_top(top, b, r);
  }
}

// Merge the per-lane top-8 lists of LANES contiguous lanes.
template <int LANES>
inline void
lane_merge_top8(const sycl::sub_group& sg, unsigned (&top)[8], unsigned& r) {
#pragma unroll
  for (int m = 1; m < LANES; m <<= 1) {
    unsigned b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      b[i] = sycl::permute_group_by_xor(sg, top[i], static_cast<size_t>(m));
    }
    r = sycl::max(r, sycl::permute_group_by_xor(sg, r, static_cast<size_t>(m)));
    merge_top(top, b, r);
  }
}

template <int LANES, typename T, typename Op>
inline T lane_reduce(const sycl::sub_group& sg, T x, Op op) {
#pragma unroll
  for (int m = 1; m < LANES; m <<= 1) {
    x = op(x, sycl::permute_group_by_xor(sg, x, static_cast<size_t>(m)));
  }
  return x;
}

template <typename T>
inline float sigmoid_typed(float x) {
  const float val = 1.0f / (1.0f + sycl::exp(-x));
  return static_cast<float>(static_cast<T>(val));
}

inline float softplus_sqrt(float x) {
  float val = x > 20.0f ? x : sycl::native::log(1.0f + sycl::native::exp(x));
  val = sycl::sqrt(val);
  return (sycl::isnan(val) || sycl::isinf(val)) ? 0.f : val;
}

template <
    int N,
    int TOPK,
    int LANES,
    Score SCORE,
    bool HAS_BIAS,
    typename InT,
    typename IndT>
struct TopkNetKernel {
  static_assert(TOPK >= 1 && TOPK <= 8);
  static_assert(LANES >= TOPK && LANES <= kSgSize);
  static_assert((LANES & (LANES - 1)) == 0);
  static constexpr int kNC = N / 4;  // 4-element chunks per row
  static_assert(N % 4 == 0 && kNC % LANES == 0);
  static constexpr int kCpl = kNC / LANES;  // chunks per lane
  static constexpr int kEpl = kCpl * 4;     // elements per lane
  static_assert(kEpl <= 32);
  static constexpr int kEB = ilog2(N);
  static constexpr unsigned kEMask = (1u << kEB) - 1u;

  const InT* input;
  const float* bias;
  float* weights;
  IndT* indices;
  int* source_rows;
  const bool* is_padding;
  int num_rows;
  bool renormalize;
  float scale;

  static int expert_of(int lane, int i) {
    return ((i / 4) * LANES + lane) * 4 + i % 4;
  }

  // s: weight score, sel: selection score.
  void load_scores(
      const sycl::sub_group& sg,
      const InT* row_in,
      int lane,
      float (&s)[kEpl],
      float (&sel)[kEpl]) const {
    float x[kEpl];
#pragma unroll
    for (int c = 0; c < kCpl; ++c) {
      const auto v = *reinterpret_cast<const WideVec<InT, 4>*>(
          row_in + (c * LANES + lane) * 4);
#pragma unroll
      for (int e = 0; e < 4; ++e)
        x[c * 4 + e] = static_cast<float>(v.v[e]);
    }
    float b[kEpl];
    if constexpr (HAS_BIAS) {
#pragma unroll
      for (int c = 0; c < kCpl; ++c) {
        const auto v = *reinterpret_cast<const WideVec<float, 4>*>(
            bias + (c * LANES + lane) * 4);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          b[c * 4 + e] = v.v[e];
      }
    }
    if constexpr (SCORE == Score::SOFTMAX) {
      float m = x[0];
#pragma unroll
      for (int i = 1; i < kEpl; ++i)
        m = sycl::fmax(m, x[i]);
      m = lane_reduce<LANES>(
          sg, m, [](float p, float q) { return sycl::fmax(p, q); });
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < kEpl; ++i) {
        s[i] = sycl::native::exp(x[i] - m);
        sum += s[i];
      }
      sum = lane_reduce<LANES>(sg, sum, [](float p, float q) { return p + q; });
      const float inv = 1.0f / sum;
#pragma unroll
      for (int i = 0; i < kEpl; ++i) {
        s[i] *= inv;
        // Softmax is monotone: select on the logits. Distinct logits whose
        // fp32 weights round equal keep the logit order.
        sel[i] = HAS_BIAS ? s[i] + b[i] : x[i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < kEpl; ++i) {
        s[i] = SCORE == Score::SIGMOID ? sigmoid_typed<InT>(x[i])
                                       : softplus_sqrt(x[i]);
        sel[i] = HAS_BIAS ? s[i] + b[i] : s[i];
      }
    }
  }

  static float
  from_owner(const sycl::sub_group& sg, const float (&v)[kEpl], int e) {
    const int owner = (e / 4) % LANES;
    const int slot = (e / (4 * LANES)) * 4 + e % 4;
    const int row_first_lane =
        static_cast<int>(sg.get_local_linear_id()) & ~(LANES - 1);
    // Masked OR keeps v in registers.
    unsigned bits = 0u;
#pragma unroll
    for (int i = 0; i < kEpl; ++i) {
      bits |= sycl::bit_cast<unsigned>(v[i]) &
              (0u - static_cast<unsigned>(i == slot));
    }
    return sycl::bit_cast<float>(sycl::select_from_group(
        sg, bits, static_cast<uint32_t>(row_first_lane + owner)));
  }

  void write_row(
      const sycl::sub_group& sg,
      int row,
      int lane,
      bool store,
      const float (&s)[kEpl],
      const int (&wid)[TOPK]) const {
    float my_weight = 0.f;
    int my_expert = 0;
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      const float w = from_owner(sg, s, wid[j]);
      sum += w;
      my_weight = lane == j ? w : my_weight;
      my_expert = lane == j ? wid[j] : my_expert;
    }
    float out_scale = scale;
    if (renormalize) out_scale /= sum > 0.f ? sum : 1.f;
    if (store && lane < TOPK) {
      const bool pad_row = is_padding != nullptr && is_padding[row];
      const int idx = row * TOPK + lane;
      weights[idx] = pad_row ? 0.f : my_weight * out_scale;
      indices[idx] =
          pad_row ? static_cast<IndT>(-1) : static_cast<IndT>(my_expert);
      source_rows[idx] = lane * num_rows + row;
    }
  }

  [[sycl::reqd_sub_group_size(kSgSize)]] void
  operator()(sycl::nd_item<1> item) const {
    const sycl::sub_group sg = item.get_sub_group();
    const int gid = static_cast<int>(item.get_global_linear_id());
    const int lane = gid & (LANES - 1);
    const int row = gid / LANES;
    // Out-of-range rows run on row 0 so the shuffles stay convergent.
    const bool active = row < num_rows;
    const InT* row_in = input + static_cast<int64_t>(active ? row : 0) * N;

    float s[kEpl], sel[kEpl];
    load_scores(sg, row_in, lane, s, sel);

    int lane_max = ord_key(sel[0]);
    int low_bits = 0;
#pragma unroll
    for (int i = 0; i < kEpl; ++i) {
      lane_max = sycl::max(lane_max, ord_key(sel[i]));
      low_bits |= ord_key(sel[i]);
    }
    const int omax = lane_reduce<LANES>(
        sg, lane_max, [](int p, int q) { return sycl::max(p, q); });
    // Every top-k value is >= the smallest lane max, since LANES >= k.
    const int base = lane_reduce<LANES>(
        sg, lane_max, [](int p, int q) { return sycl::min(p, q); });
    low_bits = lane_reduce<LANES>(
        sg, low_bits | base, [](int p, int q) { return p | q; });
    const unsigned span = static_cast<unsigned>(omax - base);
    const int span_bits = 32 - static_cast<int>(sycl::clz(span));
    const int shift = sycl::max(span_bits - (31 - kEB), 0);
    const bool lossy =
        shift > static_cast<int>(
                    sycl::ctz(static_cast<unsigned>(low_bits) | (1u << 31)));

    unsigned keys[kEpl];
#pragma unroll
    for (int i = 0; i < kEpl; ++i) {
      const int o = ord_key(sel[i]);
      const unsigned rel =
          o >= base ? (static_cast<unsigned>(o - base) >> shift) + 1u : 0u;
      keys[i] =
          (rel << kEB) | (kEMask - static_cast<unsigned>(expert_of(lane, i)));
    }
    unsigned top[8], rejected;
    local_top8<kEpl>(keys, top, rejected);
    lane_merge_top8<LANES>(sg, top, rejected);

    int wid[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      wid[j] = static_cast<int>(kEMask - (top[j] & kEMask));
    }
    // A lossy bucket is only exact for equal values.
    bool collide = false;
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      const unsigned next_key =
          j + 1 < 8 ? top[j + 1 < 8 ? j + 1 : 7] : rejected;
      collide |= (top[j] >> kEB) == (next_key >> kEB);
    }
    collide &= lossy;
    bool exact = true;
    // Equal values straddle the top-k boundary: the rest of that bucket is
    // checked off the hot path.
    bool verify = false;
    if (sycl::any_of_group(sg, collide)) {
      float prev = from_owner(sg, sel, wid[0]);
#pragma unroll
      for (int j = 0; j < TOPK; ++j) {
        const unsigned next_key =
            j + 1 < 8 ? top[j + 1 < 8 ? j + 1 : 7] : rejected;
        const float next =
            from_owner(sg, sel, static_cast<int>(kEMask - (next_key & kEMask)));
        const bool same = (top[j] >> kEB) == (next_key >> kEB);
        exact &= !collide || !same || (prev == next);
        if (j + 1 == TOPK) verify = collide && same;
        prev = next;
      }
      verify &= exact;
    }
    write_row(sg, row, lane, active, s, wid);

    // Rare; after the store.
    if (!sycl::all_of_group(sg, exact && !verify)) {
      float s2[kEpl], sel2[kEpl];
      load_scores(sg, row_in, lane, s2, sel2);
      if (sycl::any_of_group(sg, verify)) {
        // A lossy bucket can hide a larger unselected value.
        const float bnd_val = from_owner(sg, sel2, wid[TOPK - 1]);
        const int bo = ord_key(bnd_val);
        const unsigned bnd = (static_cast<unsigned>(bo - base) >> shift) + 1u;
        int above = 0;
#pragma unroll
        for (int i = 0; i < kEpl; ++i) {
          const int o = ord_key(sel2[i]);
          const unsigned rel =
              o >= base ? (static_cast<unsigned>(o - base) >> shift) + 1u : 0u;
          above |= rel == bnd && sel2[i] > bnd_val;
        }
        above =
            lane_reduce<LANES>(sg, above, [](int p, int q) { return p | q; });
        exact &= !verify || !above;
      }
      if (!sycl::all_of_group(sg, exact)) {
        exact_select(sg, lane, sel2, wid);
        write_row(sg, row, lane, active && !exact, s2, wid);
      }
    }
  }

  // TOPK rounds of argmax over the row, lowest expert on ties.
  static void exact_select(
      const sycl::sub_group& sg,
      int lane,
      const float (&sel)[kEpl],
      int (&wid)[TOPK]) {
    unsigned taken = 0u;
#pragma unroll 1
    for (int j = 0; j < TOPK; ++j) {
      float best = -std::numeric_limits<float>::infinity();
      int best_e = N;
#pragma unroll
      for (int i = 0; i < kEpl; ++i) {
        const int e = expert_of(lane, i);
        const bool t = !((taken >> i) & 1u) &
                       ((sel[i] > best) | ((sel[i] == best) & (e < best_e)));
        best = t ? sel[i] : best;
        best_e = t ? e : best_e;
      }
#pragma unroll
      for (int m = 1; m < LANES; m <<= 1) {
        const float ob =
            sycl::permute_group_by_xor(sg, best, static_cast<size_t>(m));
        const int oe =
            sycl::permute_group_by_xor(sg, best_e, static_cast<size_t>(m));
        const bool t = (ob > best) | ((ob == best) & (oe < best_e));
        best = t ? ob : best;
        best_e = t ? oe : best_e;
      }
#pragma unroll
      for (int i = 0; i < kEpl; ++i) {
        const int e = expert_of(lane, i);
        taken |= static_cast<unsigned>(e == best_e) << i;
      }
#pragma unroll
      for (int jj = 0; jj < TOPK; ++jj) {
        wid[jj] = (wid[jj] & -static_cast<int>(jj != j)) |
                  (best_e & -static_cast<int>(jj == j));
      }
    }
  }
};

}  // namespace topk_net
}  // namespace moe
}  // namespace vllm

namespace vllm {
namespace moe {
namespace topk_net {

struct Args {
  const float* bias;
  float* weights;
  int* indices;
  int* source_rows;
  const bool* is_padding;
  int num_rows;
  bool renormalize;
  float scale;
};

template <int N, int TOPK, Score SCORE, bool HAS_BIAS, typename InT>
void launch(sycl::queue& q, const InT* input, const Args& a) {
  constexpr int kLanes = N / 4 < kSgSize ? N / 4 : kSgSize;
  constexpr int kRowsPerWg = kWgSize / kLanes;
  const size_t groups =
      static_cast<size_t>((a.num_rows + kRowsPerWg - 1) / kRowsPerWg);
  sycl::nd_range<1> ndr{
      sycl::range<1>{groups * kWgSize}, sycl::range<1>{kWgSize}};
  TopkNetKernel<N, TOPK, kLanes, SCORE, HAS_BIAS, InT, int> kernel{
      input,
      a.bias,
      a.weights,
      a.indices,
      a.source_rows,
      a.is_padding,
      a.num_rows,
      a.renormalize,
      a.scale};
  vllm::xpu::sycl_kernel_submit(q, ndr, kernel);
}

template <int N, Score SCORE, bool HAS_BIAS, typename InT>
bool dispatch_topk(sycl::queue& q, const InT* input, const Args& a, int topk) {
  switch (topk) {
    case 2:
      launch<N, 2, SCORE, HAS_BIAS>(q, input, a);
      return true;
    case 4:
      launch<N, 4, SCORE, HAS_BIAS>(q, input, a);
      return true;
    case 6:
      launch<N, 6, SCORE, HAS_BIAS>(q, input, a);
      return true;
    case 8:
      launch<N, 8, SCORE, HAS_BIAS>(q, input, a);
      return true;
    default:
      return false;
  }
}

inline bool aligned16(const void* p) {
  return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

// Returns false when the shape is not covered.
template <Score SCORE, typename InT>
bool try_launch(
    sycl::queue& q,
    const InT* input,
    const Args& a,
    int num_experts,
    int topk) {
  static_assert(SCORE == Score::SOFTMAX || SCORE == Score::SIGMOID);
  constexpr int64_t kMaxElems = sizeof(InT) == 2 ? 131072 : 65536;
  if (a.num_rows <= 0 ||
      static_cast<int64_t>(a.num_rows) * num_experts > kMaxElems ||
      !aligned16(input) || (a.bias != nullptr && !aligned16(a.bias))) {
    return false;
  }
  auto by_bias = [&]<int N>() {
    return a.bias != nullptr
               ? dispatch_topk<N, SCORE, true>(q, input, a, topk)
               : dispatch_topk<N, SCORE, false>(q, input, a, topk);
  };
  switch (num_experts) {
    case 32:
      return by_bias.template operator()<32>();
    case 64:
      return by_bias.template operator()<64>();
    case 128:
      return by_bias.template operator()<128>();
    case 256:
      return by_bias.template operator()<256>();
    default:
      return false;
  }
}

// DeepSeek V4 top-6 routing (non-hash layers) for small batches.
template <typename InT>
bool try_launch_softplus_sqrt(
    sycl::queue& q,
    const InT* input,
    const Args& a,
    int num_experts,
    int topk) {
  if (topk != 6 || a.num_rows <= 0 || a.num_rows > 1024 || !aligned16(input) ||
      (a.bias != nullptr && !aligned16(a.bias))) {
    return false;
  }
  auto by_bias = [&]<int N>() {
    if (a.bias != nullptr) {
      launch<N, 6, Score::SOFTPLUS_SQRT, true>(q, input, a);
    } else {
      launch<N, 6, Score::SOFTPLUS_SQRT, false>(q, input, a);
    }
    return true;
  };
  switch (num_experts) {
    case 256:
      return by_bias.template operator()<256>();
    case 384:
      return by_bias.template operator()<384>();
    default:
      return false;
  }
}

}  // namespace topk_net
}  // namespace moe
}  // namespace vllm
