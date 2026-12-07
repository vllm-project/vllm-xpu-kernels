#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "../xpu/grf_mode.hpp"

#include "../utils.h"
#include "../dispatch_utils.h"
#include "sycl_launch.h"
#include "ordered_remap_gather.h"

namespace vllm {
namespace moe {

constexpr int kSubGroupSize = 32;
constexpr int kWorkGroupSize = 256;
constexpr int kRowGroupLanes = 0;
constexpr int kRowGroupPadLanes = 256;
constexpr int kMaxWorkGroupSize = 1024;
constexpr int kMaxRowBytesPerItem = 64;
constexpr int kMinRowBytesPerItem = 16;
// Fewest work-items a row is ever split across; at this width a work-group
// holds four sibling rows instead of one.
constexpr int kMinLanesPerRow = 64;
// Below this many rows the dispatch cannot fill the device and is dominated by
// launch latency rather than by the gather itself.
constexpr int kSaturationTokens = 256;
// Up to this many rows the gather still cannot hide a narrow per-item access,
// so the row is covered in as few passes as the vector width allows.
constexpr int kMultiTokenGroupMaxTokens = 2048;
// Per-rank expert counts: below the first, expert parallelism has thinned the
// routing tables enough for the sparse kernel to pay; above the second, the
// tables are dense and every row feeds the accumulator.
constexpr int kShardedExpertsMax = 48;
constexpr int kDenseExpertsMin = 80;
// Row width bands. A narrow row cannot keep a work-group busy however it is
// sliced; a wide-block row is one a work-group covers in a single pass of the
// widest access; past the very-wide mark the widest access stops paying off.
constexpr int kNarrowRowBytes = 3072;
constexpr int kMidRowBytes = 2048;
constexpr int kWideRowBytes = 5120;
constexpr int kWideBlockRowBytes = 4096;
constexpr int kVeryWideRowBytes = 10240;
// A long routing table keeps more accumulators live, which is where the large
// register file earns its reduced occupancy.
constexpr int kWideAccumTopk = 8;
// A row is split across work-groups until the grid reaches this many.
constexpr int kSplitTargetGroups = 64;

#ifndef MOE_GATHER_GRF
  #define MOE_GATHER_GRF 256
#endif

// Token runs kept contiguous by the remap, and the column count it transposes.
constexpr unsigned kSwizzleBlockTokens = 4;
constexpr unsigned kSwizzleCols = 31;

// Whether consecutive rows collide on one memory channel depends on how many
// channels the part has: a row stride that camps on 16 channels spreads over
// 20, and the tuning that fixes one hurts the other. No device query reports
// the channel count, but it sets the capacity -- this family ships 8 GiB per
// channel -- so the memory size stands in for it.
constexpr size_t kBytesPerMemoryChannel = 8ull << 30;
constexpr int kNarrowMemoryChannels = 16;
// Above this token count the wider part already spreads across all of its
// channels on its own, and the swizzle only buys a longer reuse distance.
constexpr int kWideMemorySwizzleMaxTokens = 16384;
// Consecutive stripes of the address space sit on consecutive channels, so
// the channel an address lands on repeats every channels x stripe bytes. On
// the 20 channel part the gather time against the swizzle stride peaks every
// 1.25 MiB and, lower, half way between; the 16 channel part is not measured.
constexpr size_t kMemoryChannelStripeBytes = 64 << 10;
// A stride closer than 1/48 of the period to a whole number of periods, once
// or taken twice, counts as landing on it: the slow band is narrower.
constexpr size_t kSwizzleClearanceDiv = 48;
// Row counts tried from the largest that fits downwards.
constexpr unsigned kSwizzleRowCandidates = 8;

inline int moe_gather_memory_channels(sycl::queue& queue) {
  static const int channels = [&] {
    const size_t bytes =
        queue.get_device().get_info<sycl::info::device::global_mem_size>();
    return static_cast<int>(
        (bytes + kBytesPerMemoryChannel / 2) / kBytesPerMemoryChannel);
  }();
  return channels;
}

inline bool moe_gather_wide_memory(sycl::queue& queue) {
  return moe_gather_memory_channels(queue) > kNarrowMemoryChannels;
}

template <typename T>
struct Cvt;

template <>
struct Cvt<sycl::ext::oneapi::bfloat16> {
  using storage_t = uint16_t;
  using element_t = sycl::ext::oneapi::bfloat16;

  static float to(storage_t value) {
    return static_cast<float>(sycl::bit_cast<element_t>(value));
  }
  static storage_t from(float value) {
    return sycl::bit_cast<storage_t>(static_cast<element_t>(value));
  }
};

template <>
struct Cvt<sycl::half> {
  using storage_t = uint16_t;

  static float to(storage_t value) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(value));
  }
  static storage_t from(float value) {
    return sycl::bit_cast<storage_t>(static_cast<sycl::half>(value));
  }
};

template <>
struct Cvt<float> {
  using storage_t = float;

  static float to(storage_t value) { return value; }
  static storage_t from(float value) { return value; }
};

template <typename T, int VEC, int BLOCK, int LANES>
struct DirectRowOps {
  using storage_t = typename Cvt<T>::storage_t;
  using vec_t = sycl::vec<storage_t, VEC>;

  struct Geometry {
    int num_vecs;
    int num_blocks;
    int tail_first;
  };

  static Geometry geometry(int num_vecs) {
    Geometry g;
    g.num_vecs = num_vecs;
    g.num_blocks = num_vecs / BLOCK;
    g.tail_first = g.num_blocks * BLOCK;
    return g;
  }

  static void store(vec_t* ptr, const vec_t& value) { *ptr = value; }
  static vec_t load(const vec_t* ptr) { return *ptr; }

  static vec_t scale(const vec_t& values, float weight) {
    vec_t result;
#pragma unroll
    for (int e = 0; e < VEC; ++e)
      result[e] = Cvt<T>::from(Cvt<T>::to(values[e]) * weight);
    return result;
  }

  static void zero(vec_t* output, int lane, int stride, const Geometry& g) {
    const vec_t zero_value(static_cast<storage_t>(0));
    for (int b = lane; b < g.num_blocks; b += stride) {
      vec_t* dst = output + b * BLOCK;
#pragma unroll
      for (int p = 0; p < BLOCK; ++p)
        store(dst + p, zero_value);
    }
    // With one vector per block the blocks cover the whole row, so the tail is
    // provably empty and must not cost a branch on the hot small-row path.
    if constexpr (BLOCK > 1) {
      for (int v = g.tail_first + lane; v < g.num_vecs; v += stride)
        store(output + v, zero_value);
    }
  }

  static void copy_scaled(
      vec_t* output,
      const T* input,
      float weight,
      int lane,
      int stride,
      const Geometry& g) {
    const vec_t* source = reinterpret_cast<const vec_t*>(input);

    for (int b = lane; b < g.num_blocks; b += stride) {
      const vec_t* src = source + b * BLOCK;
      vec_t* dst = output + b * BLOCK;
#pragma unroll
      for (int p = 0; p < BLOCK; ++p)
        store(dst + p, scale(load(src + p), weight));
    }

    if constexpr (BLOCK > 1) {
      for (int v = g.tail_first + lane; v < g.num_vecs; v += stride)
        store(output + v, scale(load(source + v), weight));
    }
  }

  template <int TOPK, bool GUARD>
  static void accumulate(
      vec_t* output,
      const T* moe_output,
      const int (&rows)[TOPK],
      const float (&scores)[TOPK],
      int src_stride,
      int lane,
      int stride,
      const Geometry& g) {
    for (int b = lane; b < g.num_blocks; b += stride) {
      float accumulator[BLOCK][VEC];
#pragma unroll
      for (int p = 0; p < BLOCK; ++p) {
#pragma unroll
        for (int e = 0; e < VEC; ++e)
          accumulator[p][e] = 0.0f;
      }

#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        if constexpr (GUARD) {
          if (rows[k] < 0) continue;
        }
        const vec_t* src =
            reinterpret_cast<const vec_t*>(
                moe_output + static_cast<size_t>(rows[k]) * src_stride) +
            b * BLOCK;
#pragma unroll
        for (int p = 0; p < BLOCK; ++p) {
          const vec_t values = load(src + p);
#pragma unroll
          for (int e = 0; e < VEC; ++e)
            accumulator[p][e] =
                sycl::fma(Cvt<T>::to(values[e]), scores[k], accumulator[p][e]);
        }
      }

      vec_t* dst = output + b * BLOCK;
#pragma unroll
      for (int p = 0; p < BLOCK; ++p) {
        vec_t result;
#pragma unroll
        for (int e = 0; e < VEC; ++e)
          result[e] = Cvt<T>::from(accumulator[p][e]);
        store(dst + p, result);
      }
    }

    if constexpr (BLOCK > 1) {
      for (int v = g.tail_first + lane; v < g.num_vecs; v += stride) {
        float accumulator[VEC];
#pragma unroll
        for (int e = 0; e < VEC; ++e)
          accumulator[e] = 0.0f;

#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          if constexpr (GUARD) {
            if (rows[k] < 0) continue;
          }
          const vec_t values = load(
              reinterpret_cast<const vec_t*>(
                  moe_output + static_cast<size_t>(rows[k]) * src_stride) +
              v);
#pragma unroll
          for (int e = 0; e < VEC; ++e)
            accumulator[e] =
                sycl::fma(Cvt<T>::to(values[e]), scores[k], accumulator[e]);
        }

        vec_t result;
#pragma unroll
        for (int e = 0; e < VEC; ++e)
          result[e] = Cvt<T>::from(accumulator[e]);
        store(output + v, result);
      }
    }
  }
};

// Empty when the launch cannot split, so those instances carry no extra
// kernel argument.
template <bool SPLIT>
struct SplitInfo {
  static constexpr bool kSplit = SPLIT;
  int chunks;
  int vecs_per_chunk;
};

template <>
struct SplitInfo<false> {
  static constexpr bool kSplit = false;
};

// Rows routed in token order sit a power-of-two apart in every expert's
// block, so work-groups running together hit the same memory channels.
// Transposing the token-run index as a rows x kSwizzleCols matrix spreads
// them out; tokens past the last full matrix keep their place.
struct TokenSwizzle {
  unsigned rows;

  int operator()(int token) const {
    const unsigned t = static_cast<unsigned>(token);
    const unsigned b = t / kSwizzleBlockTokens;
    const unsigned r = b / kSwizzleCols;
    if (r >= rows) return token;
    const unsigned c = b - r * kSwizzleCols;
    return static_cast<int>(
        (c * rows + r) * kSwizzleBlockTokens + (t - b * kSwizzleBlockTokens));
  }
};

// Token runs issued one after the other land `rows` runs apart in the output.
// When that stride is a whole channel period, the work-groups running
// together all write through the same channels; when two strides are, through
// two sets of them. Returns the largest row count up to max_rows whose stride
// stays clear of both, or the clearest of the candidates.
inline unsigned swizzle_rows_clear_of_channels(
    unsigned max_rows, size_t run_bytes, size_t period) {
  unsigned rows = max_rows;
  size_t best = 0;
  for (unsigned r = max_rows; r >= 2 && r + kSwizzleRowCandidates > max_rows;
       --r) {
    const size_t once = r * run_bytes % period;
    const size_t twice = 2 * once % period;
    const size_t clearance = std::min(
        std::min(once, period - once), std::min(twice, period - twice));
    if (clearance > best) {
      best = clearance;
      rows = r;
    }
    if (clearance >= period / kSwizzleClearanceDiv) break;
  }
  return rows;
}

// The swizzle of a direct launch, chosen once by the dispatcher rather than
// in every kernel instantiation.
inline TokenSwizzle
direct_gather_swizzle(sycl::queue& queue, int num_tokens, size_t row_bytes) {
  TokenSwizzle swizzle{0};
  // The remap only has rows to spread once the grid is deep enough, and on the
  // wider part it stops paying once the baseline already covers every channel.
  if (num_tokens >= kMultiTokenGroupMaxTokens &&
      (!moe_gather_wide_memory(queue) ||
       num_tokens < kWideMemorySwizzleMaxTokens)) {
    unsigned rows = static_cast<unsigned>(num_tokens) /
                    (kSwizzleBlockTokens * kSwizzleCols);
    if (moe_gather_wide_memory(queue)) {
      rows = swizzle_rows_clear_of_channels(
          rows,
          kSwizzleBlockTokens * row_bytes,
          moe_gather_memory_channels(queue) * kMemoryChannelStripeBytes);
    }
    if (rows >= 2) swizzle.rows = rows;
  }
  return swizzle;
}

template <
    typename T,
    int TOPK,
    int VEC,
    int BLOCK,
    int LANES,
    bool SPARSE,
    bool SPLIT>
class MoeGather {
 public:
  MoeGather(
      T* output,
      const T* moe_output,
      const float* topk_weights,
      const int* unpermuted_row_to_permuted_row,
      const int num_experts,
      const int num_tokens,
      const int hidden_size,
      const int src_stride,
      const TokenSwizzle swizzle,
      const SplitInfo<SPLIT> split)
      : output(output),
        moe_output(moe_output),
        topk_weights(topk_weights),
        unpermuted_row_to_permuted_row(unpermuted_row_to_permuted_row),
        num_experts(num_experts),
        num_tokens(num_tokens),
        hidden_size(hidden_size),
        src_stride(src_stride),
        swizzle(swizzle),
        split(split) {}

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{
        syclex::sub_group_size<kSubGroupSize>, VLLM_GRF_PROP(MOE_GATHER_GRF)};
  }

  void operator()(sycl::nd_item<1> item) const {
    int token_idx;
    int lane;
    int stride = LANES;
    int chunk = 0;
    if constexpr (LANES == kRowGroupLanes) {
      token_idx = static_cast<int>(item.get_group(0));
      lane = static_cast<int>(item.get_local_id(0));
      stride = static_cast<int>(item.get_local_range(0));
    } else if constexpr (kWorkGroupSize / LANES == 1) {
      const int group = static_cast<int>(item.get_group(0));
      if constexpr (SPLIT) {
        token_idx = group / split.chunks;
        chunk = group - token_idx * split.chunks;
      } else {
        token_idx = group;
      }
      lane = static_cast<int>(item.get_local_id(0));
    } else {
      constexpr int kTokensPerGroup = kWorkGroupSize / LANES;
      const int local_id = static_cast<int>(item.get_local_id(0));
      token_idx = static_cast<int>(item.get_group(0)) * kTokensPerGroup +
                  local_id / LANES;
      lane = local_id % LANES;
    }
    if (token_idx >= num_tokens) return;
    token_idx = swizzle(token_idx);

    using Ops = DirectRowOps<T, VEC, BLOCK, LANES>;
    using vec_t = typename Ops::vec_t;

    // The slices are disjoint, so the split costs a shift of the base
    // pointers and no reduction.
    int vec_count = hidden_size / VEC;
    int elem_begin = 0;
    if constexpr (SPLIT) {
      const int vec_begin = chunk * split.vecs_per_chunk;
      vec_count -= vec_begin;
      if (vec_count <= 0) return;
      if (vec_count > split.vecs_per_chunk) vec_count = split.vecs_per_chunk;
      elem_begin = vec_begin * VEC;
    }
    const auto row_geometry = Ops::geometry(vec_count);

    vec_t* output_row = reinterpret_cast<vec_t*>(
        output + static_cast<size_t>(token_idx) * hidden_size + elem_begin);
    const T* moe_base = moe_output + elem_begin;

    // The routing table is read once and kept in registers: the zero and
    // single-row paths would otherwise walk it again, and that second pass is
    // pure overhead on the short rows where the kernel is launch bound.
    const int base = token_idx * TOPK;
    int rows[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
      rows[k] = unpermuted_row_to_permuted_row[base + k];

    // With expert parallelism most of a token's routing table points at rows
    // another rank owns, so the common case is a row that is either untouched
    // or scaled from a single source. Skipping the accumulator for those is
    // what keeps the short, launch-bound dispatches cheap -- but it costs a
    // second pass over the table, which a dense table never recovers.
    if constexpr (SPARSE) {
      int valid_rows = 0;
      int first_valid = 0;
#pragma unroll
      for (int k = TOPK - 1; k >= 0; --k) {
        if (rows[k] >= 0) {
          ++valid_rows;
          first_valid = k;
        }
      }

      if (valid_rows == 0) {
        Ops::zero(output_row, lane, stride, row_geometry);
        return;
      }

      if (valid_rows == 1) {
        Ops::copy_scaled(
            output_row,
            moe_base + static_cast<size_t>(rows[first_valid]) * src_stride,
            topk_weights[base + first_valid],
            lane,
            stride,
            row_geometry);
        return;
      }
    }

    float scores[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
      scores[k] = topk_weights[base + k];

    if constexpr (!SPARSE) {
      int any_live = -1;
#pragma unroll
      for (int k = 0; k < TOPK; ++k)
        any_live = sycl::max(any_live, rows[k]);
      if (any_live < 0) {
        Ops::zero(output_row, lane, stride, row_geometry);
        return;
      }
    }

    Ops::template accumulate<TOPK, true>(
        output_row,
        moe_base,
        rows,
        scores,
        src_stride,
        lane,
        stride,
        row_geometry);
  }

 private:
  T* output;
  const T* moe_output;
  const float* topk_weights;
  const int* unpermuted_row_to_permuted_row;
  const int num_experts;
  const int num_tokens;
  const int hidden_size;
  const int src_stride;
  const TokenSwizzle swizzle;
  const SplitInfo<SPLIT> split;
};

template <typename T, int TOPK, int VEC, int BLOCK, int LANES, bool SPARSE>
void launch_direct_moe_gather(
    T* output,
    const T* moe_output,
    const float* topk_weights,
    const int* unpermuted_row_to_permuted_row,
    int num_experts,
    int num_tokens,
    int hidden_size,
    int src_stride,
    int row_group_lanes,
    TokenSwizzle swizzle,
    sycl::queue& queue) {
  if (num_tokens == 0) return;
  const int num_vecs = hidden_size / VEC;
  size_t groups;
  size_t group_size;
  int chunks = 1;
  if constexpr (LANES == kRowGroupLanes) {
    groups = static_cast<size_t>(num_tokens);
    group_size = static_cast<size_t>(row_group_lanes);
  } else {
    constexpr int kTokensPerGroup = kWorkGroupSize / LANES;
    groups = (static_cast<size_t>(num_tokens) + kTokensPerGroup - 1) /
             kTokensPerGroup;
    group_size = kWorkGroupSize;
    // Past one vector per lane the extra groups are bought with idle lanes.
    if constexpr (kTokensPerGroup == 1) {
      const int max_chunks = num_vecs / LANES;
      if (max_chunks > 1 && groups < static_cast<size_t>(kSplitTargetGroups)) {
        chunks = static_cast<int>((kSplitTargetGroups + groups - 1) / groups);
        if (chunks > max_chunks) chunks = max_chunks;
      }
    }
  }
  const sycl::range<1> local(group_size);
  const sycl::range<1> global(groups * chunks * group_size);
  const sycl::nd_range<1> range(global, local);

  const auto submit = [&](auto split) {
    vllm::xpu::sycl_kernel_submit(
        queue,
        range,
        MoeGather<T, TOPK, VEC, BLOCK, LANES, SPARSE, decltype(split)::kSplit>{
            output,
            moe_output,
            topk_weights,
            unpermuted_row_to_permuted_row,
            num_experts,
            num_tokens,
            hidden_size,
            src_stride,
            swizzle,
            split});
  };

  if (chunks > 1) {
    submit(SplitInfo<true>{chunks, (num_vecs + chunks - 1) / chunks});
  } else {
    submit(SplitInfo<false>{});
  }
}

// Permuted-row-ordered gather, used for large row counts when the caller
// hands over the permuted -> source row map that remap_hidden_states built.
//
// Work is issued in permuted-row order: for permuted row p the source token is
// looked up and, if p is that token's first live route, that token is
// gathered; its other TOPK - 1 rows are skipped. Tokens that are neighbours in
// this order share their first expert, so the rows the concurrently running
// groups read sit next to each other in the expert blocks. In token order
// (MoeGather) consecutive tokens of a balanced/deterministic routing land on
// consecutive experts, which puts the concurrent reads a whole expert block
// apart - a fixed multi-MB stride that serialises on the memory channels for
// wide rows.
//
// A token with no live route (padding: every topk id is -1) owns no permuted
// row, so the group with the token's index zeroes its output row instead, as
// MoeGather does.
//
// One group per token, walking p = g, g + num_tokens, ...: on the wide rows
// the gate admits (> 8 KiB), fewer, longer-lived groups win over one group
// per permuted row.
template <typename T, int TOPK, int VEC, int BLOCK, int LANES>
class MoeGatherOrdered {
 public:
  static constexpr int kSubGroup = 16;

  MoeGatherOrdered(
      T* output,
      const T* moe_output,
      const float* topk_weights,
      const int* unpermuted_row_to_permuted_row,
      const int* permuted_to_unpermuted_row,
      const int num_tokens,
      const int hidden_size,
      const int src_stride)
      : output(output),
        moe_output(moe_output),
        topk_weights(topk_weights),
        unpermuted_row_to_permuted_row(unpermuted_row_to_permuted_row),
        permuted_to_unpermuted_row(permuted_to_unpermuted_row),
        num_tokens(num_tokens),
        hidden_size(hidden_size),
        src_stride(src_stride) {}

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{
        syclex::sub_group_size<kSubGroup>, VLLM_GRF_PROP(MOE_GATHER_GRF)};
  }

  void gather_row(int p, int lane) const {
    using Ops = DirectRowOps<T, VEC, BLOCK, LANES>;
    using vec_t = typename Ops::vec_t;
    const int token_idx = permuted_to_unpermuted_row[p];
    if (token_idx < 0) return;
    const int base = token_idx * TOPK;
    int rows[TOPK];
    int owner = -1;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      rows[k] = unpermuted_row_to_permuted_row[base + k];
      if (owner < 0 && rows[k] >= 0) owner = rows[k];
    }
    if (owner != p) return;
    float scores[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
      scores[k] = topk_weights[base + k];
    vec_t* output_row = reinterpret_cast<vec_t*>(
        output + static_cast<size_t>(token_idx) * hidden_size);
    Ops::template accumulate<TOPK, true>(
        output_row,
        moe_output,
        rows,
        scores,
        src_stride,
        lane,
        LANES,
        Ops::geometry(hidden_size / VEC));
  }

  void zero_if_unrouted(int token_idx, int lane) const {
    using Ops = DirectRowOps<T, VEC, BLOCK, LANES>;
    using vec_t = typename Ops::vec_t;
    const int base = token_idx * TOPK;
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
      if (unpermuted_row_to_permuted_row[base + k] >= 0) return;
    Ops::zero(
        reinterpret_cast<vec_t*>(
            output + static_cast<size_t>(token_idx) * hidden_size),
        lane,
        LANES,
        Ops::geometry(hidden_size / VEC));
  }

  void operator()(sycl::nd_item<1> item) const {
    const int group = static_cast<int>(item.get_group(0));
    const int lane = static_cast<int>(item.get_local_id(0));
    const int total_rows = num_tokens * TOPK;
    zero_if_unrouted(group, lane);
    for (int p = group; p < total_rows; p += num_tokens)
      gather_row(p, lane);
  }

 private:
  T* output;
  const T* moe_output;
  const float* topk_weights;
  const int* unpermuted_row_to_permuted_row;
  const int* permuted_to_unpermuted_row;
  const int num_tokens;
  const int hidden_size;
  const int src_stride;
};

template <typename T, int TOPK>
void launch_ordered_moe_gather(
    T* output,
    const T* moe_output,
    const float* topk_weights,
    const int* unpermuted_row_to_permuted_row,
    const int* permuted_to_unpermuted_row,
    int num_tokens,
    int hidden_size,
    int src_stride,
    sycl::queue& queue) {
  constexpr int kVectorWidth = 32 / static_cast<int>(sizeof(T));
  constexpr int kLanes = 128;
  vllm::xpu::sycl_kernel_submit(
      queue,
      sycl::nd_range<1>(
          sycl::range<1>(static_cast<size_t>(num_tokens) * kLanes),
          sycl::range<1>(kLanes)),
      MoeGatherOrdered<T, TOPK, kVectorWidth, 2, kLanes>{
          output,
          moe_output,
          topk_weights,
          unpermuted_row_to_permuted_row,
          permuted_to_unpermuted_row,
          num_tokens,
          hidden_size,
          src_stride});
}

template <typename T>
void MoeGatherLauncher(
    T* output,
    const T* moe_output,
    const float* topk_weights,
    const int* unpermuted_row_to_permuted_row,
    const int* permuted_to_unpermuted_row,
    const int num_experts,
    const int num_tokens,
    const int topk,
    const int hidden_size,
    const int src_stride,
    sycl::queue& queue) {
  constexpr int kVectorWidth = 32 / static_cast<int>(sizeof(T));

  int vec_width = kVectorWidth;
  while (vec_width > 1 &&
         (hidden_size % vec_width != 0 || src_stride % vec_width != 0 ||
          reinterpret_cast<uintptr_t>(output) % (vec_width * sizeof(T)) != 0 ||
          reinterpret_cast<uintptr_t>(moe_output) % (vec_width * sizeof(T)) !=
              0)) {
    vec_width /= 2;
  }

  const int row_bytes = hidden_size * static_cast<int>(sizeof(T));
  // Tuning policy fitted to a sweep of
  // (routing density x lanes-per-row x bytes-per-item) over the production
  // shape set; GRF is fixed (see MOE_GATHER_GRF above). The three token
  // regimes below are the ones where the dispatch is limited by different
  // things: launch latency, group supply and memory throughput respectively.
  // `num_experts` is the per-rank count, so a small value means expert
  // parallelism left most of each routing table pointing at another rank --
  // that is what makes the sparse kernel pay.
  int tuned_bytes = kMinRowBytesPerItem;
  int tuned_lanes = kWorkGroupSize;
  bool tuned_sparse = false;

  if (num_tokens < kSaturationTokens) {
    // Too few rows to fill the device: each row owns a work-group and the only
    // lever left is how much of it the kernel has to set up per token.
    if (num_experts < kShardedExpertsMax) {
      tuned_sparse = true;
      if (topk < kWideAccumTopk) {
        if (row_bytes < kNarrowRowBytes) {
          tuned_sparse = false;
        }
      } else if (row_bytes >= kWideRowBytes) {
        tuned_bytes = kMaxRowBytesPerItem;
      } else if (num_tokens < 2) {
        tuned_bytes = 2 * kMinRowBytesPerItem;
      }
    }
  } else if (num_tokens < kMultiTokenGroupMaxTokens) {
    // Enough rows to keep the device busy but not enough to hide a narrow
    // per-item access, so the row is covered in as few passes as possible.
    if (row_bytes < kWideBlockRowBytes) {
      if (row_bytes < kMidRowBytes) {
        tuned_bytes = 2 * kMinRowBytesPerItem;
      } else {
        tuned_sparse = true;
      }
    } else {
      tuned_sparse = true;
      if (num_experts >= kShardedExpertsMax) {
        tuned_bytes = kMaxRowBytesPerItem;
      } else {
        tuned_bytes = 2 * kMinRowBytesPerItem;
        if (row_bytes < kVeryWideRowBytes) tuned_lanes = kMinLanesPerRow;
      }
    }
  } else {
    // Saturated: the gather is bandwidth bound, so what matters is how many
    // rows a work-group walks and how wide each of its accesses is. Once the
    // working set spills the device cache, packing several rows into one
    // narrow work-group starves DRAM of parallel streams (worst on parts with
    // fewer memory channels), so rows get a wide split or a group of their own.
    // The split that wins depends on the channel count: packing rows into
    // narrow groups is what rescues the 16 channel part and what starves the
    // 20 channel one, so each gets the shape it was measured with.
    tuned_sparse = true;
    if (moe_gather_wide_memory(queue)) {
      if (num_experts < kShardedExpertsMax) {
        if (row_bytes < kWideBlockRowBytes) {
          tuned_bytes = 2 * kMinRowBytesPerItem;
          tuned_lanes = kMinLanesPerRow;
        } else if (row_bytes < kVeryWideRowBytes) {
          tuned_lanes = row_bytes < 2 * kWideBlockRowBytes
                            ? kMinLanesPerRow
                            : 2 * kMinLanesPerRow;
        } else {
          tuned_lanes = kWorkGroupSize;
        }
      } else if (num_experts < kDenseExpertsMin) {
        tuned_bytes = 2 * kMinRowBytesPerItem;
        tuned_lanes = kMinLanesPerRow;
      } else {
        tuned_bytes = kMaxRowBytesPerItem;
        tuned_lanes = kRowGroupLanes;
      }
    } else if (num_experts < kShardedExpertsMax) {
      if (row_bytes < 2 * kWideBlockRowBytes) {
        tuned_bytes = 2 * kMinRowBytesPerItem;
        tuned_lanes = 2 * kMinLanesPerRow;
      } else if (row_bytes < kVeryWideRowBytes) {
        tuned_bytes = 2 * kMinRowBytesPerItem;
        tuned_lanes = kRowGroupLanes;
      } else {
        // A very wide row has the same thin routing table as the band below
        // it, so folding instead of skipping rereads the single live source
        // TOPK times. Keep the sparse walk and give the row the whole
        // work-group so one pass covers it.
        tuned_lanes = kWorkGroupSize;
      }
    } else if (num_experts < kDenseExpertsMin) {
      if (row_bytes < kWideBlockRowBytes) {
        tuned_bytes = 2 * kMinRowBytesPerItem;
        tuned_sparse = false;
      } else if (row_bytes < kVeryWideRowBytes) {
        tuned_bytes = 2 * kMinRowBytesPerItem;
        tuned_lanes = kRowGroupLanes;
      }
    } else if (row_bytes < kWideBlockRowBytes) {
      tuned_bytes = kMaxRowBytesPerItem;
      tuned_lanes = kRowGroupLanes;
    }
  }

  // Never hand an item more bytes than the row can keep busy.
  while (tuned_bytes > kMinRowBytesPerItem && row_bytes < tuned_bytes * 8) {
    tuned_bytes /= 2;
  }

  int row_group_lanes = 0;
  if (tuned_lanes == kRowGroupLanes) {
    const int needed = (row_bytes / tuned_bytes + kSubGroupSize - 1) /
                       kSubGroupSize * kSubGroupSize;
    row_group_lanes = std::min(needed + kRowGroupPadLanes, kMaxWorkGroupSize);
  }

  const int bytes_per_item = tuned_bytes;
  const int lanes = tuned_lanes;
  const bool sparse_routing = tuned_sparse;

  // Large wide launches (ordered_remap_gather.h) with the full vector width
  // and rows that split into whole 2-vector blocks; other shapes and top-k
  // values fall through to the direct kernel.
  if (permuted_to_unpermuted_row != nullptr &&
      ordered_remap_gather(num_tokens, hidden_size) &&
      vec_width == kVectorWidth && hidden_size % (2 * kVectorWidth) == 0) {
#define LAUNCH_ORDERED(TOPK)          \
  launch_ordered_moe_gather<T, TOPK>( \
      output,                         \
      moe_output,                     \
      topk_weights,                   \
      unpermuted_row_to_permuted_row, \
      permuted_to_unpermuted_row,     \
      num_tokens,                     \
      hidden_size,                    \
      src_stride,                     \
      queue)
    switch (topk) {
      case 1:
        LAUNCH_ORDERED(1);
        return;
      case 2:
        LAUNCH_ORDERED(2);
        return;
      case 3:
        LAUNCH_ORDERED(3);
        return;
      case 4:
        LAUNCH_ORDERED(4);
        return;
      case 6:
        LAUNCH_ORDERED(6);
        return;
      case 7:
        LAUNCH_ORDERED(7);
        return;
      case 8:
        LAUNCH_ORDERED(8);
        return;
      case 10:
        LAUNCH_ORDERED(10);
        return;
      default:
        break;
    }
#undef LAUNCH_ORDERED
  }

  const TokenSwizzle swizzle = direct_gather_swizzle(
      queue, num_tokens, static_cast<size_t>(hidden_size) * sizeof(T));

#define LAUNCH(TOPK, VEC, BLOCK, LANES)                         \
  launch_direct_moe_gather<T, TOPK, VEC, BLOCK, LANES, SPARSE>( \
      output,                                                   \
      moe_output,                                               \
      topk_weights,                                             \
      unpermuted_row_to_permuted_row,                           \
      num_experts,                                              \
      num_tokens,                                               \
      hidden_size,                                              \
      src_stride,                                               \
      row_group_lanes,                                          \
      swizzle,                                                  \
      queue)

#define DISPATCH_TOPK(VEC, BLOCK, LANES)                    \
  switch (topk) {                                           \
    case 1:                                                 \
      LAUNCH(1, VEC, BLOCK, LANES);                         \
      break;                                                \
    case 2:                                                 \
      LAUNCH(2, VEC, BLOCK, LANES);                         \
      break;                                                \
    case 3:                                                 \
      LAUNCH(3, VEC, BLOCK, LANES);                         \
      break;                                                \
    case 4:                                                 \
      LAUNCH(4, VEC, BLOCK, LANES);                         \
      break;                                                \
    case 6:                                                 \
      LAUNCH(6, VEC, BLOCK, LANES);                         \
      break;                                                \
    case 7:                                                 \
      LAUNCH(7, VEC, BLOCK, LANES);                         \
      break;                                                \
    case 8:                                                 \
      LAUNCH(8, VEC, BLOCK, LANES);                         \
      break;                                                \
    case 10:                                                \
      LAUNCH(10, VEC, BLOCK, LANES);                        \
      break;                                                \
    case 12:                                                \
      LAUNCH(12, VEC, BLOCK, LANES);                        \
      break;                                                \
    case 16:                                                \
      LAUNCH(16, VEC, BLOCK, LANES);                        \
      break;                                                \
    default:                                                \
      TORCH_CHECK(false, "error: not support TOPK=", topk); \
  }

// A work-item covers BLOCK vectors, so 64B/32B/16B granularity maps onto the
// full 32-byte vector with BLOCK 2 or 1, and onto the half-width vector.
#define DISPATCH_GRAN(LANES)                     \
  switch (bytes_per_item) {                      \
    case 16:                                     \
      DISPATCH_TOPK(kVectorWidth / 2, 1, LANES); \
      break;                                     \
    case 32:                                     \
      DISPATCH_TOPK(kVectorWidth, 1, LANES);     \
      break;                                     \
    default:                                     \
      DISPATCH_TOPK(kVectorWidth, 2, LANES);     \
      break;                                     \
  }

#define DISPATCH_LANES()                                               \
  switch (lanes) {                                                     \
    case 64:                                                           \
      DISPATCH_GRAN(64);                                               \
      break;                                                           \
    case 128:                                                          \
      DISPATCH_GRAN(128);                                              \
      break;                                                           \
    case 256:                                                          \
      DISPATCH_GRAN(256);                                              \
      break;                                                           \
    case kRowGroupLanes:                                               \
      DISPATCH_GRAN(kRowGroupLanes);                                   \
      break;                                                           \
    default:                                                           \
      TORCH_CHECK(                                                     \
          false,                                                       \
          "moe_gather: lanes per row must be 0, 64, 128 or 256, got ", \
          lanes);                                                      \
  }

  if (vec_width == kVectorWidth) {
    if (sparse_routing) {
      constexpr bool SPARSE = true;
      DISPATCH_LANES();
    } else {
      constexpr bool SPARSE = false;
      DISPATCH_LANES();
    }
  } else {
    constexpr bool SPARSE = true;
    switch (vec_width) {
      case 8:
        DISPATCH_TOPK(8, 1, 256);
        break;
      case 4:
        DISPATCH_TOPK(4, 1, 256);
        break;
      case 2:
        DISPATCH_TOPK(2, 1, 256);
        break;
      default:
        DISPATCH_TOPK(1, 1, 256);
        break;
    }
  }

#undef DISPATCH_LANES
#undef DISPATCH_GRAN
#undef DISPATCH_TOPK
#undef LAUNCH
}

}  // namespace moe
}  // namespace vllm

void moe_gather(
    torch::Tensor& output,              // [num_tokens, hidden_size]
    const torch::Tensor& moe_output,    // [num_tokens * topk, hidden_size]
    const torch::Tensor& topk_weights,  // [num_tokens, topk]
    const torch::Tensor& unpermuted_row_to_permuted_row,  // [num_tokens * topk]
    const int64_t num_experts,
    const c10::optional<torch::Tensor>&
        permuted_to_unpermuted_row) {  // [num_tokens * topk] or none
  const int num_tokens = topk_weights.size(0);
  const int topk = topk_weights.size(1);
  const int hidden_size = output.size(1);

  TORCH_CHECK(
      topk_weights.scalar_type() == torch::kFloat32,
      "topk_weights must be float32");
  TORCH_CHECK(output.is_contiguous(), "output must be contiguous");

  const int64_t src_stride64 = moe_output.stride(-2);
  TORCH_CHECK(
      moe_output.stride(-1) == 1,
      "moe_output must be unit-stride along the hidden dimension");
  TORCH_CHECK(
      src_stride64 >= hidden_size,
      "moe_output row stride ",
      src_stride64,
      " is smaller than hidden_size ",
      hidden_size);
  TORCH_CHECK(
      src_stride64 <= std::numeric_limits<int>::max(),
      "moe_output row stride does not fit in int32");
  const int src_stride = static_cast<int>(src_stride64);
  const int* inverse_rows = nullptr;
  if (permuted_to_unpermuted_row.has_value()) {
    TORCH_CHECK(
        permuted_to_unpermuted_row->scalar_type() == torch::kInt32 &&
            permuted_to_unpermuted_row->is_contiguous() &&
            permuted_to_unpermuted_row->numel() >= num_tokens * topk &&
            permuted_to_unpermuted_row->device() == output.device(),
        "permuted_to_unpermuted_row must be a contiguous int32 tensor of at "
        "least num_tokens * topk elements on the output device");
    inverse_rows =
        reinterpret_cast<const int*>(permuted_to_unpermuted_row->data_ptr());
  }

  const at::DeviceGuard device_guard(output.device());
  auto& queue = vllm::xpu::vllmGetQueue();

#define LAUNCH_MOE_GATHER(T)                                             \
  vllm::moe::MoeGatherLauncher<T>(                                       \
      reinterpret_cast<T*>(output.data_ptr()),                           \
      reinterpret_cast<T*>(moe_output.data_ptr()),                       \
      reinterpret_cast<float*>(topk_weights.data_ptr()),                 \
      reinterpret_cast<int*>(unpermuted_row_to_permuted_row.data_ptr()), \
      inverse_rows,                                                      \
      num_experts,                                                       \
      num_tokens,                                                        \
      topk,                                                              \
      hidden_size,                                                       \
      src_stride,                                                        \
      queue);

  if (output.scalar_type() == torch::kFloat16) {
    using scalar_t = sycl::half;
    LAUNCH_MOE_GATHER(scalar_t);
  } else if (output.scalar_type() == torch::kBFloat16) {
    using scalar_t = sycl::ext::oneapi::bfloat16;
    LAUNCH_MOE_GATHER(scalar_t);
  } else if (output.scalar_type() == torch::kFloat32) {
    using scalar_t = float;
    LAUNCH_MOE_GATHER(scalar_t);
  } else {
    throw std::runtime_error("Unsupported data type in moe_gather");
  }
#undef LAUNCH_MOE_GATHER
}