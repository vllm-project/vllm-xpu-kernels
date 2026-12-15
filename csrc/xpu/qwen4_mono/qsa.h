// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>

#include "stages.h"

#include <sycl/ext/oneapi/sub_group_mask.hpp>

namespace vllm::xpu::qwen4_mono {

inline Bf16* cache_row(PagedCache cache, int page, int offset) {
  if (page < 0 || page >= cache.pages) return nullptr;
  return cache.data + int64_t(page) * cache.page_stride +
         int64_t(offset) * cache.token_stride;
}

inline Bf16* slot_row(PagedCache cache, int64_t slot) {
  if (slot < 0) return nullptr;
  return cache_row(cache, slot / cache.page_size, slot % cache.page_size);
}

inline Bf16* logical_row(PagedCache cache, Table table, int req, int pos) {
  const int idx = pos / cache.page_size;
  if (pos < 0 || idx >= table.columns || req < 0 || req >= table.requests)
    return nullptr;
  return cache_row(
      cache, table.ids[req * table.stride + idx], pos % cache.page_size);
}

struct RopePosition {
  int64_t time, height, width;
};

inline RopePosition position(Qsa q, int row) {
  const int64_t* p = q.positions + row * q.position_stride;
  return {*p, p[q.axis_stride], p[2 * q.axis_stride]};
}

inline float rope_value(Weights w, int64_t pos, int col) {
  const int64_t offset =
      sycl::clamp(pos, int64_t(0), int64_t(w.rope_length - 1)) * 64 + col;
  return w.rope_fp32 ? static_cast<const float*>(w.rope)[offset]
                     : float(static_cast<const Bf16*>(w.rope)[offset]);
}

// The main Q/K and indexer Q/K rotate the first 64 channels in NeoX order
// using the same MRoPE table.
template <int Dim, int RotStride>
inline void normalize_rotate(
    sycl::sub_group sg,
    const Bf16* input,
    const Bf16* weight,
    Bf16* output,
    float epsilon,
    Weights w,
    RopePosition pos) {
  const int lane = sg.get_local_linear_id();
  float sum = 0;
#pragma unroll
  for (int i = lane; i < Dim; i += Subgroup) {
    const float x = float(input[i]);
    sum += x * x;
  }
  const float norm = sycl::rsqrt(
      sycl::reduce_over_group(sg, sum, sycl::plus<float>()) / Dim + epsilon);
#pragma unroll
  for (int i = lane; i < Dim; i += Subgroup) {
    const float raw = float(input[i]) * norm * (1.f + float(weight[i]));
    float result = raw;
    if (i < 64 * RotStride && i % RotStride == 0) {
      const int d = i / RotStride % 32;
      const int other =
          (i < 32 * RotStride ? i + 32 * RotStride : i - 32 * RotStride);
      const int64_t p = d % 3 == 1 && d < 33   ? pos.height
                        : d % 3 == 2 && d < 30 ? pos.width
                                               : pos.time;
      const float c = rope_value(w, p, d), s = rope_value(w, p, d + 32);
      const float x = float(Bf16(raw));
      const float y = float(
          Bf16(float(input[other]) * norm * (1.f + float(weight[other]))));
      result = i < 32 * RotStride ? x * c - y * s : x * c + y * s;
    }
    output[i] = Bf16(result);
  }
}

inline void prepare_qsa(Item item, const Step& p) {
  constexpr int Tasks = Heads + 1 + IndexHeads + 1;
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const auto q = p.qsa;
  auto& w = *p.work;
  for (int task =
           sg.get_group_linear_id() * Groups + item.get_group_linear_id();
       task < q.active_rows * Tasks;
       task += Groups * Subgroups) {
    const int row = task / Tasks, head = task % Tasks;
    if (q.logical[row] < 0) continue;
    const auto pos = position(q, row);
    const Bf16* src = w.projection[row];
    if (head < Heads) {
      normalize_rotate<HeadDim, 1>(
          sg,
          src + 2 * head * HeadDim,
          p.weights.projection_norm[0],
          w.query[row] + head * HeadDim,
          p.epsilon,
          p.weights,
          pos);
    } else if (head == Heads) {
      auto* dst = slot_row(q.kv, q.kv_slots[row]);
      if (!dst) continue;
      normalize_rotate<HeadDim, 1>(
          sg,
          src + 2 * Heads * HeadDim,
          p.weights.projection_norm[1],
          dst,
          p.epsilon,
          p.weights,
          pos);
      for (int i = lane; i < HeadDim; i += Subgroup)
        dst[HeadDim + i] = src[(2 * Heads + 1) * HeadDim + i];
    } else if (head <= Heads + IndexHeads) {
      const int h = head - Heads - 1;
      if (!q.skip_topk)
        normalize_rotate<IndexDim, 1>(
            sg,
            src + MainQkv + h * IndexDim,
            p.weights.projection_norm[2],
            w.index_query[row] + h * IndexDim,
            p.epsilon,
            p.weights,
            pos);
    } else {
      auto* dst = slot_row(q.raw, q.raw_slots[row]);
      if (!dst) continue;
      for (int i = lane; i < IndexDim; i += Subgroup)
        dst[i] = src[MainQkv + IndexHeads * IndexDim + i];
      if (q.raw_has_rope && lane == 0) {
        auto* cached_pos = reinterpret_cast<int64_t*>(dst + IndexDim);
        cached_pos[0] = pos.time;
        cached_pos[1] = pos.height;
        cached_pos[2] = pos.width;
      }
    }
  }
}

inline void
compress_key(sycl::sub_group sg, Bf16* local, const Step& p, int row) {
  const int lane = sg.get_local_linear_id();
  const auto& q = p.qsa;
  const int end = q.logical[row], request = q.requests[row];
  auto* dst = slot_row(q.compressed, q.compressed_slots[row]);
  if (end < Compress - 1 || !dst || request < 0 ||
      request >= q.raw_pages.requests)
    return;
  const int page = q.raw_pages.ids[request * q.raw_pages.stride];
  const int first = end - (Compress - 1);
  auto* first_key = cache_row(q.raw, page, first % q.raw.page_size);
  if (!first_key || page == 0) return;
#pragma unroll
  for (int i = lane; i < IndexDim; i += Subgroup) {
    float total = 0;
#pragma unroll
    for (int j = 0; j < Compress; ++j)
      total += float(cache_row(q.raw, page, (first + j) % q.raw.page_size)[i]);
    local[i] = Bf16(total / Compress);
  }
  sycl::group_barrier(sg);
  RopePosition pos{first, first, first};
  if (q.raw_has_rope) {
    const auto* xyz = reinterpret_cast<const int64_t*>(first_key + IndexDim);
    pos = {xyz[0], xyz[1], xyz[2]};
  }
  normalize_rotate<IndexDim, 1>(
      sg, local, p.weights.projection_norm[3], dst, p.epsilon, p.weights, pos);
}

inline void compress_keys(Item item, float* slm, const Step& p) {
  const auto sg = item.get_sub_group();
  const int sub = sg.get_group_linear_id();
  auto* local = reinterpret_cast<Bf16*>(slm) + sub * IndexDim;
  for (int row = sub * Groups + item.get_group_linear_id();
       row < p.qsa.active_rows;
       row += Groups * Subgroups)
    compress_key(sg, local, p, row);
}

template <bool LongContext>
inline int visible(const Qsa& q, int row) {
#ifdef Q4_SPEC_LONG_ON
  // Spec runs short and long rows in one kernel: a long workspace is detected
  // at run time.
  const int limit =
      (LongContext || q.long_scores) ? q.score_stride * Compress : ShortContext;
#else
  const int limit = LongContext ? q.score_stride * Compress : ShortContext;
#endif
  return row < q.active_rows ? sycl::clamp(int(q.logical[row] + 1), 0, limit)
                             : 0;
}

template <bool LongContext>
inline float* score_row(const Step& p, int row) {
  if constexpr (LongContext)
    return p.qsa.long_scores + row * p.qsa.score_stride;
#ifdef Q4_SPEC_LONG_ON
  if (p.qsa.long_scores) return p.qsa.long_scores + row * p.qsa.score_stride;
#endif
  return p.work->scores[row];
}

// Fuse the new key's write only when the destination is the last logical
// key read by exactly one score tile. Repeated blocks use the stage barrier.
inline int compress_score_group(const Qsa& q, int keys) {
  const int last = keys - 1;
  const int req = q.requests[0];
  const auto* address =
      logical_row(q.compressed, q.compressed_pages, req, last);
  if (!address || address != slot_row(q.compressed, q.compressed_slots[0]))
    return -1;
  const int page = last / q.compressed.page_size;
  const auto* blocks = q.compressed_pages.ids + req * q.compressed_pages.stride;
  for (int i = 0; i < page; ++i)
    if (blocks[i] == blocks[page]) return -1;
  return (last / (Subgroup * Subgroups)) % Groups;
}

template <bool LongContext, bool Spread = false>
inline void score_keys(
    Item item,
    const Step& p,
    int skip_base = -1,
    const Bf16* iq = nullptr,
    uint32_t* hist = nullptr,
    int group = -1) {
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int g = group >= 0 ? group : int(item.get_group_linear_id());
  const int sub = Spread ? sg.get_group_linear_id() * Groups + g
                         : g * Subgroups + sg.get_group_linear_id();
  auto& w = *p.work;
  const auto q = p.qsa;
  // Interleave rows so a short-context or padding row does not consume a
  // whole work-group. A DPAS tile scores sixteen keys against four Q heads.
  const int row = sub % p.rows;
  const int total = visible<LongContext>(q, row) / Compress;
  if (total <= BlocksSelected) return;
  const int req = q.requests[row];
  auto* scores = score_row<LongContext>(p, row);
  for (int base = (sub / p.rows) * Subgroup; base < total;
       base += ((Groups * Subgroups - 1 - row) / p.rows + 1) * Subgroup) {
    if (base == skip_base) continue;
    const int col = base + lane;
    const auto* key =
        col < total ? logical_row(q.compressed, q.compressed_pages, req, col)
                    : nullptr;
    const auto* first =
        logical_row(q.compressed, q.compressed_pages, req, base);
    const bool block =
        first && base + Subgroup <= total &&
        base % q.compressed.page_size + Subgroup <= q.compressed.page_size &&
        reinterpret_cast<uintptr_t>(first) % 64 == 0 &&
        q.compressed.token_stride % 8 == 0;
    DpasAccumulator<IndexHeads> acc{};
    for (int d = 0; d < IndexDim; d += 16) {
      UInt4 a{};
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int k = d + 2 * (lane % 8);
        const int h = 2 * j + (lane / 8);
        const auto* x = (iq ? iq : w.index_query[row]) + h * IndexDim;
        a[j] = pair(x[k], x[k + 1]);
      }
      UInt8 b{};
      if (block) {
#ifdef __SYCL_DEVICE_ONLY__
        b = __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
            reinterpret_cast<intptr_t>(first),
            IndexDim * sizeof(Bf16) - 1,
            Subgroup - 1,
            q.compressed.token_stride * sizeof(Bf16) - 1,
            Int2{d / 2, 0});
#endif
      } else if (key) {
        const auto raw =
            *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(key + d);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          b[j] = raw[j];
      }
      mma<IndexHeads>(acc, a, b);
    }
    if (col < total) {
      float score = 0;
#pragma unroll
      for (int h = 0; h < IndexHeads; ++h)
        score += sycl::fmax(acc[h], 0.f);
      scores[col] = score;
      if (hist)
        sycl::atomic_ref<
            uint32_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::work_group,
            sycl::access::address_space::local_space>(
            hist[sycl::bit_cast<uint32_t>(score) >> 20])
            .fetch_add(1u);
    }
  }
}

using LocalCount = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::work_group,
    sycl::access::address_space::local_space>;

// Nonnegative FP32 scores have the same order as their unsigned bits.
// Refine the radix bucket containing the 512th score, then resolve ties by
// increasing logical key index. Each subgroup owns a contiguous range.
template <bool Streaming>
inline void select_radix(
    Item item, float* slm, const float* scores, int n, int32_t* selected) {
  constexpr int CachedItems = (IndexColumns + Threads - 1) / Threads;
  const int items = Streaming ? (n + Threads - 1) / Threads : CachedItems;
  const int lid = item.get_local_linear_id();
  const int lane = lid % Subgroup;
  const int first = lid / Subgroup * items * Subgroup + lane;
  const auto group = item.get_group();
  const auto sg = item.get_sub_group();
  const auto load = [=](int j) {
    const int i = first + j * Subgroup;
    return i < n ? sycl::bit_cast<uint32_t>(scores[i]) : 0u;
  };
  // The short path keeps its scores in registers. Reread the contiguous
  // ranges for long rows so the register footprint is independent of length.
  uint32_t cached[Streaming ? 1 : CachedItems];
  if constexpr (!Streaming) {
#pragma unroll
    for (int j = 0; j < CachedItems; ++j)
      cached[j] = load(j);
  }
  const auto read = [&](int j) {
    if constexpr (Streaming) return load(j);
    return cached[j];
  };
  auto* histograms = reinterpret_cast<uint32_t*>(slm);
  auto* chosen = histograms + Subgroups * 256;
  auto* local_histogram = histograms + (lid / Subgroup) * 256;
  uint32_t threshold = 0, mask = 0;
  int rank = BlocksSelected;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = lid; i < Subgroups * 256; i += Threads)
      histograms[i] = 0;
    item.barrier(sycl::access::fence_space::local_space);
#pragma unroll
    for (int j = 0; j < items; ++j) {
      const uint32_t score = read(j);
      if (first + j * Subgroup < n && (score & mask) == threshold)
        LocalCount(local_histogram[(score >> shift) & 255u]).fetch_add(1);
    }
    item.barrier(sycl::access::fence_space::local_space);
    const int bin = 255 - lid;
    int count = 0;
    if (bin >= 0) {
#pragma unroll 8
      for (int s = 0; s < Subgroups; ++s)
        count += histograms[256 * s + bin];
    }
    const int before =
        sycl::exclusive_scan_over_group(group, count, sycl::plus<int>());
    if (before < rank && before + count >= rank) {
      chosen[0] = bin;
      chosen[1] = before;
      chosen[2] = count;
    }
    item.barrier(sycl::access::fence_space::local_space);
    rank -= chosen[1];
    threshold |= chosen[0] << shift;
    mask |= 255u << shift;
    const bool done = rank == int(chosen[2]);
    item.barrier(sycl::access::fence_space::local_space);
    if (done) break;
  }
  // At most 511 scores can beat the threshold. Reserve enough low bits
  // for every candidate to tie, including 262,144 keys at 1M tokens.
  constexpr int TieBits = Streaming ? 19 : 16;
  constexpr uint32_t TieMask = (1u << TieBits) - 1;
  static_assert((Streaming ? MaxContext / Compress : IndexColumns) <= TieMask);
  static_assert(BlocksSelected <= (1u << (32 - TieBits)));
  uint32_t total = 0;
#pragma unroll
  for (int j = 0; j < items; ++j) {
    const bool valid = first + j * Subgroup < n;
    const uint32_t score = read(j) & mask;
    total += (uint32_t(valid && score > threshold) << TieBits) |
             uint32_t(valid && score == threshold);
  }
  total = sycl::reduce_over_group(sg, total, sycl::plus<uint32_t>());
  const uint32_t prefix = sycl::exclusive_scan_over_group(
      group, lane == 0 ? total : 0u, sycl::plus<uint32_t>());
  uint32_t seen = sycl::select_from_group(sg, prefix, 0);
  const uint32_t lower = (1u << lane) - 1u;
#pragma unroll
  for (int j = 0; j < items; ++j) {
    const int i = first + j * Subgroup;
    const uint32_t score = read(j) & mask;
    const bool equal = i < n && score == threshold;
    const bool better = i < n && score > threshold;
    uint32_t equal_mask, better_mask;
    sycl::ext::oneapi::group_ballot(sg, equal).extract_bits(equal_mask);
    sycl::ext::oneapi::group_ballot(sg, better).extract_bits(better_mask);
    const int ties = (seen & TieMask) + sycl::popcount(equal_mask & lower);
    if (better || (equal && ties < rank)) {
      const int offset = (seen >> TieBits) +
                         sycl::popcount(better_mask & lower) +
                         sycl::min(ties, rank);
#pragma unroll
      for (int k = 0; k < Compress; ++k)
        selected[offset * Compress + k] = i * Compress + k;
    }
    seen +=
        (sycl::popcount(better_mask) << TieBits) | sycl::popcount(equal_mask);
  }
}

template <bool LongContext>
inline void select_keys(Item item, float* slm, const Step& p) {
  const int row = item.get_group_linear_id();
  if (row >= p.rows) return;
  const auto q = p.qsa;
  const int lid = item.get_local_linear_id();
  const int length = visible<LongContext>(q, row), n = length / Compress;
  auto* selected = q.selection + row * q.selection_stride;
  const int kept = sycl::min(n, BlocksSelected);
  if (n <= BlocksSelected) {
    for (int i = lid; i < n * Compress; i += Threads)
      selected[i] = i;
  } else {
    const auto* scores = score_row<LongContext>(p, row);
    if (LongContext && n > IndexColumns)
      select_radix<true>(item, slm, scores, n, selected);
    else
      select_radix<false>(item, slm, scores, n, selected);
  }
  const int tail = length % Compress;
  if (lid < tail) selected[kept * Compress + lid] = n * Compress + lid;
  for (int i = kept * Compress + tail + lid; i < SelectionWidth - 1;
       i += Threads)
    selected[i] = -1;
  if (lid == 0) selected[SelectionWidth - 1] = kept * Compress + tail;
}

// A subgroup consumes 32 selected keys for all eight GQA heads. The K
// operand is already token-major. V is transposed a panel at a time into
// local memory, with one dword for each pair of selected tokens.
constexpr int ValuePanel = 32;
constexpr int ValuePitch = ValuePanel + 2;
constexpr int ValueWords = (Subgroup / 2) * ValuePitch;
static_assert(ValueWords * Subgroups <= SlmFloats);

inline UInt8 read_pairs(const Bf16* ptr) {
  UInt8 packed;
  __builtin_memcpy(&packed, ptr, sizeof(packed));
  return packed;
}

inline void
stage_values(sycl::sub_group sg, uint32_t* local, const Bf16* row, int dim) {
  const int lane = sg.get_local_linear_id();
  const int side = lane % 2;
  const int start = lane / 2 * ValuePitch;
#pragma unroll
  for (int i = 0; i < ValuePanel; i += 16) {
    const auto words = row ? read_pairs(row + HeadDim + dim + i) : UInt8{};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t other = sycl::permute_group_by_xor(sg, words[j], 1);
      const uint32_t pair = side == 0
                                ? (words[j] & 0xffffu) | (other << 16)
                                : (other >> 16) | (words[j] & 0xffff0000u);
      local[start + i + 2 * j + side] = pair;
    }
  }
}

template <bool Residual>
inline UInt4 softmax_operand(sycl::sub_group sg, Float8 probability) {
  const int lane = sg.get_local_linear_id();
  const int token = 2 * (lane % 8);
  const int shift = 16 * (lane / 8);
  UInt4 operand;
  const auto round = [](float x) {
    const Bf16 high(x);
    if constexpr (Residual) return Bf16(x - float(high));
    return high;
  };
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t data =
        pair(round(probability[2 * j]), round(probability[2 * j + 1]));
    const uint32_t left = sycl::select_from_group(sg, data, token);
    const uint32_t right = sycl::select_from_group(sg, data, token + 1);
    operand[j] = ((left >> shift) & 0xffffu) | ((right >> shift) << 16);
  }
  return operand;
}

inline void sparse_tiles(Item item, float* slm, const Step& p) {
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int sub = sg.get_group_linear_id();
  auto* const values = reinterpret_cast<uint32_t*>(slm) + sub * ValueWords;
  const auto& q = p.qsa;
  auto& w = *p.work;
  for (int task = sub * Groups + item.get_group_linear_id();
       task < p.rows * SparseTiles;
       task += Groups * Subgroups) {
    const int row = task / SparseTiles, tile = task % SparseTiles;
    const auto* selection = q.selection + row * q.selection_stride;
    const int count =
        row < q.active_rows && q.logical[row] >= 0
            ? sycl::clamp(selection[SelectionWidth - 1], 0, SelectionWidth - 1)
            : 0;
    const int begin = tile * SparseTileWidth;
    if (begin >= count) continue;
    const int req = q.requests[row];
    const int first = begin + lane;
    const auto read_key = [&](int i) -> const Bf16* {
      return i < count ? logical_row(q.kv, q.kv_pages, req, selection[i])
                       : nullptr;
    };
    const auto* k0 = read_key(first);
    const auto* k1 = read_key(first + Subgroup);
    Float8 d0{}, d1{};
    for (int k = 0; k < HeadDim; k += 16) {
      UInt4 a;
      const int dim = k + 2 * (lane % 8);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto* x = w.query[row] + (2 * j + lane / 8) * HeadDim + dim;
        a[j] = *reinterpret_cast<const uint32_t*>(x);
      }
      mma(d0, a, k0 ? read_pairs(k0 + k) : UInt8{});
      mma(d1, a, k1 ? read_pairs(k1 + k) : UInt8{});
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
      constexpr float Scale = 1.4426950408889634f / 16.f;
      const float s0 = k0 ? d0[h] * Scale : -1.e30f;
      const float s1 = k1 ? d1[h] * Scale : -1.e30f;
      const float m = sycl::reduce_over_group(
          sg, sycl::fmax(s0, s1), sycl::maximum<float>());
      d0[h] = k0 ? sycl::native::exp2(s0 - m) : 0.f;
      d1[h] = k1 ? sycl::native::exp2(s1 - m) : 0.f;
      const float denom =
          sycl::reduce_over_group(sg, d0[h] + d1[h], sycl::plus<float>());
      if (lane == 0) {
        w.partial[row][h][tile][HeadDim] = m;
        w.partial[row][h][tile][HeadDim + 1] = denom;
      }
    }
    const auto a0 = softmax_operand<false>(sg, d0);
    const auto a1 = softmax_operand<false>(sg, d1);
    // Retain the low bits of the FP32 probability while sharing the same V
    // load. This preserves the ordinary sparse attention's output rounding.
    const auto lo0 = softmax_operand<true>(sg, d0);
    const auto lo1 = softmax_operand<true>(sg, d1);
    for (int dim = 0; dim < HeadDim; dim += ValuePanel) {
      Float8 out0{}, out1{};
      const auto accumulate = [&](const Bf16* k, UInt4 a, UInt4 lo) {
        stage_values(sg, values, k, dim);
        sycl::group_barrier(sg);
        UInt8 v0, v1;
#pragma unroll
        for (int j = 0; j < Subgroup / 2; ++j) {
          v0[j] = values[j * ValuePitch + lane];
          v1[j] = values[j * ValuePitch + Subgroup + lane];
        }
        sycl::group_barrier(sg);
        mma(out0, a, v0);
        mma(out1, a, v1);
        mma(out0, lo, v0);
        mma(out1, lo, v1);
      };
      accumulate(k0, a0, lo0);
      if (begin + Subgroup < count) accumulate(k1, a1, lo1);
#pragma unroll
      for (int h = 0; h < Heads; ++h) {
        auto* out = w.partial[row][h][tile] + dim + lane;
        out[0] = out0[h];
        out[Subgroup] = out1[h];
      }
    }
  }
}

// Keep the 32-key softmax partitions. Once their weights are available,
// different sub-groups operate on independent columns of V.
inline void prefetch_l1_row(const Bf16* row, int bytes) {
  if (!row) return;
  const auto global = sycl::address_space_cast<
      sycl::access::address_space::global_space,
      sycl::access::decorated::yes>(row);
  sx::prefetch(global, bytes, sx::properties{sx::prefetch_hint_L1});
}

template <typename SelectionPtr = const int32_t*>
inline void sparse_tiles_m1(
    Item item,
    float* slm,
    const Step& p,
    SelectionPtr selection_override = nullptr,
    int count_override = -1) {
  constexpr int PanelWorkers = 4;
  constexpr int Tiles = (SparseTiles + Groups - 1) / Groups;
  constexpr int ValueFloats = Tiles * PanelWorkers * ValueWords;
  constexpr int ProbabilityFloats = Tiles * Subgroup * 4 * 4;
  static_assert(Tiles * PanelWorkers <= Subgroups);
  static_assert(ValueFloats + ProbabilityFloats <= SlmFloats);
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int sub = sg.get_group_linear_id();
  const int gid = item.get_group_linear_id();
  const auto& q = p.qsa;
  auto& w = *p.work;
  constexpr bool Local = !std::is_same_v<SelectionPtr, const int32_t*>;
  const auto selection = [&] {
    if constexpr (Local)
      return selection_override;
    else
      return selection_override ? selection_override
                                : static_cast<const int32_t*>(q.selection);
  }();
  const int count =
      count_override >= 0 ? count_override
      : q.active_rows > 0 && q.logical[0] >= 0
          ? sycl::clamp(selection[SelectionWidth - 1], 0, SelectionWidth - 1)
          : 0;
  const int req = count ? q.requests[0] : 0;
  auto* probability = reinterpret_cast<UInt4*>(slm + ValueFloats);
  const auto read_key = [&](int i) -> const Bf16* {
    return i < count ? logical_row(q.kv, q.kv_pages, req, selection[i])
                     : nullptr;
  };
  const auto keys = [&](int begin) {
    return std::array{
        read_key(begin + lane), read_key(begin + lane + Subgroup)};
  };
  const int score_tile = sub * Groups + gid;
  if (score_tile * SparseTileWidth < count) {
    const int tile = score_tile;
    const auto [k0, k1] = keys(tile * SparseTileWidth);
    // V shares the selected row: start its fetch with K's.
    prefetch_l1_row(k0 ? k0 + HeadDim : nullptr, HeadDim * sizeof(Bf16));
    prefetch_l1_row(k1 ? k1 + HeadDim : nullptr, HeadDim * sizeof(Bf16));
    Float8 d0{}, d1{};
    for (int k = 0; k < HeadDim; k += 16) {
      UInt4 a;
      const int dim = k + 2 * (lane % 8);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto* x = w.query[0] + (2 * j + lane / 8) * HeadDim + dim;
        a[j] = *reinterpret_cast<const uint32_t*>(x);
      }
      mma(d0, a, k0 ? read_pairs(k0 + k) : UInt8{});
      mma(d1, a, k1 ? read_pairs(k1 + k) : UInt8{});
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
      constexpr float Scale = 1.4426950408889634f / 16.f;
      const float s0 = k0 ? d0[h] * Scale : -1.e30f;
      const float s1 = k1 ? d1[h] * Scale : -1.e30f;
      const float m = sycl::reduce_over_group(
          sg, sycl::fmax(s0, s1), sycl::maximum<float>());
      d0[h] = k0 ? sycl::native::exp2(s0 - m) : 0.f;
      d1[h] = k1 ? sycl::native::exp2(s1 - m) : 0.f;
      const float denom =
          sycl::reduce_over_group(sg, d0[h] + d1[h], sycl::plus<float>());
      if (lane == 0) {
        w.partial[0][h][tile][HeadDim] = m;
        w.partial[0][h][tile][HeadDim + 1] = denom;
      }
    }
    const auto a0 = softmax_operand<false>(sg, d0);
    const auto a1 = softmax_operand<false>(sg, d1);
    // Retain the low bits of the FP32 probability while sharing the same V
    // load. This preserves the ordinary sparse attention's output rounding.
    const auto lo0 = softmax_operand<true>(sg, d0);
    const auto lo1 = softmax_operand<true>(sg, d1);
    auto* out = probability + (sub * Subgroup + lane) * 4;
    out[0] = a0;
    out[1] = a1;
    out[2] = lo0;
    out[3] = lo1;
  }
  item.barrier(sycl::access::fence_space::local_space);
  const int slot = sub / PanelWorkers;
  const int tile = slot * Groups + gid;
  const int begin = tile * SparseTileWidth;
  if (begin < count) {
    const auto [k0, k1] = keys(begin);
    const auto* a = probability + (slot * Subgroup + lane) * 4;
    const UInt4 a0 = a[0], a1 = a[1], lo0 = a[2], lo1 = a[3];
    auto* const values = reinterpret_cast<uint32_t*>(slm) + sub * ValueWords;
    for (int dim = (sub % PanelWorkers) * ValuePanel; dim < HeadDim;
         dim += PanelWorkers * ValuePanel) {
      Float8 out0{}, out1{};
      const auto accumulate = [&](const Bf16* k, UInt4 a, UInt4 lo) {
        stage_values(sg, values, k, dim);
        sycl::group_barrier(sg);
        UInt8 v0, v1;
#pragma unroll
        for (int j = 0; j < Subgroup / 2; ++j) {
          v0[j] = values[j * ValuePitch + lane];
          v1[j] = values[j * ValuePitch + Subgroup + lane];
        }
        sycl::group_barrier(sg);
        mma(out0, a, v0);
        mma(out1, a, v1);
        mma(out0, lo, v0);
        mma(out1, lo, v1);
      };
      accumulate(k0, a0, lo0);
      if (begin + Subgroup < count) accumulate(k1, a1, lo1);
#pragma unroll
      for (int h = 0; h < Heads; ++h) {
        auto* out = w.partial[0][h][tile] + dim + lane;
        out[0] = out0[h];
        out[Subgroup] = out1[h];
      }
    }
  }
}

inline void sparse_merge(Item item, float* slm, const Step& p) {
  auto& w = *p.work;
  const auto sg = item.get_sub_group();
  const int lid = item.get_local_linear_id();
  const int lane = sg.get_local_linear_id();
  constexpr int HeadsPerGroup = Threads / HeadDim;
  const int col = lid % HeadDim;
  auto* factors = slm + (lid / HeadDim) * (SparseTiles + 1);
  constexpr int Tile = SparseTileWidth;
  for (int base = item.get_group_linear_id() * HeadsPerGroup;
       base < p.rows * Heads;
       base += Groups * HeadsPerGroup) {
    const int i = base + lid / HeadDim;
    const int row = i / Heads, head = i % Heads;
    const auto& q = p.qsa;
    const int count =
        row < q.active_rows && q.logical[row] >= 0
            ? sycl::clamp(
                  q.selection[row * q.selection_stride + SelectionWidth - 1],
                  0,
                  SelectionWidth - 1)
            : 0;
    const int tiles = (count + Tile - 1) / Tile;
    const auto* partial = w.partial[row][head];
    if (col < Subgroup) {
      float local_max = -1.e30f;
      for (int t = lane; t < tiles; t += Subgroup)
        local_max = sycl::fmax(local_max, partial[t][HeadDim]);
      const float maximum =
          sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
      float local_denom = 0;
      for (int t = lane; t < tiles; t += Subgroup) {
        const float factor = sycl::native::exp2(partial[t][HeadDim] - maximum);
        factors[t] = factor;
        local_denom += factor * partial[t][HeadDim + 1];
      }
      const float denom =
          sycl::reduce_over_group(sg, local_denom, sycl::plus<float>());
      if (lane == 0) factors[SparseTiles] = denom;
    }
    item.barrier(sycl::access::fence_space::local_space);
    float sum = 0;
#pragma unroll 4
    for (int t = 0; t < tiles; ++t)
      sum += factors[t] * partial[t][col];
    const float denom = factors[SparseTiles];
    const float attn = denom > 0 ? float(Bf16(sum / denom)) : 0.f;
    const float gate = float(w.projection[row][(2 * head + 1) * HeadDim + col]);
    w.mixer[row][head * HeadDim + col] = Bf16(attn * sigmoid(gate));
    item.barrier(sycl::access::fence_space::local_space);
  }
}

}  // namespace vllm::xpu::qwen4_mono
#include "qsa_m1.h"
#include "sparse_wg_m1.h"
#ifdef Q4_SPEC_LONG_ON
  #include "select_dist.h"
#endif
namespace vllm::xpu::qwen4_mono {

// ---------------------------------------------------------------------------
// co-run split: P (hc0 + projection + prepare) || I (indexer + top-k) -> K3.
// ---------------------------------------------------------------------------
// P part after hc0: projection, grid sync, publish, prepare tasks.
inline bool qsa_co_front(Grid& grid, float* slm, const UInt8* front_prefix) {
  const auto& p = grid.step;
  const auto item = grid.item;
  const int sub = item.get_sub_group().get_group_linear_id();
  const int gid = item.get_group_linear_id();
  auto& w = *p.work;
  const auto input = [&](int row) { return w.mixed[row]; };
  const auto output = [&](int row, int n, float x) {
    w.projection[row][n] = Bf16(x);
  };
  // Pass 1: the 640 index columns (I's only input), 40 tiles over all groups.
  {
    constexpr int IndexCols = QkvIndex - MainQkv;
    static_assert(IndexCols == 40 * Subgroup);
    // 64-column aligned chunks: a [K, N] weight row segment is one full cache
    // line. all 32 groups: 32/16-column chunks (pair with a wide Split)
    const int first = gid < 8 ? 32 * gid : 256 + Subgroup * (gid - 8);
    const int cols = gid < 8 ? 32 : Subgroup;
    project_rows<1, Hidden, 16, true, false, true, 2>(
        item,
        slm,
        p.weights.projection,
        MainQkv + first,
        cols,
        1,
        input,
        output);
  }
  publish_hc_m1(item, p.control->co_proj_done);
  // Pass 2: the main q/gate/k/v columns.
  {
    constexpr int MainCols = MainQkv / Groups;
    static_assert(MainCols % Subgroup == 0);
    // 128 columns (8 tiles x Split 4 = all 32 sub-groups, one pass), then one
    // 16-column tile of the k/v tail per group with Split 32 (one round).
    constexpr int ACols = (MainQkv - 2 * HeadDim) / Groups;
    static_assert(ACols == 8 * Subgroup);
    project_rows<1, Hidden, 4, true, false, true, 2>(
        item, slm, p.weights.projection, gid * ACols, ACols, 1, input, output);
    project_rows<1, Hidden, 32, true, false, true, 2>(
        item,
        slm,
        p.weights.projection,
        ACols * Groups + gid * Subgroup,
        Subgroup,
        1,
        input,
        output);
  }
  publish_hc_m1(item, p.control->co_main_done);
  return true;
}

// I: wait for the projection, then index query, scores, compress, top-k.
// normalize_rotate<IndexDim, 1> split in two: everything that does not depend
// on the projection (norm weight, MRoPE values) is loaded while I waits for P;
// apply() then only needs the 8 input values per lane. Element i = lane + 16k
// and its rope partner i +- 32 (k ^ 2) live in the same lane, so the math is
// the original one, in the same order.
template <int Dim = IndexDim>
struct NrPreT {
  float wt[Dim / Subgroup];
  float c[4], s[4];
};
using NrPre = NrPreT<IndexDim>;
template <int Dim>
inline void nr_load(
    sycl::sub_group sg,
    const Bf16* weight,
    const Weights& w,
    RopePosition pos,
    NrPreT<Dim>& pre) {
  static_assert(Dim / Subgroup >= 8);
  const int lane = sg.get_local_linear_id();
#pragma unroll
  for (int k = 0; k < Dim / Subgroup; ++k)
    pre.wt[k] = float(weight[lane + k * Subgroup]);
  // Offsets first, then one uniform branch on the table dtype so the 8 loads
  // issue together.
  int64_t off[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int d = (lane + k * Subgroup) % 32;
    const int64_t p = d % 3 == 1 && d < 33   ? pos.height
                      : d % 3 == 2 && d < 30 ? pos.width
                                             : pos.time;
    off[k] = sycl::clamp(p, int64_t(0), int64_t(w.rope_length - 1)) * 64 + d;
  }
  if (w.rope_fp32) {
    const auto* t = static_cast<const float*>(w.rope);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      pre.c[k] = t[off[k]];
      pre.s[k] = t[off[k] + 32];
    }
  } else {
    const auto* t = static_cast<const Bf16*>(w.rope);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      pre.c[k] = float(t[off[k]]);
      pre.s[k] = float(t[off[k] + 32]);
    }
  }
}
template <int Dim>
inline void nr_apply(
    sycl::sub_group sg,
    const float (&x)[Dim / Subgroup],
    const NrPreT<Dim>& pre,
    Bf16* output,
    float epsilon) {
  constexpr int N = Dim / Subgroup;
  const int lane = sg.get_local_linear_id();
  float sum = 0;
#pragma unroll
  for (int k = 0; k < N; ++k)
    sum += x[k] * x[k];
  const float norm = sycl::rsqrt(
      sycl::reduce_over_group(sg, sum, sycl::plus<float>()) / Dim + epsilon);
  float raw[N];
#pragma unroll
  for (int k = 0; k < N; ++k)
    raw[k] = x[k] * norm * (1.f + pre.wt[k]);
#pragma unroll
  for (int k = 0; k < N; ++k) {
    float result = raw[k];
    if (k < 4) {
      const float a = float(Bf16(raw[k])), b = float(Bf16(raw[k ^ 2]));
      result =
          k < 2 ? a * pre.c[k] - b * pre.s[k] : a * pre.c[k] + b * pre.s[k];
    }
    output[lane + k * Subgroup] = Bf16(result);
  }
}

inline bool qsa_co_index(
    Grid& grid,
    float* slm,
    uint32_t epoch,
    uint32_t* proj_done,
    int gid,
    uint32_t* ghist_base = nullptr,
    uint32_t* dist_scratch = nullptr,
    uint32_t dist_tag = 0) {
  const auto& p = grid.step;
  const auto item = grid.item;
  auto& w = *p.work;
  const auto sg = item.get_sub_group();
  const int sub = sg.get_group_linear_id();
  const int lid = item.get_local_linear_id();
  const auto& q = p.qsa;
  const uint32_t parity = (epoch / Groups) & 1u;
  uint32_t* ghist = ghist_base + parity * 4096;
  if (gid < 8)
    ghist_base[(parity ^ 1u) * 4096 + gid * Threads + lid] =
        0;  // next launch's buffer
  auto* lhist = reinterpret_cast<uint32_t*>(slm + M1HistOffset);
  for (int i = lid; i < 4096; i += Threads)
    lhist[i] = 0;
  const int keys = visible<false>(q, 0) / Compress;
  const bool score = keys > BlocksSelected;
  const bool write_key =
      slot_row(q.compressed, q.compressed_slots[0]) != nullptr;
  const int tiles = score ? (keys + ScoreTileKeys - 1) / ScoreTileKeys : 0;
  int owner = -1;
  bool early_key = false;
  if (write_key && score) {
    if (compress_score_group(q, keys) >= 0)
      owner = ((keys - 1) / ScoreTileKeys) % Groups;
    else
      early_key = true;
  }
  // Preloads that do not depend on the projection.
  NrPre pre{};
  float partial[8] = {};
  Bf16* key_dst = nullptr;
  bool pre_iq = false, pre_key = false;
  if (score && sub < IndexHeads) {
    nr_load(sg, p.weights.projection_norm[2], p.weights, position(q, 0), pre);
    pre_iq = true;
  }
  if (owner == gid && sub == Subgroups - 1) {
    const int end = q.logical[0], request = q.requests[0];
    key_dst = slot_row(q.compressed, q.compressed_slots[0]);
    if (end >= Compress - 1 && key_dst && request >= 0 &&
        request < q.raw_pages.requests) {
      const int page = q.raw_pages.ids[request * q.raw_pages.stride];
      const int first = end - (Compress - 1);
      const Bf16* first_key = cache_row(q.raw, page, first % q.raw.page_size);
      if (first_key && page != 0) {
        const int lane = sg.get_local_linear_id();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          float t = 0;
#pragma unroll
          for (int j = 0; j < Compress - 1; ++j)
            t += float(cache_row(
                q.raw,
                page,
                (first + j) % q.raw.page_size)[lane + k * Subgroup]);
          partial[k] = t;
        }
        RopePosition pos{first, first, first};
        if (q.raw_has_rope) {
          const auto* xyz =
              reinterpret_cast<const int64_t*>(first_key + IndexDim);
          pos = {xyz[0], xyz[1], xyz[2]};
        }
        nr_load(sg, p.weights.projection_norm[3], p.weights, pos, pre);
        pre_key = true;
      }
    }
  }
  {
    // Idle until proj publishes: pull this sub-group's score tile (16 keys)
    // into L2 so the score loads do not queue behind P's weight stream.
    const int lane = sg.get_local_linear_id();
    const int total = visible<false>(q, 0) / Compress;
    const int req = q.requests[0];
    for (int base = (sub * Groups + gid) * Subgroup; base < total;
         base += Groups * Subgroups * Subgroup) {
      const auto* row =
          logical_row(q.compressed, q.compressed_pages, req, base + lane);
      if (row && base + lane < total)
#pragma unroll
        for (int l = 0; l < int(IndexDim * sizeof(Bf16)) / 64; ++l)
          sx::prefetch(
              reinterpret_cast<const char*>(row) + l * 64,
              64,
              sx::properties{sx::prefetch_hint_L2});
    }
  }
  {
    bool ready = false;
    if (item.get_group().leader()) {
      WaitClock clock{sx::clock<sx::clock_scope::sub_group>()};
      uint32_t polls = 0;
      while (true) {
        if (int32_t(poll_uncached(proj_done) - epoch) >= 0) {
          sycl::atomic_fence(
              sycl::memory_order::acquire, sycl::memory_scope::device);
          ready = true;
          break;
        }
        if ((++polls & 255u) == 0 &&
            (failed(p) ||
             clock.expired(sx::clock<sx::clock_scope::sub_group>()))) {
          record_failure(p, 0x170);
          break;
        }
      }
    }
    item.barrier(sycl::access::fence_space::global_and_local);
    if (!sycl::group_broadcast(item.get_group(), ready)) return false;
  }
  auto* iq = reinterpret_cast<Bf16*>(slm + M1IndexQueryOffset);
  static_assert(Groups * (Subgroups - 1) * ScoreTileKeys >= IndexColumns);
  const bool early_owner = owner >= 0;
  if (early_owner && owner == gid && sub == Subgroups - 1) {
    if (pre_key) {
      const Bf16* current = w.projection[0] + MainQkv + IndexHeads * IndexDim;
      const int lane = sg.get_local_linear_id();
      float x[8];
#pragma unroll
      for (int k = 0; k < 8; ++k)
        x[k] = float(Bf16(
            (partial[k] + float(current[lane + k * Subgroup])) / Compress));
      nr_apply(sg, x, pre, key_dst, p.epsilon);
    }
  }
  if (early_owner)
    owner = -1;  // key is written before the barrier below: score all tiles
                 // normally
  if (score) {
    if (pre_iq) {
      const Bf16* in = w.projection[0] + MainQkv + sub * IndexDim;
      const int lane = sg.get_local_linear_id();
      float x[8];
#pragma unroll
      for (int k = 0; k < 8; ++k)
        x[k] = float(in[lane + k * Subgroup]);
      nr_apply(sg, x, pre, iq + sub * IndexDim, p.epsilon);
    }
    item.barrier(sycl::access::fence_space::global_and_local);
    if (gid == 0) w.index_query[0][lid] = iq[lid];
  }
  if (early_key) {
    if (gid == 0 && sub == 0)
      compress_key_m1(sg, reinterpret_cast<Bf16*>(slm + M1SelectionOffset), p);
    if (!grid.sync()) return false;
  }
  int deferred = -1;
  score_keys<false, true>(
      item, p, owner >= 0 ? (tiles - 1) * ScoreTileKeys : -1, iq, lhist, gid);
  if (owner >= 0 && sub * Groups + gid == tiles - 1) deferred = tiles - 1;
  if (owner == gid) {
    if (sub == Subgroups - 1)
      compress_key_m1(sg, reinterpret_cast<Bf16*>(slm + M1SelectionOffset), p);
    item.barrier(sycl::access::fence_space::global_and_local);
    if (deferred >= 0)
      score_tile_m1(sg, p, iq, keys, deferred * ScoreTileKeys, lhist);
  } else if (write_key && !score && gid == 0 && sub == Subgroups - 1) {
    compress_key_m1(sg, reinterpret_cast<Bf16*>(slm + M1SelectionOffset), p);
  }
  if (score) {
    item.barrier(sycl::access::fence_space::local_space);
    for (int i = lid; i < 4096; i += Threads) {
      const uint32_t c = lhist[i];
      if (c) Arrival(ghist[i]).fetch_add(c);
    }
  }
  if (!grid.sync()) return false;
#ifdef Q4_SPEC_LONG_ON
  if (q.long_scores) {
    // Each I WG owns a slice; pass 0 = ghist; tagged per-WG rows instead of
    // grid syncs.
    const uint32_t tag = dist_tag;
    if (!select_keys_distributed(
            grid,
            slm,
            score_row<false>(p, 0),
            visible<false>(q, 0),
            ghist,
            dist_scratch,
            tag,
            q.selection))
      return false;
    item.barrier(sycl::access::fence_space::global_and_local);
    return true;
  }
#endif
  auto* sel = reinterpret_cast<int32_t*>(slm + M1SelectionOffset);
  select_keys_m1(item, slm, p, sel, ghist);
  if (gid == 0)
    for (int i = lid; i < SelectionWidth; i += Threads)
      q.selection[i] = sel[i];
  return true;
}

// Spec I role, after the selection: run the QSA prepare (q heads, kv row, raw
// index key) once P's main projection is published. Norm weights, MRoPE values
// and destinations are loaded while P is still streaming; after the wait only
// the projection values are read.
struct CoPrep {
  NrPreT<HeadDim> pre{};
  Bf16* dst = nullptr;
  RopePosition pos{};
  bool mine = false;
};
// Preloads for the I-side prepare; independent of P's output, so they can be
// issued while I idles through hc0.
inline CoPrep qsa_co_prepare_load(Item item, const Step& p, int gid) {
  CoPrep c;
  const auto sg = item.get_sub_group();
  const int sub = sg.get_group_linear_id();
  const auto q = p.qsa;
  auto& w = *p.work;
  const int task = gid;
  c.mine = sub == 0 && task < Heads + 2 && q.logical[0] >= 0;
  if (c.mine) {
    c.pos = position(q, 0);
    if (task < Heads) {
      c.dst = w.query[0] + task * HeadDim;
      nr_load(sg, p.weights.projection_norm[0], p.weights, c.pos, c.pre);
    } else if (task == Heads) {
      c.dst = slot_row(q.kv, q.kv_slots[0]);
      nr_load(sg, p.weights.projection_norm[1], p.weights, c.pos, c.pre);
    } else {
      c.dst = slot_row(q.raw, q.raw_slots[0]);
    }
  }
  return c;
}

inline bool qsa_co_prepare(
    Item item,
    const Step& p,
    uint32_t epoch,
    uint32_t* main_done,
    int gid,
    const CoPrep& c) {
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const auto q = p.qsa;
  auto& w = *p.work;
  const int task = gid;
  const bool mine = c.mine;
  Bf16* dst = c.dst;
  const RopePosition pos = c.pos;
  const auto& pre = c.pre;
  // Groups without a prepare task: pull K3's first weights into L2 across the
  // boundary.
  if (gid >= Heads + 2) {
    const int worker =
        (gid - (Heads + 2)) * Threads + int(item.get_local_linear_id());
    const int workers = (Groups - Heads - 2) * Threads;
    prefetch_l2(
        p.weights.out.data,
        size_t(Hidden) * p.weights.out.k_stride * 3 / 4,
        worker,
        workers);
    return true;  // no prepare task: exit without waiting (no fence on the
                  // prefetches)
  }
  bool ready = false;
  if (item.get_group().leader()) {
    WaitClock clock{sx::clock<sx::clock_scope::sub_group>()};
    uint32_t polls = 0;
    while (true) {
      if (int32_t(poll_uncached(main_done) - epoch) >= 0) {
        sycl::atomic_fence(
            sycl::memory_order::acquire, sycl::memory_scope::device);
        ready = true;
        break;
      }
      if ((++polls & 255u) == 0 &&
          (failed(p) ||
           clock.expired(sx::clock<sx::clock_scope::sub_group>()))) {
        record_failure(p, 0x171);
        break;
      }
    }
  }
  item.barrier(sycl::access::fence_space::global_and_local);
  if (!sycl::group_broadcast(item.get_group(), ready)) return false;
  if (!mine || !dst) return true;
  const Bf16* src = w.projection[0];
  if (task <= Heads) {
    const Bf16* in =
        task < Heads ? src + 2 * task * HeadDim : src + 2 * Heads * HeadDim;
    float x[HeadDim / Subgroup];
#pragma unroll
    for (int k = 0; k < HeadDim / Subgroup; ++k)
      x[k] = float(in[lane + k * Subgroup]);
    if (task == Heads)
      for (int i = lane; i < HeadDim; i += Subgroup)
        dst[HeadDim + i] = src[(2 * Heads + 1) * HeadDim + i];
    nr_apply(sg, x, pre, dst, p.epsilon);
  } else {
    for (int i = lane; i < IndexDim; i += Subgroup)
      dst[i] = src[MainQkv + IndexHeads * IndexDim + i];
    if (q.raw_has_rope && lane == 0) {
      auto* cached_pos = reinterpret_cast<int64_t*>(dst + IndexDim);
      cached_pos[0] = pos.time;
      cached_pos[1] = pos.height;
      cached_pos[2] = pos.width;
    }
  }
  return true;
}

// K3 head: sparse tiles from the global selection, merge, then the out preload.
inline bool qsa_co_tiles(Grid& grid, float* slm, UInt8* out_prefix) {
  const auto& p = grid.step;
  const auto item = grid.item;
  const int lid = item.get_local_linear_id();
  auto* sel = reinterpret_cast<int32_t*>(slm + M1SelectionOffset);
  for (int i = lid; i < SelectionWidth; i += Threads)
    sel[i] = p.qsa.selection[i];
  sparse_stage_wg_m1(
      item, grid.extra, p);  // page table + Q -> SLM, same load round
  item.barrier(sycl::access::fence_space::local_space);
  const int count = sycl::clamp(sel[SelectionWidth - 1], 0, SelectionWidth - 1);
  const auto sel_local = sycl::address_space_cast<
      sycl::access::address_space::local_space,
      sycl::access::decorated::no>(static_cast<const int32_t*>(sel));
  sparse_tiles_wg_m1(item, slm, grid.extra, p, sel_local, count);
  if (!grid.sync()) return false;
  sparse_merge_wg_m1(item, slm, grid.extra, p, count);
  return grid.sync([&] {
    preload_dense_m1<Hidden, OutSplit>(item, p.weights.out, out_prefix);
  });
}

template <bool SingleRow, bool LongContext = false>
inline bool
qsa(Grid& grid, float* slm, const UInt8* front_prefix, UInt8* out_prefix) {
  const auto& p = grid.step;
  const auto item = grid.item;
  auto& w = *p.work;
  if constexpr (SingleRow) {
    project_front_m1<QkvIndex>(item, slm, p, front_prefix);
  } else {
    dense<Hidden, QkvIndex, 2, true>(
        item,
        slm,
        p.weights.projection,
        &w.mixed[0][0],
        &w.projection[0][0],
        p.rows,
        Hidden,
        GdnProjection);
  }
  if (!grid.sync()) return false;
  prepare_qsa(item, p);
  if (!grid.sync()) return false;
  bool score = !p.qsa.skip_topk;
  if constexpr (SingleRow) {
    const int keys = visible<LongContext>(p.qsa, 0) / Compress;
    score &= keys > BlocksSelected;
    const bool write_key =
        p.qsa.active_rows &&
        slot_row(p.qsa.compressed, p.qsa.compressed_slots[0]);
    if (write_key) {
      const int owner = score && (!LongContext || keys <= IndexColumns)
                            ? compress_score_group(p.qsa, keys)
                            : -1;
      if (owner < 0) {
        compress_keys(item, slm, p);
        if (!grid.sync()) return false;
      } else if (item.get_group_linear_id() == owner) {
        const auto sg = item.get_sub_group();
        if (sg.get_group_linear_id() == 0)
          compress_key(sg, reinterpret_cast<Bf16*>(slm), p, 0);
        item.barrier(sycl::access::fence_space::global_and_local);
      }
    }
  } else {
    compress_keys(item, slm, p);
    if (!grid.sync()) return false;
  }
  if (score) {
    score_keys<LongContext>(item, p);
    if (!grid.sync()) return false;
  }
  if (!p.qsa.skip_topk) {
    select_keys<LongContext>(item, slm, p);
    if (!grid.sync()) return false;
  }
  if constexpr (SingleRow)
    sparse_tiles_m1(item, slm, p);
  else
    sparse_tiles(item, slm, p);
  if (!grid.sync()) return false;
  sparse_merge(item, slm, p);
  if constexpr (SingleRow)
    return grid.sync([&] {
      preload_dense_m1<Hidden, OutSplit>(item, p.weights.out, out_prefix);
    });
  return grid.sync();
}

}  // namespace vllm::xpu::qwen4_mono
