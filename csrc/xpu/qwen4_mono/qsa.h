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
  const int limit = LongContext ? q.score_stride * Compress : ShortContext;
  return row < q.active_rows ? sycl::clamp(int(q.logical[row] + 1), 0, limit)
                             : 0;
}

template <bool LongContext>
inline float* score_row(const Step& p, int row) {
  if constexpr (LongContext)
    return p.qsa.long_scores + row * p.qsa.score_stride;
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

template <bool LongContext>
inline void score_keys(Item item, const Step& p) {
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int sub =
      item.get_group_linear_id() * Subgroups + sg.get_group_linear_id();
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
        const auto* x = w.index_query[row] + h * IndexDim;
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
inline void sparse_tiles_m1(Item item, float* slm, const Step& p) {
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
  const auto* selection = q.selection;
  const int count =
      q.active_rows > 0 && q.logical[0] >= 0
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
