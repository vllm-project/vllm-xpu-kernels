// SPDX-License-Identifier: Apache-2.0
// One-row short-context QSA: fewer grid hand-offs (included by qsa.h).
//
// proj -> SYNC -> { per-WG index query in SLM, score tiles over all 32 WGs,
//                   new compressed key in the owner WG, prepare (q / kv / raw)
//                   on spare sub-groups } -> SYNC -> { every WG selects the
//                   top-k itself (no select hand-off), then its sparse tiles }
//                -> SYNC -> merge over 32 WGs -> SYNC (out preload)
#pragma once

namespace vllm::xpu::qwen4_mono {

constexpr int ScoreTileKeys = Subgroup;
// SLM layout during the one-row QSA (floats)
constexpr int M1IndexQueryOffset =
    SlmFloats - IndexHeads * IndexDim / 2;  // bf16 x 512
constexpr int M1SelectionOffset = 8704;     // int32 x 2052
constexpr int M1HistOffset = 0;             // uint32 x 4096 (+8)
static_assert(M1SelectionOffset + SelectionWidth <= M1IndexQueryOffset);
static_assert(M1HistOffset + 4096 + 8 <= M1SelectionOffset);

// The compressed key of the newest block. The current token's raw key is read
// from the projection (prepare writes the same values into the ring in
// parallel). Returns false when the layout does not allow that substitution.
inline bool compress_key_m1(sycl::sub_group sg, Bf16* local, const Step& p) {
  const int lane = sg.get_local_linear_id();
  const auto& q = p.qsa;
  const int end = q.logical[0], request = q.requests[0];
  auto* dst = slot_row(q.compressed, q.compressed_slots[0]);
  if (end < Compress - 1 || !dst || request < 0 ||
      request >= q.raw_pages.requests)
    return true;
  const int page = q.raw_pages.ids[request * q.raw_pages.stride];
  const int first = end - (Compress - 1);
  auto* first_key = cache_row(q.raw, page, first % q.raw.page_size);
  if (!first_key || page == 0) return true;
  const Bf16* current = p.work->projection[0] + MainQkv + IndexHeads * IndexDim;
#pragma unroll
  for (int i = lane; i < IndexDim; i += Subgroup) {
    float total = 0;
#pragma unroll
    for (int j = 0; j < Compress; ++j)
      total += float(
          j == Compress - 1
              ? current[i]
              : cache_row(q.raw, page, (first + j) % q.raw.page_size)[i]);
    local[i] = Bf16(total / Compress);
  }
  sycl::group_barrier(sg);
  RopePosition pos{first, first, first};
  if (q.raw_has_rope) {
    if constexpr (Compress == 1) {
      pos = position(q, 0);
    } else {
      const auto* xyz = reinterpret_cast<const int64_t*>(first_key + IndexDim);
      pos = {xyz[0], xyz[1], xyz[2]};
    }
  }
  normalize_rotate<IndexDim, 1>(
      sg, local, p.weights.projection_norm[3], dst, p.epsilon, p.weights, pos);
  return true;
}

// One 16-key DPAS score tile against the four index heads held in SLM.
__attribute__((always_inline)) inline void score_tile_m1(
    sycl::sub_group sg,
    const Step& p,
    const Bf16* iq,
    int total,
    int base,
    uint32_t* hist = nullptr) {
  const int lane = sg.get_local_linear_id();
  const auto q = p.qsa;
  const int req = q.requests[0];
  auto* scores = score_row<false>(p, 0);
  const int col = base + lane;
  const auto* key =
      col < total ? logical_row(q.compressed, q.compressed_pages, req, col)
                  : nullptr;
  const auto* first = logical_row(q.compressed, q.compressed_pages, req, base);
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
      const auto* x = iq + h * IndexDim;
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

// Exact top-k threshold with 12/12/8-bit radix passes over one shared SLM
// histogram, then the same compaction as select_radix (ties by lower index).
// Every WG runs it on all scores; the result lands in `selected` (SLM or
// global).
inline void select_fast(
    Item item,
    float* slm,
    const float* scores,
    int n,
    int32_t* selected,
    const Step& p) {
  constexpr int CachedItems = (IndexColumns + Threads - 1) / Threads;
  const int items = CachedItems;
  const int lid = item.get_local_linear_id();
  const int lane = lid % Subgroup;
  const int first = lid / Subgroup * items * Subgroup + lane;
  const auto group = item.get_group();
  const auto sg = item.get_sub_group();
  uint32_t cached[CachedItems];
#pragma unroll
  for (int j = 0; j < CachedItems; ++j) {
    const int i = first + j * Subgroup;
    cached[j] = i < n ? sycl::bit_cast<uint32_t>(scores[i]) : 0u;
  }
  auto* hist = reinterpret_cast<uint32_t*>(slm + M1HistOffset);
  auto* chosen = hist + 4096;
  // Bits above the first difference between the largest and smallest key are
  // shared by every key: start the radix window right below them so the bins
  // spread (scores cluster in a few octaves).
  uint32_t hi = 0, lo = 0xffffffffu;
#pragma unroll
  for (int j = 0; j < CachedItems; ++j) {
    if (first + j * Subgroup < n) {
      hi = sycl::max(hi, cached[j]);
      lo = sycl::min(lo, cached[j]);
    }
  }
  hi = sycl::reduce_over_group(group, hi, sycl::maximum<uint32_t>());
  lo = sycl::reduce_over_group(group, lo, sycl::minimum<uint32_t>());
  const int common = hi == lo ? 32 : sycl::clz(hi ^ lo);
  uint32_t mask =
      common >= 32 ? 0xffffffffu : (common == 0 ? 0u : ~0u << (32 - common));
  uint32_t threshold = hi & mask;
  int rank = BlocksSelected;
  int top = 31 - common;  // highest undecided bit
  // torch-style radix select: 8-bit passes, one private 256-bin histogram per
  // sub-group (no cross-sub-group atomics), merged by 256 threads, one scan.
  {
    constexpr int Bins = 256;
    static_assert(M1HistOffset + Subgroups * Bins + 8 <= M1SelectionOffset);
    auto* phist = reinterpret_cast<uint32_t*>(slm + M1HistOffset);
    auto* pick = phist + Subgroups * Bins;
    uint32_t* mine = phist + (lid / Subgroup) * Bins;
    for (int pass = 0; pass < 4 && top >= 0; ++pass) {
      const int width = sycl::min(8, top + 1);
      const int shift = top - width + 1;
      const uint32_t bin_mask = (1u << width) - 1u;
#pragma unroll
      for (int i = 0; i < Bins / Subgroup; ++i)
        mine[i * Subgroup + lane] = 0;
      sycl::group_barrier(sg);
#pragma unroll
      for (int j = 0; j < CachedItems; ++j) {
        const uint32_t score = cached[j];
        if (first + j * Subgroup < n && (score & mask) == threshold)
          LocalCount(mine[(score >> shift) & bin_mask]).fetch_add(1);
      }
      item.barrier(sycl::access::fence_space::local_space);
      int count = 0;
      const int bin =
          Bins - 1 - lid;  // descending: the scan runs from the top bin
      if (lid < Bins) {
#pragma unroll 8
        for (int s = 0; s < Subgroups; ++s)
          count += phist[s * Bins + bin];
      }
      const int before =
          sycl::exclusive_scan_over_group(group, count, sycl::plus<int>());
      if (lid < Bins && before < rank && before + count >= rank) {
        pick[0] = bin;
        pick[1] = before;
        pick[2] = count;
      }
      item.barrier(sycl::access::fence_space::local_space);
      rank -= pick[1];
      threshold |= pick[0] << shift;
      mask |= bin_mask << shift;
      const bool done = rank == int(pick[2]);
      // the next pass writes `pick` only after its own barrier: no barrier here
      top = shift - 1;
      if (done) break;
    }
  }
  if (false)
    for (int pass = 0; pass < 3 && top >= 0; ++pass) {
      const int width = sycl::min(12, top + 1);
      const int shift = top - width + 1;
      const int bins = 1 << width;
      const uint32_t bin_mask = uint32_t(bins - 1);
      for (int i = lid; i < bins; i += Threads)
        hist[i] = 0;
      item.barrier(sycl::access::fence_space::local_space);
#pragma unroll
      for (int j = 0; j < CachedItems; ++j) {
        const uint32_t score = cached[j];
        if (first + j * Subgroup < n && (score & mask) == threshold)
          LocalCount(hist[(score >> shift) & bin_mask]).fetch_add(1);
      }
      item.barrier(sycl::access::fence_space::local_space);
      const int per = (bins + Threads - 1) / Threads;
      const int topbin = bins - 1 - lid * per;
      int count = 0;
      for (int b = 0; b < per; ++b)
        if (topbin - b >= 0) count += hist[topbin - b];
      const int before =
          sycl::exclusive_scan_over_group(group, count, sycl::plus<int>());
      if (before < rank && before + count >= rank) {
        int acc = before;
        for (int b = 0; b < per; ++b) {
          const int bin = topbin - b;
          const int c = hist[bin];
          if (acc + c >= rank) {
            chosen[0] = bin;
            chosen[1] = acc;
            chosen[2] = c;
            break;
          }
          acc += c;
        }
      }
      item.barrier(sycl::access::fence_space::local_space);
      rank -= chosen[1];
      threshold |= chosen[0] << shift;
      mask |= bin_mask << shift;
      const bool done = rank == int(chosen[2]);
      item.barrier(sycl::access::fence_space::local_space);
      top = shift - 1;
      if (done) break;
    }
  constexpr int TieBits = 16;
  constexpr uint32_t TieMask = (1u << TieBits) - 1;
  uint32_t total = 0;
#pragma unroll
  for (int j = 0; j < CachedItems; ++j) {
    const bool valid = first + j * Subgroup < n;
    const uint32_t score = cached[j] & mask;
    total += (uint32_t(valid && score > threshold) << TieBits) |
             uint32_t(valid && score == threshold);
  }
  total = sycl::reduce_over_group(sg, total, sycl::plus<uint32_t>());
  const uint32_t prefix = sycl::exclusive_scan_over_group(
      group, lane == 0 ? total : 0u, sycl::plus<uint32_t>());
  uint32_t seen = sycl::select_from_group(sg, prefix, 0);
  const uint32_t lower = (1u << lane) - 1u;
#pragma unroll
  for (int j = 0; j < CachedItems; ++j) {
    const int i = first + j * Subgroup;
    const uint32_t score = cached[j] & mask;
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

inline void select_fast_hist(
    Item item,
    float* slm,
    const float* scores,
    int n,
    int32_t* selected,
    const uint32_t* ghist) {
  constexpr int CachedItems = (IndexColumns + Threads - 1) / Threads;
  const int items = CachedItems;
  const int lid = item.get_local_linear_id();
  const int lane = lid % Subgroup;
  const int first = lid / Subgroup * items * Subgroup + lane;
  const auto group = item.get_group();
  const auto sg = item.get_sub_group();
  uint32_t cached[CachedItems];
#pragma unroll
  for (int j = 0; j < CachedItems; ++j) {
    const int i = first + j * Subgroup;
    cached[j] = i < n ? sycl::bit_cast<uint32_t>(scores[i]) : 0u;
  }

  auto* hist = reinterpret_cast<uint32_t*>(slm + M1HistOffset);
  auto* chosen = hist + 4096;
  uint32_t mask = 0, threshold = 0;
  int rank = BlocksSelected;
  int top = 31;
  for (int pass = 0; pass < 3 && top >= 0; ++pass) {
    const int width = sycl::min(12, top + 1);
    const int shift = top - width + 1;
    const int bins = 1 << width;
    const uint32_t bin_mask = uint32_t(bins - 1);
    if (pass == 0) {
      // bits [31:20]: the score phase already counted them
      for (int i = lid; i < bins; i += Threads)
        hist[i] = poll_uncached(ghist + i);
    } else {
      for (int i = lid; i < bins; i += Threads)
        hist[i] = 0;
      item.barrier(sycl::access::fence_space::local_space);
#pragma unroll
      for (int j = 0; j < CachedItems; ++j) {
        const uint32_t score = cached[j];
        if (first + j * Subgroup < n && (score & mask) == threshold)
          LocalCount(hist[(score >> shift) & bin_mask]).fetch_add(1);
      }
    }
    item.barrier(sycl::access::fence_space::local_space);

    const int per = (bins + Threads - 1) / Threads;
    const int topbin = bins - 1 - lid * per;
    int count = 0;
    for (int b = 0; b < per; ++b)
      if (topbin - b >= 0) count += hist[topbin - b];
    const int before =
        sycl::exclusive_scan_over_group(group, count, sycl::plus<int>());
    if (before < rank && before + count >= rank) {
      int acc = before;
      for (int b = 0; b < per; ++b) {
        const int bin = topbin - b;
        const int c = hist[bin];
        if (acc + c >= rank) {
          chosen[0] = bin;
          chosen[1] = acc;
          chosen[2] = c;
          break;
        }
        acc += c;
      }
    }
    item.barrier(sycl::access::fence_space::local_space);
    rank -= chosen[1];
    threshold |= chosen[0] << shift;
    mask |= bin_mask << shift;
    const bool done = rank == int(chosen[2]);
    item.barrier(sycl::access::fence_space::local_space);

    top = shift - 1;
    if (done) break;
  }
  constexpr int TieBits = 16;
  constexpr uint32_t TieMask = (1u << TieBits) - 1;
  uint32_t total = 0;
#pragma unroll
  for (int j = 0; j < CachedItems; ++j) {
    const bool valid = first + j * Subgroup < n;
    const uint32_t score = cached[j] & mask;
    total += (uint32_t(valid && score > threshold) << TieBits) |
             uint32_t(valid && score == threshold);
  }
  total = sycl::reduce_over_group(sg, total, sycl::plus<uint32_t>());
  const uint32_t prefix = sycl::exclusive_scan_over_group(
      group, lane == 0 ? total : 0u, sycl::plus<uint32_t>());
  uint32_t seen = sycl::select_from_group(sg, prefix, 0);
  const uint32_t lower = (1u << lane) - 1u;
#pragma unroll
  for (int j = 0; j < CachedItems; ++j) {
    const int i = first + j * Subgroup;
    const uint32_t score = cached[j] & mask;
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

// select_keys for one row into `selected` (SLM); returns the count.
inline void select_keys_m1(
    Item item,
    float* slm,
    const Step& p,
    int32_t* selected,
    const uint32_t* ghist = nullptr) {
  const auto q = p.qsa;
  const int lid = item.get_local_linear_id();
  const int length = visible<false>(q, 0), n = length / Compress;
  const int kept = sycl::min(n, BlocksSelected);
  if (n <= BlocksSelected) {
    for (int i = lid; i < n * Compress; i += Threads)
      selected[i] = i;
  } else {
#ifdef Q4_SPEC_LONG_ON
    if (n > IndexColumns) {
      select_radix<true>(item, slm, score_row<false>(p, 0), n, selected);
    } else
#endif
        if (ghist)
      select_fast_hist(item, slm, score_row<false>(p, 0), n, selected, ghist);
    else
      select_fast(item, slm, score_row<false>(p, 0), n, selected, p);
  }
  const int tail = length % Compress;
  if (lid < tail) selected[kept * Compress + lid] = n * Compress + lid;
  for (int i = kept * Compress + tail + lid; i < SelectionWidth - 1;
       i += Threads)
    selected[i] = -1;
  if (lid == 0) selected[SelectionWidth - 1] = kept * Compress + tail;
  item.barrier(sycl::access::fence_space::local_space);
}

}  // namespace vllm::xpu::qwen4_mono
