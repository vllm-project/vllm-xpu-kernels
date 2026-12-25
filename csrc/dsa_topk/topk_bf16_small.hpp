#pragma once
// bf16 top-k for short rows (<= 16384), fused with the block/page transform.
// SYCL port of sglang .../deepseek_v4/topk_bf16_small.cuh (DeepSelect
// init-window select), adapted for Xe.
//
// One 512-thread WG per row (sub-group 16), 32 bf16 per work-item held in
// registers. Two exact 8-bit radix passes locate the k-th largest value; a
// census assigns every element relative to it and the selected column
// indices are staged in SLM before one coalesced, block-transformed store.
//
// Kept from the NV kernel: WG / register layout, 8 + 8 radix passes, the
// one-sub-group pivot search (suffix scan over lanes), the bit-mask census
// with a packed (gt << 16 | eq) prefix (one scan + one SLM atomic per
// sub-group), the equal-quota trim, the SLM stage overlaying the histograms.
//
// Changed for Xe (measured on Intel 0x674f, cand 16384 x topk 512):
//  1. Keys: right after the load every bf16 becomes a 16-bit key ascending in
//     value (negatives flipped, sign bit set on positives), two per word.
//     Bins are key bytes (no negative-half reversal), the pivot is a key and
//     the census is an integer compare (sign of a subtraction). NV histograms
//     raw bytes and compares bf16x2 as floats; on Xe the fp census spilled
//     flag registers. -0 / +0 are distinct keys, so NV's -0 pivot special
//     case (and its extra barrier) is gone.
//  2. Pass 1: Xe serializes same-address SLM atomics (inside a message and
//     across sub-groups); NV merges non-returning ones in hardware. The high
//     byte (sign + 7 exponent bits) is heavily clustered, so each sub-group
//     counts a window of 4 adjacent hot bins in registers (8-bit packed) and
//     flushes them with one atomic each; only the other elements use atomics.
//  3. Pass 2: elements outside the pivot's high byte are skipped (NV adds
//     them to a sink bin, a same-address hot spot on Xe).
//  4. No kNegShift bank skew (Xe is far less sensitive to bank conflicts).
//  5. Sub-group 16 instead of 32: fewer same-address lanes per atomic message.
//  6. Padding: vectors past the row end are key 0 and every compute loop runs
//     a fixed trip count; key-0 elements are never counted nor selected.
//  7. No PDL.
// Tried and slower: replicated histograms (per lane / per sub-group),
// 12+4 / 13+3 / 11+5 bit splits, a 4+4-bit register-counted pass 2, an
// 8-bin hot window, a sub-group skip of the cold atomics. Pass 1 time tracks
// its instruction count (EU issue bound: 32 hardware threads on 8 EUs).
// Details: dsa_bench/dsa_topk_notes.md (section 3.8).
//
// NaN: a positive NaN orders above +inf and can be selected (NV never
// selects NaN; sglang documents NaN as unsupported). The padding (raw 0xFFFF,
// a negative NaN) maps to key 0, the lowest, and is never counted nor
// selected; -inf and huge negative values are ordinary keys.
//
// Result is exact (ties at the pivot: an arbitrary subset of `remain`).

#include <sycl/sycl.hpp>

#include <cstdint>

namespace vllm {
namespace dsa_topk {
namespace bf16s {

struct Config {
  static constexpr uint32_t kBlockSize = 512;
  // Sub-group width used by the kernel. SG16 beats SG32 by 0.3-0.5 us: an
  // SLM atomic message carries 16 lanes, so fewer same-address collisions
  // (Xe serializes them). select_row also compiles for 32.
  static constexpr uint32_t kSG = 16;
  static constexpr uint32_t kVecSize = 8;  // bf16 per 16 B load
  static constexpr uint32_t kMaxVecs = 4;
  static constexpr uint32_t kElemsPerThread = kVecSize * kMaxVecs;  // 32
  static constexpr uint32_t kMaxSeqLen = kBlockSize * kElemsPerThread;
  static constexpr uint32_t kMaxTopK = 2048;
  static constexpr uint32_t kNumBins = 256;
  static constexpr uint32_t kPadElem = 0xFFFFu;  // raw bf16 pad -> key 0

  // SLM layout (uint32 words)
  static constexpr uint32_t kCount = 0;  // packed gt << 16 | eq
  static constexpr uint32_t kPivBin = 1;
  static constexpr uint32_t kPivRem = 2;
  static constexpr uint32_t kUnion = 4;  // hist[2][kNumBins] | stage
  static constexpr uint32_t kUnionWords =
      (2 * kNumBins > kMaxTopK) ? 2 * kNumBins : kMaxTopK;
  static constexpr uint32_t kSmemWords = kUnion + kUnionWords;

  static_assert(kMaxSeqLen == 16384 && kMaxSeqLen <= 0xFFFF);
  static_assert(kElemsPerThread == 32);
};

using LocalAtomicU32 = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::work_group,
    sycl::access::address_space::local_space>;

// Two raw bf16 (lo, hi half) -> two ascending 16-bit keys, in place:
// negative (sign 1): ~raw; positive: raw | 0x8000.
inline uint32_t to_keys(uint32_t w) {
  const uint32_t neg = (w >> 15) & 0x00010001u;    // 1 per negative half
  return w ^ (((neg << 15) - neg) | 0x80008000u);  // neg * 0x7FFF, no mul
}

// One sub-group: find the bin holding the k-th largest element of an
// ascending 256-bin histogram; lane L owns bins [P*L, P*L + P), P = 256/SG.
// Exactly one lane writes pivot bin / remain (how many of that bin are still
// needed).
template <uint32_t SG>
inline void find_pivot_sg(
    const sycl::sub_group& sg,
    const uint32_t* hist,
    uint32_t k,
    uint32_t lane,
    uint32_t* smem) {
  using C = Config;
  constexpr uint32_t P = C::kNumBins / SG;
  uint32_t count[P];
  uint32_t local = 0;
#pragma unroll
  for (uint32_t i = 0; i < P; ++i) {
    count[i] = hist[P * lane + i];
    local += count[i];
  }
  // suffix[j] = number of elements in bins >= P * lane + j
  const uint32_t incl =
      sycl::inclusive_scan_over_group(sg, local, sycl::plus<uint32_t>());
  const uint32_t total = sycl::group_broadcast(sg, incl, SG - 1);
  uint32_t suffix[P + 1];
  suffix[P] = total - incl;  // lanes > this one
#pragma unroll
  for (int j = P - 1; j >= 0; --j)
    suffix[j] = suffix[j + 1] + count[j];

  const bool found = suffix[P] < k && k <= suffix[0];
  uint32_t offset = 0;
  uint32_t next = suffix[1];
#pragma unroll
  for (uint32_t j = 1; j < P; ++j) {
    if (suffix[j] >= k) {
      offset = j;
      next = suffix[j + 1];
    }
  }
  if (found) {
    smem[C::kPivBin] = P * lane + offset;
    smem[C::kPivRem] = k - next;
  }
}

// Select top-k of one row of `n` (> topk) bf16 values starting at `row`
// (16 B aligned). Writes the selected column indices to the SLM stage
// (smem + kUnion) [0, num_staged) and returns num_staged (WG-uniform). Ends
// with a group barrier, so the caller can read the stage directly.
template <uint32_t SG>
inline uint32_t select_row(
    const sycl::nd_item<1>& item,
    const uint16_t* __restrict__ row,
    uint32_t n,
    uint32_t topk,
    uint32_t* smem) {
  using C = Config;
  const auto grp = item.get_group();
  const auto sg = item.get_sub_group();
  const uint32_t tx = item.get_local_linear_id();
  const uint32_t lane = sg.get_local_linear_id();
  const uint32_t sg_id = sg.get_group_linear_id();
  uint32_t* hist_msb = smem + C::kUnion;
  uint32_t* hist_lsb = smem + C::kUnion + C::kNumBins;
  uint32_t* stage = smem + C::kUnion;

  for (uint32_t i = tx; i < 2 * C::kNumBins; i += C::kBlockSize)
    hist_msb[i] = 0;
  if (tx == 0) {
    smem[C::kCount] = 0;
    // Defaults in case no lane finds a pivot (fewer than topk countable
    // elements, e.g. a row of raw 0xFFFF): pivot below everything counted.
    smem[C::kPivBin] = 0;
    smem[C::kPivRem] = 0;
  }

  // Contiguous slices of whole vectors, balanced across the WG. Only the
  // last vector of a row can be partial; it is padded with kPadElem.
  const uint32_t num_vecs = (n + C::kVecSize - 1) / C::kVecSize;
  const uint32_t num_full = n / C::kVecSize;
  const uint32_t vecs_per_thread = num_vecs / C::kBlockSize;
  const uint32_t vecs_rem = num_vecs % C::kBlockSize;
  const uint32_t vec_start =
      tx * vecs_per_thread + (tx < vecs_rem ? tx : vecs_rem);
  const uint32_t num_my = vecs_per_thread + (tx < vecs_rem ? 1u : 0u);

  // k[i][j]: keys of elements 8i + 2j (low half) and 8i + 2j + 1 (high half).
  // Vectors past num_my are key 0 (the padding key, lowest), so every
  // compute loop below runs exactly kMaxVecs times with no early exit.
  // Exactly key 0 is excluded from both histograms (bin 0 also holds -inf)
  // and padded slots are masked out of the census, so padding is never
  // selected.
  uint32_t k[C::kMaxVecs][4];
#pragma unroll
  for (uint32_t i = 0; i < C::kMaxVecs; ++i) {
    const uint32_t vi = vec_start + i;
    if (i >= num_my) {
      k[i][0] = k[i][1] = k[i][2] = k[i][3] = 0u;
      continue;
    }
    if (vi < num_full) {
      const auto w = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(
          row + vi * C::kVecSize);
      k[i][0] = w[0];
      k[i][1] = w[1];
      k[i][2] = w[2];
      k[i][3] = w[3];
    } else {
      const uint16_t* p = row + vi * C::kVecSize;
      const uint32_t m = n - vi * C::kVecSize;  // [1, kVecSize)
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t a = 2 * j < m ? p[2 * j] : C::kPadElem;
        const uint32_t b = 2 * j + 1 < m ? p[2 * j + 1] : C::kPadElem;
        k[i][j] = a | (b << 16);
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j)
      k[i][j] = to_keys(k[i][j]);
  }
  sycl::group_barrier(grp);

  // Pass 1: histogram of the key high byte.
  // Hot window: kWin contiguous bins [base, base + kWin) per sub-group,
  // counted in registers (8-bit packed, <= 32 elements per work-item) and
  // flushed with one atomic per bin; other elements use SLM atomics.
  // Exponents are unimodal in practice, so the hottest bins are adjacent.
  // base: of the 4 windows containing the most frequent of 16 lane samples,
  // the one holding the most samples. Arithmetic is mod 2^32, so a window
  // reaching below bin 0 is fine (those bins never match).
  constexpr uint32_t kWin = 4;
  static_assert(C::kElemsPerThread < 256);
  uint32_t base;
  {
    const uint32_t sample = (k[0][0] >> 8) & 0xFFu;
    const bool has = num_my != 0;
    uint32_t f0 = 0, f1 = 0;
#pragma unroll
    for (uint32_t l = 0; l < SG; l += 4) {
      f0 += sycl::select_from_group(sg, sample, l) == sample ? 1u : 0u;
      f1 += sycl::select_from_group(sg, sample, l + 2) == sample ? 1u : 0u;
    }
    const uint32_t freq = has ? f0 + f1 : 0u;
    const uint32_t best = sycl::reduce_over_group(
        sg, (freq << 8) | (has ? sample : 0u), sycl::maximum<uint32_t>());
    const uint32_t mode = best & 0xFFu;
    uint32_t best_cnt = 0;
    base = mode;
    // the 4 windows containing the mode
#pragma unroll
    for (uint32_t o = 0; o < 4; ++o) {
      const uint32_t b0 = mode - (kWin - 1) + o;
      const uint32_t c = sycl::reduce_over_group(
          sg, (has && sample - b0 < kWin) ? 1u : 0u, sycl::plus<uint32_t>());
      if (c > best_cnt) {  // sub-group uniform
        best_cnt = c;
        base = b0;
      }
    }
  }
  {
    uint32_t packed = 0;
#pragma unroll
    for (uint32_t i = 0; i < C::kMaxVecs; ++i) {
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t b0 = (k[i][j] >> 8) & 0xFFu;
        const uint32_t b1 = k[i][j] >> 24;
        const uint32_t d0 = b0 - base;
        const uint32_t d1 = b1 - base;
        // Only key 0 itself (padding / raw 0xFFFF) is excluded; the rest of
        // bin 0 (-inf, values <= ~-1.7e38) is counted like any other key.
        const bool c0 = (k[i][j] & 0xFFFFu) != 0;
        const bool c1 = (k[i][j] >> 16) != 0;
        packed += (c0 && d0 < kWin ? 1u << (8 * d0) : 0u) +
                  (c1 && d1 < kWin ? 1u << (8 * d1) : 0u);
        if (c0 && d0 >= kWin) LocalAtomicU32(hist_msb[b0]).fetch_add(1u);
        if (c1 && d1 >= kWin) LocalAtomicU32(hist_msb[b1]).fetch_add(1u);
      }
    }
    // sub-group sums in two 16-bit-field reductions (<= 32 * 32 per field)
    const uint32_t s02 = sycl::reduce_over_group(
        sg, packed & 0x00FF00FFu, sycl::plus<uint32_t>());
    const uint32_t s13 = sycl::reduce_over_group(
        sg, (packed >> 8) & 0x00FF00FFu, sycl::plus<uint32_t>());
    if (lane == 0) {
      const uint32_t c[4] = {
          s02 & 0xFFFFu, s13 & 0xFFFFu, s02 >> 16, s13 >> 16};
#pragma unroll
      for (uint32_t h = 0; h < kWin; ++h)
        if (c[h] != 0)  // non-zero implies base + h is a real bin
          LocalAtomicU32(hist_msb[base + h]).fetch_add(c[h]);
    }
  }
  sycl::group_barrier(grp);

  if (sg_id == 0) find_pivot_sg<SG>(sg, hist_msb, topk, lane, smem);
  sycl::group_barrier(grp);
  const uint32_t pivot_hi = smem[C::kPivBin];
  const uint32_t msb_remain = smem[C::kPivRem];

  // Pass 2: low-byte histogram among elements sharing the pivot's high byte.
  // Others are skipped (NV sends them to a sink bin; on Xe that bin would be
  // a same-address hot spot, and the pivot search never reads it).
#pragma unroll
  for (uint32_t i = 0; i < C::kMaxVecs; ++i) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const uint32_t w = k[i][j];
      if (((w >> 8) & 0xFFu) == pivot_hi && (w & 0xFFFFu) != 0)
        LocalAtomicU32(hist_lsb[w & 0xFFu]).fetch_add(1u);
      if ((w >> 24) == pivot_hi && (w >> 16) != 0)
        LocalAtomicU32(hist_lsb[(w >> 16) & 0xFFu]).fetch_add(1u);
    }
  }
  sycl::group_barrier(grp);

  if (sg_id == 0) find_pivot_sg<SG>(sg, hist_lsb, msb_remain, lane, smem);
  sycl::group_barrier(grp);
  const uint32_t pkey = (pivot_hi << 8) | smem[C::kPivBin];
  const uint32_t eq_total = smem[C::kPivRem];

  // Census: integer compares on keys; bit e of a mask = element 8i + e'.
  // (pkey - x) >> 31 == 1  <=>  x > pkey;  (x - pkey) >> 31 == 1  <=>  x < pkey
  uint32_t gt_mask = 0;
  uint32_t lt_mask = 0;
#pragma unroll
  for (uint32_t i = 0; i < C::kMaxVecs; ++i) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const uint32_t lo = k[i][j] & 0xFFFFu;
      const uint32_t hi = k[i][j] >> 16;
      const uint32_t e = 8 * i + 2 * j;
      gt_mask |= ((pkey - lo) >> 31) << e;
      gt_mask |= ((pkey - hi) >> 31) << (e + 1);
      lt_mask |= ((lo - pkey) >> 31) << e;
      lt_mask |= ((hi - pkey) >> 31) << (e + 1);
    }
  }
  // Padding (key 0) is below any real pivot; mask it anyway so a key-0 pivot
  // (a row of mostly 0xFFFF) can never stage a padded slot, whose index may
  // belong to the next work-item's slice or lie past n.
  const uint32_t elem_base = vec_start * C::kVecSize;
  const uint32_t mine =
      n > elem_base ? sycl::min(8u * num_my, n - elem_base) : 0u;
  const uint32_t valid = mine >= 32u ? 0xFFFFFFFFu : (1u << mine) - 1u;
  uint32_t eq_mask = ~(gt_mask | lt_mask) & valid;
  const uint32_t cnt_gt = sycl::popcount(gt_mask);
  const uint32_t cnt_eq = sycl::popcount(eq_mask);

  // WG exclusive prefix of (gt, eq), packed: one sub-group scan plus one SLM
  // atomic per sub-group (arrival order; output is unordered).
  const uint32_t local = (cnt_gt << 16) | cnt_eq;
  const uint32_t sg_inc =
      sycl::inclusive_scan_over_group(sg, local, sycl::plus<uint32_t>());
  uint32_t sg_base = 0;
  if (lane == SG - 1)
    sg_base = LocalAtomicU32(smem[C::kCount]).fetch_add(sg_inc);
  sg_base = sycl::group_broadcast(sg, sg_base, SG - 1);
  const uint32_t before = sg_base + sg_inc - local;

  // Everything above the pivot is taken, plus eq_total of the equal ones.
  const uint32_t gt_before = before >> 16;
  const uint32_t eq_before = before & 0xFFFFu;
  const uint32_t eq_start = eq_before < eq_total ? eq_before : eq_total;
  const uint32_t eq_end =
      eq_before + cnt_eq < eq_total ? eq_before + cnt_eq : eq_total;
  const uint32_t eq_quota = eq_end - eq_start;
  if (eq_quota == 0) {
    eq_mask = 0;
  } else {
#pragma unroll 1
    for (uint32_t c = cnt_eq; c > eq_quota; --c)
      eq_mask &= eq_mask - 1;
  }

  // The stage overlays the histograms: all histogram reads finished before
  // the last barrier (pivot search).
  uint32_t hits = gt_mask | eq_mask;
  uint32_t* dst = stage + gt_before + eq_start;
  while (hits != 0) {
    const uint32_t e = sycl::ctz(hits);
    hits &= hits - 1;
    *dst++ = elem_base + e;
  }
  sycl::group_barrier(grp);

  // Histogram and census agree exactly, so gt + eq_total == topk.
  const uint32_t totals = smem[C::kCount];
  const uint32_t eqs = totals & 0xFFFFu;
  return (totals >> 16) + (eqs < eq_total ? eqs : eq_total);
}

}  // namespace bf16s
}  // namespace dsa_topk
}  // namespace vllm
