// SPDX-License-Identifier: Apache-2.0
// Distributed exact top-k (radix) select for the one-row long-context QSA path,
// with no grid sync inside.
//
// Same selection as select_radix / select_fast_hist (bits of the nonnegative
// FP32 scores, top BlocksSelected, ties by lower index, output in increasing
// index order, Compress expansion), but every work-group of the 32-WG grid
// handles its own contiguous slice of the scores (n / Groups keys, rounded up
// to a sub-group multiple).
//
//   pass 0, bits [31:20]: from `ghist` (complete global histogram built by the
//           score phase). Every WG scans it and gets the same bucket + rank.
//   pass 1, bits [19:8] and, only if needed, pass 2, bits [7:0]:
//     1. each WG histograms its slice keys that match the prefix (SLM),
//     2. turns it into suffix counts S_w[j] = better_w + #(matching, bin >= j)
//        (better_w = its keys already above the prefix) and publishes the row
//        S_w[0..bins] plus a coarse column S_w[c * bins / 64], c = 0..64,
//     3. every WG locates the same bin from the published values: one L2 round
//        trip over the 65 coarse entries x 32 WGs, one over the fine entries
//        of the chosen coarse bin x 32 WGs (Sum_w better_w = BlocksSelected -
//        rank).
//   The loop stops once the chosen bin is taken whole. The per-WG values read
//   in step 3 stay in SLM, so the compaction gets the global better / equal
//   prefix of the WGs before this one without another round trip, then uses the
//   same ballot compaction as select_radix.
//
// Hand-off without grid sync: each published word is (tag << 16) | count, and a
// reader polls exactly the words it consumes until their tag matches. Counts
// are
// <= n / Groups <= 8192. Each pass has its own buffer, so a WG running ahead
// never overwrites words someone still needs, and words are rewritten every
// call.
//   scratch: DistScratchWords uint32, zero-initialised once at allocation
//            (otherwise garbage could match the tag), used by nothing else.
//   tag:     16-bit, nonzero, differs from the previous call's (e.g. the launch
//            tag (launches[0] + 1) & 0xffff).
// The caller needs its usual grid sync after the select before reading the
// selection. Global selection only (no per-WG SLM copy).
#pragma once

namespace vllm::xpu::qwen4_mono {

constexpr int DistBins = 4096;
constexpr int DistCoarse = 64;
constexpr int DistRow1 = DistBins + 16;  // pass-1 row pitch (bins + 1 used)
constexpr int DistRow2 = 256 + 16;       // pass-2 row pitch
constexpr int DistColPitch = 80;
constexpr int DistCols =
    DistColPitch * Groups;  // per-WG coarse columns [Groups][80] (65 used)
constexpr int DistScratchWords =
    Groups * DistRow1 + DistCols + Groups * DistRow2 + DistCols;
static_assert(
    DistScratchWords <= int(sizeof(Control::dist_scratch) / sizeof(uint32_t)));
constexpr int DistMaxItems =
    MaxContext / Compress / Groups / Threads;  // 16 keys / work-item
// SLM words
constexpr int DistSlmLocal = 0;  // counts / suffix [bins + 1], better count
constexpr int DistSlmBetter = DistBins + 4;
constexpr int DistSlmPick = DistBins + 16;                      // 16
constexpr int DistSlmScan = DistSlmPick + 16;                   // 3 x 32
constexpr int DistSlmCoarseG = DistSlmScan + 3 * Subgroups;     // 65 (+pad)
constexpr int DistSlmFineG = DistSlmCoarseG + DistCoarse + 16;  // 65 (+pad)
constexpr int DistSlmCval =
    DistSlmFineG + DistCoarse + 16;  // [65][32] coarse S_w
constexpr int DistSlmFval =
    DistSlmCval + (DistCoarse + 1) * Groups;  // [32][64] fine S_w
constexpr int DistSlmFlag = DistSlmFval + Groups * DistCoarse;
constexpr int DistSlmCount = DistSlmFlag + 16;  // 2 x 32
constexpr int DistSlmWords = DistSlmCount + 2 * Subgroups;
static_assert(DistSlmWords <= 8704, "must fit below the M1 selection offset");
static_assert(Groups == 32 && Threads == 512 && Subgroup == 16);
static_assert(MaxContext / Compress / Groups < 65536);

// Exclusive scan over the work-group: sub-group scans + one SLM exchange of the
// 32 sub-group totals (one barrier). sycl::exclusive_scan_over_group(group)
// costs 5-15 us in these kernels. `scratch` (Subgroups words) must not be
// rewritten before the next work-group barrier.
inline uint32_t wg_exclusive_scan(Item item, uint32_t x, uint32_t* scratch) {
  const auto sg = item.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  const uint32_t incl =
      sycl::inclusive_scan_over_group(sg, x, sycl::plus<uint32_t>());
  if (lane == Subgroup - 1) scratch[s] = incl;
  item.barrier(sycl::access::fence_space::local_space);
  const uint32_t a = lane < s ? scratch[lane] : 0u;
  const uint32_t b = lane + Subgroup < s ? scratch[lane + Subgroup] : 0u;
  return sycl::reduce_over_group(sg, a + b, sycl::plus<uint32_t>()) + incl - x;
}

#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL void __builtin_IB_lsc_store_global_uint(
    __attribute__((opencl_global)) uint32_t*, int, uint32_t, int);
#endif
// Store that bypasses L1 (LSC cache control L1UC_L3WB), visible to other cores
// without a fence.
inline void store_published(uint32_t* ptr, uint32_t v) {
#ifdef __SYCL_DEVICE_ONLY__
  const auto g =
      sx::static_address_cast<sycl::access::address_space::global_space>(ptr);
  __builtin_IB_lsc_store_global_uint(g.get_decorated(), 0, v, 2);
#else
  *ptr = v;
#endif
}

// Spin on a tagged word until its tag matches; returns the 16-bit count.
inline uint32_t dist_poll(
    const Step& p,
    const uint32_t* ptr,
    uint32_t first,
    uint32_t tag,
    bool& ok) {
  uint32_t v = first;
  if ((v >> 16) != tag) {
    WaitClock clock{sx::clock<sx::clock_scope::sub_group>()};
    uint32_t polls = 0;
    while (true) {
#if defined(DIST_BACKOFF) && DIST_BACKOFF > 0
      {
        const uint64_t t0 = sx::clock<sx::clock_scope::sub_group>();
        while (sx::clock<sx::clock_scope::sub_group>() - t0 < DIST_BACKOFF) {
        }
      }
#endif
      if (((v = poll_uncached(ptr)) >> 16) == tag) break;
      if ((++polls & 255u) == 0 &&
          (failed(p) ||
           clock.expired(sx::clock<sx::clock_scope::sub_group>()))) {
        record_failure(p, 150);
        ok = false;
        break;
      }
    }
  }
  return v & 0xffffu;
}

// Writes selected[0 .. BlocksSelected * Compress) for n > BlocksSelected keys.
// Every WG of the grid calls it. Returns false on failure / timeout.
template <int MaxItems = DistMaxItems>
inline bool select_distributed(
    Grid& grid,
    float* slm,
    const float* scores,
    int n,
    const uint32_t* ghist,
    uint32_t* scratch,
    uint32_t tag,
    int32_t* selected) {
  const Item item = grid.item;
  const Step& p = grid.step;
  const int gid =
      int(item.get_group_linear_id()) % Groups;  // Spec I role: groups 32..63
  const int lid = item.get_local_linear_id();
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int sub = sg.get_group_linear_id();
  const int per =
      ((n + Groups - 1) / Groups + Subgroup - 1) / Subgroup * Subgroup;
  const int items = (per + Threads - 1) / Threads;
  const int end = sycl::min(gid * per + per, n);
  const int first = gid * per + sub * items * Subgroup + lane;
  tag &= 0xffffu;
  // Loads first: the slice and the pass-0 histogram (sub-group s owns 128 bins
  // from the top, lane-interleaved, descending).
  constexpr int MaxK = DistBins / Subgroups / Subgroup;  // 8
  uint32_t cached[MaxItems];
  uint32_t valid = 0;
#pragma unroll
  for (int j = 0; j < MaxItems; ++j) {
    const int i = first + j * Subgroup;
    const bool v = j < items && i < end;
    cached[j] = v ? sycl::bit_cast<uint32_t>(scores[i]) : 0u;
    valid |= uint32_t(v) << j;
  }
  uint32_t h[MaxK];
#pragma unroll
  for (int k = 0; k < MaxK; ++k)
    h[k] = load_uncached(
        ghist + DistBins - 1 - sub * (DistBins / Subgroups) - k * Subgroup -
        lane);
  auto* u = reinterpret_cast<uint32_t*>(slm);
  uint32_t* local = u + DistSlmLocal;
  uint32_t* pick = u + DistSlmPick;
  uint32_t* scan = u + DistSlmScan;
  uint32_t* coarse_g = u + DistSlmCoarseG;
  uint32_t* fine_g = u + DistSlmFineG;
  uint32_t* cval = u + DistSlmCval;
  uint32_t* fval = u + DistSlmFval;
  uint32_t* counts = u + DistSlmCount;
  int rank = BlocksSelected;
  // pass-1 histogram zeroed while the loads are in flight (the pass-0 scan's
  // barrier orders it before the pass-1 atomics)
  for (int i = lid; i < DistBins; i += Threads)
    local[i] = 0;
  if (lid == 0) local[DistSlmBetter] = 0;
  if (lid == 0) u[DistSlmFlag] = 0;
  // pass 0 from the global histogram
  {
    uint32_t total = 0;
#pragma unroll
    for (int k = 0; k < MaxK; ++k)
      total += h[k];
    total = sycl::reduce_over_group(sg, total, sycl::plus<uint32_t>());
    uint32_t carry = sycl::group_broadcast(
        sg, wg_exclusive_scan(item, lane == 0 ? total : 0u, scan), 0);
#pragma unroll
    for (int k = 0; k < MaxK; ++k) {
      const uint32_t inc =
          sycl::inclusive_scan_over_group(sg, h[k], sycl::plus<uint32_t>());
      const uint32_t below = carry + inc - h[k];
      if (int(below) < rank && int(below + h[k]) >= rank) {
        pick[0] =
            DistBins - 1 - sub * (DistBins / Subgroups) - k * Subgroup - lane;
        pick[1] = below;
      }
      carry += sycl::group_broadcast(sg, inc, Subgroup - 1);
    }
    item.barrier(sycl::access::fence_space::local_space);
  }
  uint32_t threshold = pick[0] << 20, mask = 0xfffu << 20, better = 0;
  rank -= int(pick[1]);
  int chosen = 0, cbin = 0, step = 0, fine = 0;
  for (int pass = 1;; ++pass) {
    const int shift = pass == 1 ? 8 : 0;
    const int bins = pass == 1 ? DistBins : 256;
    const uint32_t bin_mask = uint32_t(bins - 1);
    uint32_t* rows =
        pass == 1 ? scratch : scratch + Groups * DistRow1 + DistCols;
    const int pitch = pass == 1 ? DistRow1 : DistRow2;
    uint32_t* columns = rows + Groups * pitch;
    step = bins / DistCoarse;
    // the previous pass's reads of `local` / `pick` are behind its last barrier
    if (pass == 2) {
      for (int i = lid; i < bins; i += Threads)
        local[i] = 0;
      item.barrier(sycl::access::fence_space::local_space);
    }
    uint32_t over = 0;
#pragma unroll
    for (int j = 0; j < MaxItems; ++j) {
      if (j < items) {  // uniform
        const uint32_t key = cached[j];
        const bool ok = (valid >> j) & 1u;
        const bool match = ok && (key & mask) == threshold;
        const uint32_t bin = (key >> shift) & bin_mask;
        if (pass == 1) over += uint32_t(ok && (key & mask) > threshold);
        // a whole sub-group on one bin (ties, e.g. exact zeros) adds once
        const bool uniform = sycl::all_of_group(
            sg, match && bin == sycl::group_broadcast(sg, bin, 0));
        if (uniform) {
          if (lane == 0) LocalCount(local[bin]).fetch_add(uint32_t(Subgroup));
        } else if (match) {
          LocalCount(local[bin]).fetch_add(1u);
        }
      }
    }
    if (pass == 1) {
      over = sycl::reduce_over_group(sg, over, sycl::plus<uint32_t>());
      if (lane == 0 && over) LocalCount(local[DistSlmBetter]).fetch_add(over);
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (pass == 1) better = local[DistSlmBetter];
    const int span = bins / Subgroups;
    uint32_t v[MaxK];
    {
      const int top = bins - sub * span;
      uint32_t total = 0;
#pragma unroll
      for (int k = 0; k < MaxK; ++k) {
        const int o = k * Subgroup + lane;
        v[k] = o < span ? local[top - 1 - o] : 0u;
        total += v[k];
      }
      total = sycl::reduce_over_group(sg, total, sycl::plus<uint32_t>());
      uint32_t carry =
          better +
          sycl::group_broadcast(
              sg,
              wg_exclusive_scan(
                  item, lane == 0 ? total : 0u, scan + pass * Subgroups),
              0);
#pragma unroll
      for (int k = 0; k < MaxK; ++k) {
        if (k * Subgroup < span) {
          const int o = k * Subgroup + lane;
          const uint32_t inc =
              sycl::inclusive_scan_over_group(sg, v[k], sycl::plus<uint32_t>());
          if (o < span) {
            local[top - 1 - o] = carry + inc;
            v[k] = carry + inc;
          }
          carry += sycl::group_broadcast(sg, inc, Subgroup - 1);
        }
      }
      if (lid == 0) local[bins] = better;
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (lid <= DistCoarse)
      store_published(
          columns + gid * DistColPitch + lid, (tag << 16) | local[lid * step]);
    // rows after the coarse columns (readers need the columns first), from
    // registers; reversed layout R[i] = S[bins - 1 - i] keeps every store and
    // the readers' fine loads ascending
#pragma unroll
    for (int k = 0; k < MaxK; ++k)
      if (k * Subgroup + lane < span)
        store_published(
            rows + gid * pitch + sub * span + k * Subgroup + lane,
            (tag << 16) | v[k]);
    const uint32_t above_prefix =
        uint32_t(BlocksSelected - rank);  // Sum_w better_w
    bool ok = true;
    // Coarse: work-item t polls WG t / 16, c = t % 16 + 16 i (i < 4); t < 32
    // also c = 64 of WG t (final prefix only). Then t < 64 sums G[t * step];
    // the chosen coarse bin = #{c : G[c * step] >= rank} - 1 (G decreases).
    {
      const int w = lid / Subgroup, c0 = lid % Subgroup;
      uint32_t raw[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        raw[i] = load_uncached(columns + w * DistColPitch + c0 + i * Subgroup);
      const uint32_t raw64 =
          lid < Groups
              ? load_uncached(columns + lid * DistColPitch + DistCoarse)
              : 0u;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        cval[(c0 + i * Subgroup) * Groups + w] = dist_poll(
            p, columns + w * DistColPitch + c0 + i * Subgroup, raw[i], tag, ok);
      if (lid < Groups)
        cval[DistCoarse * Groups + lid] = dist_poll(
            p, columns + lid * DistColPitch + DistCoarse, raw64, tag, ok);
      if (!ok) u[DistSlmFlag] = 1;
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (u[DistSlmFlag]) return false;
    {
      uint32_t g = 0;
      if (lid < DistCoarse) {
#pragma unroll 8
        for (int w = 0; w < Groups; ++w)
          g += cval[lid * Groups + w];
        g -= above_prefix;
        coarse_g[lid] = g;
      }
      if (lid == 0) coarse_g[DistCoarse] = 0;
      uint32_t ge;
      sycl::ext::oneapi::group_ballot(sg, lid < DistCoarse && int(g) >= rank)
          .extract_bits(ge);
      if (lane == 0 && sub < DistCoarse / Subgroup)
        counts[sub] = sycl::popcount(ge);
    }
    item.barrier(sycl::access::fence_space::local_space);
    cbin = int(counts[0] + counts[1] + counts[2] + counts[3]) - 1;
    // Fine: work-item t polls f = step - 1 - t % 64 (ascending addresses), WGs
    // (t / 64) * 4 .. + 3; then t < step sums G[cbin * step + t]. The chosen
    // fine bin = #{f : G >= rank} - 1.
    {
      const int f = step - 1 - lid % DistCoarse, w0 = (lid / DistCoarse) * 4;
      if (f >= 0) {
        const int at = bins - 1 - cbin * step - f;  // reversed row layout
        uint32_t raw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          raw[i] = load_uncached(rows + (w0 + i) * pitch + at);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          fval[(w0 + i) * DistCoarse + f] =
              dist_poll(p, rows + (w0 + i) * pitch + at, raw[i], tag, ok);
      }
      if (!ok) u[DistSlmFlag] = 1;
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (u[DistSlmFlag]) return false;
    {
      uint32_t g = 0;
      if (lid < step) {
#pragma unroll 8
        for (int w = 0; w < Groups; ++w)
          g += fval[w * DistCoarse + lid];
        g -= above_prefix;
        fine_g[lid] = g;
      }
      if (lid == 0) fine_g[step] = coarse_g[cbin + 1];
      uint32_t ge;
      sycl::ext::oneapi::group_ballot(sg, lid < step && int(g) >= rank)
          .extract_bits(ge);
      if (lane == 0 && sub < DistCoarse / Subgroup)
        counts[Subgroups + sub] = sycl::popcount(ge);
    }
    item.barrier(sycl::access::fence_space::local_space);
    fine = int(counts[Subgroups] + counts[Subgroups + 1] +
               counts[Subgroups + 2] + counts[Subgroups + 3]) -
           1;
    chosen = cbin * step + fine;
    const uint32_t before = fine_g[fine + 1];
    rank -= int(before);
    const bool done = rank == int(fine_g[fine] - before) || pass == 2;
    threshold |= uint32_t(chosen) << shift;
    mask |= bin_mask << shift;
    better = local[chosen + 1];
    if (done) break;
    item.barrier(sycl::access::fence_space::local_space);
  }
  // Keys before this WG's slice: S_w[chosen] and S_w[chosen + 1] of WGs w < gid
  // (already in SLM).
  constexpr int TieBits = 19;
  constexpr uint32_t TieMask = (1u << TieBits) - 1;
  static_assert(MaxContext / Compress <= TieMask);
  static_assert(BlocksSelected <= (1u << (32 - TieBits)));
  uint32_t base = 0;
#pragma unroll
  for (int hh = 0; hh < Groups / Subgroup; ++hh) {
    const int w = lane + hh * Subgroup;
    if (w < gid) {
      const uint32_t at = fval[w * DistCoarse + fine];
      const uint32_t above = fine + 1 < step ? fval[w * DistCoarse + fine + 1]
                                             : cval[(cbin + 1) * Groups + w];
      base += (above << TieBits) | (at - above);
    }
  }
  base = sycl::reduce_over_group(sg, base, sycl::plus<uint32_t>());
  uint32_t total = 0;
#pragma unroll
  for (int j = 0; j < MaxItems; ++j) {
    if (j < items) {
      const bool ok = (valid >> j) & 1u;
      const uint32_t key = cached[j] & mask;
      total += (uint32_t(ok && key > threshold) << TieBits) |
               uint32_t(ok && key == threshold);
    }
  }
  total = sycl::reduce_over_group(sg, total, sycl::plus<uint32_t>());
  const uint32_t prefix = wg_exclusive_scan(item, lane == 0 ? total : 0u, scan);
  uint32_t seen = base + sycl::select_from_group(sg, prefix, 0);
  const uint32_t lower = (1u << lane) - 1u;
#pragma unroll
  for (int j = 0; j < MaxItems; ++j) {
    if (j < items) {
      const int i = first + j * Subgroup;
      const bool ok = (valid >> j) & 1u;
      const uint32_t key = cached[j] & mask;
      const bool equal = ok && key == threshold;
      const bool over = ok && key > threshold;
      uint32_t equal_mask, over_mask;
      sycl::ext::oneapi::group_ballot(sg, equal).extract_bits(equal_mask);
      sycl::ext::oneapi::group_ballot(sg, over).extract_bits(over_mask);
      const int ties = int(seen & TieMask) + sycl::popcount(equal_mask & lower);
      if (over || (equal && ties < rank)) {
        const int at = int(seen >> TieBits) +
                       sycl::popcount(over_mask & lower) +
                       sycl::min(ties, rank);
        const sycl::vec<int32_t, Compress> idx{
            i * Compress, i * Compress + 1, i * Compress + 2, i * Compress + 3};
        *reinterpret_cast<sycl::vec<int32_t, Compress>*>(
            selected + at * Compress) = idx;
      }
      seen += (uint32_t(sycl::popcount(over_mask)) << TieBits) |
              uint32_t(sycl::popcount(equal_mask));
    }
  }
  // No trailing barrier: the caller's grid sync orders this call's SLM reads
  // before the next call (or other SLM users).
  return true;
}

// Full one-row selection for `length` visible tokens (n = length / Compress
// keys): selected[0 .. SelectionWidth) in the select_keys / select_keys_m1
// format (Compress expansion, tail tokens, -1 fill, count in the last slot).
inline bool select_keys_distributed(
    Grid& grid,
    float* slm,
    const float* scores,
    int length,
    const uint32_t* ghist,
    uint32_t* scratch,
    uint32_t tag,
    int32_t* selected) {
  const auto item = grid.item;
  const int gid =
      int(item.get_group_linear_id()) % Groups;  // Spec I role: groups 32..63
  const int lid = item.get_local_linear_id();
  const int n = length / Compress;
  const int kept = sycl::min(n, BlocksSelected);
  if (n <= BlocksSelected) {
    if (gid == 0)
      for (int i = lid; i < n * Compress; i += Threads)
        selected[i] = i;
  } else if (!select_distributed(
                 grid, slm, scores, n, ghist, scratch, tag, selected)) {
    return false;
  }
  if (gid == Groups - 1) {
    const int tail = length % Compress;
    if (lid < tail) selected[kept * Compress + lid] = n * Compress + lid;
    for (int i = kept * Compress + tail + lid; i < SelectionWidth - 1;
         i += Threads)
      selected[i] = -1;
    if (lid == 0) selected[SelectionWidth - 1] = kept * Compress + tail;
  }
  return true;
}

}  // namespace vllm::xpu::qwen4_mono
