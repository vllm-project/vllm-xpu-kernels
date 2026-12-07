// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "cutlass/fast_math.h"

#include "../runner/greedy_dispatch.hpp"
#include "xe_moe_mid_mask.hpp"

namespace gpu::cutlass_kernel::grouped_gemm::greedy {

// Column width of the Tiny row buckets, shared by n_tiles_for(), the schedulers
// and the T8..T128 tile policies in moe_greedy.hpp.
//
// 1024 does not work here: the general kernel's 512-thread workgroup has 32
// subgroups, so a 1024-wide tile gives each one two MMA N-steps and the greedy
// mainloop's pinned block-scale fragment cannot index the second (the GPU hangs
// rather than erroring). Widening the workgroup to 64 subgroups instead hits
// the runtime's 512-work-item cap under maximum_registers<512>.
constexpr int kTinyN = 512;

enum class Kind { Empty, Tiny, Mid, Normal };
enum class Bucket {
  Tiny8,
  Tiny32,
  Tiny64,
  Tiny128,
  Normal32,
  Normal192,
  Normal256,
  Mid192,
  Mid256,
  Mid320
};

struct MidWindow {
  int min = 0;
  int max = 0;
  int hole_min = 0;
  int hole_max = 0;
};

struct MidOverride {
  int n, k;
  MidWindow window;
};

template <std::size_t Size>
constexpr MidWindow mid_window_for(
    MidOverride const (&overrides)[Size], int n, int k, MidWindow fallback) {
  for (auto entry : overrides)
    if (entry.n == n && entry.k == k) return entry.window;
  return fallback;
}

// The helper store is only reachable when every expert holds the same count
// above 128, so the packed row total must exceed groups * 128. Testing that
// host-side bound keeps small and decode-shaped jobs on the smaller
// native-only kernel instead of the larger combined one.
// Rows of the largest Tiny bucket.
inline constexpr int kTinyMaxRows = 128;

constexpr bool may_have_large_uniform_experts(int64_t total_rows, int groups) {
  return groups > 0 && total_rows > int64_t(groups) * 128;
}

constexpr Kind classify(int rows, MidWindow window) {
  if (rows <= 0) return Kind::Empty;
  if (rows <= 128) return Kind::Tiny;
  return rows >= window.min && rows < window.max &&
                 !(rows >= window.hole_min && rows < window.hole_max)
             ? Kind::Mid
             : Kind::Normal;
}

constexpr Kind classify_mask(int rows, MidMask const& mask) {
  if (rows <= 0) return Kind::Empty;
  if (rows <= 128) return Kind::Tiny;
  return mid_mask_has(mask, rows) ? Kind::Mid : Kind::Normal;
}

struct RowTile {
  Bucket bucket;
  int offset;
  int height;
};

struct Tail {
  int first;
  int second;
};

template <int Large, int Medium, int Small, int Floor>
constexpr int leftover(int rows) {
  if (rows <= Floor) return Floor;
  if (rows <= Small) return Small;
  if (rows <= Medium) return Medium;
  return Large;
}

// SYCL-TLA LOOK-2: keep the earlier large tiles and minimize padding in
// the final pair. On a coverage tie prefer the more balanced pair.
template <int Large, int Medium, int Small, int Floor>
constexpr Tail tail_plan(int remainder) {
  const int cover = Large + remainder;
  const int rest = leftover<Large, Medium, Small, Floor>(remainder);
  int a = Large, b = Large;
  if (Large + Medium >= cover) {
    a = Large;
    b = Medium;
  }
  if (Large + Small >= cover) {
    a = Large;
    b = Small;
  }
  if (Medium + Medium >= cover) {
    a = Medium;
    b = Medium;
  }
  if (Medium + Small >= cover) {
    a = Medium;
    b = Small;
  }
  if (Small + Small >= cover) {
    a = Small;
    b = Small;
  }
  return Large + rest < a + b ? Tail{Large, rest} : Tail{a, b};
}

template <int Large, int Medium, int Small>
constexpr Tail equal_tail_plan(int remainder) {
  const int cover = Large + remainder;
  if (Small + Small >= cover) return {Small, Small};
  if (Medium + Medium >= cover) return {Medium, Medium};
  return {Large, Large};
}

constexpr bool equal_mid_tail(int groups, int n, int k) {
  return int64_t(groups) * n * k >= (int64_t(1) << 31);
}

struct EqualSplit {
  int tile_m;
  int m_tiles;
};

constexpr EqualSplit greedy_equal_split(int rows, int large_m, int medium_m) {
  const int large_tiles = (rows + large_m - 1) / large_m;
  const int medium_tiles = (rows + medium_m - 1) / medium_m;
  if (medium_tiles * medium_m < large_tiles * large_m)
    return {medium_m, medium_tiles};
  return {large_m, large_tiles};
}

constexpr bool takes_equal_split(int rows, bool allow, EqualSplit& split) {
  if (!allow) return false;
  const int full = rows / 256;
  const int rem = rows - full * 256;
  if (full <= 0 || rem == 0) return false;
  const Tail tail = tail_plan<256, 192, 192, 32>(rem);
  split = greedy_equal_split(rows, 256, 192);
  return split.tile_m * split.m_tiles <=
         (full - 1) * 256 + tail.first + tail.second;
}

constexpr int row_tiles(Kind kind, int rows, bool allow_equal_split = false) {
  if (kind == Kind::Empty) return 0;
  if (kind == Kind::Tiny) return 1;
  if (kind == Kind::Normal) {
    EqualSplit split{};
    if (takes_equal_split(rows, allow_equal_split, split)) return split.m_tiles;
  }
  const int peel = kind == Kind::Mid ? 320 : 256;
  return rows / peel + (rows % peel != 0);
}

constexpr RowTile row_tile(
    Kind kind,
    int rows,
    int index,
    bool equal_mid = false,
    bool allow_equal_split = false) {
  if (kind == Kind::Tiny) {
    if (rows <= 8) return {Bucket::Tiny8, 0, 8};
    if (rows <= 32) return {Bucket::Tiny32, 0, 32};
    if (rows <= 64) return {Bucket::Tiny64, 0, 64};
    return {Bucket::Tiny128, 0, 128};
  }
  if (kind == Kind::Normal) {
    EqualSplit split{};
    if (takes_equal_split(rows, allow_equal_split, split)) {
      return {
          split.tile_m == 256 ? Bucket::Normal256 : Bucket::Normal192,
          index * split.tile_m,
          split.tile_m};
    }
  }
  const bool mid = kind == Kind::Mid;
  const int large = mid ? 320 : 256;
  const int full = rows / large;
  const int rem = rows % large;
  int height = large;
  int offset = index * large;
  if (full == 0) {
    height = mid ? leftover<320, 256, 192, 192>(rem)
                 : leftover<256, 192, 192, 32>(rem);
  } else if (rem != 0 && index >= full - 1) {
    const Tail tail = mid ? (equal_mid ? equal_tail_plan<320, 256, 192>(rem)
                                       : tail_plan<320, 256, 192, 192>(rem))
                          : tail_plan<256, 192, 192, 32>(rem);
    offset = (full - 1) * large;
    height = tail.first;
    if (index == full) {
      offset += tail.first;
      height = tail.second;
    }
  }
  if (mid) {
    return {
        height == 320   ? Bucket::Mid320
        : height == 256 ? Bucket::Mid256
                        : Bucket::Mid192,
        offset,
        height};
  }
  return {
      height == 256   ? Bucket::Normal256
      : height == 192 ? Bucket::Normal192
                      : Bucket::Normal32,
      offset,
      height};
}

constexpr int64_t padded_rows(int rows) {
  return (int64_t(rows) + 3) & ~int64_t(3);
}

struct Work {
  int expert;
  int rows;
  int n_tile;
  int64_t row_offset;
  int64_t scale_offset;
  RowTile tile;
  constexpr bool valid() const { return expert >= 0; }
  // An empty claim of a split tail (see Scheduler); claim the next tile.
  static constexpr int kSkip = -2;
  constexpr bool skipped() const { return expert == kSkip; }
};

// Per-workgroup scheduling plan, staged in SLM. The prefix arrays hold
// groups + 1 entries so that entry e is the total contributed by experts
// below e.
//
// The entries are 32-bit because this is SLM on a persistent grid, where extra
// shared memory per workgroup costs occupancy for the whole kernel; halving the
// width measurably recovers throughput on shapes that issue many tiles. An
// expert's row count is the step in the row prefix, so the counts are not
// staged separately.
struct PlanStorage {
  int32_t* tile_prefix;
  int32_t* row_prefix;
  int32_t* scale_prefix;
  // Hot experts' tile prefix for the mixed order; nullptr for expert order.
  int32_t* hot_prefix = nullptr;
};

// `mix`: room for hot_prefix too.
constexpr std::size_t plan_bytes(int groups, bool mix = false) {
  return (mix ? 4 : 3) * (std::size_t(groups) + 1) * sizeof(int32_t);
}

inline PlanStorage plan_storage(char* base, int groups, bool mix = false) {
  auto* p = reinterpret_cast<int32_t*>(base);
  const std::size_t stride = std::size_t(groups) + 1;
  return {p, p + stride, p + 2 * stride, mix ? p + 3 * stride : nullptr};
}

template <int MidN, int NormalN, int TinyN = kTinyN>
constexpr int64_t n_tiles_for(Kind kind, int n) {
  if (kind == Kind::Tiny) return (int64_t(n) + TinyN - 1) / TinyN;
  return kind == Kind::Mid ? (int64_t(n) + MidN - 1) / MidN
                           : (int64_t(n) + NormalN - 1) / NormalN;
}

template <int MidN, int NormalN, int TinyN = kTinyN, bool EqualSplit = false>
constexpr int64_t tiles_for(int rows, MidWindow window, int n, int groups = 0) {
  const Kind kind = classify(rows, window);
  const bool allow_eq = EqualSplit && groups >= 128;
  return int64_t(row_tiles(kind, rows, allow_eq)) *
         n_tiles_for<MidN, NormalN, TinyN>(kind, n);
}

// Build the plan cooperatively across the whole workgroup.
//
// The scheduler used to find the expert owning a tile by walking the counts
// forward, a serial chain of dependent global loads run in every workgroup.
// At 128 experts that measured ~15us, independent of N, K and the row count.
//
// The scan is Hillis-Steele over SLM. Two cheaper-looking shapes measured
// worse: confining it to one subgroup serialises it and lost 8 to 12%, and
// scanning per subgroup then adding the preceding totals makes every work item
// walk up to 31 totals out of SLM and lost a further 5%. Barriers are not the
// cost here; keeping every work item busy is.
//
// The general kernel's workgroup is 512 wide (all of its buckets share one
// nd_range) and the expert count is usually below that, so each work item owns
// at most one entry, except at 512 or more experts, which take a second chunk.
//
// tiles(rows) is an expert's tile count; build_plan() passes the general
// plan's, launch_greedy_whole_n() its own.
template <bool Mix = false, class Tiles, typename Item>
void scan_plan(
    PlanStorage plan,
    const int* counts,
    int groups,
    Tiles tiles,
    Item item,
    int hot_min_rows = 0) {
  const int lid = int(item.get_local_linear_id());
  const int lrange = int(item.get_local_range().size());
  const int entries = groups + 1;
  // Wider than the workgroup (qwen3-next's 512 experts need 513 entries),
  // scan one chunk of lrange entries at a time and add the last entry of the
  // chunk before. That entry was finished in the previous pass and the scan
  // never writes it again, so the carry needs no barrier of its own. A serial
  // walk by one work item here measured ~70us at 512 experts, in every
  // workgroup. With a single chunk this is the plain scan, barrier for barrier.
  for (int chunk = 0; chunk < entries; chunk += lrange) {
    const int span = entries - chunk < lrange ? entries - chunk : lrange;
    const int i = chunk + lid;
    // Entry 0 is the empty prefix, so entry i carries expert i - 1.
    const bool owns = lid < span;
    const bool live = owns && i > 0;
    const int rows = live ? counts[i - 1] : 0;
    if (owns) {
      const int32_t expert_tiles = live ? int32_t(tiles(rows)) : 0;
      plan.tile_prefix[i] = expert_tiles;
      plan.row_prefix[i] = live ? int32_t(rows) : 0;
      plan.scale_prefix[i] = live ? int32_t(padded_rows(rows)) : 0;
      // Mix: hot_prefix counts only the experts above hot_min_rows rows.
      if constexpr (Mix)
        plan.hot_prefix[i] = rows > hot_min_rows ? expert_tiles : 0;
    }
    sycl::group_barrier(item.get_group());
    for (int offset = 1; offset < span; offset <<= 1) {
      const bool add = owns && lid >= offset;
      int32_t tile = 0, row = 0, scale = 0;
      [[maybe_unused]] int32_t hot = 0;
      if (add) {
        tile = plan.tile_prefix[i - offset];
        row = plan.row_prefix[i - offset];
        scale = plan.scale_prefix[i - offset];
        if constexpr (Mix) hot = plan.hot_prefix[i - offset];
      }
      sycl::group_barrier(item.get_group());
      if (add) {
        plan.tile_prefix[i] += tile;
        plan.row_prefix[i] += row;
        plan.scale_prefix[i] += scale;
        if constexpr (Mix) plan.hot_prefix[i] += hot;
      }
      sycl::group_barrier(item.get_group());
    }
    if (chunk > 0) {
      if (owns) {
        plan.tile_prefix[i] += plan.tile_prefix[chunk - 1];
        plan.row_prefix[i] += plan.row_prefix[chunk - 1];
        plan.scale_prefix[i] += plan.scale_prefix[chunk - 1];
        if constexpr (Mix) plan.hot_prefix[i] += plan.hot_prefix[chunk - 1];
      }
      sycl::group_barrier(item.get_group());
    }
  }
}

template <
    int MidN,
    int NormalN,
    int TinyN = kTinyN,
    bool Mix = false,
    bool EqualSplit = false,
    typename Item>
void build_plan(
    PlanStorage plan,
    const int* counts,
    int groups,
    int n,
    MidWindow window,
    Item item,
    int hot_min_rows = 0) {
  scan_plan<Mix>(
      plan,
      counts,
      groups,
      [=](int rows) {
        return tiles_for<MidN, NormalN, TinyN, EqualSplit>(
            rows, window, n, groups);
      },
      item,
      hot_min_rows);
}

// The compacted plan is only valid when no expert can exceed a single row
// tile, which is exactly the 128-row ceiling of Kind::Tiny. Every non-empty
// expert then owns one row tile and the same number of column tiles, so a
// tile index maps to an active-expert index by a single division.
constexpr int kFastDecodeMaxRows = 128;
static_assert(kFastDecodeMaxRows == kSharedPlanMaxRows);

// Depends only on the packed row total, so the schedule is chosen before
// launch. That is a function of the captured shape alone, so under a graph it
// resolves once at capture.
constexpr bool is_decode_shape(int64_t total_rows) {
  return total_rows > 0 && total_rows <= kFastDecodeMaxRows;
}

// A decode-sized launch hands its tiles out dynamically from this many rows
// (two tokens at top-8), K, K tiles and rows x K, once it holds this many
// tiles a XeCore and its active weights spill the LLC (see
// greedy_wants_dynamic).
constexpr int kDecodeDynamicMinRows = 16;
constexpr int kDecodeDynamicMinK = 256;
constexpr int kDecodeDynamicMinKTiles = 4;
constexpr int64_t kDecodeDynamicMinRowsK = 16384;
constexpr int kDecodeDynamicTilesPerWorker = 4;

// Past this total some expert must exceed the ceiling. Below it the general
// kernel checks the counts on the device and may still take the compacted
// plan.
constexpr bool may_be_decode(int64_t total_rows, int groups) {
  return total_rows > 0 && total_rows <= int64_t(groups) * kFastDecodeMaxRows;
}

// A K loop this short, in K tiles, leaves each tile too little work to hide
// its fixed cost: the dynamic claim, the prologue and the store. An MXFP8
// launch this short runs on two half-width workgroups a XeCore (see
// launch_greedy_config); other dtypes and longer K measured no gain.
constexpr int kShortKTiles = 4;

// The plan-free decode launch gives every (expert, N tile) its own workgroup
// and lets the empty ones exit, so it pays per launched workgroup rather than
// per active one. Measured on CRI over Qwen3-30B-A3B and Qwen3-Next-80B-A3B
// (bf16, fp8, block FP8, mxfp8; tp1/2/4; 1..256 tokens) against the planned
// launch, it wins by 8% geomean and on 92% of the launches it takes, under
// three bounds:
//   - More rows than a single token routes. At bs=1 the planned 256-wide tile
//     is already one tile per active expert and the empty workgroups are pure
//     cost; anywhere between 8 and 16 rows gives the same split.
//   - At most kNoPlanRowsPerExpert rows per expert on average. The grid has
//     one workgroup per expert, so an expert over the Tiny ceiling is walked
//     serially in 128-row slices while the plan would spread it over the
//     cores. A token routes to an expert at most once, so the largest expert
//     holds at most total_rows / topk rows. For 128 experts at topk 8 the
//     bound is exactly 128 tokens, so no expert can pass the ceiling; wider
//     expert sets can under skew, which the slices still get right
//     (Qwen3-Next-80B-A3B at 256 tokens, 5 per expert, peaks at 80). Real
//     routing is skewed enough to need the bound: Qwen3-30B-A3B puts ~tokens
//     rows on its hottest expert, so 12 per expert (192 tokens) already
//     exceeds the ceiling, and 512..2048-token prefill chunks ran 12-43%
//     slower on the w13 GEMM than through the general plan.
//   - At most kNoPlanExpertsPerKTile experts per K tile. An empty workgroup
//     costs ~9 ns, a live one runs its K loop, so a short K cannot hide a wide
//     expert dimension: 512 experts at K=128..256 lose up to 60% to the plan.
//   - At most kNoPlanTilesPerKTile workgroups per K tile. The expert bound
//     alone misses the N tiles: a wide w2 multiplies the empty workgroups by
//     20..28, and 160..256 experts at K=192..512 then lose 15-23% at 2..8
//     tokens (DeepSeek-V3.2 and GLM-4.6/5.x tp4/tp8). Over the paired decode
//     and MTP sweep every launch past 512 per K tile was slower (-5.5%
//     geomean, none gaining 10%), while 256..512 still gained.
constexpr int kNoPlanMinRows = 12;
constexpr int kNoPlanRowsPerExpert = 8;
constexpr int kNoPlanExpertsPerKTile = 32;
constexpr int kNoPlanTilesPerKTile = 512;

constexpr bool
is_noplan_decode(int64_t total_rows, int groups, int n_tiles, int k_tiles) {
  return total_rows > kNoPlanMinRows &&
         total_rows <= int64_t(groups) * kNoPlanRowsPerExpert &&
         int64_t(groups) <= int64_t(kNoPlanExpertsPerKTile) * k_tiles &&
         int64_t(groups) * n_tiles <= int64_t(kNoPlanTilesPerKTile) * k_tiles;
}

// The Tiny-row window: more rows an expert on average than the plan-free
// decode takes, and few enough that every expert may still fit one Tiny row
// tile. Below it a sparse launch keeps its 8-row Tiny tiles.
constexpr bool in_tiny_window(int64_t total_rows, int groups) {
  return !is_decode_shape(total_rows) &&
         total_rows > int64_t(groups) * kNoPlanRowsPerExpert &&
         may_be_decode(total_rows, groups);
}

// Whether the plan-free decode packs the non-empty experts' workgroups at
// the front of the grid (launch_decode_noplan_packed) or maps workgroups to
// experts directly. Packing pays when few workgroups share the K loop's
// work (glm-4.5-air tp8 w13, 128 experts x 2 N tiles at K=4096: 38 vs 58 us),
// but costs every workgroup a scan of the counts: at 512 experts x 1 N tile
// on K=2048 (qwen3-next tp4 w13) the direct launch was 59 vs 68 us.
constexpr int kNoPlanPackTilesPerKTile = 4;

constexpr bool packs_noplan_decode(int groups, int n_tiles, int k_tiles) {
  return int64_t(groups) * n_tiles <=
         int64_t(kNoPlanPackTilesPerKTile) * k_tiles;
}

// K tiles are scaled to a DecodeK of 32 (at most 2x) before the bound above;
// packing also needs at least kNoPlanPackMinRows rows.
constexpr int kNoPlanPackMinRows = 32;

constexpr int
noplan_pack_k_tiles(int64_t total_rows, int k_tiles, int decode_k) {
  const bool scale = decode_k >= 64 && total_rows >= kNoPlanPackMinRows;
  return scale ? 2 * k_tiles : k_tiles;
}

// Packed plan-free grids of heavy tiles run one persistent workgroup a core
// once the weights spill the LLC.
constexpr int kNoPlanShortGridMinPerWorker = 2;
constexpr int kNoPlanShortGridPerWorker = 8;
constexpr int64_t kNoPlanHeavyTileBytes = int64_t(3) << 19;

// Whether a packed plan-free launch may meet an expert past 64 rows: more
// than four rows an expert on average. Decode routing is skewed enough for
// one expert to hold several times the mean (llama-4-scout, 16 experts at
// 128 rows: 84 in one).
constexpr bool may_hold_heavy_noplan_expert(int64_t total_rows, int groups) {
  return total_rows > 64 && total_rows > int64_t(groups) * 4;
}

// Largest expert row count, reduced within each subgroup (no workgroup step).
template <typename SubGroup>
CUTLASS_DEVICE int
largest_count(const int* counts, int groups, SubGroup const& subgroup) {
  int largest = 0;
  const int lane = int(subgroup.get_local_linear_id());
  // Four counts a load when the array allows it.
  if (groups % 4 == 0 && reinterpret_cast<std::uintptr_t>(counts) % 16 == 0) {
    const auto* counts4 = reinterpret_cast<const sycl::vec<int, 4>*>(counts);
#pragma unroll 4
    for (int e = lane; e < groups / 4; e += 16) {
      const sycl::vec<int, 4> c = counts4[e];
      largest = sycl::max(
          largest, sycl::max(sycl::max(c[0], c[1]), sycl::max(c[2], c[3])));
    }
  } else {
    for (int e = lane; e < groups; e += 16)
      largest = sycl::max(largest, counts[e]);
  }
  return sycl::reduce_over_group(subgroup, largest, sycl::maximum<int>());
}

// Check whether all experts share `counts[0]` within each subgroup.
template <typename SubGroup>
CUTLASS_DEVICE bool
is_uniform_counts(const int* counts, int groups, SubGroup const& subgroup) {
  if (groups <= 1) return true;
  const int first = counts[0];
  bool same = true;
  const int lane = int(subgroup.get_local_linear_id());
  if (groups % 4 == 0 && reinterpret_cast<std::uintptr_t>(counts) % 16 == 0) {
    const auto* counts4 = reinterpret_cast<const sycl::vec<int, 4>*>(counts);
#pragma unroll 4
    for (int e = lane; e < groups / 4; e += 16) {
      const sycl::vec<int, 4> c = counts4[e];
      same &=
          (c[0] == first) & (c[1] == first) & (c[2] == first) & (c[3] == first);
    }
  } else {
    for (int e = lane; e < groups; e += 16)
      same &= counts[e] == first;
  }
  return sycl::all_of_group(subgroup, same);
}

// Below groups * 128 rows, MXFP4 launches split so the counts pick the kernel.
constexpr int kMxSplitMinRowsPerExpert = 16;
static_assert(kMxSplitMinRowsPerExpert > kNoPlanRowsPerExpert);

constexpr bool
splits_mx_prefill(int64_t total_rows, int groups, int64_t num_tokens) {
  return !is_decode_shape(total_rows) &&
         total_rows >= int64_t(groups) * kMxSplitMinRowsPerExpert &&
         total_rows < int64_t(groups) * kTinyMaxRows &&
         (num_tokens <= 0 || num_tokens > kFastDecodeMaxRows);
}

// One record per active expert, in expert order, plus the active count in the
// slot past the last expert. Four int32 keeps a record a single 16-byte load.
struct PlanRecord {
  int expert;
  int row_offset;
  int scale_offset;
  int rows;
};

// The records sit at the start of SLM, so a record is a single aligned
// 16-byte load.
constexpr std::size_t decode_shared_bytes(int groups) {
  return 4 * (std::size_t(groups) + 1) * sizeof(int32_t);
}

// Build the compacted decode plan inside the GEMM, one record per non-empty
// expert in expert order.
//
// A pre-pass kernel would compute this once instead of once per workgroup, but
// decode is captured into a graph, so every launch becomes a node replayed for
// each of the model's grouped GEMMs and costs more than the scan it saves.
//
// Under the decode ceiling only a handful of experts are live (a single token
// routes to topk of them, one row each), so the plan is a compaction, not a
// tiling: the first subgroup sums a contiguous span of counts a lane, scans
// the three totals in registers and writes the records, and the workgroup
// waits on one barrier. The workgroup-wide Hillis-Steele scan it replaces
// staged three prefix arrays in SLM and paid two barriers a step for the same
// records; at one token it measured level with this (within 0.6 us over
// 128..512 experts) but needed 1.75x the SLM.
//
// Unrolled: a lane loads its whole span at once and keeps it in registers,
// one load latency instead of one per vector and per count.
//
// Sync: end on the workgroup barrier that lets the workgroup read the records.
// A plan written for another launch needs none, and the barrier's group
// handle would add the global size to a kernel's arguments.
template <bool Unrolled = false, bool Sync = true, typename Item>
CUTLASS_DEVICE void
build_decode_plan(int* records, const int* counts, int groups, Item item) {
  const auto subgroup = item.get_sub_group();
  constexpr int kVecs = 8;  // up to 512 experts, 32 counts a lane
  if (Unrolled && groups % 64 == 0 && groups <= 64 * kVecs &&
      reinterpret_cast<std::uintptr_t>(counts) % 16 == 0) {
    if (subgroup.get_group_linear_id() == 0) {
      const int lane = int(subgroup.get_local_linear_id());
      const int vecs = groups / 64;
      const auto* counts4 =
          reinterpret_cast<const sycl::vec<int, 4>*>(counts) + lane * vecs;
      sycl::vec<int, 4> c[kVecs];
#pragma unroll
      for (int v = 0; v < kVecs; ++v)
        if (v < vecs) c[v] = counts4[v];
      int32_t live = 0, rows = 0, scale = 0;
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        if (v >= vecs) break;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          live += c[v][j] > 0 ? 1 : 0;
          rows += c[v][j];
          scale += int32_t(padded_rows(c[v][j]));
        }
      }
      int32_t rank = sycl::exclusive_scan_over_group(
          subgroup, live, sycl::plus<int32_t>());
      int32_t row = sycl::exclusive_scan_over_group(
          subgroup, rows, sycl::plus<int32_t>());
      int32_t offset = sycl::exclusive_scan_over_group(
          subgroup, scale, sycl::plus<int32_t>());
      const int first = lane * vecs * 4;
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        if (v >= vecs) break;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (c[v][j] > 0) {
            *reinterpret_cast<sycl::vec<int, 4>*>(records + 4 * rank) =
                sycl::vec<int, 4>(first + v * 4 + j, row, offset, c[v][j]);
            ++rank;
            row += c[v][j];
            offset += int32_t(padded_rows(c[v][j]));
          }
        }
      }
      if (lane == int(subgroup.get_local_linear_range()) - 1)
        records[4 * groups] = rank;
    }
    if constexpr (Sync) sycl::group_barrier(item.get_group());
    return;
  }
  if (subgroup.get_group_linear_id() == 0) {
    const int lane = int(subgroup.get_local_linear_id());
    const int lanes = int(subgroup.get_local_linear_range());
    // Four counts a load when the array allows it, spans kept whole vectors.
    const bool vec =
        groups % 4 == 0 && reinterpret_cast<std::uintptr_t>(counts) % 16 == 0;
    const int step = vec ? 4 : 1;
    const int span = ((groups / step + lanes - 1) / lanes) * step;
    const int begin = std::min(lane * span, groups);
    const int end = std::min(begin + span, groups);
    int32_t live = 0, rows = 0, scale = 0;
    auto add = [&](int c) {
      live += c > 0 ? 1 : 0;
      rows += c;
      scale += int32_t(padded_rows(c));
    };
    if (vec) {
      const auto* counts4 = reinterpret_cast<const sycl::vec<int, 4>*>(counts);
      for (int e = begin; e < end; e += 4) {
        const sycl::vec<int, 4> c = counts4[e / 4];
        add(c[0]);
        add(c[1]);
        add(c[2]);
        add(c[3]);
      }
    } else {
      for (int e = begin; e < end; ++e)
        add(counts[e]);
    }
    int32_t rank =
        sycl::exclusive_scan_over_group(subgroup, live, sycl::plus<int32_t>());
    int32_t row =
        sycl::exclusive_scan_over_group(subgroup, rows, sycl::plus<int32_t>());
    int32_t offset =
        sycl::exclusive_scan_over_group(subgroup, scale, sycl::plus<int32_t>());
    // The span is read again rather than held: a per-lane array spills.
    for (int e = begin; e < end; ++e) {
      const int c = counts[e];
      if (c > 0) {
        *reinterpret_cast<sycl::vec<int, 4>*>(records + 4 * rank) =
            sycl::vec<int, 4>(e, row, offset, c);
        ++rank;
        row += c;
        offset += int32_t(padded_rows(c));
      }
    }
    // The last lane ends on the active total; there is no expert past it.
    if (lane == lanes - 1) records[4 * groups] = rank;
  }
  if constexpr (Sync) sycl::group_barrier(item.get_group());
}

// Copy a workgroup's compacted decode plan (built by build_decode_plan) to
// `out` in device memory: the MXFP4 w13 launch publishes it for the layer's
// w2 launch (GreedyArguments::plan_offset). One subgroup, 16-byte records;
// nothing in this launch reads it back, so there is no barrier.
template <typename Item>
CUTLASS_DEVICE void
publish_decode_plan(int* out, const int* records, int groups, Item item) {
  const auto subgroup = item.get_sub_group();
  if (subgroup.get_group_linear_id() != 0) return;
  const int lane = int(subgroup.get_local_linear_id());
  const int lanes = int(subgroup.get_local_linear_range());
  const int active = records[4 * groups];
  const auto* in4 = reinterpret_cast<const sycl::vec<int, 4>*>(records);
  auto* out4 = reinterpret_cast<sycl::vec<int, 4>*>(out);
  for (int r = lane; r < active; r += lanes)
    out4[r] = in4[r];
  if (lane == 0) {
    out[4 * groups] = active;
    out[shared_plan_counter(groups)] = 0;
  }
}

// Copy the first `active` records of a shared plan (publish_decode_plan's
// output) to SLM: the w2 launch's alternative to building them when its
// workgroups each read many records. Lanes is the workgroup size; the lane
// comes from the subgroup, which keeps the local range out of the kernel's
// arguments.
template <int Lanes, typename Item>
CUTLASS_DEVICE void
stage_decode_plan(int* records, const int* plan, int active, Item item) {
  const auto subgroup = item.get_sub_group();
  const int lane =
      int(subgroup.get_group_linear_id() * subgroup.get_local_linear_range() +
          subgroup.get_local_linear_id());
  constexpr int lanes = Lanes;
  auto* dst = reinterpret_cast<sycl::vec<int, 4>*>(records);
  const auto* src = reinterpret_cast<const sycl::vec<int, 4>*>(plan);
  for (int i = lane; i < active; i += lanes)
    dst[i] = src[i];
  sycl::group_barrier(item.get_group());
}

// Decode-only scheduler. Under the 128-row ceiling every non-empty expert is
// Kind::Tiny, owns exactly one row tile and contributes the same number of
// column tiles, so scheduling collapses to one division per tile and none of
// the general scheduler's search or uniform state is needed.
class DecodeScheduler {
 public:
  // tile_n is a parameter so a decode-only kernel with its own tile width can
  // share this scheduler.
  DecodeScheduler(
      const int* plan, int groups, int n, int tile_n, int worker, int workers)
      : plan_(reinterpret_cast<const PlanRecord*>(plan)),
        n_tiles_(int((int64_t(n) + tile_n - 1) / tile_n)),
        workers_(workers),
        linear_(worker) {
    total_tiles_ = int64_t(plan[4 * groups]) * n_tiles_;
  }

  // The active count already read (see stage_decode_plan).
  struct Active {
    int count;
  };
  DecodeScheduler(
      const int* plan,
      Active active,
      int n,
      int tile_n,
      int worker,
      int workers)
      : plan_(reinterpret_cast<const PlanRecord*>(plan)),
        n_tiles_(int((int64_t(n) + tile_n - 1) / tile_n)),
        workers_(workers),
        linear_(worker),
        total_tiles_(int64_t(active.count) * n_tiles_) {}

  // Absolute index of this workgroup's first claimed tile. Later tiles are
  // handed out either by the atomic work-stealing counter (dynamic) or a fixed
  // grid stride (static); the workgroup no longer owns a fixed tile subset.
  constexpr int64_t first_tile() const { return linear_; }

  // Resolve the work for an absolute tile index. Returns an invalid Work once
  // every tile has been claimed.
  Work work_at(int64_t global) const {
    if (global >= total_tiles_) return {-1, 0, 0, 0, 0, {}};
    const int active = int(global) / n_tiles_;
    const int n_tile = int(global) - active * n_tiles_;
    const PlanRecord record = plan_[active];
    return {
        record.expert,
        record.rows,
        n_tile,
        int64_t(record.row_offset),
        int64_t(record.scale_offset),
        row_tile(Kind::Tiny, record.rows, 0)};
  }

 private:
  const PlanRecord* plan_;
  int n_tiles_;
  int workers_;
  int64_t linear_;
  int64_t total_tiles_;
};

// Mixed order needs >= 1/3 hot tiles; sparser hot tiles lose B reuse in LLC.
constexpr int kMixMinHotShareInv = 3;

struct EmptyUniformFastState {};

struct UniformFastState {
  bool equal_mid = false;
  bool allow_equal_split = false;
  bool fast = false;
  uint32_t flip_full_waves = 0;
  uint32_t flip_start_wave = 0;
  uint32_t flip_offset = 0;
  uint32_t uwave = 0;
  cutlass::FastDivmod expert_divmod{1};
  cutlass::FastDivmod n_divmod{1};
};

// Counts remain on the device, staged into SLM by build_plan. Tiles are
// assigned from a workgroup-wide prefix sum, so finding the expert that owns
// a tile is a binary search over SLM rather than a walk over global memory.
template <
    int MidN,
    int NormalN = 512,
    bool OptimizeUniform = false,
    int TinyN = kTinyN,
    bool Mix = false,
    bool SplitTail = false,
    bool EqualSplit = false>
class Scheduler : private std::conditional_t<
                      OptimizeUniform,
                      UniformFastState,
                      EmptyUniformFastState> {
  using UState = std::
      conditional_t<OptimizeUniform, UniformFastState, EmptyUniformFastState>;

 public:
  constexpr Scheduler(
      PlanStorage plan,
      const int* counts,
      int groups,
      int n,
      MidWindow window,
      int worker,
      int workers,
      bool uniform,
      int split_tail = 0,
      MidMask uniform_mask = {},
      bool flip_uniform = false,
      int k = 0,
      bool use_mask = true)
      : tile_prefix_(plan.tile_prefix),
        row_prefix_(plan.row_prefix),
        scale_prefix_(plan.scale_prefix),
        groups_(groups),
        window_(window),
        uniform_(uniform),
        linear_(worker) {
    if constexpr (OptimizeUniform) {
      UState::equal_mid = equal_mid_tail(groups, n, k);
      UState::allow_equal_split = EqualSplit && groups >= 128;
    }
    normal_n_tiles_ = int((int64_t(n) + NormalN - 1) / NormalN);
    tiny_n_tiles_ = int((int64_t(n) + TinyN - 1) / TinyN);
    mid_n_tiles_ = int((int64_t(n) + MidN - 1) / MidN);
    rows_ = counts[0];
    n_ = n;
    if (!uniform_) {
      total_tiles_ = tile_prefix_[groups_];
      claims_ = split_from_ = total_tiles_;
      if constexpr (SplitTail && MidN * 2 == NormalN) {
        const int64_t split =
            split_tail < total_tiles_ ? split_tail : total_tiles_;
        split_from_ = total_tiles_ - split;
        claims_ = total_tiles_ + split;
      }
      if constexpr (Mix) {
        hot_prefix_ = plan.hot_prefix;
        hot_total_ = hot_prefix_[groups_];
        mixed_ = hot_total_ < total_tiles_ &&
                 hot_total_ * kMixMinHotShareInv >= total_tiles_;
        if (mixed_) return;
      }
      const int64_t first = tile_of(linear_);
      if (first < total_tiles_) {
        int lo = 0, hi = groups_;
        while (lo + 1 < hi) {
          const int mid = (lo + hi) >> 1;
          if (tile_prefix_[mid] <= first)
            lo = mid;
          else
            hi = mid;
        }
        expert_ = lo;
        row_offset_ = row_prefix_[lo];
        scale_offset_ = scale_prefix_[lo];
        rows_ = int(row_prefix_[lo + 1]) - int(row_offset_);
      }
      return;
    }
    const Kind ukind = (OptimizeUniform && use_mask)
                           ? classify_mask(rows_, uniform_mask)
                           : classify(rows_, window_);
    const int n_cols = columns(ukind);
    const int m_tiles = row_tiles(ukind, rows_, allow_equal_split());
    expert_tiles_ = int64_t(m_tiles) * n_cols;
    total_tiles_ = expert_tiles_ * groups_;
    claims_ = split_from_ = total_tiles_;
    uniform_kind_ = ukind;
    if constexpr (OptimizeUniform) {
      if (flip_uniform && !SplitTail && workers > 0) {
        UState::flip_full_waves = uint32_t(total_tiles_ / workers);
        UState::flip_start_wave = UState::flip_full_waves / 2;
        UState::flip_offset = uint32_t(workers - 1 - 2 * worker);
      }
      UState::fast = rows_ > 0 && expert_tiles_ > 0 &&
                     total_tiles_ <= std::numeric_limits<int>::max();
      if (UState::fast) {
        UState::expert_divmod = cutlass::FastDivmod(int(expert_tiles_));
        UState::n_divmod = cutlass::FastDivmod(n_cols);
      }
    }
  }

  constexpr int64_t first_tile() const { return linear_; }

  constexpr Work work_at(int64_t global) {
    if constexpr (!SplitTail) return work_at_tile(global);
    if (global >= claims_) return {-1, 0, 0, 0, 0, {}};
    if (global < split_from_) return work_at_tile(global);
    Work work = work_at_tile(tile_of(global));
    const int half = int((global - split_from_) & 1);
    const Bucket bucket = work.tile.bucket;
    if (bucket == Bucket::Normal256 || bucket == Bucket::Normal192) {
      const int n_tile = 2 * work.n_tile + half;
      if (int64_t(n_tile) * MidN < n_) {
        work.tile.bucket =
            bucket == Bucket::Normal256 ? Bucket::Mid256 : Bucket::Mid192;
        work.n_tile = n_tile;
        return work;
      }
    } else if (!half) {
      return work;
    }
    work.expert = Work::kSkip;
    return work;
  }

 private:
  constexpr bool equal_mid() const {
    if constexpr (OptimizeUniform) return UState::equal_mid;
    return false;
  }

  constexpr bool allow_equal_split() const {
    if constexpr (OptimizeUniform && EqualSplit)
      return UState::allow_equal_split;
    return false;
  }

  constexpr int64_t tile_of(int64_t claim) const {
    if constexpr (!SplitTail) return claim;
    return claim < split_from_ ? claim
                               : split_from_ + ((claim - split_from_) >> 1);
  }

  constexpr Work work_at_tile(int64_t global) {
    if (global >= total_tiles_) return {-1, 0, 0, 0, 0, {}};
    int64_t local = global;
    if (uniform_) {
      if constexpr (OptimizeUniform) {
        if (UState::fast) {
          const uint32_t uglobal = uint32_t(global);
          const bool flip = (UState::uwave >= UState::flip_start_wave) &
                            (UState::uwave < UState::flip_full_waves);
          ++UState::uwave;
          const int src = int(flip ? (uglobal + UState::flip_offset) : uglobal);
          // Pass local ints so no member reference takes the scheduler address.
          int ex = 0, within = 0, m_tile = 0, n_tile = 0;
          UState::expert_divmod(ex, within, src);
          UState::n_divmod(m_tile, n_tile, within);
          return {
              ex,
              rows_,
              n_tile,
              int64_t(ex) * rows_,
              int64_t(ex) * padded_rows(rows_),
              row_tile(
                  uniform_kind_,
                  rows_,
                  m_tile,
                  equal_mid(),
                  allow_equal_split())};
        }
      }
      const int ex = int(global / expert_tiles_);
      local = global - int64_t(ex) * expert_tiles_;
      const int n_tiles = columns(uniform_kind_);
      return {
          ex,
          rows_,
          int(local % n_tiles),
          int64_t(ex) * rows_,
          int64_t(ex) * padded_rows(rows_),
          row_tile(
              uniform_kind_,
              rows_,
              int(local / n_tiles),
              equal_mid(),
              allow_equal_split())};
    } else if (Mix && mixed_) {
      const int64_t hot_before = global * hot_total_ / total_tiles_;
      const bool hot = (global + 1) * hot_total_ / total_tiles_ > hot_before;
      const int64_t index = hot ? hot_before : global - hot_before;
      int lo = 0, hi = groups_;
      while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (sequence_prefix(hot, mid) <= index)
          lo = mid;
        else
          hi = mid;
      }
      expert_ = lo;
      row_offset_ = row_prefix_[lo];
      scale_offset_ = scale_prefix_[lo];
      rows_ = int(row_prefix_[lo + 1]) - int(row_offset_);
      local = index - sequence_prefix(hot, lo);
    } else {
      int lo = expert_;
      if (!(tile_prefix_[lo] <= global && global < tile_prefix_[lo + 1])) {
        int hi = groups_;
        while (lo + 1 < hi) {
          const int mid = (lo + hi) >> 1;
          if (tile_prefix_[mid] <= global)
            lo = mid;
          else
            hi = mid;
        }
        expert_ = lo;
        row_offset_ = row_prefix_[lo];
        scale_offset_ = scale_prefix_[lo];
        rows_ = int(row_prefix_[lo + 1]) - int(row_offset_);
      }
      local = global - tile_prefix_[lo];
    }
    const Kind kind = classify(rows_, window_);
    const int n_tiles = columns(kind);
    return {
        expert_,
        rows_,
        int(local % n_tiles),
        row_offset_,
        scale_offset_,
        row_tile(
            kind,
            rows_,
            int(local / n_tiles),
            equal_mid(),
            allow_equal_split())};
  }

  constexpr int64_t sequence_prefix(bool hot, int expert) const {
    return hot ? hot_prefix_[expert]
               : int64_t(tile_prefix_[expert]) - hot_prefix_[expert];
  }

  constexpr int columns(Kind kind) const {
    if (kind == Kind::Tiny) return tiny_n_tiles_;
    return kind == Kind::Mid ? mid_n_tiles_ : normal_n_tiles_;
  }

  const int32_t* tile_prefix_;
  const int32_t* row_prefix_;
  const int32_t* scale_prefix_;
  const int32_t* hot_prefix_ = nullptr;
  bool mixed_ = false;
  int64_t hot_total_ = 0;
  int groups_;
  MidWindow window_;
  bool uniform_;
  int rows_ = 0, expert_ = 0;
  int64_t linear_;
  int normal_n_tiles_, mid_n_tiles_, tiny_n_tiles_;
  int64_t expert_tiles_ = 0, total_tiles_ = 0;
  int64_t claims_ = 0, split_from_ = 0;
  int n_ = 0;
  int64_t row_offset_ = 0, scale_offset_ = 0;
  Kind uniform_kind_ = Kind::Empty;
};

// Row tiles of the whole-N launch (launch_greedy_whole_n), whose one N tile
// covers the output width, so an expert's tiles are its row tiles alone. Rows
// are peeled B3 at a time and the remainder takes the smallest of B0 < B1 <
// B2 < B3 that covers it. Tile offsets stay multiples of B3, which keeps the
// Aligned scale pipeline's scale origins aligned.
template <int B0, int B1, int B2, int B3>
struct WholeNRows {
  static_assert(B0 < B1 && B1 < B2 && B2 < B3);
  static constexpr int Large = B3;
  static constexpr int tiles(int rows) {
    return rows <= 0 ? 0 : (rows + Large - 1) / Large;
  }
  static constexpr int height(int rem) {
    return rem <= B0 ? B0 : rem <= B1 ? B1 : rem <= B2 ? B2 : B3;
  }
};

// Finds a tile's expert by the same sticky binary search over the SLM tile
// prefix as Scheduler, on a plan scanned with WholeNRows::tiles. The tile's
// bucket field is unused: the launcher picks the policy by height.
template <class Rows, bool SplitTail = false>
class WholeNScheduler {
 public:
  constexpr WholeNScheduler(PlanStorage plan, int groups, int split_tail = 0)
      : plan_(plan), groups_(groups), total_tiles_(plan.tile_prefix[groups]) {
    const int64_t split = split_tail < total_tiles_ ? split_tail : total_tiles_;
    split_from_ = total_tiles_ - split;
    claims_ = total_tiles_ + split;
  }

  // Split tiles run 64 rows + the rest (64-row origins keep A scales aligned).
  constexpr Work work_at(int64_t global) {
    if constexpr (!SplitTail) return work_at_tile(global);
    if (global >= claims_) return {-1, 0, 0, 0, 0, {}};
    if (global < split_from_) return work_at_tile(global);
    const int64_t j = global - split_from_;
    Work work = work_at_tile(split_from_ + (j >> 1));
    const int half = int(j & 1);
    const int height = work.tile.height;
    if (height > 64) {
      work.tile.offset += half * 64;
      work.tile.height = half ? height - 64 : 64;
    } else if (half) {
      work.expert = Work::kSkip;
    }
    return work;
  }

 private:
  constexpr Work work_at_tile(int64_t global) {
    if (global >= total_tiles_) return {-1, 0, 0, 0, 0, {}};
    int lo = expert_;
    if (!(plan_.tile_prefix[lo] <= global &&
          global < plan_.tile_prefix[lo + 1])) {
      int hi = groups_;
      while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (plan_.tile_prefix[mid] <= global)
          lo = mid;
        else
          hi = mid;
      }
      expert_ = lo;
    }
    const int row0 = plan_.row_prefix[lo];
    const int rows = plan_.row_prefix[lo + 1] - row0;
    const int offset = int(global - plan_.tile_prefix[lo]) * Rows::Large;
    const int rem = rows - offset;
    const int height = rem >= Rows::Large ? Rows::Large : Rows::height(rem);
    return {
        lo,
        rows,
        0,
        int64_t(row0),
        int64_t(plan_.scale_prefix[lo]),
        {Bucket::Normal256, offset, height}};
  }

  PlanStorage plan_;
  int groups_;
  int64_t total_tiles_, claims_, split_from_;
  int expert_ = 0;
};

}  // namespace gpu::cutlass_kernel::grouped_gemm::greedy
