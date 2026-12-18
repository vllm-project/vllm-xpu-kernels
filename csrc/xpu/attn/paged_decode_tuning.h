#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

// Paged decode tuning for XE3P (calibrated on CRI): head_dim 128/256 with
// 64-token KV tiles, for 16-bit (bf16/fp16) Q/KV, fp8 KV with a 16-bit query
// and full fp8. Shared by the host split heuristic (flash_api.cpp) and the
// kernel launcher (xe_3/paged_decode.hpp) so both agree on the concurrency.
//
// Decode streams K/V from DRAM, and CRI loses bandwidth when too many
// work-groups per Xe core stream different KV heads at once (16-bit head_dim
// 256 reaches ~92% of peak with two streams per Xe core, ~60% with eight).
// The launcher reserves SLM to cap work-groups per Xe core, and the host picks
// the split count that fills and balances the capped slots.
namespace vllm::xpu::paged_decode_tuning {

enum class Precision : int {
  k16Bit,    // bf16/fp16 Q and KV
  kFullFp8,  // fp8 Q and KV (fp8 MMAs)
  kFp8KV,    // bf16/fp16 Q, fp8 KV (converted to 16-bit in registers)
};

// The calibration is in 64-token KV tiles, so it applies only to kernels whose
// KV tile (TileShapeQK's KV extent) matches. Retune before adding a tile size.
constexpr int kCalibratedKvTile = 64;

// Whether a decode kernel with this head-size bucket and KV tile is tuned.
constexpr bool is_tuned(int head_dim, int kv_tile) {
  return (head_dim == 128 || head_dim == 256) && kv_tile == kCalibratedKvTile;
}

// Sequences shorter than this many KV tiles are not split (the kernel uses it
// as XeFMHAFwdSplitKVKernel::kMinBlocksForSplit).
constexpr int kMinTilesForSplit = 4;

// Fitted to exhaustive occupancy and split sweeps on CRI. Streams are KV heads
// streamed concurrently per Xe core; fp8 tiles carry half the bytes of 16-bit
// ones, so they need more streams to saturate DRAM.
struct Calibration {
  int cap_streams;    // occupancy cap; 0 = no cap
  int split_streams;  // streams the split model fills
  int sat_streams;    // grids with this many streams are not split
  int reduce_tiles;   // split-K reduction cost per 8-row q-tile, in KV tiles
};

constexpr Calibration calibration(int head_dim, Precision prec) {
  const bool hd128 = head_dim <= 128;
  if (prec == Precision::kFullFp8) {
    return hd128 ? Calibration{6, 4, 4, 2} : Calibration{4, 3, 2, 1};
  }
  if (prec == Precision::kFp8KV) {
    // head_dim 128 was slower with any cap.
    return hd128 ? Calibration{0, 6, 4, 2} : Calibration{4, 4, 4, 2};
  }
  return hd128 ? Calibration{4, 3, 3, 4} : Calibration{2, 2, 2, 2};
}

// Work-groups per Xe core for the launcher's SLM-based occupancy cap, or 0 for
// no cap. wgs_per_kv_head is the launch grid's q-tile count: the q-tiles of a
// KV head re-read the same K/V (mostly from L2), so the cap scales with it.
// The cap pays off when work-groups stream many KV tiles, or when a grid of
// <= 4-subgroup work-groups is several capped waves deep (for fp8 KV only from
// four tiles per work-group). Small grids of short work-groups are latency
// bound and keep every slot.
inline int occupancy_cap(
    int head_dim,
    Precision prec,
    int64_t tiles_per_wg,
    int64_t num_wgs,
    int num_xe_cores,
    int wgs_per_kv_head,
    int subgroups_per_wg) {
  const int streams = calibration(head_dim, prec).cap_streams;
  if (streams <= 0) return 0;
  // Each subgroup takes one of the 32 hardware threads of an Xe core (256-GRF
  // mode).
  const int max_wgs = std::max(1, 32 / std::max(1, subgroups_per_wg));
  const int wgs = std::clamp(streams * wgs_per_kv_head, 1, max_wgs);
  const bool deep_grid = subgroups_per_wg <= 4 &&
                         (prec != Precision::kFp8KV || tiles_per_wg >= 4) &&
                         num_wgs >= 4 * int64_t{num_xe_cores} * wgs;
  return (tiles_per_wg >= 8 || deep_grid) ? wgs : 0;
}

// Split count for uniform-length decode: minimise, in KV-tile units,
//   waves(s) * (ceil(kv_tiles / s) + 2) + (s > 1 ? reduce_cost(s) : 0)
// where waves(s) = ceil(batch * num_heads_kv * s / slots), slots is
// split_streams per Xe core and 2 is the fixed per-work-group cost (Q load,
// epilogue, partial write). This fills an under-occupied GPU with splits only
// while the extra parallelism pays for the reduction; ties keep fewer splits.
inline int num_splits(
    int head_dim,
    Precision prec,
    int batch,
    int num_heads_q,
    int num_heads_kv,
    int kv_tiles,
    int num_xe_cores) {
  if (kv_tiles < kMinTilesForSplit) return 1;
  const Calibration cal = calibration(head_dim, prec);
  // GQA group size in 8-row q-tiles.
  const int q_tiles = std::max(1, (num_heads_q / num_heads_kv + 7) / 8);

  // A grid that already fills the GPU is balanced by the hardware dispatcher;
  // splitting it only adds the reduction. Short head_dim-256 sequences (<= 16
  // tiles) saturate earlier: 16-bit at one stream per Xe core, fp8 KV on the
  // 16-row tile at two.
  int sat_streams = cal.sat_streams;
  if (head_dim > 128 && kv_tiles <= 16) {
    if (prec == Precision::k16Bit) sat_streams = 1;
    if (prec == Precision::kFp8KV && q_tiles > 1) sat_streams = 2;
  }
  const int64_t streams = int64_t{batch} * num_heads_kv;
  if (streams >= int64_t{num_xe_cores} * sat_streams) return 1;

  // Costs are in half-tile units: full fp8 head_dim 256 on the 8-row tile also
  // pays half a tile per split.
  const int64_t slots =
      std::max<int64_t>(1, int64_t{num_xe_cores} * cal.split_streams);
  const int64_t reduce_cost = 2 * int64_t{cal.reduce_tiles} * q_tiles;
  const int64_t split_cost =
      (prec == Precision::kFullFp8 && head_dim > 128 && q_tiles == 1) ? 1 : 0;
  int best_splits = 1;
  int64_t best_cost = std::numeric_limits<int64_t>::max();
  // At most 32 splits, within every tuned kernel's max_num_kv_splits.
  for (int s = 1; s <= std::min(32, kv_tiles); ++s) {
    const int64_t waves = (streams * s + slots - 1) / slots;
    const int64_t cost = 2 * waves * ((kv_tiles + s - 1) / s + 2) +
                         (s > 1 ? reduce_cost + split_cost * s : 0);
    if (cost < best_cost) {
      best_cost = cost;
      best_splits = s;
    }
  }
  // fp8 KV on the head_dim-256 16-row tile (8-subgroup work-groups) streams
  // best with 3/4 of the modelled splits once each split covers two KV tiles.
  if (prec == Precision::kFp8KV && head_dim > 128 && q_tiles == 2 &&
      best_splits >= 4 && kv_tiles >= 2 * best_splits) {
    best_splits = best_splits * 3 / 4;
  }
  return best_splits;
}

// ---------------------------------------------------------------------------
// R6 Phase A: int4-calibrated split-K (NOT a call-through to num_splits).
// Deep-only: protect short KEY (STOP_SPLITK_KEY). Conservative attempt #1.
// ---------------------------------------------------------------------------
constexpr int kInt4DeepTokens = 8192;
constexpr int kInt4DeepTiles = 2 * kMinTilesForSplit;  // 8
constexpr int kInt4MaxSplits = 4;  // hard cap (fp16 allows 32)

/// Int4 Cute decode splitter. Returns 1 unless seq is deep and the grid is
/// under-occupied. Prefer fewer splits than fp16 (per-tile dequant FE tax).
inline int num_splits_int4(
    int /*head_dim*/,
    int batch,
    int /*num_heads_q*/,
    int num_heads_kv,
    int seqlen_k,
    int kv_tiles,
    int num_xe_cores) {
  // Deep gate: short / KEY-length contexts stay splits=1.
  if (seqlen_k < kInt4DeepTokens) return 1;
  if (kv_tiles < kInt4DeepTiles) return 1;

  const int cores = std::max(1, num_xe_cores);
  const int64_t streams =
      int64_t{std::max(1, batch)} * std::max(1, num_heads_kv);
  // Already fills Xe cores → splitting only adds ReduceSplitK.
  if (streams >= int64_t{cores}) return 1;

  // Int4-aware: coarser than fp16 (/12) → fewer splits (/16).
  int splits_bw = std::max(1, kv_tiles / 16);
  int splits_par =
      std::max(1, static_cast<int>((int64_t{cores} + streams - 1) / streams));
  int splits = std::max(splits_bw, splits_par);

  splits = std::min(splits, kInt4MaxSplits);
  splits = std::min(splits, std::max(1, kv_tiles));
  // Keep ≥ kMinTilesForSplit tiles per split when possible.
  int max_by_tiles = std::max(1, kv_tiles / kMinTilesForSplit);
  splits = std::min(splits, max_by_tiles);
  return std::max(1, splits);
}

}  // namespace vllm::xpu::paged_decode_tuning
