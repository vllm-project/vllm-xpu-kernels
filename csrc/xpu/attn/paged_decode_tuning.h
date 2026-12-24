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
  int sat_quarters;   // grids with sat_quarters / 4 streams are not split
  int reduce_tiles;   // split-K reduction cost per 8-row q-tile, in KV tiles
};

constexpr Calibration calibration(int head_dim, Precision prec) {
  const bool hd128 = head_dim <= 128;
  if (prec == Precision::kFullFp8) {
    return hd128 ? Calibration{6, 4, 16, 2} : Calibration{4, 3, 8, 1};
  }
  if (prec == Precision::kFp8KV) {
    // head_dim 128 was slower with any cap.
    return hd128 ? Calibration{0, 6, 16, 2} : Calibration{4, 4, 16, 2};
  }
  return hd128 ? Calibration{2, 2, 6, 4} : Calibration{2, 2, 8, 2};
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
    int subgroups_per_wg,
    int64_t kv_token_stride_bytes = 0) {
  int streams = calibration(head_dim, prec).cap_streams;
  // Narrow-stride (< 4 KB) 16-bit head_dim <= 128 on 8-subgroup packed
  // q32/q64 tiles (max 4 WGs/Xe core) runs uncapped; wide token-major caches
  // (>= 4 KB stride, e.g. 8 KV heads packed [K, V] in LBNHC) keep the 2-stream
  // cap to avoid DRAM bank thrashing.
  if (prec == Precision::k16Bit && head_dim <= 128 && subgroups_per_wg >= 8 &&
      kv_token_stride_bytes < 4096) {
    streams = 4;
  }
  if (streams <= 0) return 0;
  // Each subgroup takes one of the 32 hardware threads of an Xe core (512-GRF
  // mode on XE3P / 256-GRF mode on XE2). When the target concurrency already
  // meets or exceeds the hardware thread limit, reserving SLM cannot reduce
  // occupancy further and only shrinks the unified L1 cache.
  const int max_wgs = std::max(1, 32 / std::max(1, subgroups_per_wg));
  if (streams * wgs_per_kv_head >= max_wgs) return 0;
  const int wgs = std::clamp(streams * wgs_per_kv_head, 1, max_wgs);
  // A 16-bit grid that already fits in a single capped wave (num_wgs <=
  // cores * wgs, e.g. 64 WGs on 32 cores at cap_streams=2) avoids reserving
  // 64 KiB of dummy SLM per WG, keeping the unified L1 cache free for large
  // 16-bit KV tiles (D=256 needs 64 KiB/WG for K+V). Likewise, a grid of short
  // work-groups (<= 16 KV tiles), full-FP8 (D=128/256), or narrow-stride
  // (< 4 KB) 16-bit head_dim <= 128 at most 1.5 capped waves deep (and fitting
  // inside one hardware wave) runs in one wave uncapped without DRAM thrashing,
  // avoiding partial-wave tails (16-bit head_dim 256, 80 WGs of 16 tiles on
  // 32 Xe cores run about 13% faster uncapped than at 2 per Xe core).
  if (prec == Precision::k16Bit && num_wgs <= int64_t{num_xe_cores} * wgs) {
    return 0;
  }
  if ((tiles_per_wg <= 16 || prec == Precision::kFullFp8 ||
       (prec == Precision::k16Bit && head_dim <= 128 &&
        kv_token_stride_bytes < 4096)) &&
      2 * num_wgs <= 3 * int64_t{num_xe_cores} * wgs &&
      num_wgs <= int64_t{num_xe_cores} * max_wgs) {
    return 0;
  }
  const bool deep_grid = subgroups_per_wg <= 4 &&
                         (prec != Precision::kFp8KV || tiles_per_wg >= 4) &&
                         num_wgs >= 4 * int64_t{num_xe_cores} * wgs;
  return (tiles_per_wg >= 8 || deep_grid) ? wgs : 0;
}

// Full fp8 head_dim 128 on the 16/32/64-row tiles: 16 Q rows per subgroup
// read K/V once per work-group on throughput-bound grids, while 8 Q rows per
// subgroup halve per-subgroup serial work on latency-bound grids (<= 4
// work-groups per Xe core).
constexpr bool split_q_rows(int64_t num_wgs, int num_xe_cores) {
  return num_wgs <= 4 * int64_t{num_xe_cores};
}

// Split count for uniform-length decode: minimise, in KV-tile units,
//   waves(s) * (ceil(kv_tiles / s) + 2) + (s > 1 ? reduce_cost(s) : 0)
// where waves(s) = ceil(batch * num_heads_kv * s / slots), slots is
// split_streams per Xe core and 2 is the fixed per-work-group cost (Q load,
// epilogue, partial write). This fills an under-occupied GPU with splits only
// while the extra parallelism pays for the reduction; ties keep fewer splits.
// kv_token_stride_bytes is the distance between consecutive tokens of one KV
// head in the cache (num_heads_kv * head_dim * element size when token-major).
// q32_q64_tile says the launcher runs the packed 32/64-row head_dim-128 tiles
// (paged_decode_xe3.cpp decides; the env switch, compiled tuples, mask flags
// and dtypes all gate them), so their wave model applies only when they launch.
inline int num_splits(
    int head_dim,
    Precision prec,
    int batch,
    int num_heads_q,
    int num_heads_kv,
    int kv_tiles,
    int num_xe_cores,
    int64_t kv_token_stride_bytes,
    bool q32_q64_tile = false) {
  if (kv_tiles < kMinTilesForSplit) return 1;
  const Calibration cal = calibration(head_dim, prec);
  // GQA group size in 8-row q-tiles.
  const int q_tiles = std::max(1, (num_heads_q / num_heads_kv + 7) / 8);

  // A grid that already fills the GPU is balanced by the hardware dispatcher;
  // splitting it only adds the reduction. Thresholds are in quarter streams
  // per Xe core. Head_dim 256 saturates earlier than calibrated for short
  // sequences (<= 16 tiles): at one stream per Xe core for 16-bit and at two
  // for fp8 KV on the 16-row tile. Long sequences with fp8 KV on the 8-row
  // tile keep the calibrated four: Qwen3.8 (24 Q / 4 KV heads) at 16-24
  // sequences of 8K-33K tokens decodes 8-29% faster with the modelled 2-8
  // splits than unsplit. 16-bit on the 8-row tile splits long
  // sequences up to four streams per Xe core as well: just above two, the
  // capped grid ends in a mostly empty wave (Qwen3.8 at 20 sequences of
  // 2K-32K tokens: 9-14% faster with 2-4 splits). 16-bit head_dim 128
  // reaches the DRAM peak from 1.5 streams per Xe core, or from 1.75 when a
  // KV head's tokens are more than 1 KB apart (8 KV heads in a token-major
  // cache: each stream reads 256-byte pieces of the token rows). Splitting
  // it further only fragments the reads and adds the reduction
  // (Qwen3-30B-A3B at TP4, 8 Q / 1 KV head, 58 sequences of 3.5K-5K tokens
  // ran 14-17% slower with 3 splits).
  // Packed speculative decode folds spec_q_len positions into the rows:
  // on the head_dim-256 16-row tile (q_tiles > 1), each KV-head stream
  // launches wgs_per_kv_head = (q_tiles + 1) / 2 8-subgroup work-groups, so
  // fp8 KV fills its 4 work-group slots per Xe core in proportionally fewer
  // streams.
  //
  // 16-bit Q with 17..64 rows per KV head (q_tiles 3..8) runs on the
  // head_dim-256 32/64-row tiles instead (paged_decode_xe3.cpp): one
  // work-group per KV head, the stream this model counts, so neither the
  // wgs_per_kv_head rule nor the 3/4 rule below applies there. q_tiles stays
  // in 8-row units: the split-K reduction still scales with the rows.
  // VLLM_XPU_DECODE_Q32=0, or a build without those tuples, runs these rows
  // on the 16-row tile with the same split counts. Full fp8 on the 64-row
  // tile (33..64 rows) is planned in flash_api.cpp get_num_splits instead.
  const bool row_tile_32_64 = head_dim == 256 && prec != Precision::kFullFp8 &&
                              q_tiles > 2 && q_tiles <= 8;
  // At head_dim <= 128 with 17..64 rows per KV head (q_tiles 3..8), 16-bit Q
  // and full fp8 alike run on the single-WG q32/q64 tiles when q32_q64_tile is
  // set: up to 4 work-groups per Xe core (8 of its 32 hardware threads each),
  // or fewer when the launcher caps occupancy (occupancy_cap with one
  // work-group per KV head, e.g. 2 for 16-bit Q/KV with >= 4 KB token
  // strides). Full fp8 switches to 4-subgroup work-groups (16 Q rows per
  // subgroup, up to 6 per Xe core under its cap) once the grid exceeds 4
  // work-groups per Xe core (split_q_rows). The wave slots follow the layout
  // and cap the launcher applies at each split count, including its
  // short-grid exceptions. Grids between whole waves (e.g. B=20,28 x 8 KV
  // heads = 160,224 streams on 128 slots) end in a partial wave when unsplit,
  // so keep splitting fractional waves below 8 streams per Xe core; grids of
  // whole unsplit waves are not split.
  const bool hd128_q32_q64 =
      q32_q64_tile && head_dim <= 128 && q_tiles > 2 && q_tiles <= 8;
  int sat_quarters = cal.sat_quarters;
  if (head_dim > 128) {
    if (kv_tiles <= 16) {
      if (prec == Precision::k16Bit) sat_quarters = 4;
      if (prec == Precision::kFp8KV && q_tiles > 1) sat_quarters = 8;
    } else if (prec == Precision::k16Bit && q_tiles == 1) {
      sat_quarters = 16;
    } else if (prec == Precision::kFp8KV && q_tiles > 2 && !row_tile_32_64) {
      const int wgs_per_kv_head = (q_tiles + 1) / 2;
      sat_quarters = std::max(4, sat_quarters / wgs_per_kv_head);
    }
  } else if (hd128_q32_q64) {
    sat_quarters = 32;
  } else if (prec == Precision::k16Bit && kv_token_stride_bytes > 1024) {
    sat_quarters = 7;
  }
  const int64_t streams = int64_t{batch} * num_heads_kv;
  // Concurrent work-group slots with s splits.
  // - For narrow-stride (< 4 KB) 16-bit head_dim <= 128, 2 streams/Xe-core
  //   fills the GPU cleanly when streams <= num_xe_cores; for 1..1.75
  //   streams/core, 1 split leaves a 2:1 core imbalance, so allow up to 3
  //   streams/core to balance with 2 splits.
  // - For non-q32/q64 full-FP8 head_dim <= 128, split_streams=4 keeps small
  //   latency-bound grids within split_q_rows (<= 4 WGs/core); once streams >
  //   2/core (e.g. 68 streams on 32 cores), align to cap_streams=6 (192 slots)
  //   capped to one wave so grids pick 2 splits instead of overshooting to 5.
  const auto split_slots = [&](int s) -> int64_t {
    const int64_t tiles_per_wg = (int64_t{kv_tiles} + s - 1) / s;
    int per_core = cal.split_streams;
    if (prec == Precision::k16Bit && head_dim <= 128 &&
        streams > num_xe_cores && kv_token_stride_bytes < 4096) {
      per_core = 3;
    } else if (
        prec == Precision::kFullFp8 && head_dim <= 128 && !hd128_q32_q64 &&
        streams > 2 * int64_t{num_xe_cores}) {
      per_core = cal.cap_streams;
    }
    if (hd128_q32_q64) {
      const int subgroups = (prec == Precision::kFullFp8 &&
                             !split_q_rows(streams * s, num_xe_cores))
                                ? 4
                                : 8;
      const int max_wgs = 32 / subgroups;
      const int cap = occupancy_cap(
          head_dim,
          prec,
          tiles_per_wg,
          streams * s,
          num_xe_cores,
          1,
          subgroups,
          kv_token_stride_bytes);
      per_core = cap > 0 ? std::min(cap, max_wgs) : max_wgs;
    } else if (
        prec == Precision::k16Bit && head_dim <= 128 &&
        kv_token_stride_bytes >= 4096) {
      // The 8/16-row tiles (4 subgroups, ceil(rows / 16) work-groups per KV
      // head) under the launcher's wide-stride cap of 2 streams per Xe core.
      const int wgs_per_kv_head = (q_tiles + 1) / 2;
      const int cap = occupancy_cap(
          head_dim,
          prec,
          tiles_per_wg,
          streams * s * wgs_per_kv_head,
          num_xe_cores,
          wgs_per_kv_head,
          4,
          kv_token_stride_bytes);
      if (cap > 0) {
        per_core = std::min(per_core, std::max(1, cap / wgs_per_kv_head));
      }
    }
    return std::max<int64_t>(1, int64_t{num_xe_cores} * per_core);
  };
  const int64_t slots = split_slots(1);
  if (hd128_q32_q64 && streams >= slots && streams % slots == 0) return 1;
  if (4 * streams >= int64_t{num_xe_cores} * sat_quarters) return 1;

  // Costs are in half-tile units: full fp8 head_dim 256 on the 8-row tile also
  // pays half a tile per split. ReduceSplitK launches batch * num_heads_q WGs
  // in parallel (~16 2-SG WGs per Xe core = 512 WGs/wave on 32-core CRI), so
  // on small-batch q32/q64 shapes the reduction cost stays near one wave rather
  // than scaling linearly with q_tiles (avoiding sp=1 under-splitting on
  // B=1..3 C=1024 q64 shapes like 20/2x128 Q=4 and 16/1x128 Q=4).
  const int64_t reduce_wave_wgs = 16 * int64_t{num_xe_cores};
  const int64_t reduce_q_scale =
      (hd128_q32_q64 && int64_t{batch} * num_heads_q <= 2 * reduce_wave_wgs)
          ? std::min<int64_t>(
                q_tiles,
                std::max<int64_t>(
                    2,
                    (int64_t{batch} * num_heads_q + reduce_wave_wgs / 2 - 1) /
                        (reduce_wave_wgs / 2)))
          : int64_t{q_tiles};
  const int64_t reduce_cost = 2 * int64_t{cal.reduce_tiles} * reduce_q_scale;
  const int64_t split_cost =
      (prec == Precision::kFullFp8 && head_dim > 128 && q_tiles == 1) ? 1 : 0;
  // At most 32 splits, within every tuned kernel's max_num_kv_splits.
  int max_splits = std::min(32, kv_tiles);
  // 16-bit head_dim 128 (and mid-sized non-q32/q64 full-FP8 head_dim 128 with
  // > 2 streams per Xe core) saturates DRAM within one wave of slots, so a
  // deeper grid streams no faster: extra splits only add waves and reduction
  // work.
  if (!hd128_q32_q64 && ((prec == Precision::k16Bit && head_dim <= 128) ||
                         (prec == Precision::kFullFp8 && head_dim <= 128 &&
                          streams > 2 * int64_t{num_xe_cores}))) {
    max_splits = static_cast<int>(std::clamp<int64_t>(
        slots / std::max<int64_t>(1, streams), 1, max_splits));
  }
  int best_splits = 1;
  int64_t best_cost = std::numeric_limits<int64_t>::max();
  for (int s = 1; s <= max_splits; ++s) {
    const int64_t s_slots = split_slots(s);
    const int64_t waves = (streams * s + s_slots - 1) / s_slots;
    const int64_t cost = 2 * waves * ((kv_tiles + s - 1) / s + 2) +
                         (s > 1 ? reduce_cost + split_cost * s : 0);
    if (cost < best_cost) {
      best_cost = cost;
      best_splits = s;
    }
  }
  // fp8 KV on the head_dim-256 16-row tile (8-subgroup work-groups) streams
  // best with 3/4 of the modelled splits once each split covers two KV tiles.
  if (prec == Precision::kFp8KV && head_dim > 128 && q_tiles >= 2 &&
      !row_tile_32_64 && best_splits >= 4 && kv_tiles >= 2 * best_splits) {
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
