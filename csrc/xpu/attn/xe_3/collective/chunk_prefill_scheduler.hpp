/***************************************************************************************************
 * Copyright (c) 2024 - 2025 Codeplay Software Ltd. All rights reserved.
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"
#include "cutlass/kernel_hardware_info.h"

namespace cutlass::fmha::kernel {
// Arch-tagged inline namespace: gives these definitions a mangled name
// distinct from the other Xe architecture's identically named copies,
// while leaving name lookup (cutlass::fmha::...) unchanged.
inline namespace vllm_xpu_xe3 {

template <bool Causal, bool QFastest = false>
struct XeFHMAIndividualTileScheduler {
  struct Params {
    dim3 grid;
    FastDivmod divmod_num_heads;
  };

  bool valid_ = true;
  Params params;

  CUTLASS_DEVICE
  XeFHMAIndividualTileScheduler(Params const& params) : params(params) {}

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape,
      KernelHardwareInfo hw_info,
      TileShape const& tile_shape) {
    using namespace cute;

    dim3 grid;
    if constexpr (Causal && !QFastest) {
      grid = dim3(
          size(ceil_div(shape.head_size_vo, get<1>(tile_shape))),  // V
          size(shape.batch * shape.num_heads_q),                   // (h, b)
          size(ceil_div(shape.seq_len_qo, get<0>(tile_shape))));   // Q
    } else {
      grid = dim3(
          size(ceil_div(shape.head_size_vo, get<1>(tile_shape))),  // V
          size(ceil_div(shape.seq_len_qo, get<0>(tile_shape))),    // Q
          size(shape.batch * shape.num_heads_q));  // (h,b) -- split later
    }
    return Params{grid, {shape.num_heads_q}};
  }

  template <int Num_SGs>
  static dim3 get_grid_shape(Params const& params) {
    return params.grid;
  }

  CUTLASS_DEVICE
  bool is_valid() { return valid_; }

  CUTLASS_DEVICE
  auto get_block_coord() {
    using namespace cute;

    int head, idx_b;
    if constexpr (Causal && !QFastest) {
      // Causal: (V, (h,b), Q)
      idx_b = BlockIdxY();
      params.divmod_num_heads(idx_b, head, idx_b);
      // Reverse Q dispatch order for causal
      int q_tile = params.grid.z - 1 - BlockIdxZ();
      return make_coord(q_tile, BlockIdxX(), head, idx_b);
    } else if constexpr (Causal) {
      // (V, Q, (h,b)): a head's Q tiles run together, heaviest first.
      idx_b = BlockIdxZ();
      params.divmod_num_heads(idx_b, head, idx_b);
      int q_tile = params.grid.y - 1 - BlockIdxY();
      return make_coord(q_tile, BlockIdxX(), head, idx_b);
    } else {
      // Non-causal: (V, Q, (h,b))
      idx_b = BlockIdxZ();
      params.divmod_num_heads(idx_b, head, idx_b);
      return make_coord(BlockIdxY(), BlockIdxX(), head, idx_b);
    }
  }

  CUTLASS_DEVICE
  XeFHMAIndividualTileScheduler& operator++() {
    valid_ = false;
    return *this;
  }
};

// Persistent tile scheduler (non-causal). One WG per resident slot, static
// round-robin.
struct XeFHMAPersistentTileScheduler {
  static constexpr bool kPersistent = true;
  struct Params {
    int total_tiles;
    int hw_threads;  // device HW threads at this GRF mode (0 = unknown)
    int forced_wgs;  // VLLM_XPU_FMHA_PERSIST_WGS override (0 = auto)
    int v_blocks;    // plain ints: FastDivmod lowers to llvm.umulh, which
                     // llvm-spirv rejects here
    int q_blocks;
    int num_heads;
  };
  Params params;
  int tile_ = 0;
  int stride_ = 1;

  CUTLASS_DEVICE
  XeFHMAPersistentTileScheduler(Params const& params) : params(params) {
    tile_ = int(BlockIdxX());
    stride_ = int(GridDimX());
  }

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape,
      KernelHardwareInfo hw_info,
      TileShape const& tile_shape) {
    using namespace cute;
    int vb = size(ceil_div(shape.head_size_vo, get<1>(tile_shape)));
    int qb = size(ceil_div(shape.seq_len_qo, get<0>(tile_shape)));
    int hb = shape.batch * shape.num_heads_q;
    int forced = 0;
    if (const char* e = std::getenv("VLLM_XPU_FMHA_PERSIST_WGS"))
      forced = std::atoi(e);
    return Params{
        vb * qb * hb, hw_info.sm_count, forced, vb, qb, shape.num_heads_q};
  }

  template <int Num_SGs>
  static dim3 get_grid_shape(Params const& params) {
    int resident = params.forced_wgs > 0   ? params.forced_wgs
                   : params.hw_threads > 0 ? params.hw_threads / Num_SGs
                                           : 64;
    return dim3(cute::max(1, cute::min(params.total_tiles, resident)), 1, 1);
  }

  CUTLASS_DEVICE bool is_valid() { return tile_ < params.total_tiles; }
  CUTLASS_DEVICE bool has_next() {
    return tile_ + stride_ < params.total_tiles;
  }

  CUTLASS_DEVICE auto decode(int t) {
    using namespace cute;
    int v = t % params.v_blocks, rest = t / params.v_blocks;
    int q = rest % params.q_blocks, hb = rest / params.q_blocks;
    int h = hb % params.num_heads, b = hb / params.num_heads;
    return make_coord(q, v, h, b);
  }
  CUTLASS_DEVICE auto get_block_coord() { return decode(tile_); }
  CUTLASS_DEVICE auto get_next_block_coord() { return decode(tile_ + stride_); }

  CUTLASS_DEVICE
  XeFHMAPersistentTileScheduler& operator++() {
    tile_ += stride_;
    return *this;
  }
};

// Work item for compact grid dispatch: each WG reads one entry
struct DecodeWorkItem {
  int seq_idx;        // which sequence (batch index)
  int kv_tile_start;  // starting KV tile index (absolute, not per-split)
  int kv_tile_count;  // number of KV tiles this WG processes
  int split_idx;      // which split within this seq (for Oaccum indexing)
};

struct DecodeTileScheduler {
  struct Params {
    dim3 grid;
    FastDivmod divmod_num_heads;
    FastDivmod divmod_batch;
    int num_kv_splits_ = -1;
    // Compact grid mode: work_list[total_wgs] lookup table
    const DecodeWorkItem* work_list = nullptr;
    int total_wgs = 0;  // = sum(splits_per_seq) per head
    // Split path grid order. false: flat = (split * batch + b) * heads + head.
    // true: flat = (b * splits + split) * heads + head, which keeps the active
    // work-groups of a batch padded with empty sequences (CUDA-graph padding)
    // contiguous and spread over all Xe cores. divmod_batch must then divide
    // by splits * heads (see set_split_seq_major).
    bool split_seq_major = false;
    // Persistent grid mode: original logical grid.z when launched with a
    // capped grid.z (0 = non-persistent, one work item per work-group).
    int total_grid_z = 0;
  };

  bool valid_ = true;
  int flat_idx_ = 0;
  Params params;

  static void set_split_seq_major(Params& params, int num_heads_kv) {
    if (params.num_kv_splits_ >= 1) {
      params.split_seq_major = true;
      params.divmod_batch = FastDivmod(params.num_kv_splits_ * num_heads_kv);
    }
  }

  CUTLASS_DEVICE
  DecodeTileScheduler(Params const& params)
      : flat_idx_(BlockIdxZ()), params(params) {}

  template <bool Persistent = false>
  CUTLASS_DEVICE void init_persistent() {
    if constexpr (Persistent) {
      valid_ = (flat_idx_ < params.total_grid_z);
    }
  }

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape,
      KernelHardwareInfo hw_info,
      TileShape const& tile_shape,
      const int& num_kv_splits = -1,
      const DecodeWorkItem* work_list = nullptr,
      int total_wgs = 0) {
    using namespace cute;

    // Decode packs the GQA head-group (head_group_q = num_heads_q /
    // num_heads_kv) into the Q/row dimension of the MMA tile (seq_len_qo is
    // always 1 for decode). When head_group_q exceeds the policy's packed-Q
    // tile size (get<0>(tile_shape), e.g. 8 or 16), we tile the head-group
    // across the grid's Q dimension so an arbitrarily large GQA ratio (e.g.
    // falcon-7b: 71 query heads / 1 KV head) is processed by ceil(ratio /
    // q_packed) work-groups instead of being capped at q_packed.
    int head_group_q = shape.num_heads_q / shape.num_heads_kv;
    dim3 grid(
        size(ceil_div(shape.head_size_vo, get<1>(tile_shape))),  // V
        size(ceil_div(head_group_q, get<0>(tile_shape))),        // Q
        size(shape.batch * shape.num_heads_q));  // (h,b) -- split later
    int num_head = shape.num_heads_q;
    if (num_kv_splits >= 1) {
      num_head = shape.num_heads_kv;
      if (work_list != nullptr && total_wgs > 0) {
        // Compact grid: exactly total_wgs × num_heads_kv WGs
        grid.z = total_wgs * shape.num_heads_kv;
      } else {
        // Original: batch × heads_kv × num_kv_splits
        grid.z = size(shape.batch * shape.num_heads_kv);
        grid.z *= num_kv_splits;
      }
    }
    return Params{
        grid,
        {num_head},
        {shape.batch * num_head},
        num_kv_splits,
        work_list,
        total_wgs};
  }

  template <int Num_SGs>
  static dim3 get_grid_shape(Params const& params) {
    return params.grid;
  }

  CUTLASS_DEVICE
  bool is_valid() { return valid_; }

  template <bool Persistent = false>
  CUTLASS_DEVICE auto get_block_coord() {
    using namespace cute;
    int flat_idx = Persistent ? flat_idx_ : BlockIdxZ();
    int head, idx_b;
    int idx_kv_split;

    if (params.work_list != nullptr && params.total_wgs > 0) {
      // Compact grid: direct lookup, O(1).
      // flat_idx = work_idx * num_heads_kv + head_kv places all KV heads of a
      // (seq, split) slice adjacent in Z so co-scheduled work-groups share the
      // same KV pages' DRAM row buffers, and reuses divmod_num_heads instead of
      // a 32-bit integer divide on Xe.
      int work_idx;
      params.divmod_num_heads(work_idx, head, flat_idx);
      DecodeWorkItem wi = params.work_list[work_idx];
      idx_b = wi.seq_idx;
      idx_kv_split = wi.split_idx;
      return make_coord(
          BlockIdxY(),
          BlockIdxX(),
          head,
          idx_b,
          idx_kv_split,
          wi.kv_tile_start,
          wi.kv_tile_count);
    }

    if (params.num_kv_splits_ >= 1) {
      if (params.split_seq_major) {
        int rem;
        params.divmod_batch(idx_b, rem, flat_idx);
        params.divmod_num_heads(idx_kv_split, head, rem);
      } else {
        idx_kv_split = flat_idx;
        params.divmod_batch(idx_kv_split, idx_b, idx_kv_split);
        params.divmod_num_heads(idx_b, head, idx_b);
      }
      return make_coord(
          BlockIdxY(),
          BlockIdxX(),
          head,
          idx_b,
          idx_kv_split,
          (int)-1,
          (int)-1);
    }

    idx_b = flat_idx;
    params.divmod_num_heads(idx_b, head, idx_b);
    return make_coord(
        BlockIdxY(), BlockIdxX(), head, idx_b, (int)-1, (int)-1, (int)-1);
  }

  template <bool Persistent = false>
  CUTLASS_DEVICE DecodeTileScheduler& advance() {
    if constexpr (Persistent) {
      flat_idx_ += GridDimZ();
      valid_ = (flat_idx_ < params.total_grid_z);
    } else {
      valid_ = false;
    }
    return *this;
  }

  CUTLASS_DEVICE
  DecodeTileScheduler& operator++() { return advance<false>(); }
};

struct XeReduceSplitKTileScheduler {
  struct Params {
    dim3 grid;
    FastDivmod divmod_num_heads;
    int num_kv_splits = -1;
  };

  bool valid_ = true;
  Params params;

  CUTLASS_DEVICE
  XeReduceSplitKTileScheduler(Params const& params) : params(params) {}

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape,
      KernelHardwareInfo hw_info,
      TileShape const& tile_shape,
      const int& num_kv_splits = -1) {
    using namespace cute;

    dim3 grid(shape.seq_len_qo, shape.num_heads_q, shape.batch);
    return Params{grid, {shape.num_heads_q}, num_kv_splits};
  }

  template <int Num_SGs>
  static dim3 get_grid_shape(Params const& params) {
    return params.grid;
  }

  CUTLASS_DEVICE
  bool is_valid() { return valid_; }

  CUTLASS_DEVICE
  auto get_block_coord() {
    using namespace cute;

    return make_coord(BlockIdxX(), BlockIdxY(), BlockIdxZ());
  }

  CUTLASS_DEVICE
  XeReduceSplitKTileScheduler& operator++() {
    valid_ = false;
    return *this;
  }
};

}  // namespace vllm_xpu_xe3

}  // namespace cutlass::fmha::kernel
