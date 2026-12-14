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

// Full-fp8 (fp8 Q/K/V) chunk-prefill copy of the bf16/fp16 file without the
// _fp8 suffix. It lives in its own inline namespace (vllm_xpu_xe3_fp8) and is
// only included by the generated *_fp8_* translation units, so changes here
// cannot affect the bf16/fp16 chunk-prefill kernels.

#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"
#include "cutlass/kernel_hardware_info.h"

namespace cutlass::fmha::kernel {
// Arch-tagged inline namespace: gives these definitions a mangled name
// distinct from the other Xe architecture's identically named copies,
// while leaving name lookup (cutlass::fmha::...) unchanged.
inline namespace vllm_xpu_xe3_fp8 {

template <bool Causal>
struct XeFHMAIndividualTileScheduler {
  struct Params {
    dim3 grid;
    FastDivmod divmod_num_heads;
    // Causal only: grid is (V, (h,b), Q) instead of (V, Q, (h,b)).
    bool heads_inner = false;
    // Causal only: a partial Q tile runs as tile 0 (see the kernel).
    bool tail_first = false;
  };

  // Total K+V bytes up to which causal keeps all heads of a Q tile
  // adjacent; between the two limits it does so only while at most
  // kHeadsInnerMaxStreams (batch * heads_q) K/V streams compete for L2.
  // Measured on CRI (fp8 hd128 paged causal, 28 shapes, b 1-8, heads 4-64,
  // GQA, seq 4k-32k): <= 32 MB heads-adjacent always wins or ties (up to
  // +13%), >= 128 MB Q-major always wins or ties (up to +16%), at 64 MB
  // heads-adjacent wins +3% with <= 32 streams and loses 6-9% with >= 64.
  static constexpr int64_t kHeadsInnerMaxKVBytes = int64_t(32) << 20;
  static constexpr int64_t kHeadsInnerFewStreamsMaxKVBytes = int64_t(64) << 20;
  static constexpr int kHeadsInnerMaxStreams = 32;
  // Resident subgroups per Xe core assumed by the tail-first rule (one
  // wave = this many subgroups on every Xe core).
  static constexpr int kTailFirstSGsPerXeCore = 32;

  bool valid_ = true;
  Params params;

  CUTLASS_DEVICE
  XeFHMAIndividualTileScheduler(Params const& params) : params(params) {}

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape,
      KernelHardwareInfo hw_info,
      TileShape const& tile_shape,
      int kv_element_bytes,
      int sg_per_wg) {
    using namespace cute;

    int num_v = size(ceil_div(shape.head_size_vo, get<1>(tile_shape)));
    int num_q = size(ceil_div(shape.seq_len_qo, get<0>(tile_shape)));
    int num_hb = size(shape.batch * shape.num_heads_q);

    // Causal Q tiles are dispatched heaviest (longest KV range) first: the
    // grid's Q index is a rank, mapped per sequence by the kernel. Two
    // layouts trade load balance against K/V reuse in L2:
    //  - (V, (h,b), Q): all heads of one Q rank are adjacent, so the heavy
    //    tiles of every head go first (global longest-first). Resident
    //    work-groups then span many heads, so only ~resident/num_heads of
    //    them share a head's K/V stream.
    //  - (V, Q, (h,b)): consecutive work-groups are Q tiles of the same head
    //    and share its K/V in L2, but heavy-first only holds per head, so the
    //    last head's heavy tiles can form a long tail.
    // Use the heads-adjacent layout while the whole K/V fits in L2 (see
    // kHeadsInnerMaxKVBytes); otherwise the Q-major layout (e.g. causal fp8
    // with batch 1, 40 heads and 75.6K tokens runs about 15% faster on CRI).
    bool heads_inner = false;
    if constexpr (Causal) {
      int64_t kv_bytes = int64_t(shape.batch) * shape.num_heads_kv *
                         static_cast<int>(shape.seq_len_kv) *
                         (shape.head_size_qk + shape.head_size_vo) *
                         kv_element_bytes;
      heads_inner = kv_bytes <= kHeadsInnerMaxKVBytes ||
                    (kv_bytes <= kHeadsInnerFewStreamsMaxKVBytes &&
                     num_hb <= kHeadsInnerMaxStreams);
    }
    dim3 grid =
        heads_inner ? dim3(num_v, num_hb, num_q) : dim3(num_v, num_q, num_hb);
    // Tail-first only pays once the grid exceeds one wave of resident
    // work-groups. Within one wave every Xe core keeps the work-groups it
    // got, and the rows moved off the partial tile lengthen the heaviest
    // tiles, so the busiest core gets slower. CRI fp8, 64 shapes with a
    // partial tile: up to 5% slower within one wave, 3.3% geomean (up to
    // 19%) faster above it.
    bool tail_first = false;
    if constexpr (Causal) {
      int64_t const wave = int64_t(hw_info.sm_count) *
                           cute::max(1, kTailFirstSGsPerXeCore / sg_per_wg);
      tail_first = int64_t(num_v) * num_q * num_hb > wave;
    }
    return Params{grid, {shape.num_heads_q}, heads_inner, tail_first};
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

    int head, idx_b, q_tile;
    if constexpr (Causal) {
      // Causal returns the Q dispatch rank (0 = dispatched first); the
      // kernel maps it to the sequence's Q tiles, heaviest first.
      if (params.heads_inner) {
        idx_b = BlockIdxY();
        q_tile = BlockIdxZ();
      } else {
        idx_b = BlockIdxZ();
        q_tile = BlockIdxY();
      }
    } else {
      idx_b = BlockIdxZ();
      q_tile = BlockIdxY();
    }
    params.divmod_num_heads(idx_b, head, idx_b);
    return make_coord(q_tile, BlockIdxX(), head, idx_b);
  }

  CUTLASS_DEVICE
  XeFHMAIndividualTileScheduler& operator++() {
    valid_ = false;
    return *this;
  }
};

}  // namespace vllm_xpu_xe3_fp8

}  // namespace cutlass::fmha::kernel
