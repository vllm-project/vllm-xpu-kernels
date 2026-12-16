/***************************************************************************************************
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
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"

#include "cute/util/type_traits.hpp"
#include "csrc/xpu/attn/fmha_fusion.hpp"
#include "csrc/xpu/attn/xe_3/collective/chunk_prefill_mainloop.hpp"
#include "csrc/xpu/attn/xe_3/collective/chunk_prefill_epilogue.hpp"
#include "csrc/xpu/attn/paged_decode_tuning.h"

namespace cutlass::fmha::kernel {
// Arch-tagged inline namespace: gives these definitions a mangled name
// distinct from the other Xe architecture's identically named copies,
// while leaving name lookup (cutlass::fmha::...) unchanged.
inline namespace vllm_xpu_xe3 {

using namespace cute;

///////////////////////////////////////////////////////////////////////////////
template <bool IsVarLen_ = false>
struct DecodeProblemShape {
  using SeqLenType = cute::
      conditional_t<IsVarLen_, cutlass::fmha::collective::VariableLength, int>;
  int batch;
  int num_heads_q, num_heads_kv;
  SeqLenType seq_len_qo, seq_len_kv;
  int head_size_qk, head_size_vo;
};

///////////////////////////////////////////////////////////////////////////////

// KV blocks a decode query visits. The query sits at position seq_len - 1.
// Without a sliding window it visits every block. With a window of
// window_left it visits logical blocks [window_blk0, num_blks), plus the
// num_sink_tokens attention-sink tokens at the start of the sequence. Visited
// block v maps to logical block v + (v >= gap_begin ? gap_tiles : 0), so the
// blocks between the sinks and the window are never loaded, and a sink block
// that overlaps the window is visited once.
struct DecodeKvBlocks {
  int num_visited;  // # of visited blocks
  int gap_begin;    // visited index of the first block after the gap
  int gap_tiles;    // # of skipped logical blocks
};

template <bool LocalMask>
CUTLASS_DEVICE DecodeKvBlocks decode_kv_blocks(
    int seq_len, int window_left, int num_sink_tokens, int kv_tile) {
  const int num_blks = cute::ceil_div(seq_len, kv_tile);
  if constexpr (!LocalMask) {
    return {num_blks, 0, 0};
  } else {
    const int window_blk0 = cute::max(seq_len - 1 - window_left, 0) / kv_tile;
    const int sink_blks =
        cute::min(cute::ceil_div(num_sink_tokens, kv_tile), window_blk0);
    return {
        sink_blks + num_blks - window_blk0, sink_blks, window_blk0 - sink_blks};
  }
}

///////////////////////////////////////////////////////////////////////////////

template <
    class ProblemShape_,
    class CollectiveMainloop_,
    class CollectiveEpilogue_,
    class TileScheduler_,
    bool LargeSurface_ = false,
    bool Persistent_ = false>
class XeFMHAFwdSplitKVKernel {
 public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  using VariableLength = cutlass::fmha::collective::VariableLength;
  static constexpr bool is_var_len =
      cutlass::fmha::collective::is_variable_length_v<
          typename ProblemShape::SeqLenType>;
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  using TiledMMAQK = typename CollectiveMainloop::TiledMMAQK;
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using TileShapePV = typename CollectiveMainloop::TileShapePV;
  using SubgroupLayoutQK = typename CollectiveMainloop::SubgroupLayoutQK;
  using ElementQ = typename CollectiveMainloop::TensorQ::element_type;
  using ElementK = typename CollectiveMainloop::TensorK::element_type;
  using ElementV = typename CollectiveMainloop::TensorV::element_type;

  using StrideQ = decltype(stride(typename CollectiveMainloop::TensorQ{}));
  using StrideK = decltype(stride(typename CollectiveMainloop::TensorK{}));
  using StrideV = decltype(stride(typename CollectiveMainloop::TensorV{}));

  using SGPerWG = typename CollectiveMainloop::SGPerWG;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;

  // Tile scheduler derived types
  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using ElementLSE = typename CollectiveEpilogue::ElementLSE;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));

  // Kernel level shared memory storage
  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize =
      is_empty_v<SharedStorage> ? size_t(0) : sizeof(SharedStorage);

  static constexpr int max_num_kv_splits = SGPerWG::value * intel::sg_size;
  static constexpr int dpas_max_repeat_count = 8;

  // Paged decode tuned for XE3P (csrc/xpu/attn/paged_decode_tuning.h): the
  // launcher caps work-groups per Xe core and the host may split short
  // sequences. Otherwise sequences shorter than the legacy minimum KV tile
  // count ignore the requested split count and run as a single split.
  using TuningPrecision = vllm::xpu::paged_decode_tuning::Precision;
  static constexpr int kHeadDimBucket = get<1>(TileShapeO{});
  static constexpr bool kTunedDecode = vllm::xpu::paged_decode_tuning::is_tuned(
      kHeadDimBucket, get<1>(TileShapeQK{}));
  static constexpr bool Persistent = Persistent_;
  static constexpr bool kCanSpecializePersistent =
      kTunedDecode && !CollectiveMainloop::Fp8Q && get<0>(TileShapeQK{}) == 8;
  static constexpr TuningPrecision kPrecision =
      CollectiveMainloop::Fp8Q    ? TuningPrecision::kFullFp8
      : CollectiveMainloop::Fp8KV ? TuningPrecision::kFp8KV
                                  : TuningPrecision::k16Bit;
  static constexpr int kMinBlocksForSplit =
      kTunedDecode ? vllm::xpu::paged_decode_tuning::kMinTilesForSplit
                   : ((get<1>(TileShapeQK{}) <= 64) ? 32 : 128);
  static constexpr bool Sink = CollectiveEpilogue::Sink;
  using ElementSink = typename CollectiveEpilogue::ElementSink;

  // Set for paged K/V pools taller than one Xe 2D block-load surface (see
  // collective::kXeMaxSurfaceRows); the mainloop then splits K/V into
  // sub-surfaces. A separate instantiation leaves the common path unchanged.
  static constexpr bool LargeSurface = LargeSurface_;
  static_assert(
      !LargeSurface || CollectiveMainloop::PagedKV,
      "LargeSurface only applies to paged K/V");

  // Device side arguments
  struct KernelArguments {
    ProblemShape shape;
    const ElementQ* Q;
    StrideQ dQ;
    const ElementK* K;
    StrideK dK;
    const ElementV* V;
    StrideV dV;
    ElementO* Oaccum;
    StrideO dOaccum;
    ElementLSE* softmax_lse_accum;
    StrideO dSoftmax_lse_accum;

    const ElementSink* sm_sink;

    // per-batch mask: true = prefill, false = decode; nullptr = process all
    const bool* is_prefill;
    const int* splits_per_seq =
        nullptr;  // per-seq split counts; null => use global num_kv_splits
    // softmax_lse output [num_heads_q, total_seqlen_q]; nullptr = disabled.
    // Only written here when num_kv_splits <= 1 (no ReduceSplitK pass).
    float* softmax_lse = nullptr;
    int lse_stride = 0;
    bool unpacked_spec_q = false;
    int spec_q_len = 1;
    int64_t o_stride_seq = 0;
    int64_t o_stride_heads = 0;
    // Q is the packed per-sequence gather (see paged_decode_args_t).
    bool q_prepacked = false;
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    int num_kv_splits = -1;  // no split by default
  };

  // Kernel entry point API
  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
  };

  template <class OtherParams>
  static Params from_params(OtherParams const& o) {
    KernelParams k{
        o.kernel.shape,
        o.kernel.Q,
        o.kernel.dQ,
        o.kernel.K,
        o.kernel.dK,
        o.kernel.V,
        o.kernel.dV,
        o.kernel.Oaccum,
        o.kernel.dOaccum,
        o.kernel.softmax_lse_accum,
        o.kernel.dSoftmax_lse_accum,
        o.kernel.sm_sink,
        o.kernel.is_prefill,
        o.kernel.splits_per_seq,
        o.kernel.softmax_lse,
        o.kernel.lse_stride,
        o.kernel.unpacked_spec_q,
        o.kernel.spec_q_len,
        o.kernel.o_stride_seq,
        o.kernel.o_stride_heads,
        o.kernel.q_prepacked};
    return Params{k, o.mainloop, o.epilogue, o.scheduler};
  }

  //
  // Methods
  //

  static Params
  to_underlying_arguments(Arguments const& args, void* workspace) {
    return {
        args.kernel,
        CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
        CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
        TileScheduler::to_underlying_arguments(
            args.kernel.shape, args.hw_info, TileShapeO{}, args.num_kv_splits)};
  }

  static bool can_implement(Arguments const& args) {
    if (!is_var_len && args.kernel.shape.seq_len_qo != 1) {
      // decode only
      return false;
    }

    if (args.num_kv_splits > max_num_kv_splits) {
      return false;
    }

    return CollectiveMainloop::can_implement(args.mainloop) &&
           CollectiveEpilogue::can_implement(args.epilogue);
  }

  static int get_workspace_size(Arguments const& args) { return 0; }

  static cutlass::Status initialize_workspace(
      Arguments const& args,
      void* workspace = nullptr,
      cudaStream_t stream = nullptr,
      CudaHostAdapter* cuda_adapter = nullptr) {
    return Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const& params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(
        params.scheduler);
  }

  static dim3 get_block_shape() {
    return dim3(SGPerWG::value * intel::sg_size, 1, 1);
  }

  CUTLASS_DEVICE
  Shape<int, int> get_sequence_length_shape(
      ProblemShape const& problem_shape, int const& batch) {
    if constexpr (is_var_len) {
      auto q_len = cutlass::fmha::collective::apply_variable_length(
          Shape<VariableLength>{problem_shape.seq_len_qo}, batch);
      return Shape<int, int>{
          get<0>(q_len), problem_shape.seq_len_kv.cumulative_length[batch]};
    } else {
      return Shape<int, int>{
          problem_shape.seq_len_qo, problem_shape.seq_len_kv};
    }
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    auto& p = params.kernel;
    ProblemShape const& s = p.shape;
    int head_group_q = s.num_heads_q / s.num_heads_kv;

    int thr_id = int(ThreadIdxX());
    int sub_group_id = thr_id / intel::sg_size;
    int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    auto cS = make_identity_tensor(take<0, 2>(TiledMMAQK{}.tile_mnk()));
    auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
    auto q_offset_wi = get<0>(tScS(0));
    auto q_offset_sg = group_broadcast(
        sycl::ext::oneapi::this_work_item::get_sub_group(), q_offset_wi, 0);

    TileScheduler tile_scheduler{params.scheduler};
    tile_scheduler.template init_persistent<Persistent>();
    auto num_kv_splits = params.scheduler.num_kv_splits_;

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid();
         tile_scheduler.template advance<Persistent>()) {
      auto
          [blk_q,
           blk_v,
           head,
           idx_b,
           idx_kv_split,
           wl_tile_start,
           wl_tile_count] =
              tile_scheduler.template get_block_coord<
                  Persistent>();  // (Q,V,h,b,split,tile_start,tile_count)

      // Skip prefill batches when is_prefill mask is provided
      if (p.is_prefill != nullptr && p.is_prefill[idx_b]) continue;

      auto blk_qv = make_coord(blk_q, blk_v);
      int head_q_start = head * head_group_q;

      auto sequence_length_shape = get_sequence_length_shape(s, idx_b);
      auto [seq_len_qo, seq_len_kv] = sequence_length_shape;
      const int q_len_b = seq_len_qo;
      const int spec_hg = p.unpacked_spec_q ? (head_group_q / p.spec_q_len) : 0;
      const int active_spec_q =
          p.unpacked_spec_q ? cute::min(q_len_b, p.spec_q_len) : 1;
      if (p.unpacked_spec_q) {
        if (active_spec_q <= 0) continue;
        seq_len_qo = 1;
      }
      // Decode packs the GQA head-group into the Q/row dimension (seq_len_qo
      // is always 1). blk_q tiles head_group_q in steps of the packed-Q tile
      // size, so skip work-groups whose first active head-group row is out of
      // range (also skips idle Q tiles on ragged varlen spec-decode requests).
      const int active_head_group_q =
          p.unpacked_spec_q ? active_spec_q * spec_hg : head_group_q;
      if (blk_q * get<0>(TileShapeQK{}) >= active_head_group_q) continue;

      auto offset = cute::min(seq_len_qo, seq_len_kv);
      auto discard_seq_coord = seq_len_qo - offset;
      auto full_tile_offset = seq_len_kv - offset;
      int seq_coord =
          cute::min(seq_len_qo, (blk_q * get<0>(TileShapeQK{}) + q_offset_sg));

      if (CollectiveMainloop::CausalMask && seq_coord < discard_seq_coord)
        continue;
      // For decode window_size_right doesn't have effect
      const int seq_len = seq_len_kv;
      // For decode, all packed GQA heads are at position seq_len_kv - 1.
      // Splits partition the visited KV blocks; ReduceSplitK uses the same
      // computation.
      const DecodeKvBlocks kv_blks =
          decode_kv_blocks<CollectiveMainloop::LocalMask>(
              seq_len,
              params.mainloop.window_size_left,
              params.mainloop.num_sink_tokens,
              get<1>(TileShapeQK{}));
      const int k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      const int windowed_k_blocks = kv_blks.num_visited;

      // 64-bit: stride * cumulative_length exceeds 2^31 for large batches.
      int64_t offset_q = 0, offset_k = 0, offset_v = 0, offset_o = 0;
      int64_t offset_softmax_lse_accum = 0;
      int64_t offset_lse = 0;
      int64_t q_start = 0;
      const bool direct_contiguous_unpacked_o =
          p.unpacked_spec_q && num_kv_splits <= 1 && s.num_heads_kv == 1 &&
          p.o_stride_seq == int64_t(spec_hg) * p.o_stride_heads &&
          p.o_stride_heads == s.head_size_vo && active_spec_q >= p.spec_q_len;
      const bool scatter_unpacked_o = p.unpacked_spec_q && num_kv_splits <= 1 &&
                                      !direct_contiguous_unpacked_o;
      if constexpr (is_var_len) {
        auto qo_cumulative = s.seq_len_qo.cumulative_length;
        q_start = qo_cumulative[idx_b];
        const int64_t accum_seq = p.unpacked_spec_q ? int64_t(idx_b) : q_start;

        // Use Q's actual per-token stride (get<0>(dQ)) instead of assuming
        // the packed value num_heads_q * head_size_qk so non-contiguous Q
        // tensors (e.g. strided slices, permuted/transposed views, slices
        // of a wider buffer) are read correctly.
        offset_q = int64_t(get<0>(p.dQ)) * (p.q_prepacked ? idx_b : q_start);
        if (direct_contiguous_unpacked_o) {
          offset_o = q_start * p.o_stride_seq;
        } else if (scatter_unpacked_o) {
          offset_o = 0;
        } else {
          offset_o = int64_t(s.num_heads_q) * s.head_size_vo * num_kv_splits *
                     accum_seq;
        }
        offset_softmax_lse_accum =
            int64_t(s.num_heads_q) * num_kv_splits * accum_seq;
        // softmax_lse is (num_heads_q, total_seqlen_q); decode has one query
        // token per sequence, so the column is the sequence's cumulative
        // query offset.
        offset_lse = q_start;

        // for gqa packing, seq_len_qo must be 1
        seq_len_qo = 1;
      } else {
        // Non-varlen decode has exactly one query token per batch entry.
        offset_lse = idx_b;
      }

      // neglect seq_len_qo since it's always 1 for decode
      auto batch_dim = is_var_len ? 1 : s.batch;
      auto shape_Q =
          make_shape(head_group_q, s.head_size_qk, s.num_heads_kv, batch_dim);
      // shape
      auto total_seqlen_kv = params.mainloop.total_seqlen_kv;
      auto shape_K = make_shape(
          total_seqlen_kv, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V = make_shape(
          s.head_size_vo, total_seqlen_kv, s.num_heads_kv, batch_dim);

      auto shape_O = make_shape(
          head_group_q,
          s.head_size_vo,
          s.num_heads_kv,
          num_kv_splits,
          batch_dim);
      auto shape_softmax_lse_accum =
          make_shape(head_group_q, num_kv_splits, s.num_heads_kv, batch_dim);
      auto shape_sink = make_shape(
          s.num_heads_kv, p.unpacked_spec_q ? spec_hg : head_group_q);

      int kv_split_offset;
      int num_effective_kv_blocks;
      int seq_num_kv_splits;
      bool is_single_split;

      if (wl_tile_start >= 0) {
        // Compact grid: use pre-computed tile range from work_list.
        // Python (build_decode_split_plan) has already folded the
        // single-split heuristic and balanced assignment into the plan.
        // Clamp against windowed_k_blocks so empty KV rows (seq_len_kv == 0)
        // never dereference padded block-table entries or cache tiles.
        kv_split_offset = wl_tile_start;
        num_effective_kv_blocks =
            cute::min(wl_tile_count, windowed_k_blocks - wl_tile_start);
        seq_num_kv_splits = (p.splits_per_seq != nullptr)
                                ? p.splits_per_seq[idx_b]
                                : num_kv_splits;
        is_single_split = (seq_num_kv_splits <= 1);
      } else {
        // Legacy path: compute split range on the fly
        seq_num_kv_splits = (p.splits_per_seq != nullptr)
                                ? p.splits_per_seq[idx_b]
                                : num_kv_splits;

        if (seq_num_kv_splits <= 0 || idx_kv_split >= seq_num_kv_splits) {
          continue;
        }

        int num_blocks_per_split =
            cute::ceil_div(windowed_k_blocks, seq_num_kv_splits);

        is_single_split =
            (seq_num_kv_splits > 1) && (windowed_k_blocks < kMinBlocksForSplit);

        if (is_single_split) {
          if (idx_kv_split > 0) {
            continue;
          }
          kv_split_offset = 0;
          num_effective_kv_blocks = windowed_k_blocks;
        } else {
          kv_split_offset = idx_kv_split * num_blocks_per_split;
          num_effective_kv_blocks = cute::min(
              windowed_k_blocks - idx_kv_split * num_blocks_per_split,
              num_blocks_per_split);
        }
      }

      if (num_effective_kv_blocks <= 0) {
        if constexpr (is_var_len) {
          if (num_kv_splits <= 1 && seq_len <= 0 && idx_kv_split == 0) {
            // Single-split empty/fully-masked KV row (e.g. ragged spec decode
            // where kv_len < query_len or graph-padded seq_len == 0): zero
            // active output rows so uninitialized outputs never expose NaNs.
            const int wg_threads = SGPerWG::value * intel::sg_size;
            const int row0 = blk_q * get<0>(TileShapeQK{});
            const int row1 = cute::min(
                row0 + int(get<0>(TileShapeQK{})), active_head_group_q);
            for (int r = row0; r < row1; ++r) {
              ElementO* dst_row = nullptr;
              if (p.unpacked_spec_q) {
                int pos = 0;
                int h = 0;
                params.mainloop.divmod_spec_rows_per_pos(pos, h, r);
                dst_row = p.Oaccum + (q_start + pos) * p.o_stride_seq +
                          int64_t(head * spec_hg + h) * p.o_stride_heads;
              } else {
                dst_row = p.Oaccum + offset_o +
                          int64_t(head * head_group_q + r) * s.head_size_vo;
              }
              for (int c = thr_id; c < s.head_size_vo; c += wg_threads) {
                dst_row[c] = ElementO(0);
              }
            }
          }
        }
        continue;
      }

      auto dcQ = const_cast<ElementQ*>(p.Q + offset_q);
      auto dcK = const_cast<ElementK*>(p.K);
      auto dcV = const_cast<ElementV*>(p.V);
      auto ptrO = p.Oaccum + offset_o;
      auto ptrSoftmax_lse_accum =
          p.softmax_lse_accum + offset_softmax_lse_accum;

      // softmax_lse row base for this (kv head, sequence). Rows of the packed
      // GQA head-group are lse_stride apart. Only written here when no
      // ReduceSplitK pass follows; otherwise ReduceSplitK owns the write
      // because it holds the cross-split statistics.
      ElementLSE* ptrLSE = (p.softmax_lse != nullptr && num_kv_splits <= 1)
                               ? p.softmax_lse +
                                     int64_t(head_q_start) * p.lse_stride +
                                     offset_lse
                               : nullptr;

      // Q layout uses the tensor's actual head stride (get<2>(dQ)) so
      // non-contiguous Q (e.g. permuted heads or sliced from a wider
      // head-dim buffer) is read correctly. The GQA grouping splits the
      // num_heads_q dim into (num_heads_kv outer, head_group_q inner) which
      // assumes heads are regularly strided by q_stride_heads.
      auto layout_q = make_layout(
          shape_Q,
          make_stride(
              get<2>(p.dQ),
              _1{},
              static_cast<int>(
                  p.unpacked_spec_q && !p.q_prepacked ? spec_hg
                                                      : head_group_q) *
                  get<2>(p.dQ),
              get<3>(p.dQ)));
      auto layout_k = make_layout(
          shape_K, make_stride(get<0>(p.dK), _1{}, get<2>(p.dK), get<3>(p.dK)));
      auto layout_v = make_layout(
          shape_V, make_stride(_1{}, get<1>(p.dV), get<2>(p.dV), get<3>(p.dV)));

      auto layout_o = make_ordered_layout(shape_O, Step<_1, _0, _2, _3, _4>{});
      auto layout_softmax_lse_accum =
          make_ordered_layout(shape_softmax_lse_accum, Step<_1, _0, _2, _3>{});
      auto layout_sink = make_ordered_layout(shape_sink, Step<_1, _0>{});

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), layout_q);
      Tensor K = make_tensor(make_gmem_ptr(dcK), layout_k);
      Tensor V = make_tensor(make_gmem_ptr(dcV), layout_v);
      Tensor O = make_tensor(make_gmem_ptr(ptrO), layout_o);
      Tensor softmax_lse_accum = make_tensor(
          make_gmem_ptr(ptrSoftmax_lse_accum), layout_softmax_lse_accum);
      Tensor sinks = make_tensor(
          make_gmem_ptr(const_cast<ElementSink*>(p.sm_sink)), layout_sink);

      // O accumulator types
      FragA tArA;
      FragARow tA_max, tA_sum;

      // Main loop
      int l_coord = is_var_len ? 0 : idx_b;

      int start_blk = kv_split_offset;
      int end_blk = kv_split_offset + num_effective_kv_blocks;

      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);

      auto Q_head = Q(_, _, head, l_coord);
      auto K_head = K(_, _, head, l_coord);
      auto V_head = V(_, _, head, l_coord);

      // Wide 2D block prefetch selection:
      // 1) Packed K/V cache (vLLM's default [.., kv_heads, 2 * head_dim]
      //    layout, including num_heads_kv == 1 after singleton-dim stride
      //    canonicalization): V_head sits immediately at K_head + kHeadDim in
      //    every token row, so each work-group prefetches its own [K, V] slice
      //    in a single 2D block prefetch (kPackedKVPrefetchHead) without
      //    touching adjacent KV heads.
      // 2) Separate K and V caches (get<2>(dK) == head_size_qk and
      //    get<2>(dV) == head_size_vo): pair-prefetch adjacent KV heads
      //    (head ^ 1) when streaming >= 2 tiles with a single Q-tile per KV
      //    head. Both modes turn off on huge long-sequence grids (>= 2048
      //    work-groups of >= 128 KV tiles).
      const int wg_tiles = end_blk - start_blk;
      const int64_t logical_z = Persistent
                                    ? int64_t{params.scheduler.total_grid_z}
                                    : int64_t{GridDimZ()};
      const int64_t grid_wgs =
          int64_t{GridDimX()} * int64_t{GridDimY()} * logical_z;
      const bool huge_long_grid = grid_wgs >= 2048 && wg_tiles >= 128;
      const bool is_packed_kv =
          sizeof(ElementK) == sizeof(ElementV) &&
          s.head_size_qk == CollectiveMainloop::kHeadDim &&
          s.head_size_vo == CollectiveMainloop::kHeadDim &&
          get<0>(p.dK) == get<1>(p.dV) &&
          get<0>(p.dK) >= 2 * CollectiveMainloop::kHeadDim &&
          get<3>(p.dK) == get<3>(p.dV) &&
          reinterpret_cast<const char*>(raw_pointer_cast(V_head.data())) ==
              reinterpret_cast<const char*>(raw_pointer_cast(K_head.data())) +
                  int64_t{CollectiveMainloop::kHeadDim} *
                      int64_t{sizeof(ElementK)};
      // Head-major packed [K, V] (lbhn2c: [num_blocks, num_kv_heads,
      // block_size, 2, head_dim]): each head's page is contiguous with
      // token stride == 2 * head_dim and head stride > token stride.
      const bool is_head_major_packed_kv =
          is_packed_kv && get<0>(p.dK) == 2 * CollectiveMainloop::kHeadDim &&
          get<2>(p.dK) > get<0>(p.dK);
      const bool packed_kv_prefetch =
          is_packed_kv && !huge_long_grid &&
          (GridDimY() == 1 || CollectiveMainloop::Fp8Q) &&
          (CollectiveMainloop::Fp8Q
               ? (wg_tiles >= 2 &&
                  (CollectiveMainloop::kHeadDim > 128 || SGPerWG::value >= 4 ||
                   (is_head_major_packed_kv && s.num_heads_kv >= 4)))
               : (CollectiveMainloop::Fp8KV
                      ? (wg_tiles >= 2 &&
                         (CollectiveMainloop::kHeadDim <= 128 ||
                          SGPerWG::value >= 8 || s.num_heads_kv <= 2))
                      : (wg_tiles >= 16 &&
                         !(s.num_heads_kv >= 4 && wg_tiles < 32))));
      const bool pair_kv_heads =
          !is_packed_kv && (head | 1) < s.num_heads_kv && wg_tiles >= 2 &&
          GridDimY() == 1 && !huge_long_grid &&
          get<2>(p.dK) == s.head_size_qk && get<2>(p.dV) == s.head_size_vo;
      const bool contig_kv_prefetch =
          !packed_kv_prefetch && !pair_kv_heads && !huge_long_grid &&
          CollectiveMainloop::Fp8KV && CollectiveMainloop::kHeadDim > 128 &&
          SGPerWG::value >= 8 && GridDimY() == 1 && wg_tiles >= 2 &&
          get<0>(p.dK) == CollectiveMainloop::kHeadDim &&
          get<1>(p.dV) == CollectiveMainloop::kHeadDim;
      const int prefetch_mode =
          packed_kv_prefetch
              ? CollectiveMainloop::kPackedKVPrefetchHead
              : (pair_kv_heads
                     ? head
                     : (contig_kv_prefetch
                            ? CollectiveMainloop::kContigKVPrefetchHead
                            : -1));

      // Amortize the per-tile work-group barrier to every 4 KV tiles on
      // non-FP8 packed speculative decode (spec_q_len > 1) and compact
      // WorkList launches, where cross-SG barrier stalls dominate while
      // bounding inter-SG page drift to <= 3 tiles.
      const bool periodic_barrier =
          !CollectiveMainloop::Fp8Q && (params.mainloop.spec_q_len > 1 ||
                                        params.scheduler.work_list != nullptr);

      mainloop.template operator()<LargeSurface>(
          Q_head,
          K_head,
          V_head,
          tArA,
          tA_max,
          tA_sum,
          blk_qv,
          idx_b,
          prefetch_mode,
          start_blk,
          end_blk,
          k_blocks,
          kv_blks.gap_begin,
          kv_blks.gap_tiles,
          thr_id,
          seq_len,
          full_tile_offset,
          discard_seq_coord,
          periodic_barrier,
          active_spec_q);

      if constexpr (
          !is_empty_v<MainloopSharedStorage> &&
          !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // Epilogue
      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      ElementO* unpacked_o_ptr =
          scatter_unpacked_o ? (p.Oaccum + q_start * p.o_stride_seq +
                                int64_t(head * spec_hg) * p.o_stride_heads)
                             : nullptr;
      if constexpr (Sink) {
        auto sinks_per_kv = sinks(head, _);
        epilogue(
            O(_, _, head, idx_kv_split, l_coord),
            tArA,
            tA_max,
            tA_sum,
            blk_qv,
            thr_id,
            softmax_lse_accum(_, _, head, l_coord),
            idx_kv_split,
            head_group_q,
            sinks_per_kv,
            num_kv_splits,
            ptrLSE,
            p.lse_stride,
            unpacked_o_ptr,
            p.o_stride_seq,
            p.o_stride_heads,
            active_spec_q,
            spec_hg,
            params.mainloop.divmod_spec_rows_per_pos);
      } else {
        epilogue(
            O(_, _, head, idx_kv_split, l_coord),
            tArA,
            tA_max,
            tA_sum,
            blk_qv,
            thr_id,
            softmax_lse_accum(_, _, head, l_coord),
            idx_kv_split,
            head_group_q,
            sinks,
            num_kv_splits,
            ptrLSE,
            p.lse_stride,
            unpacked_o_ptr,
            p.o_stride_seq,
            p.o_stride_heads,
            active_spec_q,
            spec_hg,
            params.mainloop.divmod_spec_rows_per_pos);
      }

      if constexpr (Persistent && !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }
    }
  }
};

// The properties of an XeFMHAFwdSplitKVKernel that its split-K reduction
// depends on. FMHA kernels that differ only in what the reduction does not
// read (K/V dtype, sink, causal) share one ReduceSplitK instantiation.
template <
    class ElementO_,
    class ElementLSE_,
    class StrideO_,
    class TileShapeO_,
    class TileShapeQK_,
    class SGPerWG_,
    bool TunedDecode,
    int MaxNumKVSplits,
    int MinBlocksForSplit,
    bool LocalMask_>
struct DecodeReduceTraits {
  using ElementO = ElementO_;
  using ElementLSE = ElementLSE_;
  using StrideO = StrideO_;
  using TileShapeO = TileShapeO_;
  using TileShapeQK = TileShapeQK_;
  using SGPerWG = SGPerWG_;
  static constexpr bool kTunedDecode = TunedDecode;
  static constexpr int max_num_kv_splits = MaxNumKVSplits;
  static constexpr int kMinBlocksForSplit = MinBlocksForSplit;
  struct CollectiveMainloop {
    static constexpr bool LocalMask = LocalMask_;
  };
};

// Tuned decode kernels with 16-bit partial outputs combine splits per subgroup
// (ReduceSplitK::kSubgroupCombine), which reads only the head-dim and KV-tile
// extents of the tiles; their other fields are normalized so more FMHA kernels
// share a reduction. The FMHA kernel still bounds the split count.
template <class FMHAKernel>
inline constexpr bool kDecodeSubgroupCombine =
    FMHAKernel::kTunedDecode && sizeof(typename FMHAKernel::ElementO) == 2;

template <class FMHAKernel>
using decode_reduce_traits_t = DecodeReduceTraits<
    typename FMHAKernel::ElementO,
    typename FMHAKernel::ElementLSE,
    typename FMHAKernel::StrideO,
    cute::conditional_t<
        kDecodeSubgroupCombine<FMHAKernel>,
        cute::Shape<
            cute::_1,
            cute::Int<cute::size<1>(typename FMHAKernel::TileShapeO{})>>,
        typename FMHAKernel::TileShapeO>,
    cute::conditional_t<
        kDecodeSubgroupCombine<FMHAKernel>,
        cute::Shape<
            cute::_1,
            cute::Int<cute::size<1>(typename FMHAKernel::TileShapeQK{})>,
            cute::_1>,
        typename FMHAKernel::TileShapeQK>,
    cute::conditional_t<
        kDecodeSubgroupCombine<FMHAKernel>,
        cute::_1,
        typename FMHAKernel::SGPerWG>,
    FMHAKernel::kTunedDecode,
    kDecodeSubgroupCombine<FMHAKernel> ? 128 : FMHAKernel::max_num_kv_splits,
    FMHAKernel::kMinBlocksForSplit,
    FMHAKernel::CollectiveMainloop::LocalMask>;

template <class ProblemShape_, class TileScheduler_, class FMHAKernel_>
class ReduceSplitK {
 public:
  using ProblemShape = ProblemShape_;
  using VariableLength = cutlass::fmha::collective::VariableLength;
  static constexpr bool is_var_len =
      cutlass::fmha::collective::is_variable_length_v<
          typename ProblemShape::SeqLenType>;
  using TileScheduler = TileScheduler_;
  static_assert(
      is_same_v<
          TileScheduler,
          cutlass::fmha::kernel::XeReduceSplitKTileScheduler>,
      "ReduceSplitK kernel requires XeReduceSplitKTileScheduler");
  using TileSchedulerParams = typename TileScheduler::Params;

  using ElementO = typename FMHAKernel_::ElementO;
  using StrideO = typename FMHAKernel_::StrideO;
  using TileShapeO = typename FMHAKernel_::TileShapeO;
  using TileShapeQK = typename FMHAKernel_::TileShapeQK;

  using ElementLSE = typename FMHAKernel_::ElementLSE;

  using SGPerWG = typename FMHAKernel_::SGPerWG;
  // Tuned decode kernels (16-bit partial outputs) combine the splits with one
  // subgroup per 64 output columns and no SLM or barriers (see
  // combine_subgroup()). The SLM path below used one work-group of up to 8
  // subgroups per (q head, sequence), which ran latency-bound waves on large
  // grids (e.g. 1024 heads x sequences at 2 splits).
  static constexpr bool kSubgroupCombine =
      FMHAKernel_::kTunedDecode && sizeof(ElementO) == 2;
  static constexpr int kColsPerSG = 64;
  // Subgroups per reduce work-group. On the SLM path, tuned decode kernels
  // use at least head_dim / 64 (full fp8 decode work-groups have only 2
  // subgroups).
  static constexpr int kReduceSGs =
      kSubgroupCombine ? cute::max(1, int(get<1>(TileShapeO{})) / kColsPerSG)
      : FMHAKernel_::kTunedDecode
          ? cute::max(int(SGPerWG::value), int(get<1>(TileShapeO{})) / 64)
          : int(SGPerWG::value);

  // num values (head_dim) processed by each thread
  constexpr static int num_vals_per_thread =
      int(get<1>(TileShapeO{}) / (kReduceSGs * intel::sg_size));

  //
  // Types
  //

  struct KernelArguments {
    ProblemShape shape;
    // outputs:
    ElementO* O;
    StrideO dO;
    // below are inputs
    // TODO: whether same dtype as output or accum?
    const ElementO* Oaccum;
    StrideO dOaccum;
    const ElementLSE* softmax_lse_accum;
    StrideO dSoftmax_lse_accum;
    int window_size_left = -1;

    // per-batch mask: true = prefill, false = decode; nullptr = process all
    const bool* is_prefill;
    const int* splits_per_seq = nullptr;  // per-seq split counts
    bool has_work_list = false;  // true when FMHAKernel ran compact work_list
    // softmax_lse output [num_heads_q, total_seqlen_q]; nullptr = disabled.
    float* softmax_lse = nullptr;
    int lse_stride = 0;
    int num_sink_tokens = 0;
    bool unpacked_spec_q = false;
    int spec_q_len = 1;
    int64_t o_stride_seq = 0;
    int64_t o_stride_heads = 0;
  };
  struct KernelParams : KernelArguments {
    int head_group_q = 1;
    int spec_hg = 1;
    cutlass::FastDivmod divmod_head_group_q{1};
    cutlass::FastDivmod divmod_spec_hg{1};
  };

  struct Arguments {
    KernelArguments kernel{};
    KernelHardwareInfo hw_info{};
    int num_kv_splits = -1;  // no split by default
  };

  /// Params structure
  struct Params {
    KernelParams kernel;
    TileSchedulerParams scheduler;
  };

  struct SharedStorage {
    cutlass::Array<ElementLSE, FMHAKernel_::max_num_kv_splits>
        softmax_lse_slm_array;
  };

  static constexpr int SharedStorageSize =
      kSubgroupCombine || is_empty_v<SharedStorage> ? size_t(0)
                                                    : sizeof(SharedStorage);

 public:
  static Params
  to_underlying_arguments(Arguments const& args, void* workspace) {
    KernelParams kp{args.kernel};
    if (args.kernel.unpacked_spec_q && args.kernel.shape.num_heads_kv > 0 &&
        args.kernel.spec_q_len > 0) {
      kp.head_group_q =
          args.kernel.shape.num_heads_q / args.kernel.shape.num_heads_kv;
      kp.spec_hg = cute::max(1, kp.head_group_q / args.kernel.spec_q_len);
      kp.divmod_head_group_q =
          cutlass::FastDivmod{cute::max(1, kp.head_group_q)};
      kp.divmod_spec_hg = cutlass::FastDivmod{kp.spec_hg};
    }
    // Native spec decode reduces one packed row group per sequence, so only
    // seq_idx 0 has work: launch one work-group per (head, sequence) instead
    // of spec_q_len.
    auto sched_shape = args.kernel.shape;
    if (args.kernel.unpacked_spec_q) {
      if constexpr (is_var_len) {
        sched_shape.seq_len_qo.max_length = 1;
      } else {
        sched_shape.seq_len_qo = 1;
      }
    }
    return {
        kp,
        TileScheduler::to_underlying_arguments(
            sched_shape, args.hw_info, TileShapeO{}, args.num_kv_splits)};
  }

  static bool can_implement(Arguments const& args) {
    // only support decode
    if (!is_var_len && args.kernel.shape.seq_len_qo > 1) {
      return false;
    }

    if (args.num_kv_splits > FMHAKernel_::max_num_kv_splits) {
      return false;
    }
    return true;
  }

  static int get_workspace_size(Arguments const& args) { return 0; }

  static cutlass::Status initialize_workspace(
      Arguments const& args,
      void* workspace = nullptr,
      cudaStream_t stream = nullptr,
      CudaHostAdapter* cuda_adapter = nullptr) {
    return Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const& params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(
        params.scheduler);
  }

  static dim3 get_block_shape() {
    return dim3(kReduceSGs * intel::sg_size, 1, 1);
  }

  CUTLASS_DEVICE
  Shape<int, int> get_sequence_length_shape(
      ProblemShape const& problem_shape, int const& batch) {
    if constexpr (is_var_len) {
      auto q_len = cutlass::fmha::collective::apply_variable_length(
          Shape<VariableLength>{problem_shape.seq_len_qo}, batch);
      return Shape<int, int>{
          get<0>(q_len), problem_shape.seq_len_kv.cumulative_length[batch]};
    } else {
      return Shape<int, int>{
          problem_shape.seq_len_qo, problem_shape.seq_len_kv};
    }
  }

  /// Perform a reduction
  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    auto& p = params.kernel;
    ProblemShape const& s = p.shape;

    int thr_id = int(ThreadIdxX());
    TileScheduler tile_scheduler{params.scheduler};
    auto num_kv_splits = params.scheduler.num_kv_splits;

    auto batch_dim = is_var_len ? 1 : s.batch;
    auto num_heads_q = s.num_heads_q;
    auto head_size_vo = s.head_size_vo;

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [seq_idx, head_q, idx_b] = tile_scheduler.get_block_coord();

      // Skip prefill batches when is_prefill mask is provided
      if (p.is_prefill != nullptr && p.is_prefill[idx_b]) continue;

      auto sequence_length_shape = get_sequence_length_shape(s, idx_b);
      auto [seq_len_qo, seq_len_kv] = sequence_length_shape;

      // when varlen enabled, use largest seq_len_qo to decide work group num
      const int q_len_b = seq_len_qo;
      const int active_spec_q =
          p.unpacked_spec_q ? cute::min(q_len_b, p.spec_q_len) : 1;
      if (p.unpacked_spec_q) {
        if (active_spec_q <= 0 || seq_idx > 0) continue;
        seq_len_qo = 1;
      } else if (seq_idx >= seq_len_qo) {
        continue;
      }

      // Sliding window: only the visited blocks are split (see the FMHA
      // kernel).
      constexpr bool LocalMask = FMHAKernel_::CollectiveMainloop::LocalMask;
      const int windowed_k_blocks = decode_kv_blocks<LocalMask>(
                                        seq_len_kv,
                                        p.window_size_left,
                                        p.num_sink_tokens,
                                        get<1>(TileShapeQK{}))
                                        .num_visited;
      // Per-sequence adaptive split count
      int seq_num_kv_splits = (p.splits_per_seq != nullptr)
                                  ? p.splits_per_seq[idx_b]
                                  : num_kv_splits;

      int num_blocks_per_split =
          seq_num_kv_splits > 0
              ? cute::ceil_div(windowed_k_blocks, seq_num_kv_splits)
              : 0;

      // Only treat splits_per_seq as a complete work-list plan when an explicit
      // work_list drove FMHAKernel's even (base / base+1) tile partitioning.
      // When splits_per_seq is passed without a work_list, FMHAKernel falls
      // back to the legacy ceil-div + single-split rules, so ReduceSplitK must
      // keep the legacy valid-split guards to avoid reading unwritten trailing
      // splits (e.g. 33 KV tiles with 8 splits -> split 7 starts at tile 35).
      const bool plan_driven = p.has_work_list;
      int effective_splits;
      if (plan_driven) {
        effective_splits = seq_num_kv_splits;
      } else {
        bool is_single_split =
            (seq_num_kv_splits > 1) &&
            (windowed_k_blocks < FMHAKernel_::kMinBlocksForSplit);
        effective_splits = is_single_split ? 1 : seq_num_kv_splits;
      }

      // 64-bit: stride * cumulative_length exceeds 2^31 for large batches.
      int64_t offset_o = 0, offset_o_accum = 0;
      int64_t offset_softmax_lse_accum = 0;
      int64_t q_start = 0;
      ElementO* out_row_ptr = nullptr;

      if constexpr (is_var_len) {
        auto qo_cumulative = s.seq_len_qo.cumulative_length;
        q_start = qo_cumulative[idx_b];
        const int64_t accum_seq = p.unpacked_spec_q ? int64_t(idx_b) : q_start;

        offset_o_accum =
            int64_t(s.num_heads_q) * s.head_size_vo * num_kv_splits * accum_seq;
        offset_softmax_lse_accum =
            int64_t(s.num_heads_q) * num_kv_splits * accum_seq;

        offset_o = p.unpacked_spec_q
                       ? int64_t(0)
                       : int64_t(s.num_heads_q) * s.head_size_vo * q_start;
      }
      if (p.unpacked_spec_q) {
        int kvh = 0, rem = 0, pos = 0, h = 0;
        p.divmod_head_group_q(kvh, rem, head_q);
        p.divmod_spec_hg(pos, h, rem);
        if (pos >= active_spec_q) continue;
        out_row_ptr = p.O + (q_start + pos) * p.o_stride_seq +
                      int64_t(kvh * p.spec_hg + h) * p.o_stride_heads;
      }

      auto shape_O =
          make_shape(seq_len_qo, head_size_vo, num_heads_q, batch_dim);
      auto shape_Oaccum = is_var_len ? make_shape(
                                           seq_len_qo,
                                           head_size_vo,
                                           num_heads_q * num_kv_splits,
                                           batch_dim)
                                     : make_shape(
                                           seq_len_qo,
                                           head_size_vo,
                                           num_heads_q * num_kv_splits,
                                           batch_dim);

      auto shape_softmax_lse_accum =
          make_shape(seq_len_qo, num_kv_splits, num_heads_q, batch_dim);

      auto dcOaccum = const_cast<ElementO*>(p.Oaccum + offset_o_accum);
      auto ptrSoftmax_lse_accum = const_cast<ElementLSE*>(
          p.softmax_lse_accum + offset_softmax_lse_accum);
      auto ptrO = p.O + offset_o;

      auto stride_o = is_var_len
                          ? cutlass::make_cute_packed_stride(StrideO{}, shape_O)
                          : p.dO;
      auto stride_o_accum =
          is_var_len ? cutlass::make_cute_packed_stride(StrideO{}, shape_Oaccum)
                     : p.dOaccum;
      auto stride_softmax_lse_accum =
          is_var_len ? cutlass::make_cute_packed_stride(
                           StrideO{}, shape_softmax_lse_accum)
                     : p.dSoftmax_lse_accum;

      Tensor Oaccum = make_tensor(
          make_gmem_ptr(dcOaccum), make_layout(shape_Oaccum, stride_o_accum));
      Tensor O =
          make_tensor(make_gmem_ptr(ptrO), make_layout(shape_O, stride_o));

      Tensor softmax_lse_accum = make_tensor(
          make_gmem_ptr(ptrSoftmax_lse_accum),
          make_layout(shape_softmax_lse_accum, stride_softmax_lse_accum));

      int l_coord = is_var_len ? 0 : idx_b;

      // Splits [0, num_valid_splits) produced output. Any sequence without KV
      // blocks (e.g. graph-padded empty rows) has zero valid splits on both
      // WorkList and legacy paths so reduction writes zero output and -inf LSE
      // without touching Oaccum / softmax_lse_accum.
      const int num_valid_splits =
          (windowed_k_blocks <= 0 || effective_splits <= 0) ? 0
          : plan_driven                                     ? effective_splits
          : num_blocks_per_split > 0
              ? cute::min(
                    effective_splits,
                    cute::ceil_div(windowed_k_blocks, num_blocks_per_split))
              : 0;

      if constexpr (kSubgroupCombine) {
        float* lse_out = nullptr;
        if (p.softmax_lse != nullptr) {
          int global_q = seq_idx;
          if constexpr (is_var_len) {
            global_q += s.seq_len_qo.cumulative_length[idx_b];
          } else {
            global_q += idx_b * seq_len_qo;
          }
          lse_out = p.softmax_lse + int64_t(head_q) * p.lse_stride + global_q;
        }
        combine_subgroup(
            &Oaccum(seq_idx, 0, head_q, l_coord),
            int64_t(num_heads_q) * get<2>(Oaccum.stride()),
            &softmax_lse_accum(seq_idx, 0, head_q, l_coord),
            int(get<1>(softmax_lse_accum.stride())),
            num_valid_splits,
            out_row_ptr != nullptr ? out_row_ptr
                                   : &O(seq_idx, 0, head_q, l_coord),
            s.head_size_vo,
            lse_out);
        continue;
      }

      // SLM path: the launcher reserves SharedStorage only here
      // (SharedStorageSize is 0 for kSubgroupCombine).
      SharedStorage& shared_storage =
          *reinterpret_cast<SharedStorage*>(smem_buf);
      const bool split_thread_active = thr_id < num_valid_splits;

      // Load the per-split natural-log LSE values into SLM and find their
      // maximum. This matches CUDA FlashAttention's split-K combine contract.
      ElementLSE local_lse{
          cutlass::platform::numeric_limits<ElementLSE>::lowest()};
      ElementLSE global_max_lse{
          cutlass::platform::numeric_limits<ElementLSE>::lowest()};
      if (split_thread_active) {
        local_lse = softmax_lse_accum(seq_idx, thr_id, head_q, l_coord);
        global_max_lse = local_lse;
        shared_storage.softmax_lse_slm_array[thr_id] = local_lse;
      }

      sycl::group_barrier(get_work_group<3>());

      global_max_lse = reduce_over_group(
          get_work_group<1>(), global_max_lse, sycl::maximum<>());
      global_max_lse =
          sycl::group_broadcast(get_work_group<1>(), global_max_lse, 0);

      constexpr float kLog2e = 1.4426950408889634074f;
      ElementLSE local_weight{0};
      // Splits with every key masked report LSE = -inf; give them zero weight.
      if (split_thread_active && local_lse != ElementLSE(-INFINITY)) {
        local_weight = sycl::native::exp2(
            (local_lse - global_max_lse) * ElementLSE(kLog2e));
      }
      ElementLSE lse_exp_sum =
          reduce_over_group(get_work_group<1>(), local_weight, sycl::plus<>());
      lse_exp_sum = sycl::group_broadcast(get_work_group<1>(), lse_exp_sum, 0);
      // If every active split is fully masked (all local_weight == 0), the sum
      // is zero; guard the reciprocal so we write 0 instead of 1/0 == +inf,
      // which would otherwise yield 0 * inf == NaN below. Mirrors the rA_sum
      // guard in chunk_prefill_epilogue.hpp's DecodeFwdEpilogue.
      ElementLSE inv_lse_exp_sum = lse_exp_sum > ElementLSE(0)
                                       ? ElementLSE(1) / lse_exp_sum
                                       : ElementLSE(0);

      // Convert LSE values to normalized weights once per split. All output
      // elements reuse the SLM weights instead of recomputing exponentials.
      if (split_thread_active) {
        shared_storage.softmax_lse_slm_array[thr_id] =
            local_weight * inv_lse_exp_sum;
      }

      if (p.softmax_lse != nullptr && thr_id == 0) {
        int global_q = seq_idx;
        if constexpr (is_var_len) {
          global_q += s.seq_len_qo.cumulative_length[idx_b];
        } else {
          global_q += idx_b * seq_len_qo;
        }
        p.softmax_lse[int64_t(head_q) * p.lse_stride + global_q] =
            lse_exp_sum > ElementLSE(0)
                ? static_cast<float>(global_max_lse) +
                      sycl::log(static_cast<float>(lse_exp_sum))
                : -INFINITY;
      }

      sycl::group_barrier(get_work_group<3>());

      // Combine the normalized partial outputs with the normalized split
      // weights. Loads for kSplitChunk splits and kVals output elements are
      // issued together so their latencies overlap (a serial loop over splits
      // made this kernel latency bound).
      constexpr int kWgThreads = kReduceSGs * intel::sg_size;
      constexpr int kVals = cute::max(
          1, (int(get<1>(TileShapeO{})) + kWgThreads - 1) / kWgThreads);
      constexpr int kSplitChunk = 8;
      for (int idx0 = thr_id; idx0 < s.head_size_vo;
           idx0 += kVals * kWgThreads) {
        ElementLSE acc[kVals];
        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < kVals; ++v)
          acc[v] = ElementLSE(0);

        for (int i0 = 0; i0 < num_valid_splits; i0 += kSplitChunk) {
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < kSplitChunk; ++j) {
            const int i = i0 + j;
            if (i < num_valid_splits) {
              const ElementLSE weight = shared_storage.softmax_lse_slm_array[i];
              CUTLASS_PRAGMA_UNROLL
              for (int v = 0; v < kVals; ++v) {
                const int idx = idx0 + v * kWgThreads;
                if (idx < s.head_size_vo) {
                  ElementLSE o_accum_val = static_cast<ElementLSE>(
                      Oaccum(seq_idx, idx, i * num_heads_q + head_q, l_coord));
                  acc[v] += weight > ElementLSE(0) ? o_accum_val * weight
                                                   : ElementLSE(0);
                }
              }
            }
          }
        }

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < kVals; ++v) {
          const int idx = idx0 + v * kWgThreads;
          if (idx < s.head_size_vo) {
            if (out_row_ptr != nullptr) {
              out_row_ptr[idx] = static_cast<ElementO>(acc[v]);
            } else {
              O(seq_idx, idx, head_q, l_coord) = static_cast<ElementO>(acc[v]);
            }
          }
        }
      }
    }
  }

 private:
  // Combines the num_splits normalized partial outputs of one (q head,
  // sequence) row with weights exp(LSE_i - logsumexp(LSE)). Subgroup g owns
  // output columns [64 g, 64 g + 64) and each lane two column pairs (32-bit
  // words lane and lane + 16 of the slice). Every subgroup reduces the split
  // statistics itself, so nothing goes through SLM, and the partial-output
  // loads of up to kStep splits are issued before the statistics are reduced.
  CUTLASS_DEVICE static void combine_subgroup(
      ElementO const* oaccum,  // split 0's partial output row
      int64_t split_stride,    // elements between the splits' rows
      ElementLSE const* lse,   // split 0's natural-log LSE
      int lse_split_stride,
      int num_splits,
      ElementO* out,
      int head_size,
      float* lse_out) {  // combined LSE, or null
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int col0 = static_cast<int>(sg.get_group_linear_id()) * kColsPerSG;
    const bool words = head_size % 2 == 0 && split_stride % 2 == 0 &&
                       reinterpret_cast<uintptr_t>(oaccum) % 4 == 0 &&
                       reinterpret_cast<uintptr_t>(out) % 4 == 0;
    if (words && col0 + kColsPerSG <= head_size) {
      combine_subgroup_impl<true>(
          sg,
          lane,
          col0,
          oaccum,
          split_stride,
          lse,
          lse_split_stride,
          num_splits,
          out,
          head_size,
          lse_out);
    } else {
      combine_subgroup_impl<false>(
          sg,
          lane,
          col0,
          oaccum,
          split_stride,
          lse,
          lse_split_stride,
          num_splits,
          out,
          head_size,
          lse_out);
    }
  }

  template <bool FullWords, class SubGroup>
  CUTLASS_DEVICE static void combine_subgroup_impl(
      SubGroup const& sg,
      int lane,
      int col0,
      ElementO const* oaccum,
      int64_t split_stride,
      ElementLSE const* lse,
      int lse_split_stride,
      int num_splits,
      ElementO* out,
      int head_size,
      float* lse_out) {
    // Splits loaded per step. The guarded fallback (head sizes that do not
    // fill whole 64-column slices, or misaligned rows) unrolls less, to keep
    // the code size down.
    constexpr int kStep = FullWords ? 2 * intel::sg_size : 8;
    constexpr int kGroup = 4;  // loads past the last split skip whole groups
    constexpr int kStats = (kStep + intel::sg_size - 1) / intel::sg_size;
    constexpr float kLog2e = 1.4426950408889634074f;
    const ElementLSE kNegInf = ElementLSE(-INFINITY);

    // Lane's column pairs: c and c + 1 for c = col0 + 2 * lane + 32 * j.
    auto load_pair = [&](int split, int j) -> uint32_t {
      ElementO const* row = oaccum + split * split_stride;
      const int c = col0 + 2 * lane + 32 * j;
      if constexpr (FullWords) {
        return reinterpret_cast<uint32_t const*>(row)[c >> 1];
      } else {
        const uint32_t lo = c < head_size ? uint32_t(row[c].raw()) : 0u;
        const uint32_t hi = c + 1 < head_size ? uint32_t(row[c + 1].raw()) : 0u;
        return lo | (hi << 16);
      }
    };
    auto store_pair = [&](int j, ElementLSE v0, ElementLSE v1) {
      const int c = col0 + 2 * lane + 32 * j;
      const ElementO o0 = static_cast<ElementO>(v0);
      const ElementO o1 = static_cast<ElementO>(v1);
      if constexpr (FullWords) {
        reinterpret_cast<uint32_t*>(out)[c >> 1] =
            uint32_t(o0.raw()) | (uint32_t(o1.raw()) << 16);
      } else {
        if (c < head_size) out[c] = o0;
        if (c + 1 < head_size) out[c + 1] = o1;
      }
    };

    if (num_splits <= 0) {
      // No split produced output (a sequence without KV blocks).
      store_pair(0, ElementLSE(0), ElementLSE(0));
      store_pair(1, ElementLSE(0), ElementLSE(0));
      if (lse_out != nullptr && col0 == 0 && lane == 0) *lse_out = kNegInf;
      return;
    }

    // Small-split fast paths (1, 2, 3-4 splits): subgroup-uniform scalar LSE
    // loads avoid subgroup reductions and broadcasts completely, and only the
    // active splits' partial rows are fetched (1-split copies directly, which
    // hits every unsplit sequence in compact WorkList batches).
    if constexpr (FullWords) {
      if (num_splits == 1) {
        const uint32_t r00 = load_pair(0, 0);
        const uint32_t r01 = load_pair(0, 1);
        const ElementLSE l0 = lse[0];
        const bool valid = l0 != kNegInf;
        const int c0 = col0 + 2 * lane;
        reinterpret_cast<uint32_t*>(out)[c0 >> 1] = valid ? r00 : 0u;
        reinterpret_cast<uint32_t*>(out)[(c0 + 32) >> 1] = valid ? r01 : 0u;
        if (lse_out != nullptr && col0 == 0 && lane == 0) {
          *lse_out = static_cast<float>(l0);
        }
        return;
      }
      if (num_splits == 2) {
        const uint32_t r00 = load_pair(0, 0);
        const uint32_t r01 = load_pair(0, 1);
        const uint32_t r10 = load_pair(1, 0);
        const uint32_t r11 = load_pair(1, 1);
        const ElementLSE l0 = lse[0];
        const ElementLSE l1 = lse[lse_split_stride];
        const ElementLSE gmax = sycl::fmax(l0, l1);
        const ElementLSE w0 = l0 == kNegInf
                                  ? ElementLSE(0)
                                  : sycl::native::exp2((l0 - gmax) * kLog2e);
        const ElementLSE w1 = l1 == kNegInf
                                  ? ElementLSE(0)
                                  : sycl::native::exp2((l1 - gmax) * kLog2e);
        const ElementLSE sum = w0 + w1;
        const ElementLSE inv_sum =
            sum > ElementLSE(0) ? ElementLSE(1) / sum : ElementLSE(0);
        const ElementLSE nw0 = w0 * inv_sum;
        const ElementLSE nw1 = w1 * inv_sum;
        auto mix2 = [&](uint32_t p0, uint32_t p1, int shift) {
          const ElementLSE x0 = static_cast<ElementLSE>(
              ElementO::bitcast(static_cast<uint16_t>(p0 >> shift)));
          const ElementLSE x1 = static_cast<ElementLSE>(
              ElementO::bitcast(static_cast<uint16_t>(p1 >> shift)));
          return (nw0 > ElementLSE(0) ? x0 * nw0 : ElementLSE(0)) +
                 (nw1 > ElementLSE(0) ? x1 * nw1 : ElementLSE(0));
        };
        store_pair(0, mix2(r00, r10, 0), mix2(r00, r10, 16));
        store_pair(1, mix2(r01, r11, 0), mix2(r01, r11, 16));
        if (lse_out != nullptr && col0 == 0 && lane == 0) {
          *lse_out =
              static_cast<float>(gmax) + sycl::log(static_cast<float>(sum));
        }
        return;
      }
      if (num_splits <= 4) {
        const uint32_t r00 = load_pair(0, 0);
        const uint32_t r01 = load_pair(0, 1);
        const uint32_t r10 = load_pair(1, 0);
        const uint32_t r11 = load_pair(1, 1);
        const uint32_t r20 = load_pair(2, 0);
        const uint32_t r21 = load_pair(2, 1);
        const bool has3 = (num_splits == 4);
        const uint32_t r30 = has3 ? load_pair(3, 0) : 0u;
        const uint32_t r31 = has3 ? load_pair(3, 1) : 0u;
        const ElementLSE l0 = lse[0];
        const ElementLSE l1 = lse[lse_split_stride];
        const ElementLSE l2 = lse[2 * lse_split_stride];
        const ElementLSE l3 = has3 ? lse[3 * lse_split_stride] : kNegInf;
        const ElementLSE gmax =
            sycl::fmax(sycl::fmax(l0, l1), sycl::fmax(l2, l3));
        const ElementLSE w0 = l0 == kNegInf
                                  ? ElementLSE(0)
                                  : sycl::native::exp2((l0 - gmax) * kLog2e);
        const ElementLSE w1 = l1 == kNegInf
                                  ? ElementLSE(0)
                                  : sycl::native::exp2((l1 - gmax) * kLog2e);
        const ElementLSE w2 = l2 == kNegInf
                                  ? ElementLSE(0)
                                  : sycl::native::exp2((l2 - gmax) * kLog2e);
        const ElementLSE w3 = l3 == kNegInf
                                  ? ElementLSE(0)
                                  : sycl::native::exp2((l3 - gmax) * kLog2e);
        const ElementLSE sum = (w0 + w1) + (w2 + w3);
        const ElementLSE inv_sum =
            sum > ElementLSE(0) ? ElementLSE(1) / sum : ElementLSE(0);
        const ElementLSE nw0 = w0 * inv_sum;
        const ElementLSE nw1 = w1 * inv_sum;
        const ElementLSE nw2 = w2 * inv_sum;
        const ElementLSE nw3 = w3 * inv_sum;
        auto mix4 =
            [&](uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, int shift) {
              const ElementLSE x0 = static_cast<ElementLSE>(
                  ElementO::bitcast(static_cast<uint16_t>(p0 >> shift)));
              const ElementLSE x1 = static_cast<ElementLSE>(
                  ElementO::bitcast(static_cast<uint16_t>(p1 >> shift)));
              const ElementLSE x2 = static_cast<ElementLSE>(
                  ElementO::bitcast(static_cast<uint16_t>(p2 >> shift)));
              const ElementLSE x3 = static_cast<ElementLSE>(
                  ElementO::bitcast(static_cast<uint16_t>(p3 >> shift)));
              return (nw0 > ElementLSE(0) ? x0 * nw0 : ElementLSE(0)) +
                     (nw1 > ElementLSE(0) ? x1 * nw1 : ElementLSE(0)) +
                     (nw2 > ElementLSE(0) ? x2 * nw2 : ElementLSE(0)) +
                     (nw3 > ElementLSE(0) ? x3 * nw3 : ElementLSE(0));
            };
        store_pair(
            0, mix4(r00, r10, r20, r30, 0), mix4(r00, r10, r20, r30, 16));
        store_pair(
            1, mix4(r01, r11, r21, r31, 0), mix4(r01, r11, r21, r31, 16));
        if (lse_out != nullptr && col0 == 0 && lane == 0) {
          *lse_out =
              static_cast<float>(gmax) + sycl::log(static_cast<float>(sum));
        }
        return;
      }
    }

    ElementLSE acc[4] = {};
    ElementLSE lane_sum = 0;
    ElementLSE global_max = 0;
    for (int s0 = 0; s0 < num_splits; s0 += kStep) {
      uint32_t raw[kStep][2];
      CUTLASS_PRAGMA_UNROLL
      for (int g = 0; g < kStep; g += kGroup) {
        if (g == 0 || s0 + g < num_splits) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < kGroup; i++) {
            const int split = cute::min(s0 + g + i, num_splits - 1);
            raw[g + i][0] = load_pair(split, 0);
            raw[g + i][1] = load_pair(split, 1);
          }
        }
      }
      // Lane k of the subgroup holds the LSE of splits s0 + k + 16 i.
      ElementLSE l[kStats];
      CUTLASS_PRAGMA_UNROLL
      for (int k = 0; k < kStats; k++) {
        const int idx = lane + k * intel::sg_size;
        const int split = s0 + idx;
        l[k] = idx < kStep && split < num_splits ? lse[split * lse_split_stride]
                                                 : kNegInf;
      }
      if (s0 == 0) {
        ElementLSE m = l[0];
        CUTLASS_PRAGMA_UNROLL
        for (int k = 1; k < kStats; k++)
          m = sycl::fmax(m, l[k]);
        for (int split = lane + kStep; split < num_splits;
             split += intel::sg_size) {
          m = sycl::fmax(m, lse[split * lse_split_stride]);
        }
        global_max = sycl::reduce_over_group(sg, m, sycl::maximum<>());
      }
      // Splits with every key masked report LSE = -inf: zero weight.
      ElementLSE w[kStats];
      CUTLASS_PRAGMA_UNROLL
      for (int k = 0; k < kStats; k++) {
        w[k] = l[k] == kNegInf
                   ? ElementLSE(0)
                   : sycl::native::exp2((l[k] - global_max) * kLog2e);
        lane_sum += w[k];
      }
      CUTLASS_PRAGMA_UNROLL
      for (int g = 0; g < kStep; g += kGroup) {
        if (g == 0 || s0 + g < num_splits) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < kGroup; i++) {
            const int k = g + i;
            const ElementLSE wk = sycl::group_broadcast(
                sg, w[k / intel::sg_size], k % intel::sg_size);
            CUTLASS_PRAGMA_UNROLL
            for (int v = 0; v < 4; v++) {
              const ElementLSE x = static_cast<ElementLSE>(ElementO::bitcast(
                  static_cast<uint16_t>(raw[k][v / 2] >> (16 * (v % 2)))));
              // Splits past the last valid one reload its data: select, not
              // multiply by a zero weight (empty splits may hold garbage).
              acc[v] += wk > ElementLSE(0) ? x * wk : ElementLSE(0);
            }
          }
        }
      }
    }
    const ElementLSE sum =
        sycl::reduce_over_group(sg, lane_sum, sycl::plus<>());
    const ElementLSE inv_sum =
        sum > ElementLSE(0) ? ElementLSE(1) / sum : ElementLSE(0);
    store_pair(0, acc[0] * inv_sum, acc[1] * inv_sum);
    store_pair(1, acc[2] * inv_sum, acc[3] * inv_sum);
    if (lse_out != nullptr && col0 == 0 && lane == 0) {
      *lse_out =
          static_cast<float>(global_max) + sycl::log(static_cast<float>(sum));
    }
  }
};

}  // namespace vllm_xpu_xe3

}  // namespace cutlass::fmha::kernel
