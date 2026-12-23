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

// Full-fp8 (fp8 Q/K/V) chunk-prefill copy of the bf16/fp16 file without the
// _fp8 suffix. It lives in its own inline namespace (vllm_xpu_xe3_fp8) and is
// only included by the generated *_fp8_* translation units, so changes here
// cannot affect the bf16/fp16 chunk-prefill kernels.

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"

#include "cute/util/type_traits.hpp"
#include "csrc/xpu/attn/fmha_fusion.hpp"
#include "csrc/xpu/attn/xe_3/collective/chunk_prefill_fp8_mainloop.hpp"
#include "csrc/xpu/attn/xe_3/collective/chunk_prefill_fp8_epilogue.hpp"

namespace cutlass::fmha::kernel {
// Arch-tagged inline namespace: gives these definitions a mangled name
// distinct from the other Xe architecture's identically named copies,
// while leaving name lookup (cutlass::fmha::...) unchanged.
inline namespace vllm_xpu_xe3_fp8 {

using namespace cute;

///////////////////////////////////////////////////////////////////////////////
template <bool IsVarLen_ = false>
struct FMHAProblemShape {
  using SeqLenType = cute::
      conditional_t<IsVarLen_, cutlass::fmha::collective::VariableLength, int>;
  int batch;
  int num_heads_q, num_heads_kv;
  SeqLenType seq_len_qo, seq_len_kv;
  int head_size_qk, head_size_vo;
};

///////////////////////////////////////////////////////////////////////////////

template <
    class ProblemShape_,
    class CollectiveMainloop_,
    class CollectiveEpilogue_,
    class TileScheduler_,
    bool SoftmaxLSE_ = false,
    bool LargeSurface_ = false>
class XeFMHAFwdKernel {
 public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  using VariableLength = cutlass::fmha::collective::VariableLength;
  static constexpr bool is_var_len =
      cutlass::fmha::collective::is_variable_length_v<
          typename ProblemShape::SeqLenType>;
  // Mainloop derived types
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
  using FragSPartialRow = typename CollectiveMainloop::FragSPartialRow;

  // Tile scheduler derived types
  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));

  // Template Features
  static constexpr bool PagedKV = CollectiveMainloop::PagedKV;
  static constexpr bool CausalMask = CollectiveMainloop::CausalMask;
  static constexpr bool LocalMask = CollectiveMainloop::LocalMask;
  static constexpr bool Sink = CollectiveEpilogue::Sink;
  static constexpr bool SoftmaxLSE = SoftmaxLSE_;
  // Split paged K/V taller than kXeMaxSurfaceRows into sub-surfaces.
  static constexpr bool LargeSurface = LargeSurface_;
  static_assert(
      !LargeSurface || PagedKV, "LargeSurface only applies to paged K/V");
  using ElementSink = typename CollectiveEpilogue::ElementSink;

  // Kernel level shared memory storage
  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize =
      is_empty_v<SharedStorage> ? size_t(0) : sizeof(SharedStorage);

  // Device side arguments
  struct KernelArguments {
    ProblemShape shape;
    const ElementQ* Q;
    StrideQ dQ;
    const ElementK* K;
    StrideK dK;
    const ElementV* V;
    StrideV dV;
    ElementO* O;
    StrideO dO;

    // softmax sink
    const ElementSink* ptr_S;

    // softmax_lse output [num_heads_q, total_seqlen_q] (nullptr if disabled)
    float* softmax_lse;
    int lse_stride;  // = total_seqlen_q

    // per-batch mask: true = prefill, false = decode; nullptr = process all
    const bool* is_prefill;
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
  };

  // Kernel entry point API
  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
  };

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
            args.kernel.shape,
            args.hw_info,
            TileShapeO{},
            int(sizeof(ElementK)),
            SGPerWG::value)};
  }

  static bool can_implement(Arguments const& args) {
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
      if constexpr (PagedKV) {
        auto q_len = cutlass::fmha::collective::apply_variable_length(
            Shape<VariableLength>{problem_shape.seq_len_qo}, batch);
        return Shape<int, int>{
            get<0>(q_len), problem_shape.seq_len_kv.cumulative_length[batch]};
      } else {
        return cutlass::fmha::collective::apply_variable_length(
            Shape<VariableLength, VariableLength>{
                problem_shape.seq_len_qo, problem_shape.seq_len_kv},
            batch);
      }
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
    int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    auto cS = make_identity_tensor(take<0, 2>(TiledMMAQK{}.tile_mnk()));
    auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
    auto q_offset_wi = get<0>(tScS(0));
    auto q_offset_sg = group_broadcast(
        sycl::ext::oneapi::this_work_item::get_sub_group(), q_offset_wi, 0);

    TileScheduler tile_scheduler{params.scheduler};

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head_q, idx_b] =
          tile_scheduler.get_block_coord();  // (Q,V,h,b)

      // Skip decode batches when is_prefill mask is provided
      if (p.is_prefill != nullptr && !p.is_prefill[idx_b]) continue;

      int head = head_q / head_group_q;

      auto sequence_length_shape = get_sequence_length_shape(s, idx_b);
      auto [seq_len_qo, seq_len_kv] = sequence_length_shape;
      // Causal query rows shifted past this tile by a partial tile placed
      // first (see below).
      int q_shift = 0;
      if constexpr (CausalMask) {
        constexpr int kTileQ = get<0>(TileShapeQK{});
        // blk_q is the dispatch rank. Every sequence runs its own heaviest
        // (last) Q tile first, so in a varlen batch the short sequences'
        // heavy tiles do not wait behind the longest one's light tiles.
        blk_q = cute::ceil_div(seq_len_qo, kTileQ) - 1 - blk_q;
        if (blk_q < 0) continue;
        if constexpr (!LocalMask) {
          // Tail first: a partial Q tile takes rows
          // [0, tail) (shortest key range) instead of the last rows
          // (longest), so it no longer costs about a full tile at the end of
          // the heavy-first order. The full tiles move down by tail rows.
          int const tail = seq_len_qo % kTileQ;
          if (params.scheduler.tail_first && tail != 0 && seq_len_qo > kTileQ) {
            if (blk_q == 0) {
              seq_len_kv -= seq_len_qo - tail;
              seq_len_qo = tail;
            } else {
              q_shift = tail;
              seq_len_qo -= tail;
              blk_q -= 1;
            }
          }
        }
      } else {
        if (blk_q * get<0>(TileShapeQK{}) >= seq_len_qo) continue;
      }
      auto blk_qv = make_coord(blk_q, blk_v);

      auto full_tile_offset = seq_len_kv - seq_len_qo;
      int seq_coord =
          cute::min(seq_len_qo, (blk_q * get<0>(TileShapeQK{}) + q_offset_sg));

      // calc sg level seq_len_kv
      const int sg_seq_len =
          LocalMask ? cute::min(
                          seq_len_kv,
                          full_tile_offset + seq_coord + q_sg_tile +
                              params.mainloop.local_right)
          : CausalMask
              ? cute::min(seq_len_kv, full_tile_offset + seq_coord + q_sg_tile)
              : seq_len_kv;
      const int sg_k_block0 =
          LocalMask
              ? cute::max(
                    seq_coord + full_tile_offset - params.mainloop.local_left,
                    0) /
                    get<1>(TileShapeQK{})
              : 0;
      const int sg_k_blocks = cute::ceil_div(sg_seq_len, get<1>(TileShapeQK{}));
      const int sg_k_blocks_causal =
          CausalMask ? (seq_coord + full_tile_offset) / get<1>(TileShapeQK{})
                     : 0;
      // Local mask "safe" block bounds: K blocks in [l_safe, r_safe] lie fully
      // within the local window, so the per-element local masking can be
      // skipped for them. Only tiles with K < l_safe (need left mask) or
      // K > r_safe (need right mask) require the masking pass.
      const int sg_k_block_local_l_safe =
          LocalMask ? cute::ceil_div(
                          cute::max(
                              seq_coord + q_sg_tile - 1 + full_tile_offset -
                                  params.mainloop.local_left,
                              0),
                          get<1>(TileShapeQK{}))
                    : 0;
      const int sg_k_block_local_r_safe =
          LocalMask
              ? (seq_coord + full_tile_offset + params.mainloop.local_right +
                 1) / get<1>(TileShapeQK{}) -
                    1
              : 0;

      // Every subgroup in the workgroup runs the same K-loop range (they
      // split its K/V prefetches). Reduce the per-SG bounds across the WG:
      //   k_block0        = min across WG (start no later than any SG)
      //   k_blocks        = max across WG (end no earlier than any SG)
      //   seq_len         = max across WG (common LocalMask upper bound)
      //   k_blocks_causal = min across WG (turn on causal masking no later
      //                                    than any SG needs it)
      //   k_block_local_l_safe = max across WG (left mask off no earlier
      //                                         than any SG needs it on)
      //   k_block_local_r_safe = min across WG (right mask on no earlier
      //                                         than any SG needs it on)
      // Per-element causal / local / remainder masking inside the mainloop
      // handles the widened range safely for SGs that didn't need it.
      // Causal bounds grow with the SG's first row, so without a local window
      // the WG max/min are the last/first SG's, computed without a reduction.
      auto causal_bounds = [&](int sg_off) {
        int const coord =
            cute::min(seq_len_qo, blk_q * get<0>(TileShapeQK{}) + sg_off);
        return cute::make_tuple(
            cute::ceil_div(
                cute::min(seq_len_kv, full_tile_offset + coord + q_sg_tile),
                get<1>(TileShapeQK{})),
            (coord + full_tile_offset) / get<1>(TileShapeQK{}));
      };
      constexpr bool kCausalOnly = CausalMask && !LocalMask;
      // Without SLM, paged subgroups walk their own K range and prefetch up to
      // k_blocks_prefetch; non-paged keeps the work-group bounds unchanged.
      constexpr bool kSgBounds = PagedKV && is_empty_v<MainloopSharedStorage> &&
                                 is_empty_v<EpilogueSharedStorage>;
      auto wg = sycl::ext::oneapi::this_work_item::get_work_group<3>();
      const int k_block0 = [&] {
        if constexpr (kSgBounds) return sg_k_block0;
        return LocalMask ? sycl::reduce_over_group(
                               wg, sg_k_block0, sycl::minimum<int>{})
                         : 0;
      }();
      int k_blocks = sg_k_blocks;
      if constexpr (kSgBounds) {
        k_blocks = cute::max(0, sg_k_blocks);
      } else if constexpr (kCausalOnly) {
        k_blocks = get<0>(causal_bounds(get<0>(TileShapeQK{}) - q_sg_tile));
      } else if constexpr (CausalMask || LocalMask) {
        k_blocks =
            sycl::reduce_over_group(wg, sg_k_blocks, sycl::maximum<int>{});
      }
      const int seq_len =
          (LocalMask && !kSgBounds)
              ? sycl::reduce_over_group(wg, sg_seq_len, sycl::maximum<int>{})
              : sg_seq_len;
      int k_blocks_causal = 0;
      if constexpr (kSgBounds) {
        k_blocks_causal = CausalMask
                              ? cute::max(0, seq_coord + full_tile_offset) /
                                    get<1>(TileShapeQK{})
                              : 0;
      } else if constexpr (kCausalOnly) {
        k_blocks_causal = get<1>(causal_bounds(0));
      } else if constexpr (CausalMask) {
        k_blocks_causal = sycl::reduce_over_group(
            wg, sg_k_blocks_causal, sycl::minimum<int>{});
      }
      const int k_block_local_l_safe = [&] {
        if constexpr (kSgBounds) return sg_k_block_local_l_safe;
        return LocalMask
                   ? sycl::reduce_over_group(
                         wg, sg_k_block_local_l_safe, sycl::maximum<int>{})
                   : 0;
      }();
      const int k_block_local_r_safe = [&] {
        if constexpr (kSgBounds) return sg_k_block_local_r_safe;
        return LocalMask
                   ? sycl::reduce_over_group(
                         wg, sg_k_block_local_r_safe, sycl::minimum<int>{})
                   : 0;
      }();
      int k_blocks_prefetch = k_blocks;
      if constexpr (kSgBounds && kCausalOnly) {
        k_blocks_prefetch = cute::max(
            0, get<0>(causal_bounds(get<0>(TileShapeQK{}) - q_sg_tile)));
      } else if constexpr (kSgBounds && LocalMask) {
        k_blocks_prefetch =
            sycl::reduce_over_group(wg, k_blocks, sycl::maximum<int>{});
      }
      // Subgroups past the last query of a single-block tile only prefetch.
      bool prefetch_only = false;
      if constexpr (
          kCausalOnly && is_empty_v<MainloopSharedStorage> &&
          is_empty_v<EpilogueSharedStorage>) {
        prefetch_only =
            (kSgBounds ? k_blocks_prefetch : k_blocks) <= 1 &&
            blk_q * get<0>(TileShapeQK{}) + q_offset_sg >= seq_len_qo;
      }

      // 64-bit: stride * cumulative_length exceeds 2^31 for large batches.
      int64_t offset_q = 0, offset_k = 0, offset_v = 0, offset_o = 0;
      if constexpr (is_var_len) {
        auto qo_cumulative = s.seq_len_qo.cumulative_length;
        auto kv_cumulative = s.seq_len_kv.cumulative_length;
        // Use actual seq strides for offset computation
        offset_q = int64_t(get<0>(p.dQ)) * qo_cumulative[idx_b];
        offset_k = PagedKV ? 0 : int64_t(get<0>(p.dK)) * kv_cumulative[idx_b];
        offset_v = PagedKV ? 0 : int64_t(get<1>(p.dV)) * kv_cumulative[idx_b];
        offset_o = int64_t(get<0>(p.dO)) * qo_cumulative[idx_b];
      }
      offset_q += int64_t(get<0>(p.dQ)) * q_shift;
      offset_o += int64_t(get<0>(p.dO)) * q_shift;

      auto batch_dim = is_var_len ? 1 : s.batch;
      auto total_seqlen_kv =
          PagedKV ? params.mainloop.total_seqlen_kv : seq_len_kv;
      auto shape_Q =
          make_shape(seq_len_qo, s.head_size_qk, s.num_heads_q, batch_dim);
      auto shape_K = make_shape(
          total_seqlen_kv, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V = make_shape(
          s.head_size_vo, total_seqlen_kv, s.num_heads_kv, batch_dim);
      auto shape_O =
          make_shape(seq_len_qo, s.head_size_vo, s.num_heads_q, batch_dim);

      auto dcQ = const_cast<ElementQ*>(p.Q + offset_q);
      auto dcK = const_cast<ElementK*>(p.K + offset_k);
      auto dcV = const_cast<ElementV*>(p.V + offset_v);
      auto dcO = const_cast<ElementO*>(p.O + offset_o);

      auto layout_q = make_layout(shape_Q, p.dQ);
      auto layout_k = make_layout(shape_K, p.dK);
      auto layout_v = make_layout(shape_V, p.dV);
      auto layout_o = make_layout(shape_O, p.dO);

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), layout_q);
      Tensor K = make_tensor(make_gmem_ptr(dcK), layout_k);
      Tensor V = make_tensor(make_gmem_ptr(dcV), layout_v);
      Tensor O = make_tensor(make_gmem_ptr(dcO), layout_o);

      // O accumulator types
      FragA tArA;
      FragARow tA_max;
      FragSPartialRow tA_sum_partial;

      // Main loop
      int l_coord = is_var_len ? 0 : idx_b;
      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      if constexpr (kSgBounds) {
        mainloop.template operator()<LargeSurface>(
            Q(_, _, head_q, l_coord),
            K(_, _, head, l_coord),
            V(_, _, head, l_coord),
            tArA,
            tA_max,
            tA_sum_partial,
            blk_qv,
            idx_b,
            k_block0,
            k_blocks,
            k_blocks_causal,
            thr_id,
            seq_len,
            full_tile_offset,
            k_block_local_l_safe,
            k_block_local_r_safe,
            prefetch_only,
            k_blocks_prefetch);
      } else {
        mainloop.template operator()<LargeSurface>(
            Q(_, _, head_q, l_coord),
            K(_, _, head, l_coord),
            V(_, _, head, l_coord),
            tArA,
            tA_max,
            tA_sum_partial,
            blk_qv,
            idx_b,
            k_block0,
            k_blocks,
            k_blocks_causal,
            thr_id,
            seq_len,
            full_tile_offset,
            k_block_local_l_safe,
            k_block_local_r_safe,
            prefetch_only);
      }
      if (prefetch_only) continue;

      // return softmax_lse
      if constexpr (SoftmaxLSE) {
        // Collapse the deferred per-lane partial row sums into the full sum.
        auto tA_sum = reduce<0, ReduceMode::Horizontal>(
            tA_sum_partial, sycl::plus<void>{});
        static_assert(
            size<3>(typename TiledMMAPV::ThrLayoutVMNK{}) == 1,
            "softmax_lse requires ReduceK == 1 in TiledMMAPV");
        // Only the first V-block of a (q-tile, head, batch) writes LSE: the
        // softmax stats (tA_max/tA_sum) are reduced over keys and are therefore
        // identical for every V-block covering the same query rows.
        if (get<1>(blk_qv) == 0) {
          using ElementA = typename FragA::value_type;
          constexpr float kLn2 = 0.6931471805599453f;
          int q_tile_start = blk_q * get<0>(TileShapeQK{});
          int qo_cumul = 0;
          if constexpr (is_var_len) {
            qo_cumul = s.seq_len_qo.cumulative_length[idx_b];
          }
          qo_cumul += q_shift;

          // Same row ownership as the bf16 kernel (chunk_prefill_kernel.hpp):
          // after the key reduction a subgroup's logical row r lives in lane
          // (r % sg_size), register (r / sg_size), so every work-item writes
          // the rows it owns. Lanes past q_sg_tile hold no row.
          int lane_id = thr_id % intel::sg_size;
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tA_sum.size(); i++) {
            int row_in_sg = lane_id + intel::sg_size * i;
            if (row_in_sg >= q_sg_tile) continue;
            int q_in_batch = q_tile_start + q_offset_sg + row_in_sg;
            if (q_in_batch < seq_len_qo) {
              ElementA max_val = tA_max(i);
              ElementA sum_val = tA_sum(i);
              if constexpr (Sink) {
                constexpr float kLog2e = 1.4426950408889634074f;
                ElementA sink_log2 = static_cast<ElementA>(
                    static_cast<float>(p.ptr_S[head_q]) * kLog2e);
                ElementA m_new = sycl::fmax(max_val, sink_log2);
                ElementA scale_old = (m_new > max_val)
                                         ? sycl::native::exp2(max_val - m_new)
                                         : ElementA(1);
                ElementA sink_exp = (sink_log2 > -INFINITY)
                                        ? sycl::native::exp2(sink_log2 - m_new)
                                        : ElementA(0);
                max_val = m_new;
                sum_val = sum_val * scale_old + sink_exp;
              }
              float lse = static_cast<float>(max_val) * kLn2 +
                          sycl::log(static_cast<float>(sum_val));
              int global_q = qo_cumul + q_in_batch;
              // softmax_lse is (num_heads_q, total_seqlen_q); write directly
              // in that layout so no transpose/copy is needed by callers.
              p.softmax_lse[int64_t(head_q) * p.lse_stride + global_q] = lse;
            }
          }
        }
      }

      if constexpr (
          !is_empty_v<MainloopSharedStorage> &&
          !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // Epilogue
      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      if constexpr (Sink) {
        ElementSink s_head = p.ptr_S[head_q];
        epilogue.template operator()<false>(
            O(_, _, head_q, l_coord),
            tArA,
            tA_max,
            tA_sum_partial,
            blk_qv,
            s_head,
            thr_id);
      } else {
        epilogue.template operator()<false>(
            O(_, _, head_q, l_coord),
            tArA,
            tA_max,
            tA_sum_partial,
            blk_qv,
            static_cast<ElementSink>(0),
            thr_id);
      }
    }
  }
};

}  // namespace vllm_xpu_xe3_fp8

}  // namespace cutlass::fmha::kernel
