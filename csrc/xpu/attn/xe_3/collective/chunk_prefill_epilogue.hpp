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

#include <sycl/sycl.hpp>
#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/collective_epilogue.hpp"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/detail/layout.hpp"

#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/algorithm/tensor_algorithms.hpp"

#include "flash_attention_v2/utils/mha_copy_slm.hpp"
#include "csrc/xpu/attn/xe_3/collective/chunk_prefill_gqa.hpp"

#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" void
__builtin_IB_subgroup_setBlock2DAddressPayloadHeight(
    int* addrPayload, int height_minus_one);
#endif

namespace cutlass::fmha::collective {
// Arch-tagged inline namespace: gives these definitions a mangled name
// distinct from the other Xe architecture's identically named copies,
// while leaving name lookup (cutlass::fmha::...) unchanged.
inline namespace vllm_xpu_xe3 {

using namespace cute;

template <
    bool Sink_,
    class CollectiveMainloop,  // Attention mainloop
    class TileShapeO_,         // Shape of output tile, may be larger than P*V
                               // GEMM
    class TensorO_,            // 2D slice of global output tensor
    class TiledCopyO_ = void>  // Optional TiledCopy for loading O
class FMHAFwdEpilogue {
 public:
  //
  // Type Aliases
  //
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  using TileShapeO = TileShapeO_;
  using SGPerWG = decltype(product(
      take<1, 4>(shape(typename TiledMMAPV::ThrLayoutVMNK{}))));

  using TensorO = TensorO_;
  using TensorO2D =
      decltype(TensorO_{}(append<rank_v<TensorO_>>(make_coord(_, _), 0)));
  using ElementO = typename TensorO_::value_type;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using ElementA = typename FragA::value_type;

  // softmax sink, same dtype
  static constexpr bool Sink = Sink_;
  using ElementSink = typename CollectiveMainloop::TensorQ::element_type;

  // Split k-reduced tiles between participating subgroups.
  // Assumption: the A tile is contiguous.
  using ReduceK = decltype(size<3>(typename TiledMMAPV::ThrLayoutVMNK{}));

  static auto reduce_sg_v_helper() {
    constexpr auto v_total_sg = get<1>(SGTileShapeA{}) / intel::_SGSize{};
    constexpr auto v_avail_sg = ReduceK{} / ReduceSGQ{};
    return Int<
        (v_total_sg > v_avail_sg) ? cute::gcd(v_total_sg, v_avail_sg)
                                  : v_total_sg>{};
  }

  using SGTileShapeA = decltype(atuple_coshape(FragA{}.tv_layout()));
  using ReduceSGQ = decltype(cute::gcd(get<0>(SGTileShapeA{}), ReduceK{}));
  using ReduceSGV = decltype(reduce_sg_v_helper());
  using ReduceSGLayout =
      decltype(make_identity_layout(Shape<ReduceSGQ, ReduceSGV>{}));

  using SGTileShapeO =
      decltype(shape_div(take<0, 2>(SGTileShapeA{}), shape(ReduceSGLayout{})));

  using ReduceFragA = decltype(make_subgroup_tensor<ElementA>(
      make_layout(select<1, 0>(SGTileShapeO{}), Stride<E<1>, E<0>>{})));
  using ReduceFragARow = decltype(reduce<1>(ReduceFragA{}, sycl::plus<void>{}));

  static auto default_tiled_copy_O_base_helper() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled(
          TiledMMAPV{},
          ReduceFragA{}.tv_layout(),
          ReduceSGLayout{},
          TensorO2D{});
  }

  static auto default_tiled_copy_O_helper() {
    auto default_copy = default_tiled_copy_O_base_helper();
    // For 16-bit outputs, pack two values into each d32 block2D(d32.16x8nn).
    // This increases bytes per message and avoids the slower d16
    // store(d16.16x8nn).
    using DefaultStoreOp = typename decltype(default_copy)::CopyOp;
    if constexpr (
        sizeof_bits_v<ElementO> == 16 && DefaultStoreOp::AtomWidth <= 16) {
      static_assert(
          DefaultStoreOp::CopyBits == 16 && DefaultStoreOp::AtomWidth % 2 == 0);
      using D32StoreOp = XE_STORE_2D<
          32,
          DefaultStoreOp::AtomHeight,
          DefaultStoreOp::AtomWidth>;
      if constexpr (ReduceK{} == _1{}) {
        return make_block_2d_copy_CD(D32StoreOp{}, TiledMMAPV{}, TensorO2D{});
      } else {
        return make_block_2d_copy_CD_subtiled<ElementO>(
                   D32StoreOp{},
                   TiledMMAPV{},
                   atuple_coshape(ReduceFragA{}.tv_layout()),
                   ReduceSGLayout{},
                   TensorO2D{}.stride())
            .with(TensorO2D{});
      }
    } else {
      return default_copy;
    }
  }

  using DefaultTiledCopyO = decltype(default_tiled_copy_O_helper());
  using TiledCopyO =
      conditional_t<is_void_v<TiledCopyO_>, DefaultTiledCopyO, TiledCopyO_>;

  // Stateless design -- no arguments or parameters.
  struct Arguments {};
  struct Params {};

  // Shared memory storage
  // Note sum/max tiles are padded to 16 elements, due to limitations in CuTe
  // block load infrastructure.
  using AlignedSGTileA_Q =
      C<((size<0>(SGTileShapeA{}) + intel::sg_size - 1) / intel::sg_size) *
        intel::sg_size>;

  struct SharedStorageNone {};
  struct SharedStorageReduceK {
    cute::array<ElementA, size(SGTileShapeA{}) * SGPerWG{}> a_data;
    cute::array<ElementA, AlignedSGTileA_Q{} * SGPerWG{}> a_sum_data,
        a_max_data;
  };

  using SharedStorage = conditional_t<
      (ReduceK{} > _1{}),
      SharedStorageReduceK,
      SharedStorageNone>;

 private:
  SharedStorage& shared;

 public:
  static constexpr Params
  to_underlying_arguments(Arguments const& args, void* /* workspace */) {
    return {};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

  CUTLASS_HOST_DEVICE
  FMHAFwdEpilogue(Params const&, SharedStorage& shared_) : shared(shared_) {}

  template <
      bool SumIsReduced = false,
      bool GqaFused = false,
      typename QVCoord,
      typename FragSPRow>
  CUTLASS_DEVICE void operator()(
      TensorO2D const& O,        // Global O tensor: (q,v), or (group,v) heads
      FragA& tArA,               // O accumulator:   (q,v)
      FragARow& tA_max,          // Softmax row-wise max accumulator
      FragSPRow& tA_sum,         // Softmax row-wise partial sum (per-lane)
      QVCoord blk_qv,            // WG tile indices: (q,v)
      ElementSink const& tSink,  // Sink for current head
      int thr_id,                // Work-item ID
      GqaPackedRows const& gqa = {}) {  // Packed O rows when GqaFused

    using namespace cute;
    using ElementA = typename FragA::element_type;

    // Collapse the deferred per-lane partial row sums into the full row sum,
    // unless the caller already performed the horizontal reduction.
    auto tA_sum_full =
        reduce<0, ReduceMode::Horizontal>(tA_sum, sycl::plus<void>{});

    // Reduce k-blocks of A and A_sum across WG, if needed.
    auto [rA, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum_full, thr_id);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    /* Complete softmax, dividing out sums. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++) {
      if constexpr (Sink) {
        constexpr double kLog2e = 1.4426950408889634074;
        rA_sum(i) += sycl::native::exp2(
            static_cast<ElementA>(tSink * kLog2e) - tA_max(i));
      }
      // Fully-masked rows have a zero row sum; write 0 instead of 1/0 == inf
      // so O == 0 instead of NaN (mirrors DecodeFwdEpilogue).
      rA_sum(i) =
          rA_sum(i) > ElementA(0) ? ElementA(1) / rA_sum(i) : ElementA(0);
    }

    // CUTLASS_PRAGMA_UNROLL
    // for (int i = 0; i < rA.size(); i++)
    //   rA(i) *= broadcast<0>(rA_sum, rA, i);

    /* Tile output */
    // Fused tiles index packed rows over the (group, v) surface.
    Tensor cO = make_identity_tensor(
        GqaFused ? make_shape(gqa.group * gqa.positions, get<1>(O.shape()))
                 : O.shape());                         // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);  // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    /* Reorder tile and write out */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++)
      rA(i) *= broadcast<0>(rA_sum, rA, i);
    cute::reorder(rA, tOrO);
    if constexpr (GqaFused) {
      auto prepared_o = prepare_packed_row_payloads<true>(copy_o, tOgO, gqa);
      copy(copy_o, prepared_o, tOrO);
    } else {
      copy(copy_o, tOrO, tOgO);
    }
  }

  // Reduce k-blocks of A and A_sum across WG, if needed.
  // Note that each k block has its own scale factor based on A_max,
  //   so A/A_sum contributions need to be rescaled to match.
  template <typename FragA, typename FragARow, typename FragSPRow>
  CUTLASS_DEVICE decltype(auto) reduce_A(
      FragA& tArA,        // O accumulator:   (q,v)
      FragARow& tA_max,   // Softmax row-wise max accumulator
      FragSPRow& tA_sum,  // Softmax row-wise sum accumulator (reduced)
      int thr_id) {       // Work-item ID

    using namespace sycl::ext::oneapi::this_work_item;

    if constexpr (ReduceK{} == _1{}) {
      return std::make_tuple(tArA, tA_sum, true);
    } else {
      /* Identify A tile ID and k block for this subgroup. */
      auto thr_vak = group<1, 3>(TiledMMAPV{}.get_thr_layout_vmnk())
                         .get_flat_coord(assert_uniform(thr_id));
      auto a_tile = get<1>(thr_vak);
      auto k_blk = get<2>(thr_vak);

      /* Set up SLM tensors and partition A tiles among participating subgroups
       */
      auto shape_A =
          append(append(SGTileShapeA{}, ReduceK{}), SGPerWG{} / ReduceK{});
      auto shape_A_row = make_shape(
          get<0>(SGTileShapeO{}),
          shape(ReduceSGLayout{}),
          ReduceK{},
          SGPerWG{} / ReduceK{});

      /* Physical layouts, with subtile modes broken out */
      auto sA_layout = group<2, 4>(flat_divide(
          make_ordered_layout(shape_A, Step<_1, _0, _2, _3>{}),
          SGTileShapeO{}));
      auto sA_row_stride = make_stride(
          _1{},
          make_stride(get<0>(shape_A_row), _0{}),
          AlignedSGTileA_Q{},
          AlignedSGTileA_Q{} * ReduceK{});
      auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

      /* Coordinate layouts, with subtile modes broken out */
      auto basis2 = make_basis_like(SGTileShapeO{});
      auto sA_coords = make_layout(
          append(SGTileShapeO{}, shape(ReduceSGLayout{})),
          append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

      auto sA = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_data),
          sA_layout);  // (q,v,rblk_dst,rblk_src,a_tile)
      auto sA_max = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_max_data),
          sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)
      auto sA_sum = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_sum_data),
          sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)

      /* Write my contributions to SLM. */
      copy_block_r2s(tA_max, sA_max(_, _, k_blk, a_tile));
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_, _, k_blk, a_tile));
      copy_block_r2s(tArA, sA(_, _, _, k_blk, a_tile), sA_coords);

      bool active = (k_blk < size(ReduceSGLayout{})) ||
                    (ReduceK{} == size(ReduceSGLayout{}));  // help compiler out

      /* Wait for maxima to be available, signal other data available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);

      ReduceFragA rA;
      ReduceFragARow rA_sum, rA_max, rA_kmax[ReduceK{}];

      if (active) {
        /* Read A_max back from SLM and reduce. */
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          copy_block_s2r(sA_max(_, k_blk, kr, a_tile), rA_kmax[kr]);
        }

        rA_max = rA_kmax[0];
        for (int kr = 1; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++) {
            rA_max(i) = cute::max(rA_max(i), rA_kmax[kr](i));
          }
        }

        /* Calculate scale factors for aligning per-block maxima. */
        for (int kr = 0; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++) {
            rA_kmax[kr](i) = sycl::native::exp2(rA_kmax[kr](i) - rA_max(i));
          }
        }
      }

      /* Wait for A/A_sum data to be available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);

      if (active) {
        /* Read A/A_sum back from SLM, align scaling to new maxima, and reduce.
         */
        clear(rA_sum);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragARow rA_sum_read;
          copy_block_s2r(sA_sum(_, k_blk, kr, a_tile), rA_sum_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_sum_read.size(); i++) {
            rA_sum(i) += rA_sum_read(i) * rA_kmax[kr](i);
          }
        }

        clear(rA);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragA rA_read;
          copy_block_s2r(
              sA(_, _, k_blk, kr, a_tile), sA_coords(_, _, 0), rA_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_read.size(); i++) {
            rA(i) += rA_read(i) * broadcast<0>(rA_kmax[kr], rA, i);
          }
        }
      }
      return std::make_tuple(rA, rA_sum, active);
    }
  }
};

template <
    class CollectiveMainloop,  // Attention mainloop
    class TileShapeO_,  // Shape of output tile, may be larger than P*V GEMM
    class TensorO_,     // 2D slice of global output tensor
    class TensorLSE_ = void,   // Optional tensor for storing intermediate exp
                               // sums and max logits
    class TiledCopyO_ = void,  // Optional TiledCopy for loading O
    bool Sink_ = false>        // Whether to sink softmax into epilogue
class DecodeFwdEpilogue {
 public:
  //
  // Type Aliases
  //
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  using TileShapeO = TileShapeO_;
  using SGPerWG = decltype(product(
      take<1, 4>(shape(typename TiledMMAPV::ThrLayoutVMNK{}))));

  using TensorO = TensorO_;
  using TensorO2D =
      decltype(TensorO_{}(append<rank_v<TensorO_>>(make_coord(_, _), 0)));
  using ElementO = typename TensorO_::value_type;

  using TensorLSE = TensorLSE_;
  using TensorLSE2D = conditional_t<
      is_void_v<TensorLSE_>,
      void,
      decltype(TensorLSE_{}(append<rank_v<TensorLSE_>>(make_coord(_, _), 0)))>;
  using ElementLSE = conditional_t<
      is_void_v<TensorLSE_>,
      void,
      typename TensorLSE_::value_type>;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using ElementA = typename FragA::value_type;

  // softmax sink, same dtype
  static constexpr bool Sink = Sink_;
  using ElementSink = typename CollectiveMainloop::TensorQ::element_type;
  // Full-fp8: the mainloop biases the softmax exponent by +8 (see softmax()),
  // scaling both the P*V numerator and the row-sum denominator by 2^8. The sink
  // term is added to the denominator here, so it must carry the same bias.
  static constexpr bool Fp8Q =
      cute::is_same_v<ElementSink, cutlass::float_e5m2_t> ||
      cute::is_same_v<ElementSink, cutlass::float_e4m3_t>;
  static constexpr int kFp8SinkOffset = Fp8Q ? 8 : 0;

  // Split k-reduced tiles between participating subgroups.
  // Assumption: the A tile is contiguous.
  using ReduceK = decltype(size<3>(typename TiledMMAPV::ThrLayoutVMNK{}));

  static auto reduce_sg_v_helper() {
    constexpr auto v_total_sg = get<1>(SGTileShapeA{}) / intel::_SGSize{};
    constexpr auto v_avail_sg = ReduceK{} / ReduceSGQ{};
    return Int<
        (v_total_sg > v_avail_sg) ? cute::gcd(v_total_sg, v_avail_sg)
                                  : v_total_sg>{};
  }

  using SGTileShapeA = decltype(atuple_coshape(FragA{}.tv_layout()));
  using ReduceSGQ = decltype(cute::gcd(get<0>(SGTileShapeA{}), ReduceK{}));
  using ReduceSGV = decltype(reduce_sg_v_helper());
  using ReduceSGLayout =
      decltype(make_identity_layout(Shape<ReduceSGQ, ReduceSGV>{}));

  using SGTileShapeO =
      decltype(shape_div(take<0, 2>(SGTileShapeA{}), shape(ReduceSGLayout{})));

  using ReduceFragA = decltype(make_subgroup_tensor<ElementA>(
      make_layout(select<1, 0>(SGTileShapeO{}), Stride<E<1>, E<0>>{})));
  using ReduceFragARow = decltype(reduce<1>(ReduceFragA{}, sycl::plus<void>{}));

  static auto default_tiled_copy_O_helper() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled(
          TiledMMAPV{},
          ReduceFragA{}.tv_layout(),
          ReduceSGLayout{},
          TensorO2D{});
  }

  using DefaultTiledCopyO = decltype(default_tiled_copy_O_helper());
  using TiledCopyO =
      conditional_t<is_void_v<TiledCopyO_>, DefaultTiledCopyO, TiledCopyO_>;

  // Stateless design -- no arguments or parameters.
  struct Arguments {};
  struct Params {};

  // Shared memory storage
  // Note sum/max tiles are padded to 16 elements, due to limitations in CuTe
  // block load infrastructure.
  using AlignedSGTileA_Q =
      C<((size<0>(SGTileShapeA{}) + intel::sg_size - 1) / intel::sg_size) *
        intel::sg_size>;

  struct SharedStorageNone {};
  static constexpr int kNumATiles = SGPerWG::value / ReduceK::value;
  // When > 2 Q-tiles per WG would need >= 64 KiB of SLM for a_data (e.g.
  // decode_policy_q32_h256_p64), reduce one a_tile per SLM pass to keep SLM
  // <= 32 KiB (or <= 16 KiB for full fp8, preserving 2 WGs/Xe-core).
  static constexpr bool kPassPerATile =
      (kNumATiles > 2) &&
      (size(SGTileShapeA{}) * SGPerWG{} * sizeof(ElementA) >= 65536);
  static constexpr int kSmemATiles = kPassPerATile ? 1 : kNumATiles;

  struct SharedStorageReduceK {
    cute::array<ElementA, size(SGTileShapeA{}) * ReduceK{} * kSmemATiles>
        a_data;
    // copy_block_s2r reads a full subgroup width (intel::sg_size) from each
    // subgroup's row offset, so pad by one subgroup width to avoid
    // out-of-bounds SLM loads when ReduceSGQ > 1.
    cute::array<ElementA, AlignedSGTileA_Q{} * SGPerWG{} + intel::sg_size>
        a_sum_data, a_max_data;
  };

  using SharedStorage = conditional_t<
      (ReduceK{} > _1{}),
      SharedStorageReduceK,
      SharedStorageNone>;

 private:
  SharedStorage& shared;

 public:
  static constexpr Params
  to_underlying_arguments(Arguments const& args, void* /* workspace */) {
    return {};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

  CUTLASS_HOST_DEVICE
  DecodeFwdEpilogue(Params const&, SharedStorage& shared_) : shared(shared_) {}

  template <typename QVCoord>
  CUTLASS_DEVICE void operator()(
      TensorO2D const& O,  // Global O tensor: (q,v)
      FragA& tArA,         // O accumulator:   (q,v)
      FragARow& tA_max,    // Softmax row-wise max accumulator
      FragARow& tA_sum,    // Softmax row-wise sum accumulator
      QVCoord blk_qv,      // WG tile indices: (q,v)
      int thr_id) {        // Work-item ID

    using namespace cute;
    using ElementA = typename FragA::element_type;

    // Reduce k-blocks of A and A_sum across WG, if needed.
    auto [rA, rA_max_unused, rA_sum, active] =
        reduce_A(tArA, tA_max, tA_sum, thr_id);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    /* Complete softmax, dividing out sums. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++)
      // Fully-masked rows have a zero row sum; write 0 instead of 1/0 == inf
      // so O == 0 instead of NaN (mirrors DecodeFwdEpilogue).
      rA_sum(i) =
          rA_sum(i) > ElementA(0) ? ElementA(1) / rA_sum(i) : ElementA(0);

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++)
      rA(i) *= broadcast<0>(rA_sum, rA, i);

    /* Tile output */
    Tensor cO = make_identity_tensor(O.shape());       // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);  // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    /* Reorder tile and write out */
    reorder(rA, tOrO);
    copy(copy_o, tOrO, tOgO);
  }

  // splitK version
  template <typename QVCoord, class TensorSink>
  CUTLASS_DEVICE void operator()(
      TensorO2D const& O,                    // Global O tensor: (q,v)
      FragA& tArA,                           // O accumulator:   (q,v)
      FragARow& tA_max,                      // Softmax row-wise max accumulator
      FragARow& tA_sum,                      // Softmax row-wise sum accumulator
      QVCoord blk_qv,                        // WG tile indices: (q,v)
      int thr_id,                            // Work-item ID
      const TensorLSE2D& softmax_lse_accum,  // Per-split natural-log LSE
      int idx_kv_split,
      int head_group_q,
      TensorSink& tSink,  // Sink for current head
      int num_kv_splits,
      ElementLSE* ptr_lse = nullptr,  // softmax_lse row base (null = disabled)
      int lse_stride = 0,             // stride between packed GQA rows
      ElementO* unpacked_o_ptr = nullptr,
      int64_t o_stride_seq = 0,
      int64_t o_stride_heads = 0,
      int spec_q_len_active = 0,
      int spec_hg = 0,
      cutlass::FastDivmod divmod_hg = {1}) {
    using namespace cute;
    using ElementA = typename FragA::element_type;
    constexpr float kLn2 = 0.6931471805599453f;

    // Reduce k-blocks of A and A_sum across WG, if needed.
    // Decode tiles head_group_q across the grid's Q dimension (blk_qv[0]).
    // Within the tile, subgroups are laid out (a_tile, k_blk): a_tile picks
    // a block of sg_rows packed-Q rows, k_blk a KV slice. After reduce_A,
    // each active subgroup k_blk maps to (rblk_q, rblk_v) in ReduceSGLayout
    // and owns out_rows packed-Q rows starting at rblk_q * out_rows.
    constexpr int q_tile_rows = cute::size<0>(TileShapeO{});
    constexpr int sg_rows = cute::size<0>(SGTileShapeA{});
    constexpr int out_rows = cute::size<0>(SGTileShapeO{});
    constexpr int reduce_sg_q = ReduceSGQ::value;
    auto thr_vak = group<1, 3>(TiledMMAPV{}.get_thr_layout_vmnk())
                       .get_flat_coord(assert_uniform(thr_id));
    const int a_tile = get<1>(thr_vak);
    const int k_blk = get<2>(thr_vak);
    const int lane = thr_id % intel::sg_size;
    const int rblk_q = (ReduceK::value > 1) ? (k_blk % reduce_sg_q) : 0;
    const int rblk_v = (ReduceK::value > 1) ? (k_blk / reduce_sg_q) : 0;

    auto [rA, rA_max, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum, thr_id);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    // Fold learned per-head attention sink (split 0 only) after cross-SG
    // reduction using the reduced rA_max. Rescale rA and rA_sum by
    // exp2(rA_max - max(rA_max, sink_log2)) so exp2 never overflows even when
    // sink_logit >> rA_max or all keys in split 0 / a subgroup are masked.
    [[maybe_unused]] cute::
        conditional_t<Sink, cute::remove_cvref_t<decltype(rA_sum)>, int>
            rA_scale;
    if constexpr (Sink) {
      constexpr float kLog2e = 1.4426950408889634074f;
      fill(rA_scale, ElementA(1));
      if (idx_kv_split == 0) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < rA_sum.size(); i++) {
          const int local_row = i * intel::sg_size + lane;
          const int tile_row = a_tile * sg_rows + rblk_q * out_rows + local_row;
          const int q_row = get<0>(blk_qv) * q_tile_rows + tile_row;
          if (local_row < out_rows && tile_row < q_tile_rows &&
              q_row < head_group_q) {
            const int sink_idx = (spec_hg > 0)
                                     ? (q_row - divmod_hg.div(q_row) * spec_hg)
                                     : q_row;
            const ElementA sink_log2 = static_cast<ElementA>(
                static_cast<float>(tSink(sink_idx)) * kLog2e);
            const ElementA m_old = rA_max(i);
            const ElementA m_new = sycl::fmax(m_old, sink_log2);
            const ElementA scale_old = (m_new > m_old)
                                           ? sycl::native::exp2(m_old - m_new)
                                           : ElementA(1);
            const ElementA sink_exp =
                (sink_log2 > -INFINITY)
                    ? sycl::native::exp2(
                          sink_log2 - m_new + ElementA(kFp8SinkOffset))
                    : ElementA(0);
            rA_scale(i) = scale_old;
            rA_max(i) = m_new;
            rA_sum(i) = rA_sum(i) * scale_old + sink_exp;
          }
        }
      }
    }

    // Store one natural-log LSE for this KV split. ReduceSplitK uses it exactly
    // like CUDA FlashAttention: weight_i = exp(LSE_i - logsumexp(LSE)).
    // The sink (split 0 only) is already folded into rA_max/rA_sum above, so
    // rA_sum is the full softmax denominator for q_row. rA_max is in log2
    // units. Full fp8 scales the row sum by 2^kFp8SinkOffset (the mainloop's
    // +8 exponent bias); remove it so the reported LSE is unbiased.
    // Assume seq_len_qo == 1.
    // When !Sink and sg_rows <= sg_size, k_blk == 0 already holds all sg_rows
    // contiguously in rA_max(0)/rA_sum(0), so emit one coalesced subgroup store
    // instead of ReduceSGQ separate partial stores.
    if constexpr (!Sink && sg_rows <= intel::sg_size) {
      const int q_row = get<0>(blk_qv) * q_tile_rows + a_tile * sg_rows + lane;
      const bool row_valid = (k_blk == 0) && (lane < sg_rows) &&
                             (a_tile * sg_rows + lane < q_tile_rows) &&
                             (q_row < head_group_q);
      if (row_valid && (num_kv_splits > 1 || ptr_lse != nullptr)) {
        ElementLSE row_lse = static_cast<ElementLSE>(
            (static_cast<float>(rA_max(0)) - float(kFp8SinkOffset)) * kLn2 +
            sycl::log(static_cast<float>(rA_sum(0))));
        if (num_kv_splits > 1) {
          softmax_lse_accum(q_row, idx_kv_split) = row_lse;
        }
        if (ptr_lse != nullptr) {
          ptr_lse[q_row * lse_stride] = row_lse;
        }
      }
    } else if (rblk_v == 0 && (num_kv_splits > 1 || ptr_lse != nullptr)) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA_sum.size(); i++) {
        const int local_row = i * intel::sg_size + lane;
        const int tile_row = a_tile * sg_rows + rblk_q * out_rows + local_row;
        const int q_row = get<0>(blk_qv) * q_tile_rows + tile_row;
        if (local_row < out_rows && tile_row < q_tile_rows &&
            q_row < head_group_q) {
          ElementLSE row_lse = static_cast<ElementLSE>(
              (static_cast<float>(rA_max(i)) - float(kFp8SinkOffset)) * kLn2 +
              sycl::log(static_cast<float>(rA_sum(i))));
          if (num_kv_splits > 1) {
            softmax_lse_accum(q_row, idx_kv_split) = row_lse;
          }

          // Without a ReduceSplitK pass this work-item holds the complete
          // softmax statistics for its query row, so write softmax_lse here.
          if (ptr_lse != nullptr) {
            ptr_lse[q_row * lse_stride] = row_lse;
          }
        }
      }
    }

    // Normalize every split independently. ReduceSplitK combines normalized
    // partial outputs with exp(LSE_i - LSE_global), matching CUDA
    // FlashAttention's split-K contract. A split whose keys are all masked
    // (e.g. packed spec decode) has a zero row sum; write O = 0 instead of NaN.
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++) {
      ElementA inv_sum =
          rA_sum(i) > ElementA(0) ? ElementA(1) / rA_sum(i) : ElementA(0);
      if constexpr (Sink) {
        inv_sum *= rA_scale(i);
      }
      rA_sum(i) = inv_sum;
    }

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++) {
      rA(i) *= broadcast<0>(rA_sum, rA, i);
    }

    /* Tile output */
    Tensor cO = make_identity_tensor(O.shape());       // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);  // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    /* Reorder tile and write out */
    reorder(rA, tOrO);
    if (unpacked_o_ptr != nullptr) {
      const int sg_q0 =
          get<0>(blk_qv) * q_tile_rows + a_tile * sg_rows + rblk_q * out_rows;
      constexpr int kOAtomsM = decltype(size<1>(tOgO))::value;
      constexpr int kAtomORows = out_rows / kOAtomsM;
      const int o_rows = get<0>(O.shape());
      const int o_cols = get<1>(O.shape());
      const int active_rows =
          (spec_hg > 0) ? cute::min(head_group_q, spec_q_len_active * spec_hg)
                        : head_group_q;
      auto cOrO = thr_copy_o.partition_S(gO);
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < kOAtomsM; ++m) {
        const int atom_q0 = sg_q0 + m * kAtomORows;
        const int atom_valid =
            cute::max(0, cute::min(kAtomORows, active_rows - atom_q0));
        if (atom_valid <= 0) continue;
        int pos0 = 0;
        int h0 = 0;
        divmod_hg(pos0, h0, atom_q0);
        if (pos0 >= spec_q_len_active) continue;
        const int r0 = cute::min(atom_valid, spec_hg - h0);
        const int r1 = atom_valid - r0;
        ElementO* o_base0 = unpacked_o_ptr + int64_t(pos0) * o_stride_seq +
                            int64_t(h0) * o_stride_heads;
        if (r1 == 0 && o_stride_heads == o_cols &&
            (reinterpret_cast<uintptr_t>(o_base0) & 63u) == 0u) {
#ifdef __SYCL_DEVICE_ONLY__
          __builtin_IB_subgroup_setBlock2DAddressPayloadBase(
              copy_o.payload, static_cast<long>((uint64_t)o_base0));
          __builtin_IB_subgroup_setBlock2DAddressPayloadHeight(
              copy_o.payload, r0 - 1);
#endif
          Tensor cO_atom = domain_offset(make_coord(-atom_q0, _0{}), cO);
          Tensor gO_atom = local_tile(cO_atom, TileShapeO{}, blk_qv);
          auto tOgO_atom = thr_copy_o.partition_D(gO_atom);
          auto tOrO_m = tOrO(_, m, _);
          auto tOgO_m = tOgO_atom(_, m, _);
          copy(copy_o, tOrO_m, tOgO_m);
        } else if (
            o_stride_heads == o_cols &&
            ((int64_t(o_stride_seq) | int64_t(o_stride_heads)) *
                 int64_t(sizeof(ElementO)) % 64 ==
             0) &&
            (reinterpret_cast<uintptr_t>(o_base0) & 63u) == 0u) {
          // The atom straddles positions: one 2D block store per position.
          // Shifting the tile by the segment start gives the rows before it
          // negative coordinates and the rows after it ones past the height,
          // so the store writes only this position's rows.
          auto tOrO_m = tOrO(_, m, _);
          int seg = 0;
          int pos = pos0;
          int h = h0;
          while (seg < atom_valid && pos < spec_q_len_active) {
            const int n = cute::min(atom_valid - seg, spec_hg - h);
            ElementO* base = unpacked_o_ptr + int64_t(pos) * o_stride_seq +
                             int64_t(h) * o_stride_heads;
#ifdef __SYCL_DEVICE_ONLY__
            __builtin_IB_subgroup_setBlock2DAddressPayloadBase(
                copy_o.payload, static_cast<long>((uint64_t)base));
            __builtin_IB_subgroup_setBlock2DAddressPayloadHeight(
                copy_o.payload, n - 1);
#endif
            Tensor cO_seg =
                domain_offset(make_coord(-(atom_q0 + seg), _0{}), cO);
            Tensor gO_seg = local_tile(cO_seg, TileShapeO{}, blk_qv);
            auto tOgO_seg = thr_copy_o.partition_D(gO_seg);
            copy(copy_o, tOrO_m, tOgO_seg(_, m, _));
            seg += n;
            ++pos;
            h = 0;
          }
        } else {
          auto tOrO_m = tOrO(_, m, _);
          auto cOrO_m = cOrO(_, m, _);
          const bool two_pos = (r0 > 0 && r1 > 0 && r1 <= spec_hg);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tOrO_m.size(); ++i) {
            const int q_row = get<0>(cOrO_m(i));
            const int v_col = get<1>(cOrO_m(i));
            if (q_row < active_rows && q_row < o_rows && v_col < o_cols) {
              int pos = 0;
              int h = 0;
              if (two_pos) {
                const int local_r = q_row - atom_q0;
                pos = (local_r < r0) ? pos0 : (pos0 + 1);
                h = (local_r < r0) ? (h0 + local_r) : (local_r - r0);
              } else {
                divmod_hg(pos, h, q_row);
              }
              if (pos < spec_q_len_active) {
                unpacked_o_ptr
                    [int64_t(pos) * o_stride_seq + int64_t(h) * o_stride_heads +
                     v_col] = static_cast<ElementO>(tOrO_m(i));
              }
            }
          }
        }
      }
    } else {
      copy(copy_o, tOrO, tOgO);
    }
  }

  // Reduce k-blocks of A and A_sum across WG, if needed.
  // Note that each k block has its own scale factor based on A_max,
  //   so A/A_sum contributions need to be rescaled to match.
  template <typename FragA, typename FragARow>
  CUTLASS_DEVICE decltype(auto) reduce_A(
      FragA& tArA,       // O accumulator:   (q,v)
      FragARow& tA_max,  // Softmax row-wise max accumulator
      FragARow& tA_sum,  // Softmax row-wise sum accumulator
      int thr_id) {      // Work-item ID

    using namespace sycl::ext::oneapi::this_work_item;

    if constexpr (ReduceK{} == _1{}) {
      return std::make_tuple(tArA, tA_max, tA_sum, true);
    } else {
      /* Identify A tile ID and k block for this subgroup. */
      auto thr_vak = group<1, 3>(TiledMMAPV{}.get_thr_layout_vmnk())
                         .get_flat_coord(assert_uniform(thr_id));
      auto a_tile = get<1>(thr_vak);
      auto k_blk = get<2>(thr_vak);

      /* Set up SLM tensors and partition A tiles among participating subgroups
       */
      auto shape_A =
          append(append(SGTileShapeA{}, ReduceK{}), Int<kSmemATiles>{});
      auto shape_A_row = make_shape(
          get<0>(SGTileShapeO{}),
          shape(ReduceSGLayout{}),
          ReduceK{},
          SGPerWG{} / ReduceK{});

      /* Physical layouts, with subtile modes broken out */
      auto sA_layout = group<2, 4>(flat_divide(
          make_ordered_layout(shape_A, Step<_1, _0, _2, _3>{}),
          SGTileShapeO{}));
      auto sA_row_stride = make_stride(
          _1{},
          make_stride(get<0>(shape_A_row), _0{}),
          AlignedSGTileA_Q{},
          AlignedSGTileA_Q{} * ReduceK{});
      auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

      /* Coordinate layouts, with subtile modes broken out */
      auto basis2 = make_basis_like(SGTileShapeO{});
      auto sA_coords = make_layout(
          append(SGTileShapeO{}, shape(ReduceSGLayout{})),
          append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

      auto sA = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_data),
          sA_layout);  // (q,v,rblk_dst,rblk_src,a_tile)
      auto sA_max = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_max_data),
          sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)
      auto sA_sum = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_sum_data),
          sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)

      /* Write my contributions to SLM. */
      copy_block_r2s(tA_max, sA_max(_, _, k_blk, a_tile));
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_, _, k_blk, a_tile));
      if constexpr (!kPassPerATile) {
        copy_block_r2s(tArA, sA(_, _, _, k_blk, a_tile), sA_coords);
      }

      bool active = (k_blk < size(ReduceSGLayout{})) ||
                    (ReduceK{} == size(ReduceSGLayout{}));  // help compiler out

      /* Wait for maxima to be available, signal other data available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);

      ReduceFragA rA;
      ReduceFragARow rA_sum, rA_max, rA_kmax[ReduceK{}];

      if (active) {
        /* Read A_max back from SLM and reduce. */
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          copy_block_s2r(sA_max(_, k_blk, kr, a_tile), rA_kmax[kr]);
        }

        rA_max = rA_kmax[0];
        for (int kr = 1; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++) {
            rA_max(i) = cute::max(rA_max(i), rA_kmax[kr](i));
          }
        }

        /* Calculate scale factors for aligning per-block maxima. */
        for (int kr = 0; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++) {
            rA_kmax[kr](i) = sycl::native::exp2(rA_kmax[kr](i) - rA_max(i));
          }
        }
      }

      /* Wait for A/A_sum data to be available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);

      if (active) {
        /* Read A_sum back from SLM, align scaling to new maxima, and reduce.
         */
        clear(rA_sum);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragARow rA_sum_read;
          copy_block_s2r(sA_sum(_, k_blk, kr, a_tile), rA_sum_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_sum_read.size(); i++) {
            rA_sum(i) += rA_sum_read(i) * rA_kmax[kr](i);
          }
        }
      }

      if constexpr (kPassPerATile) {
        // Reduce one a_tile per SLM pass so large multi-Q-tile policies (e.g.
        // q32_h256) keep a_data compact in SLM. Every subgroup participates in
        // every barrier.
        CUTLASS_PRAGMA_UNROLL
        for (int p = 0; p < kNumATiles; ++p) {
          if (a_tile == p) {
            copy_block_r2s(tArA, sA(_, _, _, k_blk, 0), sA_coords);
          }
          barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
          barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
          if (active && a_tile == p) {
            clear(rA);
            CUTLASS_PRAGMA_UNROLL
            for (int kr = 0; kr < ReduceK{}; kr++) {
              ReduceFragA rA_read;
              copy_block_s2r(
                  sA(_, _, k_blk, kr, 0), sA_coords(_, _, 0), rA_read);
              CUTLASS_PRAGMA_UNROLL
              for (int i = 0; i < rA_read.size(); i++) {
                rA(i) += rA_read(i) * broadcast<0>(rA_kmax[kr], rA, i);
              }
            }
          }
          if (p + 1 < kNumATiles) {
            barrier_arrive(
                ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
            barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
          }
        }
      } else if (active) {
        clear(rA);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragA rA_read;
          copy_block_s2r(
              sA(_, _, k_blk, kr, a_tile), sA_coords(_, _, 0), rA_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_read.size(); i++) {
            rA(i) += rA_read(i) * broadcast<0>(rA_kmax[kr], rA, i);
          }
        }
      }
      return std::make_tuple(rA, rA_max, rA_sum, active);
    }
  }
};

}  // namespace vllm_xpu_xe3

}  // namespace cutlass::fmha::collective
