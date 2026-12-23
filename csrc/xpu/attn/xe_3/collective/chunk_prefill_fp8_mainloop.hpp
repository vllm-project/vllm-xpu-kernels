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

#include <array>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/sycl_vec.hpp"
#include "csrc/xpu/attn/fmha_fusion.hpp"

#ifndef VLLM_GRF_SIZE
  #define VLLM_GRF_SIZE 512
#endif

#ifdef __SYCL_DEVICE_ONLY__
// SYCL-TLA declares this builtin as ...PayloadHeigth, a spelling IGC does not
// resolve (the call is silently dropped). Declare the name IGC implements.
SYCL_EXTERNAL extern "C" void
__builtin_IB_subgroup_setBlock2DAddressPayloadHeight(
    int* addrPayload, int height_minus_one);
#endif

namespace cutlass::fmha {
// Arch-tagged inline namespace: gives these definitions a mangled name
// distinct from the other Xe architecture's identically named copies,
// while leaving name lookup (cutlass::fmha::...) unchanged.
inline namespace vllm_xpu_xe3_fp8 {

template <int Stages>
class XeDefault {};  // Default FMHA mainloop, P in registers.

}  // namespace vllm_xpu_xe3_fp8

};  // namespace cutlass::fmha

namespace cutlass::fmha::collective {
// Arch-tagged inline namespace: gives these definitions a mangled name
// distinct from the other Xe architecture's identically named copies,
// while leaving name lookup (cutlass::fmha::...) unchanged.
inline namespace vllm_xpu_xe3_fp8 {

static inline void sbarrier_wait() { asm volatile("sbarrier.wait\n"); }

static inline void sbarrier_signal() { asm volatile("sbarrier.signal\n"); }

static inline void gfence() { asm volatile("lsc_fence.ugm.none.group\n"); }

static inline void barrier() {
  asm volatile("lsc_fence.ugm.none.group\n");
  asm volatile("barrier\n");
}

using namespace cute;

// The Xe LSC 2D block descriptor stores the surface height in a 24-bit field,
// so one block-load surface addresses at most 2^24 rows. A paged K/V pool can
// be taller (e.g. head-major lb2hnc/lbhn2c or cross-layer caches); the host
// then runs the paged mainloop in has_large_surface mode, which splits K/V
// into sub-surfaces of kXeMaxSurfaceRows rows and routes each physical K tile
// to the sub-surface holding it.
inline constexpr int kXeMaxSurfaceRows = 1 << 24;

// Sub-surface holding physical K tile `tile` (a shift since tiles are a power
// of two in rows).
template <int TileK>
CUTLASS_DEVICE int xe_kv_surface(int tile) {
  static_assert(
      kXeMaxSurfaceRows % TileK == 0, "K tiles must not straddle sub-surfaces");
  return static_cast<int>(
      static_cast<unsigned>(tile) / (kXeMaxSurfaceRows / TileK));
}

// View of sub-surface `surf` of a 2D K or V tensor. RowMode is the token
// mode: 0 for K (k,d), 1 for V (d,k).
template <int RowMode, class Tensor2D>
CUTLASS_DEVICE auto xe_kv_sub_surface(Tensor2D const& t, int surf) {
  int64_t const row0 = int64_t(surf) * kXeMaxSurfaceRows;
  int64_t rows = int64_t(get<RowMode>(t.shape())) - row0;
  rows = rows < kXeMaxSurfaceRows ? rows : kXeMaxSurfaceRows;
  rows = rows < 1 ? 1 : rows;
  return make_tensor(
      t.data() + row0 * get<RowMode>(t.stride()),
      make_layout(replace<RowMode>(t.shape(), int(rows)), t.stride()));
}

// Re-point an existing block 2D payload at sub-surface `surf` of `t` by
// rewriting its base address and height in place, so a sub-surface switch
// needs no new copy atoms.
template <int RowMode, class Tensor2D>
CUTLASS_DEVICE void
xe_kv_retarget_payload(int* payload, Tensor2D const& t, int surf) {
#ifdef __SYCL_DEVICE_ONLY__
  auto const s = xe_kv_sub_surface<RowMode>(t, surf);
  __builtin_IB_subgroup_setBlock2DAddressPayloadBase(
      payload, static_cast<long>((uint64_t)raw_pointer_cast(s.data())));
  __builtin_IB_subgroup_setBlock2DAddressPayloadHeight(
      payload, int(get<RowMode>(s.shape())) - 1);
#endif
}

// Re-point every payload of a prepared K/V copy at sub-surface `surf`.
template <int RowMode, int N, class BaseT, class Tensor2D>
CUTLASS_DEVICE void xe_kv_retarget_payloads(
    Xe2DPreparedPayloads<N, BaseT>& prepared, Tensor2D const& t, int surf) {
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < N; ++i) {
    xe_kv_retarget_payload<RowMode>(prepared.payloads[i], t, surf);
  }
}

// Sub-surface 0 of `t` in large-surface mode, `t` itself otherwise.
template <bool LargeSurface, int RowMode, class Tensor2D>
CUTLASS_DEVICE decltype(auto) xe_kv_first_sub_surface(Tensor2D const& t) {
  if constexpr (LargeSurface) {
    return xe_kv_sub_surface<RowMode>(t, 0);
  } else {
    return (t);
  }
}

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
CUTE_DEVICE
uint32_t subgroup_any_less(float const& lhs, float const& rhs) {
  uint32_t result;
  asm("{\n"
      ".decl OUT_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl LHS_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl RHS_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl ANY_LESS v_type=P num_elts=16\n"
      "cmp.lt (M1_NM, 16) ANY_LESS LHS_F(0,0)<1;1,0> RHS_F(0,0)<1;1,0>\n"
      "(ANY_LESS.any) sel (M1_NM, 16) OUT_UD(0,0)<1> 0x1:ud 0x0:ud\n"
      "}\n"
      : "=rw"(result)
      : "rw"(lhs), "rw"(rhs));
  return result;
}
#else
CUTE_DEVICE
uint32_t subgroup_any_less(float const& /* lhs */, float const& /* rhs */) {
  CUTE_INVALID_CONTROL_PATH(
      "subgroup_any_less requires Intel Xe SYCL device target");
}
#endif

// exp2 whose result overwrites its source register (see softmax()).
CUTE_DEVICE
void exp2_inplace(float& x) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  asm("exp (M1, 16) %0(0,0)<1> %0(0,0)<1;1,0>\n" : "+rw"(x));
#else
  x = sycl::native::exp2(x);
#endif
}

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
    class DispatchPolicy_,
    bool CausalMask_,
    bool LocalMask_,
    bool PagedKV_,
    class TiledMMAQK_,  // Tiling for Q*K GEMM
    class TiledMMAPV_,  // Tiling for P*V GEMM
    int VTiles_,        // # of tiles in V dimension
    class TensorQ_,     // Global Q/K/V tensors
    class TensorK_,
    class TensorV_,
    class TiledCopyQ_ = void,  // Optional TiledCopy for loading Q
    class TiledCopyK_ = void,  // Optional TiledCopy for loading K
    class TiledCopyV_ = void>  // Optional TiledCopy for loading V
struct FMHAFwdMainloop {
  static_assert(
      cutlass::detail::dependent_false<DispatchPolicy_>,
      "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
    int Stages,
    bool CausalMask_,
    bool LocalMask_,
    bool PagedKV_,
    class TiledMMAQK_,
    class TiledMMAPV_,
    int VTiles_,
    class TensorQ_,
    class TensorK_,
    class TensorV_,
    class TiledCopyQ_,
    class TiledCopyK_,
    class TiledCopyV_>
struct FMHAFwdMainloop<
    XeDefault<Stages>,
    CausalMask_,
    LocalMask_,
    PagedKV_,
    TiledMMAQK_,
    TiledMMAPV_,
    VTiles_,
    TensorQ_,
    TensorK_,
    TensorV_,
    TiledCopyQ_,
    TiledCopyK_,
    TiledCopyV_> {
  //
  // Type Aliases
  //
  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  static constexpr int VTiles = VTiles_;
  // Head size (VTiles * PV N-tile) must be divisible by the QK K-tile so that
  // the GEMM1 reduction dimension splits evenly into DTiles register tiles.
  static_assert(
      (VTiles * decltype(get<1>(TileShapePV{}))::value) %
              decltype(get<2>(TileShapeQK{}))::value ==
          0,
      "Head size (VTiles * PV N-tile) must be divisible by the QK "
      "K-tile (BLK_QK_D); check the ShapeQK/ShapePV tile "
      "configuration for this head dimension.");
  static constexpr int DTiles = VTiles *
                                decltype(get<1>(TileShapePV{}))::value /
                                decltype(get<2>(TileShapeQK{}))::value;
  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SGPerWG = decltype(product(
      take<1, 4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  // Number of DPAS K-atoms spanned by one QK contraction tile.
  static constexpr int kAtomsPerD =
      decltype(get<2>(TileShapeQK{}))::value /
      decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;

  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;

  using ElementQ = typename TensorQ::engine_type::value_type;
  using ElementK = typename TensorK::engine_type::value_type;

  using TensorQ2D =
      decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_, _), 0)));
  using TensorK2D =
      decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_, _), 0)));
  using TensorV2D =
      decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_, _), 0)));

  using TiledCopyQ = conditional_t<
      is_void_v<TiledCopyQ_>,
      decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})),
      TiledCopyQ_>;
  using TiledCopyK = conditional_t<
      is_void_v<TiledCopyK_>,
      decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})),
      TiledCopyK_>;
  using TiledCopyV = conditional_t<
      is_void_v<TiledCopyV_>,
      decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})),
      TiledCopyV_>;

  // Preloaded / wide-B K operand (full-fp8 datapath only; SYCL-TLA preload_k).
  //
  // The baseline GEMM1 does `copy(K -> tKrK); reorder(tKrK -> tSrK); dpas`
  // immediately before Q*K. That costs (a) a full KV-tile register shuffle
  // every iteration, (b) a second KV-tile-sized register buffer (tSrK), and
  // (c) a fully exposed global-load latency, because the DPAS consuming the
  // tile is the very next instruction.
  //
  // When the DPAS B operand is 8-bit, the block-2D copy fragment already holds
  // the tile in an order the DPAS can consume directly if each pair of K-atoms
  // is addressed as one wide B vector (see gemm_qk_wide_b). That removes the
  // reorder and tSrK entirely, and lets the K tile for block i+1 be loaded
  // during block i (issued just before GEMM2), so its latency hides under the
  // P*V DPAS instead of stalling GEMM1.
  //
  // Requirements mirror the upstream SYCL-TLA FMHA mainloop:
  //   * default block-2D K copy (a custom TiledCopyK_ may not be wide-B safe),
  //   * 8-bit DPAS B operand whose type matches the K tensor element, so the
  //     raw copy fragment needs no conversion (this excludes the fp8-KV /
  //     f16-MMA path, which dequantizes tSrK in place),
  //   * a single D tile (or multi-D paged tiles within GRF budget) with 2 or 4
  //     K-atoms, so the wide-B pairing is exact.
  static constexpr int kSGQ =
      decltype(get<0>(TileShapeQK{}))::value / SGPerWG::value;
  static constexpr int kOFragGRFs =
      (kSGQ * VTiles * decltype(get<1>(TileShapePV{}))::value * 4) / 64;
  static constexpr int kKFragGRFs = (decltype(get<1>(TileShapeQK{}))::value *
                                     decltype(get<2>(TileShapeQK{}))::value) /
                                    64;
  static constexpr int kVFragGRFs = (decltype(get<1>(TileShapePV{}))::value *
                                     decltype(get<2>(TileShapePV{}))::value) /
                                    64;

  // The register budgets below assume 512 GRF; 256-GRF builds (NVL) keep K
  // in the copy-and-reorder path so the fp8 mainloop never spills.
  static constexpr bool PreloadK =
      VLLM_GRF_SIZE >= 512 && is_void_v<TiledCopyK_> &&
      sizeof_bits_v<typename TiledMMAQK::ValTypeB> == 8 &&
      cute::is_same_v<ElementK, typename TiledMMAQK::ValTypeB> &&
      (kAtomsPerD == 2 || kAtomsPerD == 4) &&
      (DTiles == 1 ||
       (PagedKV_ && kOFragGRFs + kKFragGRFs + kVFragGRFs <= 352 &&
        !LocalMask_));

  // Q*K DPAS over a K tile kept in its native block-2D copy layout.
  //
  // Consecutive pairs of DPAS K-atoms share one BWideVector, so K-atom `KAtom`
  // is the `KAtom % 2`-th half of wide vector `NAtoms * (KAtom / 2) + n`. The
  // DPAS atom selects that half through its compile-time B byte offset.
  template <bool NoAcc, int KAtom, class ATensor, class BTensor, class CTensor>
  CUTE_DEVICE static constexpr void
  gemm_qk_wide_b(ATensor const& A, BTensor const& B, CTensor& C) {
    using MMAOp = typename TiledMMAQK::MMA_Op;
    using DVector = typename remove_extent<typename MMAOp::DRegisters>::type;
    using AVector = typename remove_extent<typename MMAOp::ARegisters>::type;
    using BVector = typename remove_extent<typename MMAOp::BRegisters>::type;
    using BWideVector = typename MMAOp::BWideVector;
    using CVector = typename remove_extent<typename MMAOp::CRegisters>::type;

    constexpr int MAtoms =
        decltype(size<1>(typename CTensor::layout_type{}))::value;
    constexpr int NAtoms =
        decltype(size<2>(typename CTensor::layout_type{}))::value;
    constexpr int Owner = NAtoms * (KAtom / 2);
    constexpr int BByteOffset = (KAtom % 2) * sizeof(BVector);

    static_assert(sizeof(BWideVector) == 2 * sizeof(BVector));
    // Guard the layout assumption: the K copy fragment must be exactly
    // NAtoms * (kAtomsPerD / 2) wide B vectors, i.e. every DPAS B operand of
    // the tile is addressable as one half of one wide vector. If a different
    // copy atom is ever selected for K this stops compiling instead of
    // silently reading the wrong operand.
    constexpr int kBBytes =
        decltype(size(typename BTensor::layout_type{}))::value *
        cute::sizeof_bits_v<typename BTensor::engine_type::value_type> / 8;
    static_assert(
        kBBytes ==
            NAtoms * (kAtomsPerD / 2) * static_cast<int>(sizeof(BWideVector)),
        "Wide-B Q*K expects the K fragment to hold NAtoms * (kAtomsPerD / 2) "
        "wide DPAS B vectors");

    auto rB = recast<BWideVector>(B);
    for_each(make_seq<NAtoms>{}, [&](auto n) {
      for_each(make_seq<MAtoms>{}, [&](auto m) {
        auto rD = recast<DVector>(C(_, m, n));
        auto rA = recast<AVector>(A(_, m));
        // SYCL-TLA selects the null-src0 DPAS through the 3-argument fma
        // overload instead of the former NoAcc parameter.
        if constexpr (NoAcc) {
          MMAOp::template fma<BByteOffset>(
              rD[0], rA[0], rB[Owner + decltype(n)::value]);
        } else {
          auto rC = recast<CVector>(C(_, m, n));
          MMAOp::template fma<BByteOffset>(
              rD[0], rA[0], rB[Owner + decltype(n)::value], rC[0]);
        }
      });
    });
  }

  // TODO: static_asserts on TiledMMAPV here...

  //
  // Accumulator types
  //
  // FragS:    accumulator for Q*K MMA
  // FragO:    accumulator for P*V MMAs.
  //           Note: v mode may be split into multiple pieces
  //             to reduce register pressure.
  // Frag*Row types are reductions of the corresponding Frag* types
  //   over rows.
  //
  template <typename TiledMMA>
  using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(
      make_identity_tensor(select<0, 1>(TiledMMA{}.tile_mnk()))));

  using FragS = FragC<TiledMMAQK>;
  using FragSRow = decltype(reduce<1>(FragS{}, sycl::plus<void>{}));
  // Per-lane partial row sum: vertical (in-register) reduction only, deferring
  // the cross-lane horizontal hreduce of the softmax denominator to the
  // epilogue.
  using FragSPartialRow =
      decltype(reduce<1, ReduceMode::Vertical>(FragS{}, sycl::plus<void>{}));
  using FragSCol = decltype(reduce<0>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;

  using SingleFragA = FragC<TiledMMAPV>;  // (atom val,q',v')
  using FragA =
      expand_sg_fragment_t<SingleFragA, 1, VTiles>;  // (atom val,q',v',VV)
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename TiledMMAPV::ValTypeD;

  // Full-fp8 path: Q, K and V are all fp8, so both DPAS GEMMs run natively in
  // fp8. The per-tensor q/k descales are folded into the softmax scale; P is
  // cast to fp8 unbiased (see softmax()).
  static_assert(
      is_any_of_v<ElementQ, float_e5m2_t, float_e4m3_t> &&
          is_any_of_v<ElementK, float_e5m2_t, float_e4m3_t>,
      "chunk_prefill_fp8_mainloop is the full-fp8 (fp8 Q/K/V) path only");
  static constexpr bool CausalMask = CausalMask_;
  static constexpr bool LocalMask = LocalMask_;
  static constexpr bool PagedKV = PagedKV_;

  // User-facing arguments
  struct Arguments {
    ElementS const scale;
    void* const scale_k;
    void* const scale_v;
    void* const scale_q;

    // Paged KV Cache
    const int* ptr_page_table;
    int page_size;
    int max_pages_per_seq;
    int total_seqlen_kv;
    // Local Mask
    int local_left, local_right;
    // Physical stride between paged blocks in seq-position units
    int page_stride_elements;
  };

  // Kernel-facing parameters
  using Params = Arguments;

  // SLM data
  struct SharedStorage {};

  Params params;

  //
  // Methods
  //

  FMHAFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

  static constexpr Params
  to_underlying_arguments(Arguments const& args, void* /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;  // log_2(e)
    ElementS val = args.scale * static_cast<ElementS>(kLog2e);
    return Params{
        val,
        args.scale_k,
        args.scale_v,
        args.scale_q,
        args.ptr_page_table,
        args.page_size,
        args.max_pages_per_seq,
        args.total_seqlen_kv,
        args.local_left,
        args.local_right,
        args.page_stride_elements};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

  // Walks consecutive KV tiles of one sequence, preloading the page table one
  // wrap ahead via uniform scalar loads so intra-page steps are constant adds.
  struct PagedTileWalker {
    int const* page_table;
    int page;
    int tile;
    int last_page;
    int tiles_per_page;
    int page_stride_scaled;
    int wrap_bias;
    int cur_block;
    int next_block;

    CUTLASS_DEVICE static int
    load_entry(int const* row, int page_idx, int last_page) {
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      int const idx =
          sycl::group_broadcast(sg, cute::min(page_idx, last_page), 0);
      return sycl::group_broadcast(sg, row[idx], 0);
    }

    // SingleTilePerPage skips the intra-page counter when tiles_per_page == 1.
    template <bool SingleTilePerPage = false>
    CUTLASS_DEVICE int step_offset() {
      constexpr int kv_stride = get<1>(TileShapeQK{});
      if constexpr (SingleTilePerPage) {
        ++page;
        int const offset = (next_block - cur_block) * page_stride_scaled;
        cur_block = next_block;
        next_block = load_entry(page_table, page + 1, last_page);
        return offset;
      } else {
        auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
        ++tile;
        if (sycl::group_broadcast(sg, tile == tiles_per_page, 0)) {
          tile = 0;
          ++page;
          int const offset =
              (next_block - cur_block) * page_stride_scaled + wrap_bias;
          cur_block = next_block;
          next_block = load_entry(page_table, page + 1, last_page);
          return offset;
        }
        return kv_stride;
      }
    }
  };

  // Initializes the walker at tile K (shift/mask when tiles_per_page is a power
  // of two, one divide otherwise) and clamps page indices to valid range.
  CUTLASS_DEVICE PagedTileWalker
  paged_tile_walker(int K, int idx_b, int& start_idx) const {
    constexpr int kv_tile = get<1>(TileShapeQK{});
    int const tiles_per_page = cute::max(params.page_size / kv_tile, 1);
    int page, tile;
    if ((tiles_per_page & (tiles_per_page - 1)) == 0) {
      unsigned const shift = static_cast<unsigned>(
          __builtin_ctz(static_cast<unsigned>(tiles_per_page)));
      page = K >> shift;
      tile = K & (tiles_per_page - 1);
    } else {
      page = K / tiles_per_page;
      tile = K - page * tiles_per_page;
    }
    int const last_page = cute::max(params.max_pages_per_seq - 1, 0);
    int const* row = params.ptr_page_table + idx_b * params.max_pages_per_seq;
    int const page_stride_tiles = params.page_stride_elements / kv_tile;
    int const cur_block = PagedTileWalker::load_entry(row, page, last_page);
    int const next_block =
        PagedTileWalker::load_entry(row, page + 1, last_page);
    start_idx = cur_block * page_stride_tiles + tile;
    return PagedTileWalker{
        row,
        page,
        tile,
        last_page,
        tiles_per_page,
        page_stride_tiles * kv_tile,
        (1 - tiles_per_page) * kv_tile,
        cur_block,
        next_block};
  }

  template <bool has_large_surface, typename QVCoord>
  CUTLASS_DEVICE void operator()(
      TensorQ2D const& Q_2D,    // (q,d)
      TensorK2D const& K_2D,    // (k,d)
      TensorV2D const& V_2D,    // (d,k)
      FragA& tArA,              // Output accumulator (q,v)
      FragARow& tA_max,         // Softmax row-wise max accumulator
      FragSPartialRow& tA_sum,  // Softmax row-wise partial sum (per-lane)
      QVCoord blk_qv,           // WG tile indices: (Q,V)
      int const& idx_b,         // WG tile indices: (B)
      int blk_k0,               // K block range: [K0,K1)
      int blk_k1,
      int blk_k1_causal,
      int thr_id,
      int seq_len,
      int full_tile_offset,
      int blk_local_l_safe,
      int blk_local_r_safe,
      bool prefetch_only = false,
      int prefetch_k1 = 0) {
    using namespace sycl::ext::oneapi::this_work_item;

    // Short dimension names:
    //    q = sequence len dimension for Q
    //    k = sequence len dimension for K
    //    d = head size dimension for K/Q
    //    v = head size dimension for V
    //   VV = MMA tile indices for V
    // Capital letters (Q, K, ...) refer to WG block indices.
    // Primed letters (q', k', ...) refer to atom block indices.

    constexpr int tile_k = get<1>(TileShapeQK{});

    auto tile_shape_v =
        make_shape(get<1>(TileShapePV{}) * C<VTiles>{}, get<2>(TileShapePV{}));

    /* Create proxy coordinate tensors for Q/K/P/V */
    Tensor cQ = make_identity_tensor(Q_2D.shape());               // (q,d)
    Tensor cK = make_identity_tensor(K_2D.shape());               // (k,d)
    Tensor cV = make_identity_tensor(V_2D.shape());               // (v,k)
    Tensor cP = make_identity_tensor(take<0, 2>(TileShapeQK{}));  // (q,k)

    /* Partition global tensors into workgroup tiles */
    Tensor gQ = local_tile(
        cQ, TileShapeQK{}, append(blk_qv, _), Step<_1, X, _1>{});  // (q,d,D)
    Tensor gK = local_tile(
        cK,
        TileShapeQK{},
        make_coord(_, _, _),
        Step<X, _1, _1>{});  // (k,d,K,D)
    Tensor gV =
        local_tile(cV, tile_shape_v, make_coord(get<1>(blk_qv), _));  // (v,k,K)
    Tensor gV_split = local_tile(
        gV,
        TileShapePV{},
        make_coord(_, _, 0),
        Step<X, _1, _1>{});  // (v,k,VV,K)
    auto tile_shape_k =
        make_shape(get<1>(TileShapeQK{}), get<2>(TileShapeQK{}) * C<DTiles>{});
    Tensor gK_prefetch =
        local_tile(cK, tile_shape_k, make_coord(_, 0));  // (k,d,K)

    /* Create global -> register copies */
    TiledCopyQ copy_q{Q_2D};
    TiledCopyK copy_k{xe_kv_first_sub_surface<has_large_surface, 0>(K_2D)};
    TiledCopyV copy_v{xe_kv_first_sub_surface<has_large_surface, 1>(V_2D)};

    /* Create MMAs */
    TiledMMAQK mma_qk{};
    TiledMMAPV mma_pv{};

    /* Slice TiledCopy/TiledMMA operations down to work-item level */
    auto thr_copy_q = copy_q.get_slice(thr_id);
    auto thr_copy_k = copy_k.get_slice(thr_id);
    auto thr_copy_v = copy_v.get_slice(thr_id);
    auto thr_mma_qk = mma_qk.get_slice(thr_id);
    auto thr_mma_pv = mma_pv.get_slice(thr_id);

    /* Partition coordinate tensors for copy */
    auto tQgQ = thr_copy_q.partition_S(gQ);        // (atom_val,q',d',D)
    auto tKgK = thr_copy_k.partition_S(gK);        // (atom_val,k',d',K,D)
    auto tVgV = thr_copy_v.partition_S(gV_split);  // (atom_val,v',k',VV,K)

    /* Create register fragments for MMA and copies */
    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0));
    [[maybe_unused]] auto tSrQ =
        thr_mma_qk.partition_sg_fragment_A(gQ(_, _, 0));
    std::array<decltype(tSrQ), DTiles> tSrQ_arr;
    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
    /* Unused on the PreloadK path, where the DPAS reads tKrK directly. */
    [[maybe_unused]] auto tSrK =
        thr_mma_qk.partition_sg_fragment_B(gK(_, _, 0, 0));
    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);
    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_, _, 0, 0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));

    /* Create TiledCopy objects for prefetches */
    constexpr int RegularKVPrefetchSGs =
        cute::bit_floor(static_cast<unsigned>(SGPerWG::value));
    constexpr int RegularKVPrefetchThreads =
        RegularKVPrefetchSGs * intel::sg_size;
    constexpr bool kAllSGsPrefetch =
        (RegularKVPrefetchSGs == static_cast<int>(SGPerWG::value));
    int const prefetch_thr_id =
        kAllSGsPrefetch ? thr_id
                        : (thr_id < RegularKVPrefetchThreads ? thr_id : 0);
    const auto subgroup_id = thr_id / intel::sg_size;
    bool const prefetch_sg_active =
        kAllSGsPrefetch || (subgroup_id < RegularKVPrefetchSGs);

    auto prefetch_k = make_block_2d_prefetch<RegularKVPrefetchSGs>(
        tile_shape_k, xe_kv_first_sub_surface<has_large_surface, 0>(K_2D));
    auto prefetch_v = make_block_2d_prefetch<RegularKVPrefetchSGs>(
        tile_shape_v, xe_kv_first_sub_surface<has_large_surface, 1>(V_2D));
    /* Partition global tensors for prefetch */
    auto pKgK = prefetch_k.get_slice(prefetch_thr_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(prefetch_thr_id).partition_S(gV);

    // ------
    // Kernel
    // ------

    /* Initialization steps for first block: Q/K prefetch, O init */
    using PreparedK_t = decltype(prepare_payloads(copy_k, tKgK(_, _, _, 0, 0)));
    using PreparedV_t = decltype(prepare_payloads(copy_v, tVgV(_, _, _, 0, 0)));
    std::array<PreparedK_t, DTiles> prepared_k;
    std::array<PreparedV_t, VTiles> prepared_v;

    auto k_seq_delta = [](auto n) { return make_coord(n, _0{}); };
    auto v_seq_delta = [](auto n) { return make_coord(_0{}, n); };

    /* Preload + reorder Q once; reused across all K iterations. */
    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      copy(copy_q, tQgQ(_, _, _, D), tQrQ);
      reorder(tQrQ, tSrQ_arr[D]);
    }

    /* Masking scalars */
    int lane_id = thr_id % intel::sg_size;
    constexpr int sg_tile_q = get<0>(TileShapeQK{}) / SGPerWG::value;
    int row_base = get<0>(blk_qv) * get<0>(TileShapeQK{}) +
                   (thr_id / intel::sg_size) * sg_tile_q;

    // Collective K/V prefetch runs two KV tiles ahead (SYCL-TLA Stages=2):
    // prime blk_k0 and blk_k0+1 here, then step one tile per iteration.
    constexpr int kv_stride = get<1>(TileShapeQK{});
    constexpr int kPrefetchDistance = 2;
    int next_page_idx = blk_k0, page_offset = kv_stride;
    int pf_page_offset = kv_stride;
    [[maybe_unused]] auto walker = [&] {
      if constexpr (PagedKV)
        return PagedTileWalker{};
      else
        return cute::tuple<>{};
    }();
    if constexpr (PagedKV) {
      walker = paged_tile_walker(blk_k0, idx_b, next_page_idx);
      pf_page_offset = walker.step_offset();
    }

    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      prepared_k[D] = prepare_payloads(copy_k, tKgK(_, _, _, next_page_idx, D));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      prepared_v[VV] =
          prepare_payloads(copy_v, tVgV(_, _, _, VV, next_page_idx));
    }

    auto prepared_pk =
        prepare_payloads(prefetch_k, pKgK(_, _, _, next_page_idx));
    auto prepared_pv =
        prepare_payloads(prefetch_v, pVgV(_, _, _, next_page_idx));

    // Large-surface mode: payloads address tiles relative to their sub-surface.
    // Track kv_surf (load payloads, tile K) and pf_surf (prefetch payloads,
    // tile K+1) independently because kPrefetchDistance == 2 can straddle a
    // sub-surface boundary between tile K and tile K+1.
    [[maybe_unused]] int kv_surf = 0, pf_surf = 0, last_surf = 0, pf_row = 0;
    if constexpr (has_large_surface) {
      last_surf = xe_kv_surface<1>(get<0>(K_2D.shape()) - 1);
      kv_surf = cute::min(xe_kv_surface<tile_k>(next_page_idx), last_surf);
      pf_surf = kv_surf;
      pf_row = next_page_idx * tile_k;
      if (kv_surf != 0) {
        int const rows = -kv_surf * kXeMaxSurfaceRows;
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) {
          prepared_k[D] += k_seq_delta(rows);
          xe_kv_retarget_payloads<0>(prepared_k[D], K_2D, kv_surf);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          prepared_v[VV] += v_seq_delta(rows);
          xe_kv_retarget_payloads<1>(prepared_v[VV], V_2D, kv_surf);
        }
        prepared_pk += k_seq_delta(rows);
        xe_kv_retarget_payloads<0>(prepared_pk, K_2D, kv_surf);
        prepared_pv += v_seq_delta(rows);
        xe_kv_retarget_payloads<1>(prepared_pv, V_2D, kv_surf);
      }
    }

    bool const do_prefetch = PagedKV
                                 ? (prefetch_sg_active && blk_k0 < prefetch_k1)
                                 : prefetch_sg_active;
    if constexpr (has_large_surface) {
      if (do_prefetch) {
        prefetch(prefetch_k, prepared_pk);
        prefetch(prefetch_v, prepared_pv);
      }
      if constexpr (kPrefetchDistance == 2) {
        // Advance the prefetch tracker from tile blk_k0 to tile blk_k0+1 and
        // express pf_page_offset relative to the new sub-surface. Keep this
        // outside `if (do_prefetch)` so the load cursor sees the same offset
        // and target sub-surface even on non-prefetching subgroups.
        pf_row += pf_page_offset;
        int const next_pf_surf = cute::min(xe_kv_surface<1>(pf_row), last_surf);
        pf_page_offset -= (next_pf_surf - pf_surf) * kXeMaxSurfaceRows;
        if (next_pf_surf != pf_surf) {
          pf_surf = next_pf_surf;
          if (do_prefetch) {
            xe_kv_retarget_payloads<0>(prepared_pk, K_2D, pf_surf);
            xe_kv_retarget_payloads<1>(prepared_pv, V_2D, pf_surf);
          }
        }
        if (do_prefetch) {
          prepared_pk += k_seq_delta(pf_page_offset);
          prepared_pv += v_seq_delta(pf_page_offset);
          prefetch(prefetch_k, prepared_pk);
          prefetch(prefetch_v, prepared_pv);
        }
      }
    } else if (do_prefetch) {
      prefetch(prefetch_k, prepared_pk);
      prefetch(prefetch_v, prepared_pv);
      if constexpr (kPrefetchDistance == 2) {
        /* Prime tile blk_k0+1 as well; the loop then advances to K+2. */
        int const prime_offset = PagedKV ? pf_page_offset : kv_stride;
        prepared_pk += k_seq_delta(prime_offset);
        prepared_pv += v_seq_delta(prime_offset);
        prefetch(prefetch_k, prepared_pk);
        prefetch(prefetch_v, prepared_pv);
      }
    }
    if (prefetch_only) return;

    clear(tArA);
    fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
    clear(tA_sum);

    /* Preload the first K tile; subsequent tiles are loaded one block ahead
     * inside the loop so their latency hides under GEMM2. The cursor is
     * advanced to phys(K+1) inside each iteration, once page_offset is
     * known. */
    if constexpr (PreloadK) {
      if constexpr (PagedKV) {
        if (blk_k0 < blk_k1) {
          copy(copy_k, prepared_k[0], tKrK);
        }
      } else {
        copy(copy_k, prepared_k[0], tKrK);
      }
    }

    bool check_remainder_k = (seq_len % tile_k != 0);

    // Per-tensor fp8 scales. Fold the q/k descales into the softmax scale
    // (S = Q·K is linear in Q and K) and defer scale_v to a single post-loop
    // output rescale (O = sum P_i·V_i is linear in V). K/V are then consumed
    // directly as fp8 by the DPAS GEMMs, so no per-element dequantize.
    float const scale_k = *static_cast<const float*>(params.scale_k);
    float const scale_v = *static_cast<const float*>(params.scale_v);
    ElementS effective_scale = params.scale * ElementS(scale_k);
    if (params.scale_q != nullptr) {
      effective_scale = effective_scale *
                        ElementS(*static_cast<const float*>(params.scale_q));
    }

    // Double-buffer K/V fragments on paged tiles when GRF budget allows; skip
    // V[0] preload on paged LocalMask to eliminate register spills.
    constexpr bool kDoubleK = PagedKV && PreloadK && (DTiles > 1) &&
                              !LocalMask &&
                              (kOFragGRFs + 2 * kKFragGRFs <= 320);
    // 256-GRF builds (NVL) preload V only within a smaller budget and never
    // double-buffer it, so they avoid register spills (which can hang Xe3).
    static constexpr int kPreloadVBudget = (VLLM_GRF_SIZE >= 512) ? 320 : 112;
    constexpr bool kPreloadV =
        (VLLM_GRF_SIZE >= 512 && !PagedKV) ||
        (!LocalMask && (kOFragGRFs + kVFragGRFs <= kPreloadVBudget));
    constexpr bool kDoubleV = PagedKV && kPreloadV && !LocalMask &&
                              VLLM_GRF_SIZE >= 512 &&
                              (kOFragGRFs + 2 * kVFragGRFs <= 320);
    [[maybe_unused]] auto tKrK_alt = [&] {
      if constexpr (kDoubleK)
        return thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
      else
        return cute::tuple<>{};
    }();
    [[maybe_unused]] auto tVrV_alt = [&] {
      if constexpr (kDoubleV)
        return thr_copy_v.partition_sg_fragment_D(gV_split(_, _, 0, 0));
      else
        return cute::tuple<>{};
    }();
    [[maybe_unused]] auto tArV_alt = [&] {
      if constexpr (kDoubleV)
        return thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));
      else
        return cute::tuple<>{};
    }();

    /* Main loop, blocked in k. The body is a generic lambda so the final K
     * tile can be peeled (SYCL-TLA run_mainloop_body<IsLastBlock>): only
     * that tile can need the k-remainder mask or skip the next-K preload, so
     * steady-state iterations then carry
     * neither the remainder-mask test nor the `K + 1 < blk_k1` guard on the
     * next-K preload, leaving GEMM1 -> softmax -> K preload as one basic
     * block for the finalizer scheduler.
     *
     * Causal masking is likewise a compile-time property of
     * the body (do_causal): the K range below the diagonal band [blk_k0,
     * blk_k1_causal) runs the unmasked body, the band itself runs a masked
     * copy. The mask is a no-op for tiles that lie fully below the diagonal,
     * so applying it to the whole band is safe for every subgroup.
     *
     * single_tile_page unswitches tiles_per_page == 1 out of the non-causal
     * paged steady-state loop. */
    auto mainloop_body = [&](auto is_last_block,
                             auto do_causal,
                             auto single_tile_page,
                             int K) {
      constexpr bool IsLastBlock = decltype(is_last_block)::value;
      constexpr bool DoCausal = CausalMask && decltype(do_causal)::value;
      constexpr bool SingleTilePage = decltype(single_tile_page)::value;

      [[maybe_unused]] int next_kv_surf = 0;
      [[maybe_unused]] bool kv_surf_switch = false;
      if constexpr (PagedKV) {
        page_offset = pf_page_offset;
        if constexpr (has_large_surface) {
          next_kv_surf = pf_surf;
          kv_surf_switch = (next_kv_surf != kv_surf);
          int const raw_pf_step = walker.template step_offset<SingleTilePage>();
          pf_row += raw_pf_step;
          int const next_pf_surf =
              cute::min(xe_kv_surface<1>(pf_row), last_surf);
          pf_page_offset =
              raw_pf_step - (next_pf_surf - pf_surf) * kXeMaxSurfaceRows;
          if (next_pf_surf != pf_surf) {
            pf_surf = next_pf_surf;
            if (prefetch_sg_active) {
              xe_kv_retarget_payloads<0>(prepared_pk, K_2D, pf_surf);
              xe_kv_retarget_payloads<1>(prepared_pv, V_2D, pf_surf);
            }
          }
        } else {
          pf_page_offset = walker.template step_offset<SingleTilePage>();
        }
      }

      /* V prefetch for tile K+kPrefetchDistance */
      if (prefetch_sg_active) {
        prepared_pv += v_seq_delta(pf_page_offset);
        prefetch(prefetch_v, prepared_pv);
      }

      /* GEMM 1: S = Q * K^T */
      if constexpr (PreloadK && DTiles == 1) {
        /* tKrK already holds this block's K tile in its native copy layout;
         * feed the DPAS directly with wide-B operand offsets. */
        auto const& tSrQ_d = tSrQ_arr[0];
        for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
          constexpr int KAtom = decltype(k)::value;
          gemm_qk_wide_b<KAtom == 0, KAtom>(tSrQ_d(_, _, k), tKrK, tSrS);
        });
        /* Move the K cursor to phys(K+1) for the next-K load issued before
         * GEMM2. */
        prepared_k[0] += k_seq_delta(page_offset);
        if constexpr (has_large_surface) {
          if (kv_surf_switch) {
            xe_kv_retarget_payloads<0>(prepared_k[0], K_2D, next_kv_surf);
          }
        }
      } else if constexpr (PreloadK) {
        // Multi-D PreloadK: overlap D+1's K load with D's wide-B DPAS.
        prepared_k[0] += k_seq_delta(page_offset);
        if constexpr (has_large_surface) {
          if (kv_surf_switch) {
            xe_kv_retarget_payloads<0>(prepared_k[0], K_2D, next_kv_surf);
          }
        }
        for_each(make_seq<DTiles>{}, [&](auto d) {
          constexpr int D = decltype(d)::value;
          auto& tKrK_cur = [&]() -> auto& {
            if constexpr (kDoubleK && D % 2 == 1)
              return tKrK_alt;
            else
              return tKrK;
          }();
          if constexpr (kDoubleK && D + 1 < DTiles) {
            auto& tKrK_nxt = [&]() -> auto& {
              if constexpr (D % 2 == 0)
                return tKrK_alt;
              else
                return tKrK;
            }();
            copy(copy_k, prepared_k[D + 1], tKrK_nxt);
            prepared_k[D + 1] += k_seq_delta(page_offset);
          }
          auto const& tSrQ_d = tSrQ_arr[D];
          for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
            constexpr int KAtom = decltype(k)::value;
            gemm_qk_wide_b<(D == 0 && KAtom == 0), KAtom>(
                tSrQ_d(_, _, k), tKrK_cur, tSrS);
          });
          if constexpr (!kDoubleK && D + 1 < DTiles) {
            copy(copy_k, prepared_k[D + 1], tKrK);
            prepared_k[D + 1] += k_seq_delta(page_offset);
          }
        });
        if constexpr (has_large_surface) {
          if (kv_surf_switch) {
            CUTLASS_PRAGMA_UNROLL
            for (int D = 1; D < DTiles; D++) {
              xe_kv_retarget_payloads<0>(prepared_k[D], K_2D, next_kv_surf);
            }
          }
        }
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) {
          copy(copy_k, prepared_k[D], tKrK);
          prepared_k[D] += k_seq_delta(page_offset);
          reorder(tKrK, tSrK);

          auto const& tSrQ_d = tSrQ_arr[D];
          if (D == 0) {
            // Null-src0 DPAS on the first K atom initializes tSrS without a
            // clear() (mma.without_acc(), as in chunk_prefill_mainloop.hpp).
            cute::gemm(
                mma_qk.without_acc(), tSrQ_d(_, _, 0), tSrK(_, _, 0), tSrS);
            CUTLASS_PRAGMA_UNROLL
            for (int k = 1; k < kAtomsPerD; k++) {
              cute::gemm(mma_qk, tSrQ_d(_, _, k), tSrK(_, _, k), tSrS);
            }
          } else {
            cute::gemm(mma_qk, tSrQ_d, tSrK, tSrS);
          }
        }
        if constexpr (has_large_surface) {
          if (kv_surf_switch) {
            CUTLASS_PRAGMA_UNROLL
            for (int D = 0; D < DTiles; D++) {
              xe_kv_retarget_payloads<0>(prepared_k[D], K_2D, next_kv_surf);
            }
          }
        }
      }

      /* K prefetch for tile K+kPrefetchDistance */
      if (prefetch_sg_active) {
        prepared_pk += k_seq_delta(pf_page_offset);
        prefetch(prefetch_k, prepared_pk);
      }

      /* Early V-load for VV=0: overlap memory latency with softmax scalar
       * work. Also reorder into tArV here so GEMM2 of VV=0 has no
       * copy/reorder left (SYCL-TLA preload_v). */
      if constexpr (kPreloadV) {
        copy(copy_v, prepared_v[0], tVrV);
        prepared_v[0] += v_seq_delta(page_offset);
        reorder(tVrV, tArV);
      }

      /* Causal masking and k remainder masking */
      if constexpr (DoCausal) {
        constexpr int kTileK = tile_k;
        constexpr int n_reps = kTileK / intel::sg_size;
        constexpr int elems_per_n = tSrS.size() / n_reps;
        int k_base = K * kTileK;
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < n_reps; n++) {
          int col = k_base + n * intel::sg_size + lane_id;
          int causal_bound = col - full_tile_offset - row_base;
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < elems_per_n; j++) {
            if (j < causal_bound) {
              tSrS(n * elems_per_n + j) = ElementS(-INFINITY);
            }
          }
        }
      }
      /* k masking for remainder tiles; only the final K tile can need it. */
      if (IsLastBlock && check_remainder_k) {
        // Tensor-free remainder masking
        constexpr int n_reps = tile_k / intel::sg_size;
        constexpr int elems_per_n = tSrS.size() / n_reps;
        int k_base = K * tile_k + lane_id;
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < n_reps; n++) {
          if (k_base + n * intel::sg_size >= seq_len) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < elems_per_n; j++) {
              tSrS(n * elems_per_n + j) = ElementS(-INFINITY);
            }
          }
        }
      }
      /* Local masking */
      if constexpr (LocalMask) {
        const bool need_left = (K < blk_local_l_safe);
        const bool need_right = (K > blk_local_r_safe);
        if (need_left || need_right) {
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(
              cPgP, take<0, 2>(TileShapeQK{}), make_coord(get<0>(blk_qv), K));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            int row_idx = get<0>(cS_thread(i));
            int col_idx = get<1>(cS_thread(i)) - full_tile_offset;
            bool left_mask = col_idx < row_idx - params.local_left;
            bool right_mask = col_idx > row_idx + params.local_right;
            if (left_mask || right_mask) {
              tSrS(i) = ElementS(-INFINITY);
            }
          }
        }
      }

      /* Apply softmax (deferred row-sum hreduce) */
      auto [rescale, tS_partial_sum, subgroup_needs_rescale] =
          softmax(effective_scale, tSrS, tA_max, tA_sum);
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      constexpr int kSumSize = decltype(tA_sum.size())::value;
      constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
      constexpr int kSumPerVT = kSumDivVT ? (kSumSize / VTiles) : 0;

      /* With the <512,64,64> tiles the generic cute::reorder (coalesced
       * Xe_Reorder fcvt atoms) beats a pairwise fp8 cvt pack by ~5 % causal /
       * ~2 % paged on CRI (A/B at 75.6k, 40 heads). */
      reorder(tSrS, tArP);

      /* Issue the next block's K load now: GEMM1 for this block is done, so
       * tKrK is free, and the load latency overlaps the GEMM2 DPAS below. */
      if constexpr (PreloadK && DTiles == 1 && !IsLastBlock) {
        copy(copy_k, prepared_k[0], tKrK);
      }

      /* GEMM 2: A += P * V, split in v dimension. tArV already holds this
       * tile; on paged tiles, double-buffer V when GRF budget allows. */
      if constexpr (!PagedKV) {
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          if (subgroup_needs_rescale) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
              tArA(_, _, _, VV)(i) *= broadcast<0>(rescale, tArA, i);
          }
          /* Rescale + accumulate per-lane partial row sums, fused into V loop.
           */
          if constexpr (kSumDivVT) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < kSumPerVT; j++) {
              int const i = VV * kSumPerVT + j;
              // rescale is subgroup-interleaved: row i lives in lane
              // i % sg_size, register i / sg_size.
              tA_sum(i) =
                  tA_sum(i) *
                      group_broadcast(
                          sg, rescale(i / intel::sg_size), i % intel::sg_size) +
                  tS_partial_sum(i);
            }
          }
          cute::gemm(mma_pv, tArP, tArV, tArA(_, _, _, VV));

          if (VV + 1 < VTiles) {
            int const next_vv = VV + 1;
            copy(copy_v, prepared_v[next_vv], tVrV);
            prepared_v[next_vv] += v_seq_delta(page_offset);
            reorder(tVrV, tArV);
          }
        }
      } else {
        for_each(make_seq<VTiles>{}, [&](auto vv) {
          constexpr int VV = decltype(vv)::value;
          auto load_v = [&](int idx_vv, auto& tVrV_dst, auto& tArV_dst) {
            copy(copy_v, prepared_v[idx_vv], tVrV_dst);
            prepared_v[idx_vv] += v_seq_delta(page_offset);
            reorder(tVrV_dst, tArV_dst);
          };
          if constexpr (!kPreloadV) {
            load_v(VV, tVrV, tArV);
          }
          auto& tArV_cur = [&]() -> auto& {
            if constexpr (kDoubleV && VV % 2 == 1)
              return tArV_alt;
            else
              return tArV;
          }();
          if constexpr (kDoubleV && VV + 1 < VTiles) {
            if constexpr (VV % 2 == 0) {
              load_v(VV + 1, tVrV_alt, tArV_alt);
            } else {
              load_v(VV + 1, tVrV, tArV);
            }
          }
          if constexpr (
              PreloadK && DTiles > 1 && !IsLastBlock && VV == VTiles - 1) {
            copy(copy_k, prepared_k[0], tKrK);
          }
          if (subgroup_needs_rescale) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
              tArA(_, _, _, VV)(i) *= broadcast<0>(rescale, tArA, i);
          }
          /* Rescale + accumulate per-lane partial row sums, fused into V loop.
           */
          if constexpr (kSumDivVT) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < kSumPerVT; j++) {
              int const i = VV * kSumPerVT + j;
              // rescale is subgroup-interleaved: row i lives in lane
              // i % sg_size, register i / sg_size.
              tA_sum(i) =
                  tA_sum(i) *
                      group_broadcast(
                          sg, rescale(i / intel::sg_size), i % intel::sg_size) +
                  tS_partial_sum(i);
            }
          }
          cute::gemm(mma_pv, tArP, tArV_cur, tArA(_, _, _, VV));

          if constexpr (kPreloadV && !kDoubleV && VV + 1 < VTiles) {
            load_v(VV + 1, tVrV, tArV);
          }
        });
      }

      // Large-surface mode: V loads switch once all V tiles for K are issued.
      if constexpr (has_large_surface) {
        if (kv_surf_switch) {
          CUTLASS_PRAGMA_UNROLL
          for (int VV = 0; VV < VTiles; VV++) {
            xe_kv_retarget_payloads<1>(prepared_v[VV], V_2D, next_kv_surf);
          }
        }
        kv_surf = next_kv_surf;
      }
    };

    /* Unmasked steady state ends where the diagonal band starts (causal) or
     * never (otherwise). blk_k1_causal <= blk_k1 - 1 whenever a causal WG
     * has any work, so the band always contains the peeled last tile. */
    int const k_unmasked_end =
        CausalMask ? cute::min(blk_k1_causal, blk_k1 - 1) : blk_k1 - 1;
    int K = blk_k0;
    auto steady_loop = [&](auto single_tile_page) {
      for (; K < k_unmasked_end; K++) {
        mainloop_body(cute::C<false>{}, cute::C<false>{}, single_tile_page, K);
      }
    };
    // Causal paged kernels keep the single loop: the unswitched copy costs
    // them ~2% (the extra loop perturbs the finalizer schedule).
    if constexpr (PagedKV && !CausalMask && !LocalMask && !has_large_surface) {
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      if (sycl::group_broadcast(sg, walker.tiles_per_page == 1, 0)) {
        steady_loop(cute::C<true>{});
      } else {
        steady_loop(cute::C<false>{});
      }
    } else {
      steady_loop(cute::C<false>{});
    }
    if constexpr (CausalMask) {
      for (; K < blk_k1 - 1; K++) {
        mainloop_body(cute::C<false>{}, cute::C<true>{}, cute::C<false>{}, K);
      }
    }
    if (K < blk_k1) {
      mainloop_body(cute::C<true>{}, cute::C<true>{}, cute::C<false>{}, K);
    }

    // Subgroups whose K range ends early keep prefetching their slice of the
    // remaining K/V tiles up to the work-group bound.
    if constexpr (PagedKV && (CausalMask || LocalMask)) {
      for (int Kt = cute::max(blk_k0, blk_k1); Kt < prefetch_k1; Kt++) {
        if constexpr (has_large_surface) {
          int const raw_pf_step = walker.step_offset();
          pf_row += raw_pf_step;
          int const next_pf_surf =
              cute::min(xe_kv_surface<1>(pf_row), last_surf);
          pf_page_offset =
              raw_pf_step - (next_pf_surf - pf_surf) * kXeMaxSurfaceRows;
          if (next_pf_surf != pf_surf) {
            pf_surf = next_pf_surf;
            if (prefetch_sg_active) {
              xe_kv_retarget_payloads<0>(prepared_pk, K_2D, pf_surf);
              xe_kv_retarget_payloads<1>(prepared_pv, V_2D, pf_surf);
            }
          }
        } else {
          pf_page_offset = walker.step_offset();
        }
        if (prefetch_sg_active) {
          prepared_pv += v_seq_delta(pf_page_offset);
          prefetch(prefetch_v, prepared_pv);
          prepared_pk += k_seq_delta(pf_page_offset);
          prefetch(prefetch_k, prepared_pk);
        }
      }
    }

    // Apply the deferred per-tensor V scale once after the K loop.
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tArA.size(); ++i) {
      tArA(i) *= ElementA(scale_v);
    }
  }

  // Single step of blocked softmax.
  // Returns (rescale, per-lane vertical partial sum). The cross-lane horizontal
  // reduction of the row-sum is deferred: tS_sum keeps per-lane partial sums
  // and is collapsed once in the epilogue (reduce<0, Horizontal>).
  CUTLASS_DEVICE
  auto softmax(
      ElementS scale,    // Effective softmax scale (fp8 q/k descales folded in)
      FragS& tS,         // Softmax src/dst block
      FragARow& tA_max,  // Softmax row-wise max accumulator
      FragSPartialRow& tA_sum) {  // Softmax row-wise partial sum (per-lane)

    // Full-fp8: no exponent bias on P. P = exp2(scale*S - max) lies in (0, 1]
    // and is cast to fp8 as-is for the P*V GEMM, matching the SYCL-TLA fp8
    // FMHA reference. (A +8 bias was tried; every formulation of it cost 5-6%
    // in the prefill mainloop.)

    /* Compute row-wise maxima for this block */
    auto tS_bmax =
        reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(
            tS, sycl::maximum<void>{});

    FragARow rescale;
    uint32_t subgroup_needs_rescale = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tA_max.size(); i++) {
      ElementS new_max = sycl::max(tA_max(i), scale * tS_bmax(i));
      subgroup_needs_rescale |= subgroup_any_less(tA_max(i), new_max);
      rescale(i) = sycl::native::exp2(tA_max(i) - new_max);
      tA_max(i) = new_max;
    }
    // Keep the O-rescale branch subgroup-uniform on paged kernels.
    if constexpr (PagedKV) {
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      subgroup_needs_rescale =
          sycl::group_broadcast(sg, subgroup_needs_rescale, 0);
    }

    /* Scale S and subtract maxima, then exponentiate */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = scale * tS(i) - broadcast<0>(tA_max, tS, i);

    /* exp2 in place (dst == src). With a fresh destination, register
     * allocation recycles exp sources as destinations of nearby mad/add
     * instructions, which adds WAR stalls on the math pipe. Overwriting the
     * source measured +2-3% on CRI full-fp8 prefill without any vISA
     * finalizer options. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++) {
      if constexpr (std::is_same_v<ElementS, float>)
        exp2_inplace(tS(i));
      else
        tS(i) = sycl::native::exp2(tS(i));
    }

    /* Per-lane vertical partial sum (deferred horizontal reduction) */
    auto tS_partial_sum =
        reduce<1, ReduceMode::Vertical>(tS, sycl::plus<void>{});

    constexpr int kSumSize = decltype(tA_sum.size())::value;
    constexpr bool kSumDivVT = (kSumSize % VTiles == 0);

    // When tS_sum.size() does not divide VTiles, rescale + accumulate the
    // partial sums once here instead of fusing per VTile in the PV loop.
    if constexpr (!kSumDivVT) {
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kSumSize; i++) {
        // rescale is subgroup-interleaved: row i lives in lane
        // i % sg_size, register i / sg_size.
        tA_sum(i) =
            tA_sum(i) *
                group_broadcast(
                    sg, rescale(i / intel::sg_size), i % intel::sg_size) +
            tS_partial_sum(i);
      }
    }

    return cute::make_tuple(rescale, tS_partial_sum, subgroup_needs_rescale);
  }
};

template <typename SGLayoutQK>
CUTLASS_HOST_DEVICE constexpr auto get_sg_layout_pv(SGLayoutQK const&) {
  return make_layout(
      get<0>(SGLayoutQK{}), Layout<_1, _0>{}, get<1>(SGLayoutQK{}));
}

// Get a P*V TiledMMA given K*Q tile size and SG configuration, for mainloops
//   not supporting S data interchange among subgroups (e.g. XeDefault).
template <
    typename MMAOp,
    typename WGTileQK,
    typename SGLayoutQK,
    typename TileV>
CUTLASS_HOST_DEVICE constexpr auto get_tiled_mma_pv(
    MMAOp const&,
    WGTileQK const& wg_tile_qk,
    SGLayoutQK const& sg_layout_qk,
    TileV const&) {
  using TileQ = decltype(get<0>(wg_tile_qk));
  using TileK = decltype(get<1>(wg_tile_qk));

  using WGTilePV = Shape<TileQ, TileV, TileK>;
  using SGLayoutPV = decltype(get_sg_layout_pv(sg_layout_qk));

  static_assert(
      size(SGLayoutPV{}) == size(SGLayoutQK{}),
      "Q*K cannot be parallelized in the head size dimension");

  return TiledMMAHelper<MMAOp, WGTilePV, SGLayoutPV>{};
}

}  // namespace vllm_xpu_xe3_fp8

}  // namespace cutlass::fmha::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
