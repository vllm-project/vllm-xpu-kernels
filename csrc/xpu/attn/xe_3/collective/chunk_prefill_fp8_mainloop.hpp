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
#include "flash_attention_v2/collective/fmha_fusion.hpp"

#ifndef VLLM_GRF_SIZE
  #define VLLM_GRF_SIZE 256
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
// be taller; the host then runs the paged mainloop in has_large_surface mode,
// which splits K/V into sub-surfaces of kXeMaxSurfaceRows rows and routes
// each physical K tile to the sub-surface holding it.
inline constexpr int kXeMaxSurfaceRows = 1 << 24;

template <int TileK>
CUTLASS_DEVICE int xe_kv_surface(int tile) {
  static_assert(
      kXeMaxSurfaceRows % TileK == 0, "K tiles must not straddle sub-surfaces");
  return static_cast<int>(
      static_cast<unsigned>(tile) / (kXeMaxSurfaceRows / TileK));
}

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

template <int RowMode, int N, class Tensor2D>
CUTLASS_DEVICE void xe_kv_retarget_payloads(
    Xe2DPreparedPayloads<N>& prepared, Tensor2D const& t, int surf) {
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < N; ++i) {
    xe_kv_retarget_payload<RowMode>(prepared.payloads[i], t, surf);
  }
}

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

  // Register footprint estimates (64 B / GRF on Xe3) used to gate V preload
  // and double-buffering so 256-GRF builds avoid spilling.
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

  //
  // Accumulator types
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

  template <bool LargeSurface = false, typename QVCoord>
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

    constexpr bool has_large_surface = PagedKV && LargeSurface;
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
    auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_, _, 0));
    std::array<decltype(tSrQ), DTiles> tSrQ_arr;
    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_, _, 0, 0));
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

    /* Initialization steps for first block: Q load, K/V payloads, O init */
    using PreparedK_t =
        decltype(prepare_payloads(copy_k, tKgK(_, _, _, 0, 0), tKrK));
    using PreparedV_t =
        decltype(prepare_payloads(copy_v, tVgV(_, _, _, 0, 0), tVrV));
    std::array<PreparedK_t, DTiles> prepared_k;
    std::array<PreparedV_t, VTiles> prepared_v;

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

    // Collective K/V prefetch runs two KV tiles ahead (Stages=2):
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
      prepared_k[D] =
          prepare_payloads(copy_k, tKgK(_, _, _, next_page_idx, D), tKrK);
    }
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      prepared_v[VV] =
          prepare_payloads(copy_v, tVgV(_, _, _, VV, next_page_idx), tVrV);
    }

    auto prepared_pk = prepare_payloads(
        prefetch_k, pKgK(_, _, _, next_page_idx), pKgK(_, _, _, next_page_idx));
    auto prepared_pv = prepare_payloads(
        prefetch_v, pVgV(_, _, _, next_page_idx), pVgV(_, _, _, next_page_idx));

    // Large-surface mode: payloads address tiles relative to their sub-surface.
    // Payload deltas move the block Y offset, which is the token mode of both
    // K (k,d) and V (d,k).
    [[maybe_unused]] int kv_surf = 0, pf_surf = 0, last_surf = 0;
    [[maybe_unused]] int kv_row = next_page_idx * tile_k;
    [[maybe_unused]] int pf_row = kv_row;
    if constexpr (has_large_surface) {
      last_surf = xe_kv_surface<1>(get<0>(K_2D.shape()) - 1);
      kv_surf = cute::min(xe_kv_surface<tile_k>(next_page_idx), last_surf);
      pf_surf = kv_surf;
      if (kv_surf != 0) {
        int const rows = -kv_surf * kXeMaxSurfaceRows;
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) {
          update_payloads(prepared_k[D], rows);
          xe_kv_retarget_payloads<0>(prepared_k[D], K_2D, kv_surf);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          update_payloads(prepared_v[VV], rows);
          xe_kv_retarget_payloads<1>(prepared_v[VV], V_2D, kv_surf);
        }
        update_payloads(prepared_pk, rows);
        xe_kv_retarget_payloads<0>(prepared_pk, K_2D, pf_surf);
        update_payloads(prepared_pv, rows);
        xe_kv_retarget_payloads<1>(prepared_pv, V_2D, pf_surf);
      }
    }

    bool const do_prefetch = PagedKV
                                 ? (prefetch_sg_active && blk_k0 < prefetch_k1)
                                 : prefetch_sg_active;
    if (do_prefetch) {
      prefetch_with_payloads(prefetch_k, prepared_pk, shape(pKgK(_, _, _, 0)));
      prefetch_with_payloads(prefetch_v, prepared_pv, shape(pVgV(_, _, _, 0)));
      if constexpr (kPrefetchDistance == 2) {
        /* Prime tile blk_k0+1 as well; the loop then advances to K+2. */
        int const prime_offset = PagedKV ? pf_page_offset : kv_stride;
        int prime_delta = prime_offset;
        if constexpr (has_large_surface) {
          int const new_pf_row = pf_row + prime_offset;
          int const new_pf_surf =
              cute::min(xe_kv_surface<1>(new_pf_row), last_surf);
          prime_delta =
              prime_offset - (new_pf_surf - pf_surf) * kXeMaxSurfaceRows;
          if (new_pf_surf != pf_surf) {
            xe_kv_retarget_payloads<0>(prepared_pk, K_2D, new_pf_surf);
            xe_kv_retarget_payloads<1>(prepared_pv, V_2D, new_pf_surf);
          }
          pf_row = new_pf_row;
          pf_surf = new_pf_surf;
        }
        update_payloads(prepared_pk, prime_delta);
        update_payloads(prepared_pv, prime_delta);
        prefetch_with_payloads(
            prefetch_k, prepared_pk, shape(pKgK(_, _, _, 0)));
        prefetch_with_payloads(
            prefetch_v, prepared_pv, shape(pVgV(_, _, _, 0)));
      }
    }
    if (prefetch_only) return;

    clear(tArA);
    fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
    clear(tA_sum);

    bool check_remainder_k = (seq_len % tile_k != 0);

    // Per-tensor fp8 scales. Fold the q/k descales into the softmax scale
    // (S = Q*K is linear in Q and K) and defer scale_v to a single post-loop
    // output rescale (O = sum P_i*V_i is linear in V). K/V are then consumed
    // directly as fp8 by the DPAS GEMMs, so no per-element dequantize.
    float const scale_k = (params.scale_k != nullptr)
                              ? *static_cast<const float*>(params.scale_k)
                              : 1.0f;
    float const scale_v = (params.scale_v != nullptr)
                              ? *static_cast<const float*>(params.scale_v)
                              : 1.0f;
    ElementS effective_scale = params.scale * ElementS(scale_k);
    if (params.scale_q != nullptr) {
      effective_scale = effective_scale *
                        ElementS(*static_cast<const float*>(params.scale_q));
    }

    // Gate V preload and double-buffering on the GRF budget so 256-GRF builds
    // avoid spilling registers (which can hang Xe3 hardware).
    static constexpr int kPreloadVBudget = (VLLM_GRF_SIZE >= 512) ? 320 : 112;
    constexpr bool kPreloadV =
        !LocalMask && (kOFragGRFs + kVFragGRFs <= kPreloadVBudget);
    constexpr bool kDoubleV = PagedKV && kPreloadV && !LocalMask &&
                              (VLLM_GRF_SIZE >= 512) &&
                              (kOFragGRFs + 2 * kVFragGRFs <= 320);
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

    auto mainloop_body = [&](auto is_last_block,
                             auto do_causal,
                             auto single_tile_page,
                             int K) {
      constexpr bool IsLastBlock = decltype(is_last_block)::value;
      constexpr bool DoCausal = CausalMask && decltype(do_causal)::value;
      constexpr bool SingleTilePage = decltype(single_tile_page)::value;

      if constexpr (PagedKV) {
        page_offset = pf_page_offset;
        pf_page_offset = walker.template step_offset<SingleTilePage>();
      }

      // Compute sub-surface retargeting deltas once per iteration if needed.
      int kv_delta = page_offset;
      [[maybe_unused]] int new_kv_surf = kv_surf;
      [[maybe_unused]] int new_kv_row = kv_row;
      if constexpr (has_large_surface) {
        new_kv_row = kv_row + page_offset;
        new_kv_surf = cute::min(xe_kv_surface<1>(new_kv_row), last_surf);
        kv_delta = page_offset - (new_kv_surf - kv_surf) * kXeMaxSurfaceRows;
      }

      int pf_delta = pf_page_offset;
      [[maybe_unused]] int new_pf_surf = pf_surf;
      [[maybe_unused]] int new_pf_row = pf_row;
      if constexpr (has_large_surface) {
        new_pf_row = pf_row + pf_page_offset;
        new_pf_surf = cute::min(xe_kv_surface<1>(new_pf_row), last_surf);
        pf_delta = pf_page_offset - (new_pf_surf - pf_surf) * kXeMaxSurfaceRows;
      }

      /* V prefetch for tile K+kPrefetchDistance */
      if (prefetch_sg_active) {
        update_payloads(prepared_pv, pf_delta);
        if constexpr (has_large_surface) {
          if (new_pf_surf != pf_surf) {
            xe_kv_retarget_payloads<1>(prepared_pv, V_2D, new_pf_surf);
          }
        }
        prefetch_with_payloads(
            prefetch_v, prepared_pv, shape(pVgV(_, _, _, 0)));
      }

      /* GEMM 1: S = Q * K^T */
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        copy_with_multi_payloads(copy_k, prepared_k[D], tKrK);
        update_payloads(prepared_k[D], kv_delta);
        if constexpr (has_large_surface) {
          if (new_kv_surf != kv_surf) {
            xe_kv_retarget_payloads<0>(prepared_k[D], K_2D, new_kv_surf);
          }
        }
        reorder(tKrK, tSrK);

        auto const& tSrQ_d = tSrQ_arr[D];
        if (D == 0) {
          // Null-src0 DPAS on the first K atom initializes tSrS without
          // clear().
          cute::gemm<true>(mma_qk, tSrQ_d(_, _, 0), tSrK(_, _, 0), tSrS);
          CUTLASS_PRAGMA_UNROLL
          for (int k = 1; k < kAtomsPerD; k++) {
            cute::gemm(mma_qk, tSrQ_d(_, _, k), tSrK(_, _, k), tSrS);
          }
        } else {
          cute::gemm(mma_qk, tSrQ_d, tSrK, tSrS);
        }
      }

      /* K prefetch for tile K+kPrefetchDistance */
      if (prefetch_sg_active) {
        update_payloads(prepared_pk, pf_delta);
        if constexpr (has_large_surface) {
          if (new_pf_surf != pf_surf) {
            xe_kv_retarget_payloads<0>(prepared_pk, K_2D, new_pf_surf);
          }
        }
        prefetch_with_payloads(
            prefetch_k, prepared_pk, shape(pKgK(_, _, _, 0)));
      }

      auto load_v_tile = [&](int idx_vv, auto& tVrV_dst, auto& tArV_dst) {
        copy_with_multi_payloads(copy_v, prepared_v[idx_vv], tVrV_dst);
        update_payloads(prepared_v[idx_vv], kv_delta);
        if constexpr (has_large_surface) {
          if (new_kv_surf != kv_surf) {
            xe_kv_retarget_payloads<1>(prepared_v[idx_vv], V_2D, new_kv_surf);
          }
        }
        reorder(tVrV_dst, tArV_dst);
      };

      /* Early V-load for VV=0: overlap memory latency with softmax scalar work
       * when the GRF budget allows. */
      if constexpr (kPreloadV) {
        load_v_tile(0, tVrV, tArV);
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
      /* Local masking (tensor-free to avoid register pressure at 256 GRF). */
      if constexpr (LocalMask) {
        const bool need_left = (K < blk_local_l_safe);
        const bool need_right = (K > blk_local_r_safe);
        if (need_left || need_right) {
          constexpr int n_reps = tile_k / intel::sg_size;
          constexpr int elems_per_n = tSrS.size() / n_reps;
          int k_base = K * tile_k;
          CUTLASS_PRAGMA_UNROLL
          for (int n = 0; n < n_reps; n++) {
            int col = k_base + n * intel::sg_size + lane_id;
            int shifted = col - full_tile_offset - row_base;
            int left_bound = shifted + params.local_left;
            int right_bound = shifted - params.local_right;
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < elems_per_n; j++) {
              if (j > left_bound || j < right_bound) {
                tSrS(n * elems_per_n + j) = ElementS(-INFINITY);
              }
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

      reorder(tSrS, tArP);

      /* GEMM 2: A += P * V, split in v dimension. */
      for_each(make_seq<VTiles>{}, [&](auto vv) {
        constexpr int VV = decltype(vv)::value;
        if constexpr (!kPreloadV) {
          load_v_tile(VV, tVrV, tArV);
        }
        auto& tArV_cur = [&]() -> auto& {
          if constexpr (kDoubleV) {
            if constexpr (VV % 2 == 1) return tArV_alt;
          }
          return tArV;
        }();
        if constexpr (kDoubleV) {
          if constexpr (VV + 1 < VTiles) {
            if constexpr (VV % 2 == 0) {
              load_v_tile(VV + 1, tVrV_alt, tArV_alt);
            } else {
              load_v_tile(VV + 1, tVrV, tArV);
            }
          }
        }
        if (subgroup_needs_rescale) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
            tArA(_, _, _, VV)(i) *= broadcast<0>(rescale, tArA, i);
        }
        /* Rescale + accumulate per-lane partial row sums, fused into V loop. */
        if constexpr (kSumDivVT) {
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < kSumPerVT; j++) {
            int const i = VV * kSumPerVT + j;
            tA_sum(i) =
                tA_sum(i) *
                    group_broadcast(
                        sg, rescale(i / intel::sg_size), i % intel::sg_size) +
                tS_partial_sum(i);
          }
        }
        cute::gemm(mma_pv, tArP, tArV_cur, tArA(_, _, _, VV));

        if constexpr (kPreloadV && !kDoubleV && VV + 1 < VTiles) {
          load_v_tile(VV + 1, tVrV, tArV);
        }
      });

      if constexpr (has_large_surface) {
        kv_row = new_kv_row;
        kv_surf = new_kv_surf;
        pf_row = new_pf_row;
        pf_surf = new_pf_surf;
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
    if constexpr (PagedKV && !CausalMask && !LocalMask) {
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
        pf_page_offset = walker.step_offset();
        int pf_delta = pf_page_offset;
        if constexpr (has_large_surface) {
          int const new_pf_row = pf_row + pf_page_offset;
          int const new_pf_surf =
              cute::min(xe_kv_surface<1>(new_pf_row), last_surf);
          pf_delta =
              pf_page_offset - (new_pf_surf - pf_surf) * kXeMaxSurfaceRows;
          if (prefetch_sg_active && new_pf_surf != pf_surf) {
            xe_kv_retarget_payloads<1>(prepared_pv, V_2D, new_pf_surf);
            xe_kv_retarget_payloads<0>(prepared_pk, K_2D, new_pf_surf);
          }
          pf_row = new_pf_row;
          pf_surf = new_pf_surf;
        }
        if (prefetch_sg_active) {
          update_payloads(prepared_pv, pf_delta);
          prefetch_with_payloads(
              prefetch_v, prepared_pv, shape(pVgV(_, _, _, 0)));
          update_payloads(prepared_pk, pf_delta);
          prefetch_with_payloads(
              prefetch_k, prepared_pk, shape(pKgK(_, _, _, 0)));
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
  // reduction of the row-sum is deferred: tA_sum keeps per-lane partial sums
  // and is collapsed once in the epilogue (reduce<0, Horizontal>).
  CUTLASS_DEVICE
  auto softmax(
      ElementS scale,    // Effective softmax scale (q/k descales folded)
      FragS& tS,         // Softmax src/dst block
      FragARow& tA_max,  // Softmax row-wise max accumulator
      FragSPartialRow& tA_sum) {  // Softmax row-wise partial sum (per-lane)

    // Full-fp8: no exponent bias on P. P = exp2(scale*S - max) lies in (0, 1]
    // and is cast to fp8 as-is for the P*V GEMM.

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

    /* exp2 in place (dst == src). */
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
