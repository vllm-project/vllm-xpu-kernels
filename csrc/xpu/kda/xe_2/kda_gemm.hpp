#pragma once

// GEMM helpers for the chunked KDA pipeline. The basic DPAS building blocks
// are shared with the Gated DeltaNet pipeline (gdn_attn/xe_2/gemm.hpp); this
// adds the one sharing pattern only KDA needs.

#include "csrc/xpu/gdn_attn/xe_2/gemm.hpp"

namespace kda_xe2 {
using namespace cute;

// Mirror of `gdn::gemm_TTS_fused_2A` for the opposite sharing pattern: one A
// operand multiplied against two different B operands (or against two n-tiles
// of the same one). Loading A once per k-tile removes half of the shared
// operand's traffic and, more importantly, halves the number of short k-loops,
// which is what these tiny GEMMs are actually latency bound on. KDA uses it
// twice: for `W = A^-1 @ Ka` / `U = A^-1 @ Vp`, which share the triangular
// inverse, and for the `S += U^T @ Kb` state update, where consecutive key
// blocks share the same `U^T` tile.
template <
    class ATensor,
    class B1Tensor,
    class B2Tensor,
    class SGCTensor1,
    class SGCTensor2,
    class TiledMMA>
CUTE_DEVICE void gemm_TTS_fused_2B(
    ATensor const& A,    // (M,K) shared A operand
    B1Tensor const& B1,  // (N,K) first B operand
    B2Tensor const& B2,  // (N,K) second B operand
    SGCTensor1& tCrC1,   // accumulator for A * B1^T
    SGCTensor2& tCrC2,   // accumulator for A * B2^T
    int wg_m,            // m tile index for the shared A
    int wg_n1,           // n tile index for B1
    int wg_n2,           // n tile index for B2
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  int local_id = item.get_local_linear_id();

  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB1 = make_identity_tensor(B1.shape());
  Tensor cB2 = make_identity_tensor(B2.shape());

  auto wg_tile = mma.tile_mnk();

  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor gB1 = local_tile(cB1, select<1, 2>(wg_tile), make_coord(wg_n1, _));
  Tensor gB2 = local_tile(cB2, select<1, 2>(wg_tile), make_coord(wg_n2, _));

  auto copy_a = get_block_2d_copy_A<void>(mma, A);
  auto copy_b1 = get_block_2d_copy_B<void>(mma, B1);
  auto copy_b2 = get_block_2d_copy_B<void>(mma, B2);

  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto thr_copy_b1 = copy_b1.get_slice(local_id);
  auto thr_copy_b2 = copy_b2.get_slice(local_id);

  // MMA fragments: A shared, B fragment reused for both B1 and B2.
  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB1(_, _, 0));

  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB1 = thr_copy_b1.partition_sg_fragment_D(gB1(_, _, 0));
  auto tBrB2 = thr_copy_b2.partition_sg_fragment_D(gB2(_, _, 0));

  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB1 = thr_copy_b1.partition_S(gB1);
  Tensor tBgB2 = thr_copy_b2.partition_S(gB2);

  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto prefetch_b1 = make_block_2d_prefetch(copy_b1);
  auto prefetch_b2 = make_block_2d_prefetch(copy_b2);

  auto thr_prefetch_A = prefetch_a.get_slice(local_id);
  auto thr_prefetch_B1 = prefetch_b1.get_slice(local_id);
  auto thr_prefetch_B2 = prefetch_b2.get_slice(local_id);

  auto pAgA = thr_prefetch_A.partition_S(gA);
  auto pBgB1 = thr_prefetch_B1.partition_S(gB1);
  auto pBgB2 = thr_prefetch_B2.partition_S(gB2);

  const int prefetch_dist = 3;

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;

  int k_tile_count = ceil_div(shape<1>(A), get<2>(wg_tile));
  int k_tile_prefetch = 0;

  CUTE_UNROLL
  for (; k_tile_prefetch < prefetch_dist; k_tile_prefetch++) {
    prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b1, pBgB1(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b2, pBgB2(_, _, _, k_tile_prefetch));
  }

  for (int k_tile = 0; k_tile < k_tile_count; k_tile++, k_tile_prefetch++) {
    barrier_arrive(barrier_scope);

    copy(copy_a, tAgA(_, _, _, k_tile), tArA);
    copy(copy_b1, tBgB1(_, _, _, k_tile), tBrB1);
    copy(copy_b2, tBgB2(_, _, _, k_tile), tBrB2);

    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b1, pBgB1(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b2, pBgB2(_, _, _, k_tile_prefetch));
    }

    reorder(tArA, tCrA);
    reorder(tBrB1, tCrB);
    cute::gemm(mma, tCrA, tCrB, tCrC1);

    reorder(tBrB2, tCrB);
    cute::gemm(mma, tCrA, tCrB, tCrC2);

    barrier_wait(barrier_scope);
  }
}

}  // namespace kda_xe2
