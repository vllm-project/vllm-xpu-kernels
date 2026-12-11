// SPDX-License-Identifier: Apache-2.0
// MXFP8 decode launchers: one short-lived workgroup a live (row chunk, N tile).
#pragma once

#include "xe_moe_gemm_greedy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

// <TileN, SGN, Prefetch, ChunkM>
template <int, int, int, int>
struct GreedyKernelMxfp8Decode;

namespace mxfp8_decode {

constexpr int kTileK = 64;
// Counts a lane of find_chunk holds: 16 lanes cover every expert.
constexpr int kLaneCounts = kMxfp8DecodeMaxExperts / 16;

// Rows row0.. of one (expert, N tile) over the whole K loop.
template <class Policy, int Prefetch>
CUTE_DEVICE void run_tile(
    GreedyKernelArguments const& args,
    greedy::PlanRecord rec,
    int n_tile,
    int row0) {
  using Cfg = typename Policy::Base;
  using ElementA = typename Cfg::ElementA;
  using ElementB = typename Cfg::ElementB;
  using ElementOutput = typename Cfg::ElementOutput;
  using ElementScaleA = typename Cfg::ElementScaleA;
  using ElementScaleB = typename Cfg::ElementScaleB;
  using TiledMma = typename Policy::TiledMma;
  static_assert(Cfg::ScaleKind == MoEScaleKind::MXBlock && Cfg::PrepackB);
  static_assert(cute::sizeof_bits_v<ElementA> == 8);
  static_assert(cute::sizeof_bits_v<ElementB> == 8);

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = int(item.get_local_linear_id());
  const int sg_id = local_id / 16;

  const int m = rec.rows - row0;
  const int n = args.n;
  const int k = args.k;
  const int b_k = args.b_k;
  const int64_t row = rec.row_offset + row0;
  const int64_t expert = rec.expert;
  const int64_t scale_k = (int64_t(k) + Cfg::ScaleBlock - 1) / Cfg::ScaleBlock;
  const int64_t pitch = greedy::padded_rows(rec.rows);

  auto A = make_tensor(
      make_gmem_ptr(static_cast<ElementA const*>(args.a) + row * k),
      make_layout(
          make_shape(m, k, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideA{}, cute::make_shape(m, k, 1))))(_, _, 0);
  auto B = make_tensor(
      make_gmem_ptr(static_cast<ElementB const*>(args.b) + expert * n * b_k),
      make_layout(
          make_shape(n, b_k, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideB{}, cute::make_shape(n, b_k, 1))))(_, _, 0);
  auto D = make_tensor(
      make_gmem_ptr(static_cast<ElementOutput*>(args.d) + row * n),
      make_layout(
          make_shape(m, n, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideD{}, cute::make_shape(m, n, 1))))(_, _, 0);
  auto SA = make_tensor(
      make_gmem_ptr(
          static_cast<ElementScaleA const*>(args.sa) +
          rec.scale_offset * scale_k + row0),
      make_layout(
          make_shape(m, int(scale_k), 1),
          make_stride(_1{}, pitch, pitch * scale_k)));
  auto SB = make_tensor(
      make_gmem_ptr(
          static_cast<ElementScaleB const*>(args.sb) + expert * n * scale_k),
      make_layout(
          make_shape(n, int(scale_k), 1),
          make_stride(_1{}, int64_t(n), int64_t(n) * scale_k)));

  TiledMma mma{};
  auto wg_tile = mma.tile_mnk();
  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B.shape());
  Tensor cD = make_identity_tensor(D.shape());
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(_0{}, _));
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(n_tile, _));
  Tensor gD =
      local_tile(cD, wg_tile, make_coord(_0{}, n_tile, 0), Step<_1, _1, X>{});
  auto thr_mma = mma.get_slice(local_id);
  auto tiled_copy_a = get_block_2d_copy_A<void>(mma, A);
  auto thr_copy_a = tiled_copy_a.get_slice(local_id);

  using Geometry = detail::MoESubgroupShape<TiledMma, decltype(wg_tile)>;
  using PrepackedB = PrepackedBLoaderFor<
      Cfg,
      Geometry::SG_N,
      Geometry::BLK_K,
      Geometry::SG_NUMS_M,
      Geometry::BLK_M,
      Geometry::BLK_N,
      Geometry::SG_NUMS_M * Geometry::SG_NUMS_N>;
  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB =
      PrepackedB::make_fragment(thr_mma.partition_sg_fragment_B(gB(_, _, 0)));
  auto tCrD = thr_mma.partition_sg_fragment_C(gD);
  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  Tensor tAgA = thr_copy_a.partition_S(gA);
  PrepackedB prepacked_b(
      raw_pointer_cast(B.data()),
      int(shape<0>(B)),
      int(shape<1>(B)),
      n_tile * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * Geometry::SG_N,
      sg_id / Geometry::SG_NUMS_N,
      n_tile * Geometry::BLK_N,
      sg_id);
  clear(tCrD);

  namespace coll = cutlass::gemm::collective;
  constexpr int GroupK = Cfg::ScaleBlock;
  constexpr int MMA_K = Geometry::MMA_K;
  constexpr int SG_M = Geometry::SG_M;
  constexpr int SG_N = Geometry::SG_N;
  constexpr int SG_K = Geometry::SG_K;
  static_assert(GroupK <= Geometry::BLK_K, "one scale copy a K tile");
  using GemmIterM = Int<decltype(size<1>(tCrA.shape()))::value>;
  using GemmIterN = Int<decltype(size<1>(tCrB.shape()))::value>;
  using GemmIterK = Int<decltype(size<2>(tCrB.shape()))::value>;
  const int k_tiles = ceil_div(k, int(get<2>(wg_tile)));
  const int m_coord = (sg_id / Geometry::SG_NUMS_N) * SG_M;
  const int n_coord =
      n_tile * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * SG_N;
  auto [tiled_copy_scaleA, copy_iter_scaleA, fragment_scaleA] =
      coll::make_scaled_copy<
          typename Policy::ScaleCopyA,
          ElementScaleA,
          SG_M,
          SG_K,
          GroupK>(SA, m_coord, 0, k_tiles);
  auto [tiled_copy_scaleB, copy_iter_scaleB, fragment_scaleB] =
      coll::make_scaled_copy<
          typename Policy::ScaleCopyB,
          ElementScaleB,
          SG_N,
          SG_K,
          GroupK>(SB, n_coord, 0, k_tiles);
  auto [scale_m_offsets, scale_n_offsets, scale_ak_offsets, scale_bk_offsets] =
      coll::make_scaled_offsets<
          GemmIterM::value,
          GemmIterN::value,
          GemmIterK::value,
          MMA_K,
          GroupK,
          typename decltype(tiled_copy_scaleA)::BlockShape,
          typename decltype(tiled_copy_scaleB)::BlockShape>();
  using scaleA_vec_t = cute::intel::
      vector_t<ElementScaleA, decltype(size(fragment_scaleA))::value>;
  using scaleB_vec_t = cute::intel::
      vector_t<ElementScaleB, decltype(size(fragment_scaleB))::value>;

  auto prefetch_a = make_block_2d_prefetch(tiled_copy_a);
  auto pAgA = prefetch_a.get_slice(local_id).partition_S(gA);
  auto [tiled_prefetch_scaleA, prefetch_iter_scaleA] = coll::
      make_scaled_prefetch<decltype(tiled_copy_scaleA), SG_M, SG_K, GroupK>(
          tiled_copy_scaleA, m_coord, 0, k_tiles);
  auto [tiled_prefetch_scaleB, prefetch_iter_scaleB] = coll::
      make_scaled_prefetch<decltype(tiled_copy_scaleB), SG_N, SG_K, GroupK>(
          tiled_copy_scaleB, n_coord, 0, k_tiles);
  auto prefetch_step = [&](int kp) {
    prefetch(prefetch_a, pAgA(_, _, _, kp));
    prepacked_b.prefetch(kp);
    prefetch(tiled_prefetch_scaleA, prefetch_iter_scaleA(_, _, _, kp));
    prefetch(tiled_prefetch_scaleB, prefetch_iter_scaleB(_, _, _, kp));
  };
  CUTE_UNROLL
  for (int p = 0; p < Prefetch; ++p)
    if (p < k_tiles) prefetch_step(p);

  for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
    barrier_arrive(ScopeWorkgroup);
    copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);
    prepacked_b.load(k_tile, tCrB);
    copy(tiled_copy_scaleA, copy_iter_scaleA(_, _, _, k_tile), fragment_scaleA);
    copy(tiled_copy_scaleB, copy_iter_scaleB(_, _, _, k_tile), fragment_scaleB);
    if (k_tile + Prefetch < k_tiles) prefetch_step(k_tile + Prefetch);
    reorder(tArA, tCrA);
    Tensor scaleA = make_tensor(
        recast<scaleA_vec_t>(fragment_scaleA).data(),
        make_layout(Shape<_1, GemmIterM, _1>{}, Stride<_1, _0, _0>{}));
    Tensor scaleB = make_tensor(
        recast<scaleB_vec_t>(fragment_scaleB).data(),
        make_layout(Shape<_1, GemmIterN, _1>{}, Stride<_1, _0, _0>{}));
    cute::gemm(
        mma,
        make_zip_tensor(tCrA, scaleA, scale_m_offsets, scale_ak_offsets),
        make_zip_tensor(tCrB, scaleB, scale_n_offsets, scale_bk_offsets),
        tCrD);
    barrier_wait(ScopeWorkgroup);
  }
  moe_greedy_epilogue<void, false>(tCrD, D, D, gD, mma, local_id, false);
}

// The slot-th ChunkM-row chunk of the live experts, from one subgroup scan.
template <int ChunkM>
CUTE_DEVICE bool find_chunk(
    const int* counts,
    int groups,
    int slot,
    greedy::PlanRecord& rec,
    int& row0) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const auto subgroup = item.get_sub_group();
  const int lane = int(subgroup.get_local_linear_id());
  const int per = (groups + 15) / 16;
  const int first = lane * per;
  const int last = sycl::min(first + per, groups) - first;
  int c[kLaneCounts];
#pragma unroll
  for (int i = 0; i < kLaneCounts; ++i)
    c[i] = i < last ? counts[first + i] : 0;
  int chunks = 0, rows = 0, scale_rows = 0;
#pragma unroll
  for (int i = 0; i < kLaneCounts; ++i) {
    chunks += (c[i] + ChunkM - 1) / ChunkM;
    rows += c[i];
    scale_rows += int(greedy::padded_rows(c[i]));
  }
  int rank = sycl::exclusive_scan_over_group(subgroup, chunks, sycl::plus<>());
  int run = sycl::exclusive_scan_over_group(subgroup, rows, sycl::plus<>());
  int run_scale =
      sycl::exclusive_scan_over_group(subgroup, scale_rows, sycl::plus<>());
  int expert = -1, count = 0, below = 0, below_scale = 0, chunk = 0;
#pragma unroll
  for (int i = 0; i < kLaneCounts; ++i) {
    const int nc = (c[i] + ChunkM - 1) / ChunkM;
    const bool hit = slot >= rank && slot < rank + nc;
    expert = hit ? first + i : expert;
    count = hit ? c[i] : count;
    below = hit ? run : below;
    below_scale = hit ? run_scale : below_scale;
    chunk = hit ? slot - rank : chunk;
    rank += nc;
    run += c[i];
    run_scale += int(greedy::padded_rows(c[i]));
  }
  const int owner = sycl::reduce_over_group(
      subgroup, expert >= 0 ? lane : -1, sycl::maximum<>());
  if (owner < 0) return false;
  rec.expert = sycl::group_broadcast(subgroup, expert, owner);
  rec.row_offset = sycl::group_broadcast(subgroup, below, owner);
  rec.scale_offset = sycl::group_broadcast(subgroup, below_scale, owner);
  rec.rows = sycl::group_broadcast(subgroup, count, owner);
  row0 = sycl::group_broadcast(subgroup, chunk, owner) * ChunkM;
  return true;
}

}  // namespace mxfp8_decode

// Slot-major (chunk slot, N tile) workgroups; 8, 16 or 32-row tiles.
template <int TileN, int SGN, int Prefetch, int ChunkM>
void launch_mxfp8_decode_tiles(
    sycl::queue& stream, GreedyKernelArguments args) {
  using namespace mxfp8_decode;
  static_assert(ChunkM == 16 || ChunkM == 32);
  constexpr GreedyDtype Dtype = GreedyDtype::MXFP8;
  using T8 = GreedyTilePolicy<Dtype, 8, TileN, kTileK, true, 1, SGN>;
  using T16 = GreedyTilePolicy<Dtype, 16, TileN, kTileK, true, 1, SGN>;
  using T32 = GreedyTilePolicy<Dtype, ChunkM, TileN, kTileK, true, 1, SGN>;
  static_assert(T8::Threads == T16::Threads && T8::Threads == T32::Threads);
  constexpr int kThreads = T8::Threads;
  const int n_tiles = args.n / TileN;
  // Any counts: L live experts hold at most L + (rows - L) / ChunkM chunks.
  const int64_t live = std::min<int64_t>(args.groups, args.total_rows);
  const int slots = int(live + (args.total_rows - live) / ChunkM);
  const size_t wgs = size_t(slots) * n_tiles;
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, intel::maximum_registers<VLLM_GRF_SIZE>};
  stream.submit([&](sycl::handler& handler) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GreedyKernelMxfp8Decode<TileN, SGN, Prefetch, ChunkM>>(
        sycl::nd_range<3>({1, 1, wgs * kThreads}, {1, 1, size_t(kThreads)}),
        properties,
        [=](sycl::nd_item<3> item) {
          const int linear = int(item.get_group_linear_id());
          const int slot = linear / n_tiles;
          const int n_tile = linear - slot * n_tiles;
          greedy::PlanRecord rec;
          int row0 = 0;
          if (!find_chunk<ChunkM>(args.counts, args.groups, slot, rec, row0))
            return;
          const int mc = sycl::min(rec.rows - row0, ChunkM);
          if (mc <= 8)
            run_tile<T8, Prefetch>(args, rec, n_tile, row0);
          else if (mc <= 16)
            run_tile<T16, Prefetch>(args, rec, n_tile, row0);
          else
            run_tile<T32, Prefetch>(args, rec, n_tile, row0);
        });
#pragma clang diagnostic pop
  });
}

// Runs an MXFP8 launch on the launchers above if mxfp8_decode_takes().
template <GreedyDtype Dtype>
bool launch_mxfp8_decode(
    sycl::queue& stream, GreedyArguments const& args, int num_tokens) {
  using namespace mxfp8_decode;
  if constexpr (
      Dtype != GreedyDtype::MXFP8 || !bool(MOE_PREPACKED_B_LOAD_FP8)) {
    return false;
  } else {
    switch (mxfp8_decode_launch(
        Dtype,
        args.n,
        args.k,
        args.groups,
        args.total_rows,
        num_tokens,
        args.bias != nullptr)) {
      // Short K: 64 columns a subgroup, the whole K loop prefetched early.
      case Mxfp8DecodeLaunch::ShortK:
        launch_mxfp8_decode_tiles<256, 4, 2, 32>(stream, args);
        return true;
      // One row an expert on a long K: skips the general decode's plan.
      case Mxfp8DecodeLaunch::OneRow:
        launch_mxfp8_decode_tiles<64, 4, 4, 16>(stream, args);
        return true;
      default:
        break;
    }
    return false;
  }
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
