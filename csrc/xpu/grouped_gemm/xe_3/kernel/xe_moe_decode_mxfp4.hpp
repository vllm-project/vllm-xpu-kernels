// SPDX-License-Identifier: Apache-2.0
// MXFP4 decode launchers for w13 and w2, at most 32 rows an expert.
#pragma once

#include "xe_moe_gemm_greedy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

// <Dtype, KGroups, Prefetch, Compact>
template <GreedyDtype, int, int, bool>
struct GreedyKernelMxfp4DecodeKGroups;

// <Dtype, TileN>
template <GreedyDtype, int>
struct GreedyKernelMxfp4DecodeWide;

namespace mxfp4_decode {

constexpr int kMaxRows = kMxfp4DecodeMaxRows;
constexpr int kTileK = 128;
constexpr int kThreads = 256;  // 16 subgroups a workgroup
static_assert(kMaxRows == 32, "row buckets of 8, 16 and 32");
// Counts a lane of find_active holds: 16 lanes cover every expert.
constexpr int kLaneCounts = 8;
static_assert(kMxfp4DecodeMaxExperts <= 16 * kLaneCounts);

}  // namespace mxfp4_decode

// Whether the w13 grid covers only the slots that can hold rows.
inline bool mxfp4_decode_compact(int groups, int64_t total_rows) {
  return 8 * std::min<int64_t>(groups, total_rows) <= groups;
}

namespace mxfp4_decode {

// One (expert, N tile), its K loop split over KGroups subgroup groups.
template <class Policy, int Prefetch, int KGroups>
CUTE_DEVICE void run_tile(
    GreedyKernelArguments const& args,
    greedy::PlanRecord rec,
    int n_tile,
    float* group_sums) {
  using Cfg = typename Policy::Base;
  using ElementA = typename Cfg::ElementA;
  using ElementB = typename Cfg::ElementB;
  using ElementOutput = typename Cfg::ElementOutput;
  using ElementScaleA = typename Cfg::ElementScaleA;
  using ElementScaleB = typename Cfg::ElementScaleB;
  using TiledMma = typename Policy::TiledMma;
  static_assert(Cfg::ScaleKind == MoEScaleKind::MXBlock && Cfg::PrepackB);
  constexpr int kGroupThreads = Policy::Threads;
  static_assert(kGroupThreads * KGroups == kThreads);

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int kgroup = int(item.get_local_linear_id()) / kGroupThreads;
  const int local_id = int(item.get_local_linear_id()) - kgroup * kGroupThreads;
  const int sg_id = local_id / 16;

  const int m = rec.rows;
  const int n = args.n;
  const int k = args.k;
  const int b_k = args.b_k;
  const int64_t row = rec.row_offset;
  const int64_t expert = rec.expert;
  const int64_t scale_k = (int64_t(k) + Cfg::ScaleBlock - 1) / Cfg::ScaleBlock;
  const int64_t pitch = greedy::padded_rows(m);

  auto A = make_tensor(
      make_gmem_ptr(static_cast<ElementA const*>(args.a) + row * k / 2),
      make_layout(
          make_shape(m, k, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideA{}, cute::make_shape(m, k, 1))))(_, _, 0);
  auto B = make_tensor(
      make_gmem_ptr(
          static_cast<ElementB const*>(args.b) + expert * n * b_k / 2),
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
          rec.scale_offset * scale_k),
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
  // This group's share of the K loop.
  const int steps = k_tiles / KGroups;
  const int k_first = kgroup * steps;
  auto prefetch_step = [&](int step) {
    const int kp = k_first + step;
    prefetch(prefetch_a, pAgA(_, _, _, kp));
    prepacked_b.prefetch(kp);
    prefetch(tiled_prefetch_scaleA, prefetch_iter_scaleA(_, _, _, kp));
    prefetch(tiled_prefetch_scaleB, prefetch_iter_scaleB(_, _, _, kp));
  };
  if constexpr (Prefetch > 0) {
    CUTE_UNROLL
    for (int p = 0; p < Prefetch; ++p)
      if (p < steps) prefetch_step(p);
  }

  // Equal step counts keep the per-K-tile workgroup barrier matched.
  for (int step = 0; step < steps; ++step) {
    const int k_tile = k_first + step;
    barrier_arrive(ScopeWorkgroup);
    copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);
    prepacked_b.load(k_tile, tCrB);
    copy(tiled_copy_scaleA, copy_iter_scaleA(_, _, _, k_tile), fragment_scaleA);
    copy(tiled_copy_scaleB, copy_iter_scaleB(_, _, _, k_tile), fragment_scaleB);
    if constexpr (Prefetch > 0)
      if (step + Prefetch < steps) prefetch_step(step + Prefetch);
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

  if constexpr (KGroups > 1) {
    constexpr int kAcc = decltype(size(tCrD.layout()))::value;
    if (kgroup > 0) {
      CUTE_UNROLL
      for (int i = 0; i < kAcc; ++i)
        group_sums[((kgroup - 1) * kAcc + i) * kGroupThreads + local_id] =
            tCrD(i);
    }
    sycl::group_barrier(item.get_group());
    if (kgroup > 0) return;
    CUTE_UNROLL
    for (int g = 1; g < KGroups; ++g) {
      CUTE_UNROLL
      for (int i = 0; i < kAcc; ++i)
        tCrD(i) += group_sums[((g - 1) * kAcc + i) * kGroupThreads + local_id];
    }
  }
  moe_greedy_epilogue<void, false>(tCrD, D, D, gD, mma, local_id, false);
}

// The row bucket of an expert: 8, 16 or 32 rows.
template <class T8, class T16, class T32, class F>
CUTE_DEVICE void by_rows(int rows, F&& f) {
  if (rows <= 8)
    f(T8{});
  else if (rows <= 16)
    f(T16{});
  else
    f(T32{});
}

// The slot-th expert holding rows, from one subgroup scan of the counts.
CUTE_DEVICE bool
find_active(const int* counts, int groups, int slot, greedy::PlanRecord& rec) {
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
  int active = 0, rows = 0, scale_rows = 0;
#pragma unroll
  for (int i = 0; i < kLaneCounts; ++i) {
    active += c[i] != 0;
    rows += c[i];
    scale_rows += int(greedy::padded_rows(c[i]));
  }
  int rank = sycl::exclusive_scan_over_group(subgroup, active, sycl::plus<>());
  int run = sycl::exclusive_scan_over_group(subgroup, rows, sycl::plus<>());
  int run_scale =
      sycl::exclusive_scan_over_group(subgroup, scale_rows, sycl::plus<>());
  int expert = -1, count = 0, below = 0, below_scale = 0;
#pragma unroll
  for (int i = 0; i < kLaneCounts; ++i) {
    const bool hit = c[i] != 0 && rank == slot;
    expert = hit ? first + i : expert;
    count = hit ? c[i] : count;
    below = hit ? run : below;
    below_scale = hit ? run_scale : below_scale;
    rank += c[i] != 0;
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
  return true;
}

// The record of `expert` if it holds rows, from the counts below it.
CUTE_DEVICE bool
expert_record(const int* counts, int expert, greedy::PlanRecord& rec) {
  const int rows = counts[expert];
  if (rows == 0) return false;
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const auto subgroup = item.get_sub_group();
  const int lane = int(subgroup.get_local_linear_id());
  int below = 0, below_scale = 0;
  for (int e = lane; e < expert; e += 16) {
    const int c = counts[e];
    below += c;
    below_scale += int(greedy::padded_rows(c));
  }
  below = sycl::reduce_over_group(subgroup, below, sycl::plus<>());
  below_scale = sycl::reduce_over_group(subgroup, below_scale, sycl::plus<>());
  rec = greedy::PlanRecord{expert, below, below_scale, rows};
  return true;
}

}  // namespace mxfp4_decode

// w13: slot-major (slot, N tile) workgroups; workgroup 0 writes the plan.
template <GreedyDtype Dtype, int KGroups, int Prefetch, bool Compact>
void launch_mxfp4_decode_kgroups(
    sycl::queue& stream, GreedyKernelArguments args, int plan_offset) {
  using namespace mxfp4_decode;
  constexpr int TileN = 256 / KGroups;
  constexpr int SGN = 16 / KGroups;
  // mxfp4_decode_takes() holds w13 to 16 rows an expert.
  static_assert(kMxfp4DecodeW13MaxRows == 16, "row buckets of 8 and 16");
  using T8 = GreedyTilePolicy<Dtype, 8, TileN, kTileK, true, 1, SGN>;
  using T16 = GreedyTilePolicy<Dtype, 16, TileN, kTileK, true, 1, SGN>;
  const int n_tiles = (args.n + TileN - 1) / TileN;
  const int slots = Compact
                        ? int(std::min<int64_t>(args.groups, args.total_rows))
                        : args.groups;
  const size_t wgs = size_t(slots) * n_tiles;
  // The other groups' sums at the widest bucket: 16 floats a lane each.
  const size_t slm_floats =
      KGroups > 1
          ? size_t(KGroups - 1) * kMxfp4DecodeW13MaxRows * (kThreads / KGroups)
          : 1;
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, intel::maximum_registers<VLLM_GRF_SIZE>};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_floats), handler);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<
        GreedyKernelMxfp4DecodeKGroups<Dtype, KGroups, Prefetch, Compact>>(
        sycl::nd_range<3>({1, 1, wgs * kThreads}, {1, 1, size_t(kThreads)}),
        properties,
        [=](sycl::nd_item<3> item) {
          const int linear = int(item.get_group_linear_id());
          if constexpr (Dtype == GreedyDtype::MXFP4) {
            if (plan_offset && linear == 0)
              greedy::build_decode_plan<false, false>(
                  shared_plan(args.counts, plan_offset),
                  args.counts,
                  args.groups,
                  item);
            if (plan_offset && linear == 0 && item.get_local_linear_id() == 0)
              shared_plan(
                  args.counts, plan_offset)[shared_plan_counter(args.groups)] =
                  0;
          }
          const int slot = linear / n_tiles;
          const int n_tile = linear - slot * n_tiles;
          greedy::PlanRecord rec;
          if constexpr (Compact) {
            if (!find_active(args.counts, args.groups, slot, rec)) return;
          } else {
            if (!expert_record(args.counts, slot, rec)) return;
          }
          float* group_sums =
              slm.template get_multi_ptr<sycl::access::decorated::no>().get();
          if (rec.rows <= 8)
            run_tile<T8, Prefetch, KGroups>(args, rec, n_tile, group_sums);
          else
            run_tile<T16, Prefetch, KGroups>(args, rec, n_tile, group_sums);
        });
#pragma clang diagnostic pop
  });
}

template <GreedyDtype Dtype, int KGroups, int Prefetch>
void launch_mxfp4_decode_kgroups(
    sycl::queue& stream, GreedyArguments const& host_args) {
  const GreedyKernelArguments args = host_args;
  const int plan_offset = host_args.plan_ready ? 0 : host_args.plan_offset;
  if (mxfp4_decode_compact(args.groups, args.total_rows))
    launch_mxfp4_decode_kgroups<Dtype, KGroups, Prefetch, true>(
        stream, args, plan_offset);
  else
    launch_mxfp4_decode_kgroups<Dtype, KGroups, Prefetch, false>(
        stream, args, plan_offset);
}

// w2: persistent workgroups over the decode plan, tiles by static stride.
template <GreedyDtype Dtype, int TileN>
void launch_mxfp4_decode_wide(
    sycl::queue& stream, GreedyArguments const& host_args, int workers) {
  using namespace mxfp4_decode;
  const GreedyKernelArguments args = host_args;
  const int plan_offset = host_args.plan_offset;
  using T8 = GreedyTilePolicy<Dtype, 8, TileN, kTileK, true, 1, 16>;
  using T16 = GreedyTilePolicy<Dtype, 16, TileN, kTileK, true, 1, 16>;
  using T32 = GreedyTilePolicy<Dtype, 32, TileN, kTileK, true, 1, 16>;
  const int max_active = int(std::min<int64_t>(args.groups, args.total_rows));
  const size_t shared_bytes = greedy::decode_shared_bytes(args.groups);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, intel::maximum_registers<VLLM_GRF_SIZE>};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<char, 1> storage(
        sycl::range<1>(shared_bytes), handler);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GreedyKernelMxfp4DecodeWide<Dtype, TileN>>(
        sycl::nd_range<3>(
            {1, 1, size_t(workers) * kThreads}, {1, 1, size_t(kThreads)}),
        properties,
        [=](sycl::nd_item<3> item) {
          int* records = reinterpret_cast<int*>(
              storage.template get_multi_ptr<sycl::access::decorated::no>()
                  .get());
          const int local_id = int(item.get_local_linear_id());
          if (plan_offset) {
            // Every record the launch can hold, in one parallel load.
            const int* plan = shared_plan(args.counts, plan_offset);
            for (int i = local_id; i < max_active; i += kThreads)
              reinterpret_cast<sycl::vec<int, 4>*>(records)[i] =
                  reinterpret_cast<const sycl::vec<int, 4>*>(plan)[i];
            if (local_id == kThreads - 1)
              records[4 * args.groups] = plan[4 * args.groups];
            sycl::group_barrier(item.get_group());
          } else {
            greedy::build_decode_plan<true>(
                records, args.counts, args.groups, item);
          }
          const auto* recs =
              reinterpret_cast<const greedy::PlanRecord*>(records);
          const int n_tiles = (args.n + TileN - 1) / TileN;
          const int tiles = records[4 * args.groups] * n_tiles;
          for (int t = int(item.get_group_linear_id()); t < tiles;
               t += workers) {
            const int slot = t / n_tiles;
            const greedy::PlanRecord rec = recs[slot];
            by_rows<T8, T16, T32>(rec.rows, [&](auto policy) {
              run_tile<decltype(policy), 0, 1>(
                  args, rec, t - slot * n_tiles, nullptr);
            });
          }
        });
#pragma clang diagnostic pop
  });
}

// Runs an MXFP4 launch on the launchers above if mxfp4_decode_takes().
template <GreedyDtype Dtype>
bool launch_mxfp4_decode(
    sycl::queue& stream, GreedyArguments const& args, int num_tokens) {
  if (!mxfp4_decode_takes(
          Dtype,
          args.n,
          args.k,
          args.groups,
          args.total_rows,
          num_tokens,
          args.bias != nullptr,
          args.plan_ready))
    return false;
  // The launchers read prepacked B; without it they are not instantiated.
  if constexpr (!bool(MOE_PREPACKED_B_LOAD_MXFP4)) {
    return false;
  } else {
    if constexpr (Dtype == GreedyDtype::MXFP4) {
      launch_mxfp4_decode_kgroups<Dtype, 2, 2>(stream, args);
    } else {
      launch_mxfp4_decode_wide<Dtype, 512>(
          stream, args, 2 * greedy_workers(stream));
    }
    return true;
  }
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
