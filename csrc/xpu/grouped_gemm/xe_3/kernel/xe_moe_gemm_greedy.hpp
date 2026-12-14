// SPDX-License-Identifier: Apache-2.0
//
// Xe3 greedy MoE grouped GEMM kernel.
//
// Code structure mirrors the SYCL-TLA MoE grouped GEMM benchmark:
//
//   runner/greedy_dispatch.hpp    -- launch API shared with the torch wrapper
//   runner/moe_types.hpp          -- dtype configuration, plain type bags
//   runner/greedy_<dtype>.cpp     -- one explicit instantiation per dtype
//   kernel/xe_moe_greedy_plan.hpp -- per-expert M split, buckets, schedulers
//   kernel/xe_moe_gemm_greedy.hpp -- tile policies, tile dispatch, launcher
//   mainloop/xe_moe_mainloop.hpp  -- CuTe mainloops + epilogue
//
// A workgroup is persistent: it builds the tile plan in SLM, then pulls
// (expert, M-slice, N-tile) work items from a scheduler and runs one CuTe GEMM
// per item. The general kernel shares one workgroup shape across all buckets;
// decode shapes get a dedicated launcher with their own tile width.
#pragma once

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>
#include <c10/util/Exception.h>
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>
#include "../runner/greedy_dispatch.hpp"
#include "../mainloop/xe_moe_mainloop.hpp"
#include "../mainloop/xe_moe_scale_copy.hpp"
#include "../runner/moe_types.hpp"
#include "xe_moe_greedy_plan.hpp"
#include "xe_moe_tile_policy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

// Select Normal-expert tile width (512 wide, or narrow 256/320/384).
template <GreedyDtype Dtype>
inline int
greedy_normal_n(int n, int k, int64_t total_rows, int groups, int workers = 0) {
  using Traits = GreedyTraits<Dtype>;
  if constexpr (Traits::WideNormalN != 0 && Dtype == GreedyDtype::FP8Block) {
    if (n >= 2048 && k <= 1024 && groups > 0 &&
        total_rows >= int64_t(groups) * 64) {
      return Traits::WideNormalN;
    }
    return Traits::NormalN;
  }
  if constexpr (Traits::NarrowNormalN != 0) {
    auto round_up_n = [n](int w) { return (n + w - 1) / w * w; };
    const int padded = round_up_n(Traits::NormalN);
    if constexpr (Traits::NarrowNormalUnderfilled) {
      const int target = workers > 32 ? 32 : workers;
      if (target > 0 && n <= 768 &&
          ((total_rows + 255) / 256) * (padded / Traits::NormalN) < target) {
        if constexpr (Traits::NarrowNormal320) {
          if (n == 320 || n == 640 || n == 960) return 320;
        }
        if constexpr (Traits::NarrowNormal384 && Dtype != GreedyDtype::W4A8) {
          if (n > 256 && n <= 384) return 384;
        }
        return Traits::NarrowNormalN;
      }
    }
    if (((n > 0 && n < 1024) || n == 1280) && groups > 0) {
      int widths[3] = {Traits::NarrowNormalN, 0, 0};
      int count = 1;
      if constexpr (Traits::NarrowNormal320) widths[count++] = 320;
      if constexpr (Traits::NarrowNormal384 && Dtype != GreedyDtype::W4A8)
        widths[count++] = 384;
      int best = 0, best_padded = padded;
      for (int i = 0; i < count; ++i) {
        const int w = widths[i], p = round_up_n(w);
        if (p < best_padded || (best != 0 && p == best_padded && w < best)) {
          best = w;
          best_padded = p;
        }
      }
      if (best != 0) {
        const int min_rows = n <= 384 ? 8
                                      : (Dtype == GreedyDtype::FP8Tensor
                                             ? 128
                                             : Traits::NarrowNormalMinRows);
        if (total_rows >= int64_t(groups) * min_rows) return best;
      }
    }
  }
  return Traits::NormalN;
}

// Run one (expert slice, N tile) GEMM with CuTe.
//
// All pointers are advanced to the tile's expert and first row here, so the
// mainloop always starts at M row 0 and only the N tile index varies.
// `RotateK` and `k_start` select the K tile the loop starts from (see
// moe_greedy_gemm); the block-FP8 pipeline does not rotate. A positive
// `PrefetchDist` raises how many K tiles the mainloop prefetches ahead to at
// least that, a negative one sets it to exactly -PrefetchDist. `FullA`: see
// GreedyFamily::FullTileA.
template <
    class Policy,
    GreedyStore Direct,
    bool RotateK = false,
    int PrefetchDist = 0,
    bool FullA = false,
    int BarrierMode = 0,
    bool DeferTile = false,
    class DeferState = MoeNoDefer>
CUTLASS_DEVICE void greedy_tile(
    GreedyKernelArguments const& args,
    greedy::Work const& work,
    bool use_direct,
    int k_start,
    DeferState& defer) {
  using Cfg = typename Policy::Base;
  static_assert(!RotateK || Cfg::ScaleKind != MoEScaleKind::Fp8Block);
  using ElementA = typename Cfg::ElementA;
  using ElementB = typename Cfg::ElementB;
  using ElementOutput = typename Cfg::ElementOutput;
  using ElementBias = typename Cfg::ElementBias;
  using TiledMma = typename Policy::TiledMma;
  constexpr bool MaybeBias = Direct == GreedyStore::Native;
  constexpr bool StoreWB_UC =
      Direct == GreedyStore::Aligned || Direct == GreedyStore::NativeNoBias;
  constexpr bool DefaultBarrier =
      !Cfg::WideTileBarrierFree || Policy::TinyBucket || Policy::TileM < 192;
  constexpr bool Barrier = BarrierMode > 0 ? true
                           : BarrierMode < 0
                               ? (Policy::TinyBucket || Policy::TileM < 192)
                               : DefaultBarrier;

  const int m = work.rows - work.tile.offset;
  const int n = args.n;
  const int k = args.k;
  const int64_t row = work.row_offset + work.tile.offset;
  const int64_t expert = work.expert;

  constexpr int64_t kPackA = cute::sizeof_bits_v<ElementA> == 4 ? 2 : 1;
  constexpr int64_t kPackB = cute::sizeof_bits_v<ElementB> == 4 ? 2 : 1;

  int m_a = m;
  if constexpr (FullA && Policy::TinyBucket) {
    if (m < Policy::TileM)
      m_a = int(std::min<int64_t>(Policy::TileM, args.total_rows - row));
  }
  auto mA_mkl = make_tensor(
      make_gmem_ptr(static_cast<ElementA const*>(args.a) + row * k / kPackA),
      make_layout(
          make_shape(m_a, k, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideA{}, cute::make_shape(m_a, k, 1))));
  const int b_k = args.b_k;
  auto mB_nkl = make_tensor(
      make_gmem_ptr(
          static_cast<ElementB const*>(args.b) + expert * n * b_k / kPackB),
      make_layout(
          make_shape(n, b_k, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideB{}, cute::make_shape(n, b_k, 1))));
  auto mD_mnl = make_tensor(
      make_gmem_ptr(static_cast<ElementOutput*>(args.d) + row * n),
      make_layout(
          make_shape(m, n, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideD{}, cute::make_shape(m, n, 1))));
  auto mC_mnl = make_tensor(
      make_gmem_ptr(
          static_cast<ElementBias const*>(args.bias) +
          (args.bias ? row * n : 0)),
      make_layout(
          make_shape(m, n, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideC{}, cute::make_shape(m, n, 1))));
  auto mA = mA_mkl(_, _, 0);
  auto mB = mB_nkl(_, _, 0);
  auto mD = mD_mnl(_, _, 0);
  auto mC = mC_mnl(_, _, 0);
  const bool has_bias = MaybeBias && args.bias != nullptr;

  if constexpr (Cfg::ScaleKind == MoEScaleKind::MXBlock) {
    using ElementScaleA = typename Cfg::ElementScaleA;
    using ElementScaleB = typename Cfg::ElementScaleB;
    const int64_t scale_k =
        (int64_t(k) + Cfg::ScaleBlock - 1) / Cfg::ScaleBlock;
    const int64_t pitch = greedy::padded_rows(work.rows);
    auto mSA = make_tensor(
        make_gmem_ptr(
            static_cast<ElementScaleA const*>(args.sa) +
            work.scale_offset * scale_k + work.tile.offset),
        make_layout(
            make_shape(m, int(scale_k), 1),
            make_stride(_1{}, pitch, pitch * scale_k)));
    auto mSB = make_tensor(
        make_gmem_ptr(
            static_cast<ElementScaleB const*>(args.sb) + expert * n * scale_k),
        make_layout(
            make_shape(n, int(scale_k), 1),
            make_stride(_1{}, int64_t(n), int64_t(n) * scale_k)));

    if constexpr (
        Direct != GreedyStore::Native && Direct != GreedyStore::NativeNoBias) {
      if (use_direct &&
          (Direct == GreedyStore::Aligned ||
           ((reinterpret_cast<uintptr_t>(raw_pointer_cast(mSA.data())) & 63) ==
                0 &&
            (reinterpret_cast<uintptr_t>(raw_pointer_cast(mSB.data())) & 63) ==
                0))) {
        moe_greedy_gemm<
            Cfg,
            true,
            false,
            BarrierMode != 0
                ? Barrier
                : (Policy::kDtype != GreedyDtype::MXFP4 || Barrier),
            void,
            void,
            RotateK,
            PrefetchDist,
            StoreWB_UC,
            DeferTile>(
            mA,
            mB,
            mSA,
            mSB,
            mC,
            mD,
            work.n_tile,
            TiledMma{},
            false,
            k_start,
            defer,
            args.stream_d);
        return;
      }
    }
    if constexpr (Direct != GreedyStore::Aligned) {
      // As before the ring store, the MXFP4 w2 prefill kernel uses the
      // regular scale copies and the default (cached) store policy.
      constexpr bool W2Legacy = Policy::kDtype == GreedyDtype::MXFP4W2 &&
                                Direct == GreedyStore::NativeNoBias;
      using ScaleCopyA = std::conditional_t<
          Direct == GreedyStore::NativeNoBias && !W2Legacy,
          typename Policy::ScaleCopyAAligned4,
          typename Policy::ScaleCopyA>;
      using ScaleCopyB = std::conditional_t<
          Direct == GreedyStore::NativeNoBias && !W2Legacy,
          void,
          typename Policy::ScaleCopyB>;
      moe_greedy_gemm<
          Cfg,
          false,
          MaybeBias,
          Barrier,
          ScaleCopyA,
          ScaleCopyB,
          RotateK,
          PrefetchDist,
          StoreWB_UC && !W2Legacy,
          DeferTile,
          W2Legacy>(
          mA,
          mB,
          mSA,
          mSB,
          mC,
          mD,
          work.n_tile,
          TiledMma{},
          has_bias,
          k_start,
          defer,
          args.stream_d);
    }
  } else if constexpr (Cfg::ScaleKind == MoEScaleKind::Fp8Block) {
    const int64_t scale_k = (int64_t(k) + 127) / 128;
    const int64_t scale_n = (int64_t(n) + 127) / 128;
    auto ptr_SA = static_cast<float const*>(args.sa) + row * scale_k;
    auto ptr_SB =
        static_cast<float const*>(args.sb) + expert * scale_n * scale_k;
    moe_greedy_gemm<
        Cfg,
        false,
        MaybeBias,
        Barrier,
        void,
        void,
        false,
        PrefetchDist,
        StoreWB_UC,
        DeferTile>(
        mA,
        mB,
        ptr_SA,
        ptr_SB,
        mC,
        mD,
        work.n_tile,
        TiledMma{},
        has_bias,
        0,
        defer,
        args.stream_d);
  } else if constexpr (Cfg::ScaleKind == MoEScaleKind::Fp8Tensor) {
    auto ptr_SA = static_cast<float const*>(args.sa);
    auto ptr_SB = static_cast<float const*>(args.sb) + expert;
    moe_greedy_gemm<
        Cfg,
        false,
        MaybeBias,
        true,
        void,
        void,
        RotateK,
        PrefetchDist,
        StoreWB_UC,
        DeferTile>(
        mA,
        mB,
        ptr_SA,
        ptr_SB,
        mC,
        mD,
        work.n_tile,
        TiledMma{},
        has_bias,
        k_start,
        defer,
        args.stream_d);
  } else {
    moe_greedy_gemm<
        Cfg,
        false,
        MaybeBias,
        true,
        void,
        void,
        RotateK,
        PrefetchDist,
        StoreWB_UC,
        DeferTile>(
        mA,
        mB,
        static_cast<float const*>(nullptr),
        static_cast<float const*>(nullptr),
        mC,
        mD,
        work.n_tile,
        TiledMma{},
        has_bias,
        k_start,
        defer,
        args.stream_d);
  }
}

template <
    class Policy,
    GreedyStore Direct,
    bool RotateK = false,
    int PrefetchDist = 0,
    bool FullA = false,
    int BarrierMode = 0>
CUTLASS_DEVICE void greedy_tile(
    GreedyKernelArguments const& args,
    greedy::Work const& work,
    bool use_direct = true,
    int k_start = 0) {
  MoeNoDefer no_defer{};
  greedy_tile<Policy, Direct, RotateK, PrefetchDist, FullA, BarrierMode, false>(
      args, work, use_direct, k_start, no_defer);
}

template <
    GreedyDtype Dtype,
    int MidN,
    int NormalNBase,
    int TinyK,
    GreedyStore Direct,
    bool RotateK,
    bool Half = false,
    bool FullA = false,
    bool NarrowTiny = false,
    bool DecodeRotate = false,
    bool Mix = false,
    bool TinyN256 = false,
    int BarrierMode = 0,
    bool DeferStore = true>
class GreedyKernel;

// <Dtype, TileN, TileK, SGM, Store, RotateK, PrefetchDist, UnrolledPlan,
//  PlanIn>
template <GreedyDtype, int, int, int, GreedyStore, bool, int, bool, bool>
struct GreedyKernelDecode;

// <Dtype, TileN, TileK, SGM, Store, RotateK>
template <GreedyDtype, int, int, int, GreedyStore, bool>
struct GreedyKernelDecodeNoPlan;

// <Dtype, TileN, TileK, SGM, Store, RotateK>
template <GreedyDtype, int, int, int, GreedyStore, bool>
struct GreedyKernelDecodeNoPlanReadin;

// <Dtype, TileN, TileK, SGM, Store, RotateK, PrefetchDist>
template <GreedyDtype, int, int, int, GreedyStore, bool, int>
struct GreedyKernelDecodeNoPlanPacked;

// How many workgroups the persistent grid holds: one per XeCore.
inline int greedy_workers(sycl::queue const& stream) {
  const auto device = stream.get_device();
  const int workers =
      device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      device
          .get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
  TORCH_CHECK(workers > 0, "Cannot determine the Xe3 greedy persistent grid");
  return workers;
}

// Weight bytes a decode launch fetches over the active experts.
template <GreedyDtype Dtype>
inline int64_t decode_weight_bytes(GreedyKernelArguments const& args) {
  using Base = typename GreedyTraits<Dtype>::Base;
  constexpr int64_t elem_bits =
      int64_t(cute::sizeof_bits_v<typename Base::ElementB>);
  constexpr int64_t scale_bits =
      Base::ScaleKind == MoEScaleKind::MXBlock ? 8 : 0;
  // Bits per 32 elements, so a 4-bit element with its scale stays exact.
  constexpr int64_t bits_per_32 = elem_bits * 32 + scale_bits;
  const int64_t experts = std::min<int64_t>(args.groups, args.total_rows);
  return experts * int64_t(args.n) * args.k * bits_per_32 / (32 * 8);
}

// How many persistent workgroups the decode grid holds. Never more than there
// are tiles: a surplus workgroup finds no work and still costs the launch.
//
// A 256-thread tile leaves room for two workgroups per XeCore, and taking the
// second one is not a free choice. While the weights fit in the LLC it hides
// latency (tp4-w2 at 6 rows: 11.2 vs 11.5 us); once they spill it congests DRAM
// instead (tp4-w13 at 24 rows: 69.8 vs 79.7 us, 769 vs 674 GB/s -- same tiles
// and same bytes, just twice as many threads asking at once). Going past what a
// core can hold is worse again: that measured 28% slower than letting a
// persistent workgroup take a second tile, so the cap never exceeds one core's
// worth. The threshold here is the cache itself, so read its size off the
// device; the crossover measured between 19 and 26 MB against a 32 MB LLC.
inline int64_t greedy_llc_bytes(sycl::queue const& stream) {
  return int64_t(stream.get_device()
                     .get_info<sycl::info::device::global_mem_cache_size>());
}

// Detect CRI memory MSU class (16 vs 20) once per SYCL device.
inline int greedy_device_msu(sycl::device const& device) {
  static std::mutex mutex;
  static std::vector<std::pair<sycl::device, int>> seen;
  const std::lock_guard<std::mutex> lock(mutex);
  for (auto const& [known, msu] : seen)
    if (known == device) return msu;
  const uint64_t mem_bytes =
      device.get_info<sycl::info::device::global_mem_size>();
  const int msu = mem_bytes < (uint64_t(144) << 30) ? 16 : 20;
  seen.emplace_back(device, msu);
  return msu;
}

inline int
greedy_decode_per_core(int64_t llc, int64_t weight_bytes, int threads) {
  return weight_bytes * 4 <= llc * 3 ? std::max(1, 512 / threads) : 1;
}

inline int
greedy_decode_workers(sycl::queue const& stream, int64_t tiles, int per_core) {
  const int64_t slots = int64_t(greedy_workers(stream)) * per_core;
  return int(std::min<int64_t>(slots, std::max<int64_t>(1, tiles)));
}

// Decode-only launcher. Under the decode row ceiling every expert is
// Kind::Tiny, so this carries the four Tiny buckets and none of the six Normal
// and Mid ones -- which lets the tile shape be chosen for decode instead of
// being shared with the prefill buckets.
//
// SGM is the subgroup split along M; the N split then covers TileN exactly, so
// SGM alone sets the workgroup width and every bucket here shares it. SGM=1 is
// what decode wants: a tile holds a handful of rows, so at SGM=2 half the
// subgroups work on rows that do not exist while still issuing the same B and
// B_scale loads as the half that does.
//
// With RotateK, expert e starts its K loop at tile (e * k_stride) % k_tiles
// (see GreedyFamily::DecodeRotateK); without it every expert starts at 0.
// A nonzero PrefetchDist raises the mainloop's prefetch distance to at least
// that many K tiles.
//
// Shared plan (GreedyArguments::plan_offset): the MXFP4 w13 launch publishes
// its plan from workgroup 0; the MXFP4 w2 launch (PlanIn) reads its records
// from it instead of building them, so none of its workgroups scans the
// counts before its first tile. Each record read from there is a global load
// on its tile's critical path, though, which outweighs the build once the
// workers hold more than kPlanInDirectTiles tiles each: the workgroups then
// copy the records to SLM instead. 512 experts, top-10, N=2560 K=320,
// uniform routing: reading direct is 6% faster than building at 16 tiles a
// worker and level at 22, where the copy is 2% faster; at 73 it is 3.5%
// slower and the copy level.
constexpr int kPlanInDirectTiles = 20;

// Default-scheduled PlanIn launches with a short K loop (under
// kDecodeDynamicMinKTiles) take the dynamic handout only past this many tiles
// a worker: below it the static stride balances as well and skips a claim per
// tile.
constexpr int kPlanInStaticTiles = 16;

template <
    GreedyDtype Dtype,
    int TileN,
    int TileK,
    int SGM,
    GreedyStore Direct,
    bool RotateK,
    int PrefetchDist = 0,
    bool UnrolledPlan = false,
    bool PlanIn = false>
void launch_decode_tile(
    sycl::queue& stream,
    GreedyArguments host_args,
    int workers,
    int k_tiles,
    int k_stride) {
  if constexpr (is_mxfp4(Dtype) && !PlanIn) {
    if (host_args.plan_offset &&
        (Dtype == GreedyDtype::MXFP4W2 || host_args.plan_ready)) {
      launch_decode_tile<
          Dtype,
          TileN,
          TileK,
          SGM,
          Direct,
          RotateK,
          PrefetchDist,
          UnrolledPlan,
          true>(stream, host_args, workers, k_tiles, k_stride);
      return;
    }
  }
  GreedyKernelArguments args = host_args;
  [[maybe_unused]] const int plan_offset = host_args.plan_offset;
  [[maybe_unused]] const bool pinned = host_args.scheduler_pinned;
  using T8 = GreedyTilePolicy<Dtype, 8, TileN, TileK, true, SGM>;
  using T32 = GreedyTilePolicy<Dtype, 32, TileN, TileK, true, SGM>;
  using T64 = GreedyTilePolicy<Dtype, 64, TileN, TileK, true, SGM>;
  using T128 = GreedyTilePolicy<Dtype, 128, TileN, TileK, true, SGM>;
  constexpr size_t threads = T8::Threads;
  static_assert(
      threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads,
      "All buckets of the decode kernel share one nd_range");
  // PlanIn copies at most min(groups, rows) records to SLM, and none when its
  // workers cannot hold more than kPlanInDirectTiles tiles each.
  const int64_t max_active = std::min<int64_t>(args.groups, args.total_rows);
  const size_t shared_bytes = !PlanIn ? greedy::decode_shared_bytes(args.groups)
                              : max_active * ((args.n + TileN - 1) / TileN) >
                                      int64_t(workers) * kPlanInDirectTiles
                                  ? size_t(max_active) * 4 * sizeof(int32_t)
                                  : sizeof(int32_t);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, intel::maximum_registers<VLLM_GRF_SIZE>};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<char, 1> storage(
        sycl::range<1>(shared_bytes), handler);
    // Two SLM slots for the dynamic scheduler's tile claim (TileClaim).
    sycl::local_accessor<int32_t, 1> claim_slots(sycl::range<1>(2), handler);
    // The positional-properties parallel_for overload is deprecated, but its
    // replacements can't carry these launch properties on a lambda kernel:
    // launch_config rejects compile-time kernel-effect properties
    // (sub_group_size/maximum_registers) and get(properties_tag) requires a
    // named functor. Suppress locally until these lambdas are refactored into
    // functors.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GreedyKernelDecode<
        Dtype,
        TileN,
        TileK,
        SGM,
        Direct,
        RotateK,
        PrefetchDist,
        UnrolledPlan,
        PlanIn>>(
        sycl::nd_range<3>({1, 1, size_t(workers) * threads}, {1, 1, threads}),
        properties,
        [=](sycl::nd_item<3> item) {
          char* shared =
              storage.template get_multi_ptr<sycl::access::decorated::no>()
                  .get();
          int* records = reinterpret_cast<int*>(shared);
          if constexpr (PlanIn) {
            // A scheduler on the shared plan and one on its SLM copy, and a
            // Work picked a tile: a pointer to either memory would make every
            // record load a generic one.
            const int* plan = shared_plan(args.counts, plan_offset);
            const int active = plan[4 * args.groups];
            const bool staged =
                int64_t(active) * ((args.n + TileN - 1) / TileN) >
                int64_t(workers) * kPlanInDirectTiles;
            if (staged)
              greedy::stage_decode_plan<T8::Threads>(
                  records, plan, active, item);
            const int worker = int(item.get_group_linear_id());
            const greedy::DecodeScheduler::Active count{active};
            const greedy::DecodeScheduler from_plan(
                plan, count, args.n, TileN, worker, workers);
            const greedy::DecodeScheduler from_slm(
                records, count, args.n, TileN, worker, workers);
            const int64_t tiles =
                int64_t(active) * ((args.n + TileN - 1) / TileN);
            const bool dynamic =
                args.dynamic_scheduler &&
                (pinned || k_tiles >= greedy::kDecodeDynamicMinKTiles ||
                 tiles > int64_t(workers) * kPlanInStaticTiles);
            greedy::TileClaim claim(claim_slots, item);
            for (int64_t linear = from_plan.first_tile();;) {
              const greedy::Work work =
                  staged ? from_slm.work_at(linear) : from_plan.work_at(linear);
              if (!work.valid()) break;
              const int k_start =
                  RotateK ? int(int64_t(work.expert) * k_stride % k_tiles) : 0;
              switch (work.tile.bucket) {
                case greedy::Bucket::Tiny8:
                  greedy_tile<T8, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                case greedy::Bucket::Tiny32:
                  greedy_tile<T32, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                case greedy::Bucket::Tiny64:
                  greedy_tile<T64, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                default:
                  greedy_tile<T128, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
              }
              linear = greedy::advance_tile(
                  item, linear, args.tile_counter, workers, dynamic, claim);
            }
            return;
          }
          greedy::build_decode_plan<UnrolledPlan>(
              records, args.counts, args.groups, item);
          if constexpr (Dtype == GreedyDtype::MXFP4) {
            if (plan_offset && item.get_group_linear_id() == 0)
              greedy::publish_decode_plan(
                  shared_plan(args.counts, plan_offset),
                  records,
                  args.groups,
                  item);
          }
          greedy::DecodeScheduler scheduler(
              records,
              args.groups,
              args.n,
              TileN,
              int(item.get_group_linear_id()),
              workers);
          greedy::TileClaim claim(claim_slots, item);
          for (int64_t linear = scheduler.first_tile();;) {
            auto work = scheduler.work_at(linear);
            if (!work.valid()) break;
            // Keep this remainder 64-bit.
            const int k_start =
                RotateK ? int(int64_t(work.expert) * k_stride % k_tiles) : 0;
            switch (work.tile.bucket) {
              case greedy::Bucket::Tiny8:
                greedy_tile<T8, Direct, RotateK, PrefetchDist>(
                    args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny32:
                greedy_tile<T32, Direct, RotateK, PrefetchDist>(
                    args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny64:
                greedy_tile<T64, Direct, RotateK, PrefetchDist>(
                    args, work, true, k_start);
                break;
              default:
                greedy_tile<T128, Direct, RotateK, PrefetchDist>(
                    args, work, true, k_start);
                break;
            }
            linear = greedy::advance_tile(
                item,
                linear,
                args.tile_counter,
                workers,
                args.dynamic_scheduler,
                claim);
          }
        });
#pragma clang diagnostic pop
  });
}

// Max workgroups for an MXFP4 w13 noplan read-in launch.
constexpr int64_t kDecodeReadinMaxWgs = 512;

// MXFP4 decode launchers (xe_moe_decode_mxfp4.hpp); true if launched.
template <GreedyDtype Dtype>
bool launch_mxfp4_decode(
    sycl::queue& stream, GreedyArguments const& args, int num_tokens);

// MXFP8 decode launchers (xe_moe_decode_mxfp8.hpp); true if launched.
template <GreedyDtype Dtype>
bool launch_mxfp8_decode(
    sycl::queue& stream, GreedyArguments const& args, int num_tokens);

// noplan read-in: one workgroup per live (expert, N tile), from a ready plan.
template <
    GreedyDtype Dtype,
    int TileN,
    int TileK,
    int SGM,
    GreedyStore Direct,
    bool RotateK>
void launch_decode_noplan_readin(
    sycl::queue& stream, GreedyArguments host_args, int k_tiles, int k_stride) {
  GreedyKernelArguments args = host_args;
  const int plan_offset = host_args.plan_offset;
  using T8 = GreedyTilePolicy<Dtype, 8, TileN, TileK, true, SGM>;
  using T32 = GreedyTilePolicy<Dtype, 32, TileN, TileK, true, SGM>;
  using T64 = GreedyTilePolicy<Dtype, 64, TileN, TileK, true, SGM>;
  using T128 = GreedyTilePolicy<Dtype, 128, TileN, TileK, true, SGM>;
  constexpr size_t threads = T8::Threads;
  static_assert(
      threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads,
      "All buckets of the decode kernel share one nd_range");
  const int n_tiles = (args.n + TileN - 1) / TileN;
  const size_t wgs =
      size_t(std::min<int64_t>(args.groups, args.total_rows)) * size_t(n_tiles);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, intel::maximum_registers<VLLM_GRF_SIZE>};
  stream.submit([&](sycl::handler& handler) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GreedyKernelDecodeNoPlanReadin<
        Dtype,
        TileN,
        TileK,
        SGM,
        Direct,
        RotateK>>(
        sycl::nd_range<3>({1, 1, wgs * threads}, {1, 1, threads}),
        properties,
        [=](sycl::nd_item<3> item) {
          const int linear = int(item.get_group_linear_id());
          const int slot = linear / n_tiles;
          const int* plan = shared_plan(args.counts, plan_offset);
          // Both loads issue before either is used.
          const auto record =
              reinterpret_cast<const greedy::PlanRecord*>(plan)[slot];
          const int active = plan[4 * args.groups];
          if (slot >= active) return;
          const int rows = record.rows;
          greedy::Work work{
              record.expert,
              rows,
              linear - slot * n_tiles,
              int64_t(record.row_offset),
              int64_t(record.scale_offset),
              {}};
          const int k_start =
              RotateK ? int(int64_t(record.expert) * k_stride % k_tiles) : 0;
          for (int offset = 0; offset < rows;
               offset += greedy::kFastDecodeMaxRows) {
            work.tile = greedy::row_tile(greedy::Kind::Tiny, rows - offset, 0);
            work.tile.offset = offset;
            switch (work.tile.bucket) {
              case greedy::Bucket::Tiny8:
                greedy_tile<T8, Direct, RotateK>(args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny32:
                greedy_tile<T32, Direct, RotateK>(args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny64:
                greedy_tile<T64, Direct, RotateK>(args, work, true, k_start);
                break;
              default:
                greedy_tile<T128, Direct, RotateK>(args, work, true, k_start);
                break;
            }
          }
        });
#pragma clang diagnostic pop
  });
}

// Plan-free decode launcher: one workgroup per (expert, N tile), the grid
// sized from the expert count because the counts only exist on the device.
// A workgroup reads its own expert's count and exits when it is empty; a live
// one only needs the rows below its expert, which each subgroup sums on its
// own. Nothing is staged in SLM and no workgroup waits on another, which is
// what the planned launch pays for on every one of its workgroups -- giving
// that launch the same one-tile-per-workgroup grid measured 9% (128 experts)
// to 31% (512 experts) slower than keeping it persistent.
//
// The launch is chosen from the row total alone, so an expert can still hold
// more than the Tiny ceiling. Its workgroup then walks the expert in 128-row
// slices, the same way the general plan offsets a tile inside an expert --
// serially, which is why is_noplan_decode() caps the row total.
//
// Each workgroup runs exactly one (expert, N tile), so there is nothing for a
// dynamic scheduler to hand out: the tile counter is not used and a dynamic
// request gets the same fixed mapping.
//
// With RotateK, expert e starts its K loop at tile (e * k_stride) % k_tiles
// (see GreedyFamily::DecodeRotateK); without it every expert starts at 0.
template <
    GreedyDtype Dtype,
    int TileN,
    int TileK,
    int SGM,
    GreedyStore Direct,
    bool RotateK>
void launch_decode_noplan(
    sycl::queue& stream, GreedyArguments host_args, int k_tiles, int k_stride) {
  GreedyKernelArguments args = host_args;
  // No publish when the plan is ready.
  [[maybe_unused]] const int plan_offset =
      host_args.plan_ready ? 0 : host_args.plan_offset;
  using T8 = GreedyTilePolicy<Dtype, 8, TileN, TileK, true, SGM>;
  using T32 = GreedyTilePolicy<Dtype, 32, TileN, TileK, true, SGM>;
  using T64 = GreedyTilePolicy<Dtype, 64, TileN, TileK, true, SGM>;
  using T128 = GreedyTilePolicy<Dtype, 128, TileN, TileK, true, SGM>;
  constexpr size_t threads = T8::Threads;
  static_assert(
      threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads,
      "All buckets of the decode kernel share one nd_range");
  // Both fit an int: at most 512 experts times a few dozen N tiles, which
  // keeps the per-workgroup division below in 32 bits.
  const int n_tiles = (args.n + TileN - 1) / TileN;
  const size_t wgs = size_t(args.groups) * size_t(n_tiles);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, intel::maximum_registers<VLLM_GRF_SIZE>};
  stream.submit([&](sycl::handler& handler) {
  // The positional-properties parallel_for overload is deprecated, but its
  // replacements can't carry these launch properties on a lambda kernel:
  // launch_config rejects compile-time kernel-effect properties
  // (sub_group_size/maximum_registers) and get(properties_tag) requires a named
  // functor. Suppress locally until these lambdas are refactored into
  // functors.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<
        GreedyKernelDecodeNoPlan<Dtype, TileN, TileK, SGM, Direct, RotateK>>(
        sycl::nd_range<3>({1, 1, wgs * threads}, {1, 1, threads}),
        properties,
        [=](sycl::nd_item<3> item) {
          const int linear = int(item.get_group_linear_id());
          // Shared plan (see launch_decode_tile): workgroup 0 builds it
          // straight into device memory, before it may exit. The looped
          // build: the unrolled one is 12 KB of code in every workgroup of
          // this grid, for a pass only one of them makes.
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
          const int expert = linear / n_tiles;
          const int rows = args.counts[expert];
          if (rows == 0) return;
          const auto subgroup = item.get_sub_group();
          const int lane = int(subgroup.get_local_linear_id());
          int below = 0;
          int below_scale = 0;
          // Four counts a load when the array allows it, as in the general
          // kernel's device check; the scalar loop picks up what is left.
          int e = lane;
          if (args.groups % 4 == 0 &&
              reinterpret_cast<std::uintptr_t>(args.counts) % 16 == 0) {
            const auto* counts4 =
                reinterpret_cast<const sycl::vec<int, 4>*>(args.counts);
            for (int v = lane; v < expert / 4; v += 16) {
              const sycl::vec<int, 4> c = counts4[v];
              below += c[0] + c[1] + c[2] + c[3];
              below_scale +=
                  int(greedy::padded_rows(c[0]) + greedy::padded_rows(c[1]) +
                      greedy::padded_rows(c[2]) + greedy::padded_rows(c[3]));
            }
            e = expert / 4 * 4 + lane;
          }
          for (; e < expert; e += 16) {
            const int count = args.counts[e];
            below += count;
            below_scale += int(greedy::padded_rows(count));
          }
          below = sycl::reduce_over_group(subgroup, below, sycl::plus<int>());
          below_scale =
              sycl::reduce_over_group(subgroup, below_scale, sycl::plus<int>());
          greedy::Work work{
              expert,
              rows,
              linear - expert * n_tiles,
              int64_t(below),
              int64_t(below_scale),
              {}};
          const int k_start =
              RotateK ? int(int64_t(expert) * k_stride % k_tiles) : 0;
          for (int offset = 0; offset < rows;
               offset += greedy::kFastDecodeMaxRows) {
            work.tile = greedy::row_tile(greedy::Kind::Tiny, rows - offset, 0);
            work.tile.offset = offset;
            switch (work.tile.bucket) {
              case greedy::Bucket::Tiny8:
                greedy_tile<T8, Direct, RotateK>(args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny32:
                greedy_tile<T32, Direct, RotateK>(args, work, true, k_start);
                break;
              case greedy::Bucket::Tiny64:
                greedy_tile<T64, Direct, RotateK>(args, work, true, k_start);
                break;
              default:
                greedy_tile<T128, Direct, RotateK>(args, work, true, k_start);
                break;
            }
          }
        });
#pragma clang diagnostic pop
  });
}

// The packed form of the plan-free launch, for grids of few live
// workgroups: workgroup `linear` takes the (linear / n_tiles)-th non-empty
// expert, so the live workgroups are the first ones in the grid and are
// spread over the XeCores in dispatch order, as the planned launch's
// compacted tiles are. Mapped by expert id they sit wherever the counts put
// them, and two can share a core while others idle (glm-4.5-air tp8 w13, 12
// of 128 experts at K=4096: 58 us scattered vs 38 us packed at the front).
//
// An expert is only split along N, so the slot is the tile index over n_tiles
// and all a workgroup needs is the slot's record. It builds the same
// compacted plan the planned decode launch does, once, and reads the record
// by slot for every tile it takes. Searching the counts for the slot's expert
// instead, then reducing the answer over the workgroup, measured the same
// over 48 packed decode shapes. The plan still costs every workgroup a pass
// over the counts, which the direct launch's single-load exit does not pay,
// so packs_noplan_decode() keeps it to grids of few workgroups for the K loop.
//
// With `workers` > 0 the grid is persistent and the workgroups claim the
// tiles through advance_tile(), so a dynamic request steals them.
//
// With RotateK, expert e starts its K loop at tile (e * k_stride) % k_tiles
// (see GreedyFamily::DecodeRotateK); without it every expert starts at 0.
// PrefetchDist is handed to the mainloop (see moe_greedy_gemm).
template <
    GreedyDtype Dtype,
    int TileN,
    int TileK,
    int SGM,
    GreedyStore Direct,
    bool RotateK,
    int PrefetchDist = 0>
void launch_decode_noplan_packed(
    sycl::queue& stream,
    GreedyArguments host_args,
    int workers,
    int k_tiles,
    int k_stride) {
  GreedyKernelArguments args = host_args;
  // No publish when the plan is ready.
  [[maybe_unused]] const int plan_offset =
      host_args.plan_ready ? 0 : host_args.plan_offset;
  using T8 = GreedyTilePolicy<Dtype, 8, TileN, TileK, true, SGM>;
  using T32 = GreedyTilePolicy<Dtype, 32, TileN, TileK, true, SGM>;
  using T64 = GreedyTilePolicy<Dtype, 64, TileN, TileK, true, SGM>;
  using T128 = GreedyTilePolicy<Dtype, 128, TileN, TileK, true, SGM>;
  constexpr size_t threads = T8::Threads;
  static_assert(
      threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads,
      "All buckets of the decode kernel share one nd_range");
  const int n_tiles = (args.n + TileN - 1) / TileN;
  // Each non-empty expert holds at least one row, so there are at most
  // total_rows of them; workgroups past that would only scan and exit.
  const int wgs =
      int(std::min<int64_t>(args.groups, args.total_rows)) * n_tiles;
  const int grid = workers > 0 ? std::min(workers, wgs) : wgs;
  const size_t shared_bytes = greedy::decode_shared_bytes(args.groups);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, intel::maximum_registers<VLLM_GRF_SIZE>};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<char, 1> storage(
        sycl::range<1>(shared_bytes), handler);
    // Two SLM slots for the dynamic scheduler's tile claim (TileClaim).
    sycl::local_accessor<int32_t, 1> claim_slots(sycl::range<1>(2), handler);
    // The positional-properties parallel_for overload is deprecated, but its
    // replacements can't carry these launch properties on a lambda kernel:
    // launch_config rejects compile-time kernel-effect properties
    // (sub_group_size/maximum_registers) and get(properties_tag) requires a
    // named functor. Suppress locally until these lambdas are refactored into
    // functors.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GreedyKernelDecodeNoPlanPacked<
        Dtype,
        TileN,
        TileK,
        SGM,
        Direct,
        RotateK,
        PrefetchDist>>(
        sycl::nd_range<3>({1, 1, size_t(grid) * threads}, {1, 1, threads}),
        properties,
        [=](sycl::nd_item<3> item) {
          int* records = reinterpret_cast<int*>(
              storage.template get_multi_ptr<sycl::access::decorated::no>()
                  .get());
          greedy::build_decode_plan<false>(
              records, args.counts, args.groups, item);
          if constexpr (Dtype == GreedyDtype::MXFP4) {
            if (plan_offset && item.get_group_linear_id() == 0)
              greedy::publish_decode_plan(
                  shared_plan(args.counts, plan_offset),
                  records,
                  args.groups,
                  item);
          }
          const int tiles = records[4 * args.groups] * n_tiles;
          const bool dynamic = grid < wgs && args.dynamic_scheduler;
          greedy::TileClaim claim(claim_slots, item);
          for (int linear = int(item.get_group_linear_id()); linear < tiles;
               linear = grid < wgs ? int(greedy::advance_tile(
                                         item,
                                         linear,
                                         args.tile_counter,
                                         grid,
                                         dynamic,
                                         claim))
                                   : wgs) {
            const int slot = linear / n_tiles;
            const auto record =
                reinterpret_cast<const greedy::PlanRecord*>(records)[slot];
            const int rows = record.rows;
            greedy::Work work{
                record.expert,
                rows,
                linear - slot * n_tiles,
                int64_t(record.row_offset),
                int64_t(record.scale_offset),
                {}};
            const int k_start =
                RotateK ? int(int64_t(record.expert) * k_stride % k_tiles) : 0;
            for (int offset = 0; offset < rows;
                 offset += greedy::kFastDecodeMaxRows) {
              work.tile =
                  greedy::row_tile(greedy::Kind::Tiny, rows - offset, 0);
              work.tile.offset = offset;
              switch (work.tile.bucket) {
                case greedy::Bucket::Tiny8:
                  greedy_tile<T8, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                case greedy::Bucket::Tiny32:
                  greedy_tile<T32, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                case greedy::Bucket::Tiny64:
                  greedy_tile<T64, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
                default:
                  greedy_tile<T128, Direct, RotateK, PrefetchDist>(
                      args, work, true, k_start);
                  break;
              }
            }
          }
        });
#pragma clang diagnostic pop
  });
}

// Decode tile geometry; the narrower tile is guarded by DecodeMinKTiles and the
// tile count when one workgroup fills a XeCore.
// The plan-free direct decode launch with the column tile of
// DecodeNarrowMaxRows320 / DecodeNarrowMaxRows384.
template <GreedyDtype Dtype, GreedyStore Direct, bool RotateK>
void launch_decode_noplan_direct(
    sycl::queue& stream, GreedyArguments args, int k_tiles, int k_stride) {
  using Traits = GreedyTraits<Dtype>;
  if constexpr (Traits::DecodeNarrowTailMaxRows > 0) {
    const int tail = args.n % Traits::DecodeN;
    if (args.total_rows <= Traits::DecodeNarrowTailMaxRows &&
        args.n > 2 * Traits::DecodeN && tail > 0 &&
        tail <= Traits::DecodeN / 2) {
      launch_decode_noplan<
          Dtype,
          Traits::DecodeN / 2,
          Traits::DecodeK,
          Traits::DecodeSGM,
          Direct,
          RotateK>(stream, args, k_tiles, k_stride);
      return;
    }
  }
  if constexpr (
      Traits::DecodeNarrowMaxRows320 > 0 ||
      Traits::DecodeNarrowMaxRows384 > 0) {
    const int64_t max_rows = args.n <= 256   ? 0
                             : args.n <= 320 ? Traits::DecodeNarrowMaxRows320
                             : args.n <= 384 ? Traits::DecodeNarrowMaxRows384
                                             : 0;
    if (args.total_rows <= max_rows) {
      launch_decode_noplan<
          Dtype,
          Traits::DecodeN / 2,
          Traits::DecodeK,
          Traits::DecodeSGM,
          Direct,
          RotateK>(stream, args, k_tiles, k_stride);
      return;
    }
  }
  launch_decode_noplan<
      Dtype,
      Traits::DecodeN,
      Traits::DecodeK,
      Traits::DecodeSGM,
      Direct,
      RotateK>(stream, args, k_tiles, k_stride);
}

template <GreedyDtype Dtype, GreedyStore Direct>
bool try_launch_decode_tile(sycl::queue& stream, GreedyArguments args) {
  using Traits = GreedyTraits<Dtype>;
  // Same mapping the general launcher applies to its tiny buckets: the helper
  // store is only reachable for large uniform experts, which decode is not.
  constexpr GreedyStore TinyDirect =
      Direct == GreedyStore::Uniform ? GreedyStore::Native : Direct;
  const int k_tiles = (args.k + Traits::DecodeK - 1) / Traits::DecodeK;
  const int noplan_n_tiles = (args.n + Traits::DecodeN - 1) / Traits::DecodeN;
  if constexpr (Dtype == GreedyDtype::MXFP4) {
    constexpr int ReadinN = Traits::DecodeN / 2;
    if (args.plan_ready && std::min<int64_t>(args.groups, args.total_rows) *
                                   ((args.n + ReadinN - 1) / ReadinN) <=
                               kDecodeReadinMaxWgs) {
      if (k_tiles >= Traits::DecodeRotateMinKTiles &&
          decode_weight_bytes<Dtype>(args) > greedy_llc_bytes(stream)) {
        launch_decode_noplan_readin<
            Dtype,
            ReadinN,
            Traits::DecodeK,
            Traits::DecodeSGM,
            TinyDirect,
            true>(stream, args, k_tiles, Traits::DecodeRotateStride);
      } else {
        launch_decode_noplan_readin<
            Dtype,
            ReadinN,
            Traits::DecodeK,
            Traits::DecodeSGM,
            TinyDirect,
            false>(stream, args, k_tiles, 0);
      }
      return true;
    }
  }
  if (greedy::is_noplan_decode(
          args.total_rows, args.groups, noplan_n_tiles, k_tiles)) {
    // Whether this launch rotates K is settled first, because on a direct
    // grid it answers the same question packing does -- why the scattered
    // live workgroups lose -- and answers it better. The experts walking K
    // in lockstep is what costs, not where their workgroups sit: glm-5.3
    // tp8 w13 mxfp8, 256 experts x 2 N tiles on K=6144, took 317 us on the
    // direct grid and 242 us packed at 64 rows, and 216 us rotated; at 16
    // rows rotating the direct grid (63.8 us) beat packing it (66.1) and the
    // plan (88.5). So the DecodeK scale below, which would pack this shape,
    // only applies where rotation does not reach: block FP8, a K loop
    // under DecodeRotateMinKTiles, or weights that fit the LLC.
    const int64_t noplan_weight_bytes = decode_weight_bytes<Dtype>(args);
    const bool rotates = Traits::DecodeRotateK &&
                         k_tiles >= Traits::DecodeRotateMinKTiles &&
                         noplan_weight_bytes > greedy_llc_bytes(stream);
    const int pack_k_tiles =
        rotates ? k_tiles
                : greedy::noplan_pack_k_tiles(
                      args.total_rows, k_tiles, Traits::DecodeK);
    if (!greedy::packs_noplan_decode(
            args.groups, noplan_n_tiles, pack_k_tiles)) {
      if constexpr (Traits::DecodeRotateK) {
        if (rotates) {
          launch_decode_noplan_direct<Dtype, TinyDirect, true>(
              stream, args, k_tiles, Traits::DecodeRotateStride);
          return true;
        }
      }
      if constexpr (Traits::DecodePersistMinNTiles > 0) {
        if (noplan_n_tiles >= Traits::DecodePersistMinNTiles &&
            k_tiles >= Traits::DecodePersistMinKTiles &&
            noplan_weight_bytes > greedy_llc_bytes(stream)) {
          const int workers = greedy_workers(stream);
          const int64_t tiles =
              std::min<int64_t>(args.groups, args.total_rows) * noplan_n_tiles;
          const bool occupied =
              k_tiles >= Traits::DecodePersistLongKTiles ||
              args.total_rows >=
                  int64_t(Traits::DecodePersistShortKRowsPerExpert) *
                      args.groups;
          if (occupied &&
              tiles >=
                  int64_t(Traits::DecodePersistMinTilesPerWorker) * workers) {
            launch_decode_noplan_packed<
                Dtype,
                Traits::DecodeN,
                Traits::DecodeK,
                Traits::DecodeSGM,
                TinyDirect,
                false,
                -Traits::DecodePersistPrefetch>(
                stream, args, workers, k_tiles, 0);
            return true;
          }
        }
      }
      launch_decode_noplan_direct<Dtype, TinyDirect, false>(
          stream, args, k_tiles, 0);
      return true;
    }
    // Heavy tiles over a spilled LLC run one persistent workgroup a core.
    using Tile = GreedyTilePolicy<
        Dtype,
        8,
        Traits::DecodeN,
        Traits::DecodeK,
        true,
        Traits::DecodeSGM>;
    const int workers = greedy_workers(stream);
    const int64_t packed_wgs =
        std::min<int64_t>(args.groups, args.total_rows) * noplan_n_tiles;
    const int64_t weight_bytes = noplan_weight_bytes;
    const bool short_heavy_grid =
        packed_wgs >= int64_t(greedy::kNoPlanShortGridMinPerWorker) * workers &&
        packed_wgs <= int64_t(greedy::kNoPlanShortGridPerWorker) * workers &&
        weight_bytes >= greedy::kNoPlanHeavyTileBytes * packed_wgs;
    const bool persistent =
        (short_heavy_grid ||
         (args.dynamic_scheduler && greedy::may_hold_heavy_noplan_expert(
                                        args.total_rows, args.groups))) &&
        greedy_decode_per_core(
            greedy_llc_bytes(stream), weight_bytes, Tile::Threads) == 1;
    if constexpr (Traits::DecodeRotateK) {
      if (rotates) {
        launch_decode_noplan_packed<
            Dtype,
            Traits::DecodeN,
            Traits::DecodeK,
            Traits::DecodeSGM,
            TinyDirect,
            true>(
            stream,
            args,
            persistent ? workers : 0,
            k_tiles,
            Traits::DecodeRotateStride);
        return true;
      }
    }
    launch_decode_noplan_packed<
        Dtype,
        Traits::DecodeN,
        Traits::DecodeK,
        Traits::DecodeSGM,
        TinyDirect,
        false>(stream, args, persistent ? workers : 0, k_tiles, 0);
    return true;
  }
  if (!greedy::is_decode_shape(args.total_rows)) return false;
  // A grid of one DecodeN tile a XeCore, too wide to halve (a single token:
  // glm-5.3 tp4 w13, 8 experts x 4 tiles on 32 cores), runs one rotated
  // workgroup a tile. The guards below send it to the general kernel, or keep
  // the experts walking K in lockstep while the weights fit the LLC; but in a
  // model every layer's weights arrive from DRAM, and the lockstep walk is
  // what limits the stream. On CRI, cold weights, glm-5.3 tp4 w13 at 8 rows:
  // MXFP4 30.2 -> 21.5 us (590 -> 830 GB/s), MXFP8 51.0 -> 38.4 us. One K
  // tile of prefetch beat the default two by 2-4%; deeper prefetch (3, 6,
  // 10), the half-width tile on 64 workgroups and one workgroup a XeCore
  // forced through SLM measured slower or the same.
  //
  // The grid has to fill the cores with whole tiles: at one row an expert
  // over N = 512..2048 and K = 4096..7168, a ragged last tile (N=576) or too
  // few tiles lost up to 30% to the half-width tile below. MXFP4 only gains
  // at a full grid (28-30 tiles: +3%, 24: -6..+12%), MXFP8 from three
  // quarters of it (24-32 tiles: 0.99-1.69x, 18-21: 0.86-0.95x) and with a
  // K loop of at least 4096 (K=2048..2560: -3..+2%). Where the guards below
  // already run the grid on the rotated wide tile (it fills the cores and
  // its heavy tiles spill the LLC), the rule changes only the prefetch and
  // the worker count, and that measured -3..+7% depending on how many of the
  // rows are distinct experts, which the host cannot tell; it is left to
  // them. MX dtypes only: block FP8 cannot rotate, the others were not
  // measured.
  if constexpr (
      Traits::DecodeRotateK &&
      (Dtype == GreedyDtype::MXFP8 || is_mxfp4(Dtype))) {
    constexpr int kMinK = is_mxfp4(Dtype) ? 0 : 4096;
    // The shape tests come first: the core count is a device query, which
    // shows in the launch latency of the small grids that never qualify.
    if (args.n % Traits::DecodeN == 0 && args.k >= kMinK &&
        k_tiles >= Traits::DecodeRotateMinKTiles) {
      const int64_t wide_tiles =
          std::min<int64_t>(args.groups, args.total_rows) * noplan_n_tiles;
      const int cores = greedy_workers(stream);
      const bool fills = is_mxfp4(Dtype) ? wide_tiles == cores
                                         : 4 * wide_tiles >= 3 * int64_t(cores);
      const int64_t weight_bytes = decode_weight_bytes<Dtype>(args);
      const bool rotated_below =
          wide_tiles == cores && weight_bytes > greedy_llc_bytes(stream) &&
          weight_bytes >= greedy::kNoPlanHeavyTileBytes * wide_tiles;
      if (wide_tiles <= cores && fills && !rotated_below) {
        launch_decode_tile<
            Dtype,
            Traits::DecodeN,
            Traits::DecodeK,
            Traits::DecodeSGM,
            TinyDirect,
            true,
            -1>(
            stream, args, int(wide_tiles), k_tiles, Traits::DecodeRotateStride);
        return true;
      }
    }
  }
  using Tile = GreedyTilePolicy<
      Dtype,
      8,
      Traits::DecodeN,
      Traits::DecodeK,
      true,
      Traits::DecodeSGM>;
  const int64_t n_tiles =
      (int64_t(args.n) + Traits::DecodeN - 1) / Traits::DecodeN;
  const int64_t tiles =
      std::min<int64_t>(args.groups, args.total_rows) * n_tiles;
  const int64_t llc = greedy_llc_bytes(stream);
  const int64_t weight_bytes = decode_weight_bytes<Dtype>(args);
  const int per_core = greedy_decode_per_core(llc, weight_bytes, Tile::Threads);
  const int workers = greedy_decode_workers(stream, tiles, per_core);
  // Both guards answer the same question -- is the half-width workgroup worth
  // it -- so both only apply when the XeCore ends up half empty. With two
  // workgroups per core the narrower tile costs nothing and is taken outright.
  if (per_core == 1) {
    if (args.k < Traits::DecodeMinK) return false;
    if (tiles < int64_t(workers) * Traits::DecodeMinTilesPerWorker &&
        weight_bytes < greedy::kNoPlanHeavyTileBytes * tiles)
      return false;
  }
  const bool rotates = Traits::DecodeRotateK &&
                       k_tiles >= Traits::DecodeRotateMinKTiles &&
                       weight_bytes > llc;
  // EXPERIMENT (prc5): a grid with fewer DecodeN tiles than XeCores takes the
  // half-width tile, so the same subgroups spread over twice the cores.
  constexpr int NarrowN = Traits::DecodeN / 2;
  if (tiles < greedy_workers(stream)) {
    using Narrow = GreedyTilePolicy<
        Dtype,
        8,
        NarrowN,
        Traits::DecodeK,
        true,
        Traits::DecodeSGM>;
    const int64_t narrow_tiles =
        std::min<int64_t>(args.groups, args.total_rows) *
        ((int64_t(args.n) + NarrowN - 1) / NarrowN);
    const int narrow_workers = greedy_decode_workers(
        stream,
        narrow_tiles,
        greedy_decode_per_core(llc, weight_bytes, Narrow::Threads));
    // With fewer tiles than XeCores every workgroup streams a whole expert
    // slice on its own, so bytes in flight set the pace. The half-width tile
    // prefetches twice as many K tiles ahead to keep the full tile's bytes in
    // flight, and it rotates K whenever the loop is long enough, not only once
    // the weights spill the LLC: weights read once per launch arrive from DRAM
    // whatever their size, and the lockstep walk costs the same there.
    constexpr int NarrowPrefetch = 4;
    const bool narrow_rotates =
        Traits::DecodeRotateK && k_tiles >= Traits::DecodeRotateMinKTiles;
    if constexpr (Traits::DecodeRotateK) {
      if (narrow_rotates) {
        launch_decode_tile<
            Dtype,
            NarrowN,
            Traits::DecodeK,
            Traits::DecodeSGM,
            TinyDirect,
            true,
            NarrowPrefetch>(
            stream, args, narrow_workers, k_tiles, Traits::DecodeRotateStride);
        return true;
      }
    }
    launch_decode_tile<
        Dtype,
        NarrowN,
        Traits::DecodeK,
        Traits::DecodeSGM,
        TinyDirect,
        false,
        NarrowPrefetch>(stream, args, narrow_workers, k_tiles, 0);
    return true;
  }
  if constexpr (Traits::DecodeRotateK) {
    if (rotates) {
      launch_decode_tile<
          Dtype,
          Traits::DecodeN,
          Traits::DecodeK,
          Traits::DecodeSGM,
          TinyDirect,
          true>(stream, args, workers, k_tiles, Traits::DecodeRotateStride);
      return true;
    }
  }
  launch_decode_tile<
      Dtype,
      Traits::DecodeN,
      Traits::DecodeK,
      Traits::DecodeSGM,
      TinyDirect,
      false>(stream, args, workers, k_tiles, 0);
  return true;
}

// Whether GreedyScheduler::Default hands tiles out dynamically; mirrors the
// decode launch guards of try_launch_decode_tile().
template <GreedyDtype Dtype>
bool greedy_wants_dynamic(
    sycl::queue& stream,
    int n,
    int k,
    int groups,
    int64_t total_rows,
    int /*num_tokens*/) {
  using Traits = GreedyTraits<Dtype>;
  // decode_weight_bytes() reads only these four; the zeroed rest faults on
  // misuse rather than reading a stale operand.
  GreedyArguments probe{};
  probe.n = n;
  probe.k = k;
  probe.groups = groups;
  probe.total_rows = total_rows;

  if constexpr (Traits::DecodeTile) {
    const int k_tiles = (k + Traits::DecodeK - 1) / Traits::DecodeK;
    const int n_tiles = (n + Traits::DecodeN - 1) / Traits::DecodeN;
    using Tile = GreedyTilePolicy<
        Dtype,
        8,
        Traits::DecodeN,
        Traits::DecodeK,
        true,
        Traits::DecodeSGM>;

    if (greedy::is_noplan_decode(total_rows, groups, n_tiles, k_tiles)) {
      // One tile per workgroup, so the counter is never read; asking for it
      // only buys its allocation and memset. The persistent grid a dtype can
      // put here instead (GreedyFamily::DecodePersistMinNTiles) reads it only
      // on a Dynamic request and keeps the static stride by default, which
      // is what its thresholds were measured with.
      if (!greedy::packs_noplan_decode(groups, n_tiles, k_tiles)) return false;
      // This launch reads dynamic_scheduler itself to turn the persistent
      // grid on, and that grid is only worth it with the dynamic handout, so
      // answer exactly when it applies and keep `persistent` in agreement.
      const int64_t packed_wgs =
          std::min<int64_t>(groups, total_rows) * n_tiles;
      const int64_t weight_bytes = decode_weight_bytes<Dtype>(probe);
      const int workers = greedy_workers(stream);
      const bool short_heavy_grid =
          packed_wgs >=
              int64_t(greedy::kNoPlanShortGridMinPerWorker) * workers &&
          packed_wgs <= int64_t(greedy::kNoPlanShortGridPerWorker) * workers &&
          weight_bytes >= greedy::kNoPlanHeavyTileBytes * packed_wgs;
      return (short_heavy_grid ||
              greedy::may_hold_heavy_noplan_expert(total_rows, groups)) &&
             greedy_decode_per_core(
                 greedy_llc_bytes(stream), weight_bytes, Tile::Threads) == 1;
    }
  }
  // Decode-sized: the decode tile, or the general plan's Tiny tiles over one
  // short K loop when that declines. Their tiles cost the same, but once the
  // grid holds several per XeCore the static stride still leaves a tail: the
  // workgroups do not stream at the same rate. On CRI, GLM-5.3-Flash tp4 w2
  // (288 experts, N=4096, K=512, cold weights) at 32..128 rows: dynamic was
  // 1.10-1.33x faster on MXFP4, MXFP8 and block FP8 (720..830 -> 900..965
  // GB/s), +2..3% at 16 rows; at 8 rows (one token) the counter's memset is
  // most of the gain and it lost 3..11%. The tp8 w2 (K=256) lost 4..10% at
  // 16 rows and -3..+4% at 32, gaining from 64 (+2..18%): the claim pays
  // once rows x K reaches kDecodeDynamicMinRowsK. Shorter K loops and
  // launches whose active weights fit the LLC lost instead: Qwen3-30B-A3B
  // w2 (N=2048) MXFP4 at K=192 and 128 rows (27 MB) -7%, at K=384 and 64
  // rows (27 MB) -2%; DeepSeek-V3.2 tp16 w2 (N=7168, K=128) block FP8 at
  // 128 rows -4.5%; DSV4 tp8 w2 (K=256, two MXFP4 K tiles) at 96 rows -2%.
  if (greedy::is_decode_shape(total_rows)) {
    const int64_t tiles =
        std::min<int64_t>(groups, total_rows) *
        ((int64_t(n) + Traits::DecodeN - 1) / Traits::DecodeN);
    return total_rows >= greedy::kDecodeDynamicMinRows &&
           k >= greedy::kDecodeDynamicMinK &&
           (k + Traits::DecodeK - 1) / Traits::DecodeK >=
               greedy::kDecodeDynamicMinKTiles &&
           total_rows * k >= greedy::kDecodeDynamicMinRowsK &&
           tiles >= int64_t(greedy::kDecodeDynamicTilesPerWorker) *
                        greedy_workers(stream) &&
           decode_weight_bytes<Dtype>(probe) > greedy_llc_bytes(stream);
  }

  // Everything else runs the general or whole-N plan: a prefill-sized grid
  // of uneven tiles, where the handout's one atomic a tile is cheap next to
  // the static stride's tail.
  return true;
}

// The general greedy kernel. With RotateK, expert e starts its K loop at tile
// (e * k_stride) % k_tiles on the general plan, as the decode launches do
// (see GreedyFamily::DecodeRotateK); the launcher only asks for it when no
// expert can take the decode schedule, so that path is compiled out.
// NarrowTiny and DecodeRotate change only the device-side decode branch: its
// Tiny tiles at half width with M split over two subgroup rows, and K rotated
// by the same rule (see GreedyFamily::TinyWindowNarrow).
// MXFP4 wide-N long-K launcher (instantiated in greedy_mxfp4_aligned.cpp).
bool launch_mxfp4_wide(sycl::queue& stream, GreedyArguments args);

template <
    GreedyDtype Dtype,
    int MidN,
    int NormalNBase,
    int TinyK,
    GreedyStore Direct,
    bool RotateK,
    bool Half = false,
    bool FullA = false,
    bool NarrowTiny = false,
    bool DecodeRotate = false,
    bool Mix = false,
    bool TinyN256 = false,
    int BarrierMode = 0,
    bool DeferStore = true>
void launch_greedy_general(
    sycl::queue& stream, GreedyArguments host_args, int k_tiles, int k_stride) {
  static_assert(!NarrowTiny || !Half);
  static_assert(!TinyN256 || (!Half && !NarrowTiny));
  using Traits = GreedyTraits<Dtype>;
  constexpr bool FullASmall =
      FullA && !(Half && MidN > 0 && Traits::HalfMidFullTileAFromTiny64);
  // The mixed order runs as its own kernel; other launches are unchanged.
  if constexpr (!Mix && Half && Traits::MixMinRows > 0) {
    if (host_args.k >= Traits::MixMinK &&
        host_args.total_rows >=
            int64_t(host_args.groups) * Traits::MixMinRowsPerExpert) {
      launch_greedy_general<
          Dtype,
          MidN,
          NormalNBase,
          TinyK,
          Direct,
          RotateK,
          Half,
          FullA,
          NarrowTiny,
          DecodeRotate,
          true,
          TinyN256,
          BarrierMode,
          DeferStore>(stream, host_args, k_tiles, k_stride);
      return;
    }
  }
  // Hot-expert row threshold of the mixed tile order.
  constexpr int MixRows = Mix ? Traits::MixMinRows : 0;
  GreedyKernelArguments args = host_args;
  [[maybe_unused]] const bool pinned = host_args.scheduler_pinned;
  // No publish when the plan is ready.
  [[maybe_unused]] const int plan_offset =
      host_args.plan_ready ? 0 : host_args.plan_offset;
  [[maybe_unused]] const GreedyDecodeGate decode_gate = host_args.decode_gate;
  constexpr int K = GreedyTraits<Dtype>::TileK;
  static_assert(
      !(RotateK || DecodeRotate) || TinyK == K,
      "k_tiles counts one K tile size");
  // As before the ring store, the MXFP4 NativeNoBias (w2 prefill) kernel keeps
  // the plain scheduler (no EqualSplit / MidMask / uniform fast path).
  constexpr bool OptimizeUniform =
      Direct != GreedyStore::Native &&
      !(is_mxfp4(Dtype) && Direct == GreedyStore::NativeNoBias);
  constexpr GreedyStore TinyDirect =
      Direct == GreedyStore::Uniform ? GreedyStore::Native : Direct;
  // MXFP4 prefill kernels compile out the decode-schedule count check.
  constexpr bool CheckDecode =
      !RotateK && !(is_mxfp4(Dtype) && (Direct == GreedyStore::Aligned ||
                                        Direct == GreedyStore::NativeNoBias));
  constexpr bool FixedNarrow320 = !Half && NormalNBase == 320;
  constexpr bool FixedNarrow384 = !Half && NormalNBase == 384;
  constexpr int NormalN = NormalNBase / (Half ? 2 : 1);
  // MidN == 0: no Mid buckets.
  constexpr bool HasMid = MidN > 0;
  constexpr int MidNw = (HasMid ? MidN : NormalNBase) / (Half ? 2 : 1);
  constexpr int TinyN = FixedNarrow320       ? 320
                        : FixedNarrow384     ? 384
                        : (Half || TinyN256) ? greedy::kTinyN / 2
                                             : greedy::kTinyN;
  constexpr int Prefetch = Half ? -GreedyTraits<Dtype>::HalfPrefetch : 0;
  constexpr int AtomN =
      GreedyTilePolicy<Dtype, 8, greedy::kTinyN, TinyK, true>::AtomN;
  constexpr int TinySGN = FixedNarrow320   ? 4
                          : FixedNarrow384 ? 8
                          : Half ? (TinyN / AtomN < 16 ? TinyN / AtomN : 16)
                                 : (TinyN256 ? 16 : 0);
  constexpr int TinySGM = FixedNarrow320   ? 8
                          : FixedNarrow384 ? 4
                          : Half           ? 16 / TinySGN
                                           : (TinyN256 ? 2 : 0);
  constexpr bool SplitTiny =
      Half && GreedyTraits<Dtype>::SplitTinyM && TinySGN % 2 == 0;
  constexpr bool BigKTiny4x8 =
      !Half && !TinyN256 && !FixedNarrow320 && !FixedNarrow384 && TinyK == 256;
  constexpr int TallSGM = FixedNarrow320                                ? 8
                          : (FixedNarrow384 || TinyN256 || BigKTiny4x8) ? 4
                          : SplitTiny ? 2 * TinySGM
                                      : TinySGM;
  constexpr int TallSGN = FixedNarrow320                                ? 4
                          : (FixedNarrow384 || TinyN256 || BigKTiny4x8) ? 8
                          : SplitTiny ? TinySGN / 2
                                      : TinySGN;
  constexpr int N32M = FixedNarrow320 ? 64 : 32;
  constexpr int N32SGN = FixedNarrow320   ? 4
                         : FixedNarrow384 ? 8
                         : Half ? (NormalN / AtomN < 16 ? NormalN / AtomN : 16)
                                : 0;
  constexpr int N32SGM = FixedNarrow320   ? 8
                         : FixedNarrow384 ? 4
                         : Half           ? 16 / N32SGN
                                          : 0;
  constexpr int BigSGM = FixedNarrow320 ? 8 : (Half ? 4 : 0);
  constexpr int BigSGN = FixedNarrow320 ? 4 : (Half ? 4 : 0);
  constexpr int T8M = FixedNarrow320                                   ? 64
                      : (FixedNarrow384 || Dtype == GreedyDtype::W4A8) ? 32
                      : TinyN256                                       ? 16
                                                                       : 8;
  constexpr int T32M = FixedNarrow320 ? 64 : 32;
  using T8 = GreedyTilePolicy<Dtype, T8M, TinyN, TinyK, true, TinySGM, TinySGN>;
  using T32 =
      GreedyTilePolicy<Dtype, T32M, TinyN, TinyK, true, TallSGM, TallSGN>;
  using T64 = GreedyTilePolicy<Dtype, 64, TinyN, TinyK, true, TallSGM, TallSGN>;
  using T128 =
      GreedyTilePolicy<Dtype, 128, TinyN, TinyK, true, TallSGM, TallSGN>;
  // NarrowTiny: the decode branch's Tiny tiles are half as wide on all 32
  // subgroups (SG_4x8 on 64/128-row buckets, SG_2x16 on 32-row bucket).
  constexpr int DecodeTinyN = NarrowTiny ? greedy::kTinyN / 2 : TinyN;
  constexpr int NarrowSGN = greedy::kTinyN / 2 / AtomN;
  using D32 = std::conditional_t<
      NarrowTiny,
      GreedyTilePolicy<Dtype, 32, DecodeTinyN, TinyK, true, 2, NarrowSGN>,
      T32>;
  using D8 = std::conditional_t<NarrowTiny, D32, T8>;
  using D64 = std::conditional_t<
      NarrowTiny,
      GreedyTilePolicy<Dtype, 64, DecodeTinyN, TinyK, true, 4, NarrowSGN / 2>,
      T64>;
  using D128 = std::conditional_t<
      NarrowTiny,
      GreedyTilePolicy<Dtype, 128, DecodeTinyN, TinyK, true, 4, NarrowSGN / 2>,
      T128>;
  using N32 = GreedyTilePolicy<Dtype, N32M, NormalN, K, true, N32SGM, N32SGN>;
  using N192 = GreedyTilePolicy<Dtype, 192, NormalN, K, false, BigSGM, BigSGN>;
  using N256 = GreedyTilePolicy<Dtype, 256, NormalN, K, false, BigSGM, BigSGN>;
  using M192 = GreedyTilePolicy<Dtype, 192, MidNw, K, false, BigSGM, BigSGN>;
  using M256 = GreedyTilePolicy<Dtype, 256, MidNw, K, false, BigSGM, BigSGN>;
  using M320 = GreedyTilePolicy<Dtype, 320, MidNw, K, false, BigSGM, BigSGN>;
  constexpr int threads = T8::Threads;
  static_assert(
      threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads && threads == N32::Threads &&
          threads == N192::Threads && threads == N256::Threads &&
          threads == M192::Threads && threads == M256::Threads &&
          threads == M320::Threads && threads == D32::Threads &&
          threads == D64::Threads && threads == D128::Threads,
      "All buckets of the general greedy kernel share one nd_range");
  greedy::MidWindow window =
      HasMid && args.k >= GreedyTraits<Dtype>::MinK
          ? greedy::MidWindow{128, GreedyTraits<Dtype>::MidMax}
          : greedy::MidWindow{};
  if constexpr (
      Dtype == GreedyDtype::BF16 || is_mxfp8_dpas(Dtype) || is_mxfp4(Dtype) ||
      Dtype == GreedyDtype::FP8Tensor) {
    // Retain the SYCL-TLA window for the previously tuned 1536x1536 cell.
    if (HasMid && args.n == 1536 && args.k == 1536) window = {128, 576};
  }
  if constexpr (Half && !GreedyTraits<Dtype>::HalfMid) window = {};
  const auto device = stream.get_device();
  const int cores =
      device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      device
          .get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
  const int workers = (Half ? 2 : 1) * cores;
  TORCH_CHECK(workers > 0, "Cannot determine the Xe3 greedy persistent grid");
  struct EmptyMask {};
  std::conditional_t<OptimizeUniform, greedy::MidMask, EmptyMask> mask_box{};
  if constexpr (OptimizeUniform) {
    const int msu = greedy_device_msu(device);
    mask_box = greedy::compute_uniform_mid_mask(
        Dtype,
        args.n,
        args.k,
        args.groups,
        HasMid && (!Half || GreedyTraits<Dtype>::HalfMid),
        MidNw,
        msu,
        NormalN,
        cores);
  }
  // Split the last half wave of a long K loop (see GreedyFamily::SplitTail).
  constexpr bool SplitTail = Half && GreedyTraits<Dtype>::SplitTail;
  const int split_tail =
      SplitTail &&
              (args.k + K - 1) / K >=
                  GreedyTraits<Dtype>::DecodeRotateMinKTiles &&
              args.total_rows >= int64_t(args.groups) * greedy::kTinyMaxRows
          ? workers / 2
          : 0;
  const bool fast_decode = greedy::is_decode_shape(args.total_rows);
  // Past groups * 128 rows some expert must exceed the Tiny ceiling, so the
  // device check below cannot pass and is skipped.
  const bool maybe_decode =
      fast_decode || greedy::may_be_decode(args.total_rows, args.groups);
  // The CuTe epilogue keeps everything in registers, so SLM holds the tile plan
  // and nothing else. Whether the decode schedule applies is only settled on
  // the device, so SLM fits either plan; the decode one is never the smaller.
  const size_t shared_bytes = CheckDecode && maybe_decode
                                  ? greedy::decode_shared_bytes(args.groups)
                                  : greedy::plan_bytes(args.groups, Mix);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, intel::maximum_registers<VLLM_GRF_SIZE>};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<char, 1> storage(
        sycl::range<1>(shared_bytes), handler);
    // Two SLM slots for the dynamic scheduler's tile claim (TileClaim).
    sycl::local_accessor<int32_t, 1> claim_slots(sycl::range<1>(2), handler);
    // The positional-properties parallel_for overload is deprecated, but its
    // replacements can't carry these launch properties on a lambda kernel:
    // launch_config rejects compile-time kernel-effect properties
    // (sub_group_size/maximum_registers) and get(properties_tag) requires a
    // named functor. Suppress locally until these lambdas are refactored into
    // functors.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GreedyKernel<
        Dtype,
        MidN,
        NormalNBase,
        TinyK,
        Direct,
        RotateK,
        Half,
        FullA,
        NarrowTiny,
        DecodeRotate,
        Mix,
        TinyN256,
        BarrierMode,
        DeferStore>>(
        sycl::nd_range<3>(
            {1, 1, size_t(workers) * threads}, {1, 1, size_t(threads)}),
        properties,
        [=](sycl::nd_item<3> item) {
          const auto subgroup = item.get_sub_group();
          char* shared =
              storage.template get_multi_ptr<sycl::access::decorated::no>()
                  .get();
          // The w2 counter slot of a shared plan is zeroed whichever branch
          // this launch takes.
          if constexpr (
              Dtype == GreedyDtype::MXFP4 && Direct != GreedyStore::Aligned &&
              Direct != GreedyStore::Uniform) {
            if (plan_offset && item.get_group_linear_id() == 0 &&
                item.get_local_linear_id() == 0)
              shared_plan(
                  args.counts, plan_offset)[shared_plan_counter(args.groups)] =
                  0;
          }
          // Decode uses a scheduler that knows every expert is Tiny, so it
          // needs neither the tile prefix nor the search structure the general
          // path builds. What makes it valid is every expert fitting one Tiny
          // row tile, which the packed row total only bounds: past 128 rows
          // routed top-k still leaves every expert under the ceiling up to
          // hundreds of tokens. So check the counts themselves. On short-K
          // shapes this is worth 15-18% (qwen3-30b tp4 w2 K=192, bs 17-128)
          // over the general loop running the same Tiny tiles.
          //
          // Every subgroup scans all the counts and reduces on its own. Any
          // workgroup-level step here -- a group reduce, or subgroup partials
          // combined through SLM behind a barrier -- made IGC move the
          // FP8Block kernel's state to private memory (3584 B a thread), which
          // cost that recipe up to 3x everywhere, prefill too.
          if constexpr (is_mxfp4(Dtype) && !RotateK && !CheckDecode) {
            // Split launch: leave decode-sized counts to the general kernel.
            if (decode_gate == GreedyDecodeGate::Prefill &&
                greedy::largest_count(args.counts, args.groups, subgroup) <=
                    greedy::kFastDecodeMaxRows)
              return;
          }
          if constexpr (CheckDecode) {
            bool decode = fast_decode;
            if (!decode && maybe_decode)
              decode =
                  greedy::largest_count(args.counts, args.groups, subgroup) <=
                  greedy::kFastDecodeMaxRows;
            // Split launch: the prefill kernel ran the tiles.
            if constexpr (is_mxfp4(Dtype)) {
              if (decode_gate == GreedyDecodeGate::Decode && !decode) return;
            }
            if (decode) {
              int* records = reinterpret_cast<int*>(shared);
              greedy::build_decode_plan(
                  records, args.counts, args.groups, item);
              // Shared plan (see launch_decode_tile): every expert fits a
              // Tiny tile whenever it is requested, so this branch runs.
              if constexpr (Dtype == GreedyDtype::MXFP4) {
                if (plan_offset && item.get_group_linear_id() == 0)
                  greedy::publish_decode_plan(
                      shared_plan(args.counts, plan_offset),
                      records,
                      args.groups,
                      item);
              }
              greedy::DecodeScheduler scheduler(
                  records,
                  args.groups,
                  args.n,
                  DecodeTinyN,
                  int(item.get_group_linear_id()),
                  workers);
              greedy::TileClaim claim(claim_slots, item);
              for (int64_t linear = scheduler.first_tile();;) {
                auto work = scheduler.work_at(linear);
                if (!work.valid()) break;
                const int dk =
                    DecodeRotate
                        ? int(int64_t(work.expert) * k_stride % k_tiles)
                        : 0;
                switch (work.tile.bucket) {
                  case greedy::Bucket::Tiny8:
                    greedy_tile<D8, TinyDirect, DecodeRotate, 0, FullASmall>(
                        args, work, true, dk);
                    break;
                  case greedy::Bucket::Tiny32:
                    greedy_tile<D32, TinyDirect, DecodeRotate, 0, FullASmall>(
                        args, work, true, dk);
                    break;
                  case greedy::Bucket::Tiny64:
                    greedy_tile<D64, TinyDirect, DecodeRotate, 0, FullA>(
                        args, work, true, dk);
                    break;
                  default:
                    greedy_tile<D128, TinyDirect, DecodeRotate, 0, FullA>(
                        args, work, true, dk);
                    break;
                }
                linear = greedy::advance_tile(
                    item,
                    linear,
                    args.tile_counter,
                    workers,
                    args.dynamic_scheduler,
                    claim);
              }
              return;
            }
          }
          constexpr bool EqualSplit =
              OptimizeUniform && Dtype != GreedyDtype::W4A8;
          greedy::PlanStorage plan =
              greedy::plan_storage(shared, args.groups, Mix);
          const int* counts = args.counts;
          if constexpr (!OptimizeUniform) {
            greedy::build_plan<MidNw, NormalN, TinyN, Mix, false>(
                plan, counts, args.groups, args.n, window, item, MixRows);
          }
          const int first = counts[0];
          const bool uniform =
              greedy::is_uniform_counts(counts, args.groups, subgroup);
          bool dynamic = args.dynamic_scheduler;
          if constexpr (OptimizeUniform) {
            dynamic = args.dynamic_scheduler &&
                      (Half || SplitTail || !uniform || pinned);
            if (!uniform) {
              greedy::build_plan<MidNw, NormalN, TinyN, Mix, EqualSplit>(
                  plan, counts, args.groups, args.n, window, item, MixRows);
            }
          }
          greedy::MidMask mask_arg{};
          if constexpr (OptimizeUniform) mask_arg = mask_box;
          greedy::Scheduler<
              MidNw,
              NormalN,
              OptimizeUniform,
              TinyN,
              Mix,
              SplitTail,
              EqualSplit>
          scheduler(
              plan,
              counts,
              args.groups,
              args.n,
              window,
              int(item.get_group_linear_id()),
              workers,
              uniform,
              split_tail,
              mask_arg,
              !dynamic && !SplitTail,
              args.k,
              !Half);
          const bool use_direct =
              Direct != GreedyStore::Uniform || (uniform && first > 128) ||
              Dtype == GreedyDtype::MXFP4;  // w13: any aligned tile
          constexpr bool DeferN256 =
              !Half && DeferStore &&
              (Direct == GreedyStore::Aligned ||
               Direct == GreedyStore::NativeNoBias) &&
              (Dtype == GreedyDtype::MXFP8 || is_mxfp4(Dtype));
          constexpr int MaxAcc = moe_max_acc_values<
              typename T8::TiledMma,
              typename T32::TiledMma,
              typename T64::TiledMma,
              typename T128::TiledMma,
              typename N32::TiledMma,
              typename N192::TiledMma,
              typename N256::TiledMma,
              typename M192::TiledMma,
              typename M256::TiledMma,
              typename M320::TiledMma>();
          std::conditional_t<DeferN256, MoeDeferredStore<MaxAcc>, MoeNoDefer>
              defer{};
          auto flush_defer = [&]() {
            if constexpr (DeferN256) {
              using Cfg = typename N256::Base;
              moe_flush_deferred_store<
                  true,
                  false,
                  typename Cfg::ElementOutput,
                  typename Cfg::StrideD>(
                  defer,
                  args.n,
                  typename N256::TiledMma{},
                  int(item.get_local_linear_id()));
            }
          };
          greedy::TileClaim claim(claim_slots, item);
          for (int64_t linear = scheduler.first_tile();;) {
            auto work = scheduler.work_at(linear);
            if constexpr (SplitTail) {
              if (work.skipped()) {
                linear = greedy::advance_tile(
                    item, linear, args.tile_counter, workers, dynamic, claim);
                continue;
              }
            }
            if (!work.valid()) break;
            if constexpr (DeferN256) {
              if (work.tile.bucket != greedy::Bucket::Normal256) flush_defer();
            }
            const int k_start =
                RotateK ? int(int64_t(work.expert) * k_stride % k_tiles) : 0;
            switch (work.tile.bucket) {
              case greedy::Bucket::Tiny8:
                greedy_tile<
                    T8,
                    TinyDirect,
                    RotateK,
                    Prefetch,
                    FullASmall,
                    BarrierMode,
                    false>(args, work, true, k_start, defer);
                break;
              case greedy::Bucket::Tiny32:
                greedy_tile<
                    T32,
                    TinyDirect,
                    RotateK,
                    Prefetch,
                    FullASmall,
                    BarrierMode,
                    false>(args, work, true, k_start, defer);
                break;
              case greedy::Bucket::Tiny64:
                greedy_tile<
                    T64,
                    TinyDirect,
                    RotateK,
                    Prefetch,
                    FullA,
                    BarrierMode,
                    false>(args, work, true, k_start, defer);
                break;
              case greedy::Bucket::Tiny128:
                greedy_tile<
                    T128,
                    TinyDirect,
                    RotateK,
                    Prefetch,
                    FullA,
                    BarrierMode,
                    false>(args, work, true, k_start, defer);
                break;
              case greedy::Bucket::Normal32:
                greedy_tile<
                    N32,
                    Direct,
                    RotateK,
                    Prefetch,
                    false,
                    BarrierMode,
                    false>(args, work, use_direct, k_start, defer);
                break;
              case greedy::Bucket::Normal192:
                greedy_tile<
                    N192,
                    Direct,
                    RotateK,
                    Prefetch,
                    false,
                    BarrierMode,
                    false>(args, work, use_direct, k_start, defer);
                break;
              case greedy::Bucket::Normal256:
                greedy_tile<
                    N256,
                    Direct,
                    RotateK,
                    Prefetch,
                    false,
                    BarrierMode,
                    DeferN256>(args, work, use_direct, k_start, defer);
                break;
              case greedy::Bucket::Mid192:
                if constexpr (HasMid)
                  greedy_tile<
                      M192,
                      Direct,
                      RotateK,
                      Prefetch,
                      false,
                      BarrierMode,
                      false>(args, work, use_direct, k_start, defer);
                break;
              case greedy::Bucket::Mid256:
                if constexpr (HasMid)
                  greedy_tile<
                      M256,
                      Direct,
                      RotateK,
                      Prefetch,
                      false,
                      BarrierMode,
                      false>(args, work, use_direct, k_start, defer);
                break;
              case greedy::Bucket::Mid320:
                if constexpr (HasMid)
                  greedy_tile<
                      M320,
                      Direct,
                      RotateK,
                      Prefetch,
                      false,
                      BarrierMode,
                      false>(args, work, use_direct, k_start, defer);
                break;
            }
            linear = greedy::advance_tile(
                item, linear, args.tile_counter, workers, dynamic, claim);
          }
          flush_defer();
        });
#pragma clang diagnostic pop
  });
}

template <GreedyDtype Dtype, GreedyStore Direct, int N>
class GreedyKernelWholeN;

// Rows a whole-N launch needs per expert on average; below it the decode
// launches and the general plan keep the shape.
constexpr int kWholeNMinRowsPerExpert = 8;

// The whole-N launch takes N above this. That includes N=256, which the
// general plan already covers in one Mid tile: whole-N still took TP4 w13 at
// 4096 tokens (K=2560, E=512, top10) from 545 / 862 to 434 / 554 us in MXFP8
// (real large_mid / balanced), 503 / 824 to 386 / 486 in FP8 and 844 / 1310 to
// 816 / 1048 in BF16.
constexpr int kWholeNMinN = 192;

// Prefill launcher for an output of kWholeNMinN to GreedyTraits::WholeNMax
// columns. The general plan runs an N past its 256-column Mid tile as one
// 512-wide Tiny or Normal tile, computing and discarding the padding (192
// columns at N=320), or as two Mid tiles (256 + the rest), reading A twice.
// Here one N tile of N columns (N = 256, 320 or 384, the output rounded up to
// a multiple of 64) covers the whole width: 16 subgroups in a 4 x 4 grid,
// N / 64 MMA atoms a subgroup, and two workgroups share a XeCore. Rows go in
// buckets of 32, 64, 96 and 128 (see greedy::WholeNRows), K rotates by expert
// under the general plan's rule, and only the dtype's WholeNStore pipeline is
// built.
//
// TP4 w13 of a 512-expert top-10 MXFP8 MoE (N=320, K=2560) at 4096 tokens on
// the real large_early / mid / late routing: 555 / 467 / 426 us against the
// general kernel's 636 / 541 / 500 (1.15x). BF16 at N=320 and 32768 tokens:
// 3091 us real, 3308 balanced, against 3559 and 5166.
template <GreedyDtype Dtype, GreedyStore Direct, int N>
void launch_greedy_whole_n(sycl::queue& stream, GreedyArguments host_args) {
  GreedyKernelArguments args = host_args;
  using Traits = GreedyTraits<Dtype>;
  constexpr int K = Traits::TileK, SGM = 4, SGN = 4;
  using Rows = greedy::WholeNRows<32, 64, 96, 128>;
  using P0 = GreedyTilePolicy<Dtype, 32, N, K, false, SGM, SGN>;
  using P1 = GreedyTilePolicy<Dtype, 64, N, K, false, SGM, SGN>;
  using P2 = GreedyTilePolicy<Dtype, 96, N, K, false, SGM, SGN>;
  using P3 = GreedyTilePolicy<Dtype, 128, N, K, false, SGM, SGN>;
  constexpr int threads = P0::Threads;
  static_assert(
      threads == P1::Threads && threads == P2::Threads &&
          threads == P3::Threads,
      "All whole-N buckets share one nd_range");
  // Two workgroups a XeCore, so one's loads overlap the other's barrier.
  const int workers = greedy_workers(stream) * 2;
  const int k_tiles = (args.k + K - 1) / K;
  // K rotates under the general plan's rule (see launch_greedy_config): a K
  // loop of at least DecodeRotateMinKTiles and active weights over the LLC.
  // Otherwise every expert starts at tile 0.
  const bool rotates =
      Traits::DecodeRotateK && k_tiles >= Traits::DecodeRotateMinKTiles &&
      decode_weight_bytes<Dtype>(args) > greedy_llc_bytes(stream) &&
      // Only below WholeNRotateMaxRowsPerExpert rows an expert (0: any).
      (Traits::WholeNRotateMaxRowsPerExpert == 0 ||
       args.total_rows <
           int64_t(args.groups) * Traits::WholeNRotateMaxRowsPerExpert);
  const int k_stride = rotates ? Traits::DecodeRotateStride : 0;
  // Split the last wave of a long K loop (see GreedyFamily::SplitTail).
  const int split_tail =
      Traits::SplitTail && k_tiles >= Traits::DecodeRotateMinKTiles &&
              args.total_rows >= int64_t(args.groups) * Rows::Large
          ? workers
          : 0;
  const size_t shared_bytes = greedy::plan_bytes(args.groups);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, intel::maximum_registers<VLLM_GRF_SIZE>};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<char, 1> storage(
        sycl::range<1>(shared_bytes), handler);
    // Two SLM slots for the dynamic scheduler's tile claim (TileClaim).
    sycl::local_accessor<int32_t, 1> claim_slots(sycl::range<1>(2), handler);
    // The positional-properties parallel_for overload is deprecated, but its
    // replacements can't carry these launch properties on a lambda kernel:
    // launch_config rejects compile-time kernel-effect properties
    // (sub_group_size/maximum_registers) and get(properties_tag) requires a
    // named functor. Suppress locally until these lambdas are refactored into
    // functors.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GreedyKernelWholeN<Dtype, Direct, N>>(
        sycl::nd_range<3>(
            {1, 1, size_t(workers) * threads}, {1, 1, size_t(threads)}),
        properties,
        [=](sycl::nd_item<3> item) {
          char* shared =
              storage.template get_multi_ptr<sycl::access::decorated::no>()
                  .get();
          greedy::PlanStorage plan = greedy::plan_storage(shared, args.groups);
          greedy::scan_plan(
              plan,
              args.counts,
              args.groups,
              [](int rows) { return Rows::tiles(rows); },
              item);
          greedy::WholeNScheduler<Rows, Traits::SplitTail> scheduler(
              plan, args.groups, split_tail);
          greedy::TileClaim claim(claim_slots, item);
          for (int64_t linear = item.get_group_linear_id();;) {
            auto work = scheduler.work_at(linear);
            if constexpr (Traits::SplitTail) {
              if (work.skipped()) {
                linear = greedy::advance_tile(
                    item,
                    linear,
                    args.tile_counter,
                    workers,
                    args.dynamic_scheduler,
                    claim);
                continue;
              }
            }
            if (!work.valid()) break;
            const int k_start = int(int64_t(work.expert) * k_stride % k_tiles);
            const int h = work.tile.height;
            if (h == 32)
              greedy_tile<P0, Direct, true>(args, work, true, k_start);
            else if (h == 64)
              greedy_tile<P1, Direct, true>(args, work, true, k_start);
            else if (h == 96)
              greedy_tile<P2, Direct, true>(args, work, true, k_start);
            else
              greedy_tile<P3, Direct, true>(args, work, true, k_start);
            linear = greedy::advance_tile(
                item,
                linear,
                args.tile_counter,
                workers,
                args.dynamic_scheduler,
                claim);
          }
        });
#pragma clang diagnostic pop
  });
}

// Pick the normal-expert tile width for this shape and launch the general
// kernel with it.
template <
    GreedyDtype Dtype,
    int MidN,
    int TinyK,
    GreedyStore Direct,
    bool RotateK,
    bool Half = false>
void launch_greedy_normal(
    sycl::queue& stream, GreedyArguments args, int k_tiles, int k_stride) {
  using Traits = GreedyTraits<Dtype>;
  if constexpr (
      Traits::WideNormalN != 0 && Dtype == GreedyDtype::FP8Block && !Half &&
      Direct != GreedyStore::Native) {
    if (greedy_normal_n<Dtype>(args.n, args.k, args.total_rows, args.groups) ==
        Traits::WideNormalN) {
      launch_greedy_general<
          Dtype,
          MidN,
          Traits::WideNormalN,
          TinyK,
          Direct,
          RotateK,
          Half>(stream, args, k_tiles, k_stride);
      return;
    }
  }
  if constexpr (Traits::NarrowNormalN != 0 && MidN == Traits::MidN && !Half) {
    int workers = 0;
    if constexpr (Traits::NarrowNormalUnderfilled) {
      const auto device = stream.get_device();
      workers = device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
                device.get_info<
                    sycl::ext::intel::info::device::gpu_subslices_per_slice>();
    }
    const int picked = greedy_normal_n<Dtype>(
        args.n, args.k, args.total_rows, args.groups, workers);
    constexpr bool NarrowFullA = Traits::FullTileA && !RotateK;
    if constexpr (Traits::NarrowNormal320) {
      if (picked == 320) {
        launch_greedy_general<
            Dtype,
            0,
            320,
            TinyK,
            Direct,
            RotateK,
            false,
            NarrowFullA>(stream, args, k_tiles, k_stride);
        return;
      }
    }
    if constexpr (Traits::NarrowNormal384 && Dtype != GreedyDtype::W4A8) {
      if (picked == 384) {
        launch_greedy_general<
            Dtype,
            0,
            384,
            TinyK,
            Direct,
            RotateK,
            false,
            NarrowFullA>(stream, args, k_tiles, k_stride);
        return;
      }
    }
    if (picked == Traits::NarrowNormalN) {
      launch_greedy_general<
          Dtype,
          MidN,
          Traits::NarrowNormalN,
          TinyK,
          Direct,
          RotateK,
          Half,
          NarrowFullA>(stream, args, k_tiles, k_stride);
      return;
    }
  }
  if constexpr (Traits::FullTileA && !RotateK && !Half) {
    if (args.n < greedy::kTinyN) {
      launch_greedy_general<
          Dtype,
          MidN,
          Traits::NormalN,
          TinyK,
          Direct,
          false,
          false,
          true>(stream, args, 0, 0);
      return;
    }
  }
  launch_greedy_general<
      Dtype,
      MidN,
      Traits::NormalN,
      TinyK,
      Direct,
      RotateK,
      Half>(stream, args, k_tiles, k_stride);
}

// Half width pays on short K, and on long K below N 1536.
template <GreedyDtype Dtype>
inline bool greedy_takes_half(GreedyArguments const& args) {
  using Traits = GreedyTraits<Dtype>;
  if (args.groups <= 0) return false;
  const int64_t groups = args.groups;
  if (args.k <= Traits::HalfMaxK &&
      args.total_rows >= groups * Traits::HalfMinRowsPerExpert)
    return true;
  if (args.k <= Traits::HalfMidMaxK &&
      args.total_rows >= groups * Traits::HalfMidMinRowsPerExpert)
    return true;
  if (args.n >= 1536) return false;
  const int max_k = args.n % Traits::NormalN ? Traits::HalfLongPaddedMaxK
                                             : Traits::HalfLongMaxK;
  return args.k <= max_k && args.n > kWholeNMinN &&
         args.total_rows >= groups * Traits::HalfLongMinRowsPerExpert;
}

// Prefill takes the decode launches' K rotation rule too: a K loop of at
// least DecodeRotateMinKTiles and active weights over the LLC. It applies to
// the general plan only, when the row total rules out the decode schedule.
template <
    GreedyDtype Dtype,
    int MidN,
    int TinyK,
    GreedyStore Direct = GreedyStore::Native>
void launch_greedy_config(
    sycl::queue& stream, GreedyArguments args, int num_tokens) {
  using Traits = GreedyTraits<Dtype>;
  // MXFP4 prefill-only kernels (see launch_greedy).
  constexpr bool Mxfp4Prefill =
      is_mxfp4(Dtype) &&
      (Direct == GreedyStore::Aligned || Direct == GreedyStore::NativeNoBias);
  if constexpr (is_mxfp4(Dtype) && !Mxfp4Prefill)
    if (launch_mxfp4_decode<Dtype>(stream, args, num_tokens)) return;
  if constexpr (Dtype == GreedyDtype::MXFP8)
    if (launch_mxfp8_decode<Dtype>(stream, args, num_tokens)) return;
  if constexpr (Traits::DecodeTile && !Mxfp4Prefill)
    if (try_launch_decode_tile<Dtype, Direct>(stream, args)) return;
  if constexpr (Traits::ShortKDecodeN > 0 && !Mxfp4Prefill) {
    constexpr GreedyStore TinyDirect =
        Direct == GreedyStore::Uniform ? GreedyStore::Native : Direct;
    const int k_tiles = (args.k + Traits::DecodeK - 1) / Traits::DecodeK;
    if (k_tiles <= greedy::kShortKTiles &&
        args.groups >= Traits::ShortKDecodeMinExperts &&
        (greedy::is_decode_shape(args.total_rows) ||
         (num_tokens > 0 && num_tokens <= greedy::kFastDecodeMaxRows))) {
      using Tile = GreedyTilePolicy<
          Dtype,
          8,
          Traits::ShortKDecodeN,
          Traits::DecodeK,
          true,
          Traits::DecodeSGM>;
      const int64_t tiles = std::min<int64_t>(args.groups, args.total_rows) *
                            ((int64_t(args.n) + Traits::ShortKDecodeN - 1) /
                             Traits::ShortKDecodeN);
      launch_decode_tile<
          Dtype,
          Traits::ShortKDecodeN,
          Traits::DecodeK,
          Traits::DecodeSGM,
          TinyDirect,
          false,
          0,
          true>(
          stream,
          args,
          greedy_decode_workers(stream, tiles, 512 / int(Tile::Threads)),
          k_tiles,
          0);
      return;
    }
  }
  if constexpr (
      Traits::WholeNMax > 0 && (Direct == Traits::WholeNStore ||
                                (Traits::WholeNStore == GreedyStore::Native &&
                                 Direct == GreedyStore::Aligned))) {
    static_assert(Traits::WholeNMax <= 384, "No whole-N tile past 384");
    if (args.n > 320 && args.n <= Traits::WholeNMax && args.groups <= 160 &&
        args.total_rows >= int64_t(args.groups) * 128 &&
        args.total_rows >=
            int64_t(args.groups) * Traits::WholeN384MinRowsPerExpert) {
      if constexpr (Traits::WholeNMax > 320) {
        launch_greedy_whole_n<Dtype, Direct, 384>(stream, args);
        return;
      }
    }
  }
  // MXFP4 prefill kernels run on half-width tiles and drop the Mid buckets
  // below MinK.
  if constexpr (Mxfp4Prefill) {
    if (args.k < Traits::MinK)
      launch_greedy_general<
          Dtype,
          0,
          Traits::PrefillNormalN,
          TinyK,
          Direct,
          false,
          true,
          Traits::PrefillShortKFullTileA>(stream, args, 0, 0);
    else
      launch_greedy_general<
          Dtype,
          Traits::MidN,
          Traits::PrefillNormalN,
          TinyK,
          Direct,
          false,
          true,
          Traits::PrefillFullTileA>(stream, args, 0, 0);
    return;
  }
  // Short MX K and greedy_takes_half run at half width, before K rotation.
  if constexpr (is_mxfp8_dpas(Dtype) || is_mxfp4(Dtype)) {
    if ((args.k + Traits::TileK - 1) / Traits::TileK <= greedy::kShortKTiles ||
        greedy_takes_half<Dtype>(args)) {
      launch_greedy_normal<Dtype, Traits::MidN, TinyK, Direct, false, true>(
          stream, args, 0, 0);
      return;
    }
  } else if constexpr (
      Traits::HalfMaxK > 0 || Traits::HalfMidMaxK > 0 ||
      Traits::HalfLongMaxK > 0 || Traits::HalfLongPaddedMaxK > 0) {
    if (greedy_takes_half<Dtype>(args)) {
      launch_greedy_normal<Dtype, 0, TinyK, Direct, false, true>(
          stream, args, 0, 0);
      return;
    }
  }
  if constexpr (Traits::DecodeRotateK) {
    const int k_tiles = (args.k + Traits::TileK - 1) / Traits::TileK;
    const bool past_decode =
        args.total_rows > int64_t(args.groups) * greedy::kTinyMaxRows ||
        (args.groups <= 32 && args.n <= 512 &&
         num_tokens > greedy::kFastDecodeMaxRows &&
         args.total_rows == int64_t(args.groups) * greedy::kTinyMaxRows);
    if (k_tiles >= Traits::DecodeRotateMinKTiles &&
        !greedy::is_decode_shape(args.total_rows) && past_decode &&
        decode_weight_bytes<Dtype>(args) > greedy_llc_bytes(stream)) {
      launch_greedy_normal<Dtype, MidN, TinyK, Direct, true>(
          stream, args, k_tiles, Traits::DecodeRotateStride);
      return;
    }
  }
  if constexpr (
      Traits::TinyWindowNarrow && Traits::DecodeRotateK && !Mxfp4Prefill &&
      (Direct == GreedyStore::Aligned ||
       (is_mxfp4(Dtype) && Direct == GreedyStore::Native))) {
    const int k_tiles = (args.k + Traits::TileK - 1) / Traits::TileK;
    bool takes_narrow_normal = false;
    if constexpr (Traits::NarrowNormalN != 0 && MidN == Traits::MidN) {
      takes_narrow_normal = greedy_normal_n<Dtype>(
                                args.n,
                                args.k,
                                args.total_rows,
                                args.groups,
                                greedy_workers(stream)) != Traits::NormalN;
    }
    if (!takes_narrow_normal && k_tiles >= Traits::DecodeRotateMinKTiles &&
        (!Traits::TinyWindowNarrowRaggedN || args.n % greedy::kTinyN != 0) &&
        greedy::in_tiny_window(args.total_rows, args.groups)) {
      launch_greedy_general<
          Dtype,
          MidN,
          Traits::NormalN,
          TinyK,
          Direct,
          false,
          false,
          true,
          true,
          true>(stream, args, k_tiles, Traits::DecodeRotateStride);
      return;
    }
  }
  // While the device-side decode check may still put every expert on a Tiny
  // tile (see GreedyFamily::FullTileAWindow).
  if constexpr (Traits::FullTileAWindow && Direct == GreedyStore::Aligned) {
    if (greedy::in_tiny_window(args.total_rows, args.groups)) {
      launch_greedy_general<
          Dtype,
          MidN,
          Traits::NormalN,
          TinyK,
          Direct,
          false,
          false,
          true>(stream, args, 0, 0);
      return;
    }
  }
  launch_greedy_normal<Dtype, MidN, TinyK, Direct, false>(stream, args, 0, 0);
}

template <GreedyDtype Dtype>
void launch_greedy(sycl::queue& stream, GreedyArguments args, int num_tokens) {
  constexpr int K = GreedyTraits<Dtype>::TileK;
  using ElementOutput = typename GreedyTraits<Dtype>::Base::ElementOutput;
  // A prefill's 16-bit output past the LLC cannot be read back from it, so
  // its large tiles stream to memory (see moe_greedy_epilogue_wide). Decode
  // keeps the cached store. Rows must start on a 64 B line: the streaming
  // and the cached tiles of one launch then never share a line.
  args.stream_d =
      !greedy::is_decode_shape(args.total_rows) && args.n % 32 == 0 &&
      (reinterpret_cast<uintptr_t>(args.d) & 63) == 0 &&
      args.total_rows * int64_t(args.n) * 2 > greedy_llc_bytes(stream);
  const bool aligned_d =
      (int64_t(args.n) * int64_t(sizeof(ElementOutput))) % 64 == 0 &&
      (reinterpret_cast<uintptr_t>(args.d) & 63) == 0;
  constexpr int MidN = GreedyTraits<Dtype>::MidN;
  constexpr bool AllowMid384 = GreedyTraits<Dtype>::AllowMid384;
  const bool mid384 = (args.n == 1536 || args.n == 3072) && AllowMid384;
  if constexpr (is_mxfp8_dpas(Dtype)) {
    if (!args.bias && aligned_d) {
      const bool aligned = (((int64_t(args.k) + 31) / 32) % 16 == 0) &&
                           args.n % 64 == 0 &&
                           (reinterpret_cast<uintptr_t>(args.sa) & 63) == 0 &&
                           (reinterpret_cast<uintptr_t>(args.sb) & 63) == 0;
      if (aligned) {
        if constexpr (AllowMid384) {
          if (mid384) {
            launch_greedy_config<Dtype, 384, K, GreedyStore::Aligned>(
                stream, args, num_tokens);
            return;
          }
        }
        launch_greedy_config<Dtype, 256, K, GreedyStore::Aligned>(
            stream, args, num_tokens);
        return;
      }
      const bool aligned4 = args.n % 64 == 0 &&
                            (reinterpret_cast<uintptr_t>(args.sa) & 3) == 0 &&
                            (reinterpret_cast<uintptr_t>(args.sb) & 63) == 0;
      if (aligned4) {
        if constexpr (AllowMid384) {
          if (mid384) {
            launch_greedy_config<Dtype, 384, K, GreedyStore::NativeNoBias>(
                stream, args, num_tokens);
            return;
          }
        }
        launch_greedy_config<Dtype, 256, K, GreedyStore::NativeNoBias>(
            stream, args, num_tokens);
        return;
      }
    }
  } else if constexpr (
      Dtype == GreedyDtype::BF16 || Dtype == GreedyDtype::FP16 ||
      Dtype == GreedyDtype::FP8Tensor || Dtype == GreedyDtype::FP8Block) {
    if (!args.bias && aligned_d) {
      if constexpr (AllowMid384) {
        if (mid384) {
          launch_greedy_config<Dtype, 384, K, GreedyStore::Aligned>(
              stream, args, num_tokens);
          return;
        }
      }
      launch_greedy_config<Dtype, MidN, K, GreedyStore::Aligned>(
          stream, args, num_tokens);
      return;
    }
  }
  if constexpr (is_mxfp4(Dtype)) {
    if (!args.bias && args.plan_offset == 0 && args.n >= 1536 &&
        args.k >= 1024 && launch_mxfp4_wide(stream, args)) {
      return;
    }
    if (!args.bias && !greedy::is_decode_shape(args.total_rows)) {
      const bool prefill =
          args.total_rows >= int64_t(args.groups) * greedy::kTinyMaxRows;
      bool aligned = true;
      if constexpr (Dtype == GreedyDtype::MXFP4) {
        aligned = (((int64_t(args.k) + 31) / 32) % 16 == 0) &&
                  args.n % 64 == 0 &&
                  (reinterpret_cast<uintptr_t>(args.sa) & 63) == 0 &&
                  (reinterpret_cast<uintptr_t>(args.sb) & 63) == 0;
      } else {
        aligned = args.n % 64 == 0 &&
                  (reinterpret_cast<uintptr_t>(args.sa) & 3) == 0 &&
                  (reinterpret_cast<uintptr_t>(args.sb) & 63) == 0;
      }
      const bool split =
          !prefill && aligned && args.plan_offset == 0 &&
          greedy::splits_mx_prefill(args.total_rows, args.groups, num_tokens);
      if (prefill || split) {
        constexpr GreedyStore PrefillStore = Dtype == GreedyDtype::MXFP4W2
                                                 ? GreedyStore::NativeNoBias
                                                 : GreedyStore::Aligned;
        if (!aligned) {
          if constexpr (Dtype == GreedyDtype::MXFP4) {
            launch_greedy_config<Dtype, MidN, K, GreedyStore::Uniform>(
                stream, args, num_tokens);
          } else {
            launch_greedy_config<Dtype, MidN, K, GreedyStore::Native>(
                stream, args, num_tokens);
          }
          return;
        }
        GreedyArguments prefill_args = args;
        if (split) prefill_args.decode_gate = GreedyDecodeGate::Prefill;
        launch_greedy_config<Dtype, MidN, K, PrefillStore>(
            stream, prefill_args, num_tokens);
        if (!split) return;
        args.decode_gate = GreedyDecodeGate::Decode;
        launch_greedy_config<Dtype, MidN, K>(stream, args, num_tokens);
        return;
      }
    }
  }
  if constexpr (AllowMid384 && Dtype != GreedyDtype::W4A8) {
    if (mid384) {
      launch_greedy_config<Dtype, 384, K>(stream, args, num_tokens);
      return;
    }
  }
  launch_greedy_config<Dtype, MidN, K>(stream, args, num_tokens);
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
