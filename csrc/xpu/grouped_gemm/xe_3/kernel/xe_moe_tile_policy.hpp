// SPDX-License-Identifier: Apache-2.0
// Shared tile policies and family defaults for Xe3 MoE grouped GEMM and
// fused gate/up kernels.
#pragma once

#include <cstdint>
#include <cute/tensor.hpp>

#include "../runner/greedy_dispatch.hpp"
#include "../runner/moe_types.hpp"
#include "../mainloop/xe_moe_scale_copy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

namespace greedy {

// Next tile index of a workgroup: claimed from the shared counter and broadcast
// through two SLM slots (dynamic), or a fixed grid stride (static).
struct TileClaim {
  int32_t* slots;
  bool leader;
  int phase = 0;
  template <typename Accessor, typename Item>
  CUTLASS_DEVICE TileClaim(Accessor const& storage, Item const& item)
      : slots(storage.template get_multi_ptr<sycl::access::decorated::no>()
                  .get()),
        leader(item.get_local_linear_id() == 0) {}
};

template <typename Item>
CUTLASS_DEVICE int64_t advance_tile(
    Item item,
    int64_t current,
    int32_t* counter,
    int workers,
    bool dynamic,
    TileClaim& claim) {
  if (!dynamic) return current + workers;
  int32_t* slot = claim.slots + claim.phase;
  claim.phase ^= 1;
  if (claim.leader) {
    *slot = int32_t(workers) + cutlass::atomicAdd(counter, int32_t(1));
  }
  sycl::group_barrier(item.get_group());
  return int64_t(*slot);
}

}  // namespace greedy

// How a tile reaches global memory / consumes its scales:
//   Native        -- alignment-safe scale copies, bias supported
//   NativeNoBias  -- same, statically known to have no bias
//   CheckAlignment-- pick the benchmark pipeline per tile when scales allow it
//   Aligned       -- always the benchmark pipeline
//   Uniform       -- benchmark pipeline only for large uniform-expert launches
enum class GreedyStore {
  Native,
  CheckAlignment,
  Aligned,
  Uniform,
  NativeNoBias
};

template <GreedyDtype>
struct GreedyTraits;

template <class Config, int TileK_, int MinK_, int MidMax_>
struct GreedyFamily {
  using Base = Config;
  static constexpr int TileK = TileK_, MinK = MinK_, MidMax = MidMax_;
  static constexpr int NormalN = 512, MidN = 256;
  static constexpr int WideNormalN = 0;
  static constexpr bool AllowMid384 = true, SplitTinyM = false;
  static constexpr bool TinySG4x8 = false;
  static constexpr bool GeneralTinyN256 = false;
  static constexpr bool DecodeTile = true;
  static constexpr int DecodeN = 256, DecodeK = TileK_, DecodeSGM = 1;
  static constexpr int DecodeMinKTiles = 16;
  static constexpr int DecodeMinK = DecodeMinKTiles * DecodeK;
  static constexpr bool DecodeRotateK = true;
  static constexpr int DecodeRotateMinKTiles = DecodeMinKTiles;
  static constexpr int DecodeRotateStride = 7;
  static constexpr int DecodeMinTilesPerWorker = 2;
  static constexpr int64_t DecodeNarrowMaxRows320 = 0;
  static constexpr int64_t DecodeNarrowMaxRows384 = 0;
  static constexpr int64_t DecodeNarrowTailMaxRows = 0;
  static constexpr int ShortKDecodeN = 0;
  static constexpr int ShortKDecodeMinExperts = 0;
  static constexpr int DecodePersistMinNTiles = 0;
  static constexpr int DecodePersistMinKTiles = 0;
  static constexpr int DecodePersistMinTilesPerWorker = 0;
  static constexpr int DecodePersistLongKTiles = 0;
  static constexpr int DecodePersistShortKRowsPerExpert = 0;
  static constexpr int DecodePersistPrefetch = 0;
  static constexpr bool FullTileA = false;
  static constexpr bool HalfMidFullTileAFromTiny64 = false;
  static constexpr bool FullTileAWindow = false;
  static constexpr bool TinyWindowNarrow = false;
  static constexpr bool TinyWindowNarrowRaggedN = false;
  static constexpr int WholeNMax = 0;
  static constexpr GreedyStore WholeNStore = GreedyStore::Aligned;
  static constexpr int WholeN384MinRowsPerExpert = 0;
  static constexpr int WholeNRotateMaxRowsPerExpert = 0;
  static constexpr int NarrowNormalN = 0;
  static constexpr bool NarrowNormal320 = false;
  static constexpr bool NarrowNormal384 = false;
  static constexpr int NarrowNormalMinRows = 480;
  static constexpr bool NarrowNormalRagged = false;
  static constexpr bool NarrowNormalUnderfilled = false;
  static constexpr int HalfMaxK = 0;
  static constexpr int HalfMinRowsPerExpert = 0;
  static constexpr int HalfMidMaxK = 0;
  static constexpr int HalfMidMinRowsPerExpert = 48;
  static constexpr int HalfLongMaxK = 0;
  static constexpr int HalfLongPaddedMaxK = 0;
  static constexpr int HalfLongMinRowsPerExpert = 256;
  static constexpr int HalfPrefetch = 0;
  static constexpr bool HalfMid = true;
  static constexpr bool SplitTail = false;
  // Mixed tile order: experts above MixMinRows rows are hot; 0 = off.
  static constexpr int MixMinRows = 0;
  static constexpr int MixMinK = 0;
  static constexpr int MixMinRowsPerExpert = 128;
};

// Per-bucket tile configuration: workgroup tile, subgroup grid and the derived
// TiledMMA / scale copy atoms. This is the only place tile geometry is defined.
template <
    GreedyDtype Dtype,
    int M,
    int N,
    int K,
    bool Tiny,
    int SGMOverride = 0,
    int SGNOverride = 0>
struct GreedyTilePolicy {
  static constexpr GreedyDtype kDtype = Dtype;
  using Base = typename GreedyTraits<Dtype>::Base;
  static constexpr bool MX = Base::ScaleKind == MoEScaleKind::MXBlock;
  static constexpr int AtomN =
      int(cute::size<1>(typename Base::MmaAtom::Shape_MNK{}));
  static constexpr int SGM =
      SGMOverride
          ? SGMOverride
          : (Tiny ? (N == 512 && GreedyTraits<Dtype>::TinySG4x8 &&
                             (M >= 64 || Dtype == GreedyDtype::W4A8)
                         ? 4
                         : ((N < 512 ||
                             (GreedyTraits<Dtype>::SplitTinyM && M >= 32))
                                ? 2
                                : 1))
                  : 4);
  static constexpr int SGN =
      SGNOverride ? SGNOverride : (SGMOverride ? N / AtomN : 32 / SGM);
  static_assert(
      !SGMOverride || N % (SGN * AtomN) == 0,
      "An explicitly split tile must be a whole number of MMA N atoms");
  static_assert(Dtype != GreedyDtype::FP8Block || 128 % K == 0);
  static_assert(
      Dtype != GreedyDtype::FP8Block || 128 % (N / SGN) == 0,
      "A block-FP8 subgroup must not cross a B-scale block");
  static constexpr int TileM = M;
  static constexpr bool TinyBucket = Tiny;
  using TileShape = Shape<Int<M>, Int<N>, Int<K>>;
  using SGLayout =
      Layout<Shape<Int<SGM>, Int<SGN>, _1>, Stride<Int<SGN>, _1, _0>>;
  using TiledMma = typename TiledMMAHelper<
      typename Base::MmaAtom,
      Layout<TileShape>,
      SGLayout>::TiledMMA;
  using ScaleCopyA = cute::MoEGreedyScaleLoad<
      (K + 31) / 32,
      ((K + 31) / 32 == 1 || M / SGM > 32 ? 64 : 32)>;
  using ScaleCopyAAligned4 = cute::MoEGreedyScaleLoadAligned4<
      (K + 31) / 32,
      ((K + 31) / 32 == 1 || M / SGM > 32 ? 64 : 32)>;
  using ScaleCopyB =
      cute::MoEGreedyScaleLoad<(K + 31) / 32, (N / SGN > 32 ? 64 : 32)>;
  static constexpr int Threads = int(size(TiledMma{}));
};

}  // namespace gpu::cutlass_kernel::grouped_gemm
