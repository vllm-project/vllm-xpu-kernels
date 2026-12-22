// SPDX-License-Identifier: Apache-2.0
//
// Prepacked-B loads: B is stored as the DPAS B
// register image, [K / (G * kKAtom)][N / 16][G][8][16] dwords, so plain 2D
// loads place it in the MMA fragment without a reorder.
#pragma once

#include <cute/tensor.hpp>

#include "../runner/moe_types.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

using namespace cute;

// Smallest workgroup tile M that counts as a prefill tile (the general
// kernel's normal and mid buckets; decode and tiny tiles are 128 rows or
// fewer).
constexpr int kPrepackedBPrefillMinTileM = 192;

template <
    class ElementB,
    int SubgroupN,
    int TileK,
    int SubgroupsM,
    int AtomGroup,
    int TileN = SubgroupN,
    int Subgroups = SubgroupsM,
    bool PrefillTile = false>
struct PrepackedBLoader {
  static constexpr int kBits = sizeof_bits_v<ElementB>;
  static constexpr int kKAtom = 256 / kBits;  // K per DPAS atom
  static constexpr int kRowBytes = 64;        // one DPAS B register
  static constexpr int kNBlock = 16;          // N lanes per register
  static constexpr int kRowsPerBlock = 8;     // K-dwords per atom
  static constexpr int kNBlocks = SubgroupN / kNBlock;
  static constexpr int kAtomsPerTile = TileK / kKAtom;
  static constexpr int kAtomGroup = AtomGroup;
  static constexpr int kGroupsPerTile = kAtomsPerTile / kAtomGroup;
  // One K group of this subgroup: all its N blocks x kAtomGroup atoms.
  static constexpr int kRowsPerGroup = kNBlocks * kAtomGroup * kRowsPerBlock;
  // Largest multiple of 8 rows <= 32 that splits the group evenly, so every
  // message shares one load type.
  static constexpr int kRowsPerMessage = kRowsPerGroup % 32 == 0   ? 32
                                         : kRowsPerGroup % 24 == 0 ? 24
                                         : kRowsPerGroup % 16 == 0 ? 16
                                                                   : 8;
  static constexpr int kMessagesPerGroup = kRowsPerGroup / kRowsPerMessage;
  static constexpr int kMessagesPerTile = kGroupsPerTile * kMessagesPerGroup;
  static constexpr int kBytesPerLanePerMessage = kRowsPerMessage * 4;
  static_assert(
      SubgroupN % kNBlock == 0, "prepacked B: SG_N must be a multiple of 16");
  static_assert(
      TileK % kKAtom == 0,
      "prepacked B: the K tile must be a multiple of the DPAS atom K");
  static_assert(
      kAtomsPerTile % kAtomGroup == 0,
      "prepacked B: the K tile must hold a whole number of K-atom groups");

  // The fragment's per-lane storage element, which cute's own copy writes
  // through. An int32_t view makes IGC gather bytes into the narrower vector
  // layout with extra movs after every load.
  using Storage = cute::uint_bit_t<cute::max(8, kBits)>;
  using Load = XE_LOAD_2D<32, kRowsPerMessage, kNBlock>;
  using Prefetch = XE_PREFETCH_2D<32, kRowsPerMessage, kNBlock>;

  // Prefill tiles prefetch B the way the unpacked kernel does
  // (make_block_2d_prefetch over the workgroup's B tile): the whole
  // workgroup's tile of this K step split evenly over all of its subgroups,
  // one share each. In the prepacked layout the workgroup's tile is
  // kGroupsPerTile contiguous runs of kTileRowsPerGroup rows, so a share is a
  // contiguous run of kTileRowsPerSubgroup rows that never crosses a K group.
  static constexpr int kTileRowsPerGroup =
      TileN / kNBlock * kAtomGroup * kRowsPerBlock;
  static constexpr int kTileRowsPerSubgroup =
      kTileRowsPerGroup * kGroupsPerTile / Subgroups;
  static constexpr int kTileRowsPerPrefetch =
      kTileRowsPerSubgroup > 32 ? 32 : kTileRowsPerSubgroup;
  static constexpr bool kTilePrefetch =
      PrefillTile && TileN % kNBlock == 0 &&
      (kTileRowsPerGroup * kGroupsPerTile) % Subgroups == 0 &&
      kTileRowsPerSubgroup > 0 &&
      kTileRowsPerSubgroup % kTileRowsPerPrefetch == 0 &&
      kTileRowsPerGroup % kTileRowsPerPrefetch == 0;
  static constexpr int kTilePrefetchesPerSubgroup =
      kTilePrefetch ? kTileRowsPerSubgroup / kTileRowsPerPrefetch : 0;
  using TilePrefetch = XE_PREFETCH_2D<
      32,
      (kTileRowsPerPrefetch > 0 ? kTileRowsPerPrefetch : 1),
      kNBlock>;

  int* payload = nullptr;
  int* tile_payload = nullptr;
  int n_blocks_total = 0;      // N / 16
  int first_n_block = 0;       // this subgroup's first 16-wide N block
  int tile_first_n_block = 0;  // the workgroup tile's first N block
  int subgroup_m = 0;
  int subgroup = 0;

  CUTE_DEVICE
  PrepackedBLoader(
      void const* b_base,
      int N,
      int K,
      int n_coord,
      int sg_m,
      int tile_n_coord = 0,
      int sg_id = 0)
      : n_blocks_total(N / kNBlock),
        first_n_block(n_coord / kNBlock),
        tile_first_n_block(tile_n_coord / kNBlock),
        subgroup_m(sg_m),
        subgroup(sg_id) {
#ifdef __SYCL_DEVICE_ONLY__
    // Surface: 64 B rows with a 64 B pitch, N * K * bits / 512 of them. Rows
    // past the end (a K tile past K) read as zero; the rows of N blocks past
    // N belong to the next K group but only feed output columns >= N, which
    // the D store drops.
    const int height =
        static_cast<int>((static_cast<int64_t>(N) * K * kBits) / 512);
    payload = __builtin_IB_subgroup_createBlock2DAddressPayload(
        reinterpret_cast<long>(b_base),
        kRowBytes - 1,
        height - 1,
        kRowBytes - 1,
        0,
        0,
        kNBlock,
        kRowsPerMessage,
        1);
    if constexpr (kTilePrefetch)
      tile_payload = __builtin_IB_subgroup_createBlock2DAddressPayload(
          reinterpret_cast<long>(b_base),
          kRowBytes - 1,
          height - 1,
          kRowBytes - 1,
          0,
          0,
          kNBlock,
          kTileRowsPerPrefetch,
          1);
#endif
  }

  // The MMA B fragment re-strided to the message order
  // [K group][N block][atom][V] (the identity when kAtomGroup == 1).
  // cute::gemm indexes the fragment by coordinate, so only the register
  // placement changes.
  // Single-atom groups keep the fragment as is: load() checks its size, and a
  // converted B (W4A8) loads into another fragment than the MMA's.
  template <class Fragment>
  CUTE_DEVICE static auto make_fragment(Fragment const& frag) {
    if constexpr (kAtomGroup == 1) {
      return frag;
    } else {
      static_assert(
          decltype(size<1>(frag.layout()))::value == kNBlocks &&
              decltype(size<2>(frag.layout()))::value == kAtomsPerTile,
          "prepacked B: fragment must be (atom values, N blocks, K atoms)");
      auto value_layout = layout<0>(frag.layout());
      constexpr int V = decltype(size(value_layout))::value;
      static_assert(
          decltype(cosize(value_layout))::value == V,
          "prepacked B: fragment atom values must be compact");
      auto n_layout = make_layout(Int<kNBlocks>{}, Int<V * kAtomGroup>{});
      auto k_layout = [&] {
        if constexpr (kGroupsPerTile == 1)
          return make_layout(Int<kAtomGroup>{}, Int<V>{});
        else
          return make_layout(
              make_shape(Int<kAtomGroup>{}, Int<kGroupsPerTile>{}),
              make_stride(Int<V>{}, Int<V * kAtomGroup * kNBlocks>{}));
      }();
      return make_subgroup_tensor(
          make_tensor<typename Fragment::element_type>(
              make_layout(value_layout, n_layout, k_layout)),
          frag.tv_layout());
    }
  }

  // Surface row of message m (of kMessagesPerTile) in K tile k_tile.
  CUTE_DEVICE int message_row(int k_tile, int m) const {
    const int group = k_tile * kGroupsPerTile + m / kMessagesPerGroup;
    return (group * n_blocks_total + first_n_block) * kAtomGroup *
               kRowsPerBlock +
           (m % kMessagesPerGroup) * kRowsPerMessage;
  }

  template <class Fragment>
  CUTE_DEVICE void load(int k_tile, Fragment& frag) const {
#ifdef __SYCL_DEVICE_ONLY__
    static_assert(
        decltype(size(frag.shape()))::value *
                sizeof_bits_v<typename Fragment::value_type> ==
            kMessagesPerTile * kRowsPerMessage * 32,
        "prepacked B: fragment size must equal SG_N x BLK_K per subgroup");
    constexpr int kStoragePerMessage =
        kBytesPerLanePerMessage / sizeof(Storage);
    Storage* dst = reinterpret_cast<Storage*>(raw_pointer_cast(frag.data()));
    CUTE_UNROLL
    for (int m = 0; m < kMessagesPerTile; ++m) {
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(
          payload, message_row(k_tile, m));
      Load::copy(payload, dst + m * kStoragePerMessage);
    }
#endif
  }

  // Otherwise cooperative: the SubgroupsM M-subgroups that share this N slice
  // split the messages, so each line is prefetched once per workgroup.
  CUTE_DEVICE void prefetch(int k_tile) const {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (kTilePrefetch) {
      CUTE_UNROLL
      for (int p = 0; p < kTilePrefetchesPerSubgroup; ++p) {
        const int r =
            subgroup * kTileRowsPerSubgroup + p * kTileRowsPerPrefetch;
        const int group = k_tile * kGroupsPerTile + r / kTileRowsPerGroup;
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(
            tile_payload,
            (group * n_blocks_total + tile_first_n_block) * kAtomGroup *
                    kRowsPerBlock +
                r % kTileRowsPerGroup);
        TilePrefetch::copy(tile_payload);
      }
      return;
    }
    CUTE_UNROLL
    for (int m = 0; m < kMessagesPerTile; ++m) {
      if (m % SubgroupsM != subgroup_m) continue;
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(
          payload, message_row(k_tile, m));
      Prefetch::copy(payload);
    }
#endif
  }
};

// Stand-in when a config reads B unpacked, so the loader and its asserts are
// never instantiated.
struct NoPrepackedBLoader {
  CUTE_DEVICE
  NoPrepackedBLoader(void const*, int, int, int, int, int = 0, int = 0) {}
  template <class Fragment>
  CUTE_DEVICE static auto make_fragment(Fragment const& frag) {
    return frag;
  }
};

template <
    class Cfg,
    int SG_N,
    int BLK_K,
    int SG_NUMS_M,
    int BLK_M = 0,
    int BLK_N = SG_N,
    int SG_COUNT = SG_NUMS_M>
using PrepackedBLoaderFor = cute::conditional_t<
    Cfg::PrepackB,
    PrepackedBLoader<
        typename Cfg::ElementB,
        SG_N,
        BLK_K,
        SG_NUMS_M,
        Cfg::PrepackAtomGroup,
        BLK_N,
        SG_COUNT,
        (BLK_M >= kPrepackedBPrefillMinTileM)>,
    NoPrepackedBLoader>;

}  // namespace gpu::cutlass_kernel::grouped_gemm
