// SPDX-License-Identifier: Apache-2.0
// Shared GreedyTraits specialization for block-scaled FP8 (128x128).
#pragma once

#include "../kernel/xe_moe_tile_policy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

template <>
struct GreedyTraits<GreedyDtype::FP8Block>
    : GreedyFamily<MoEFp8BlockConfig, 64, 2048, 512> {
  static constexpr int NormalN = 256, MidN = 256;
  static constexpr int WideNormalN = 512;
  static constexpr bool AllowMid384 = false, SplitTinyM = true;
  static constexpr bool DecodeRotateK = false;
  static constexpr int DecodePersistMinNTiles = 12;
  static constexpr int DecodePersistMinKTiles = 10;
  static constexpr int DecodePersistMinTilesPerWorker = 16;
  static constexpr int DecodePersistLongKTiles = 40;
  static constexpr int DecodePersistShortKRowsPerExpert = 2;
  static constexpr int DecodePersistPrefetch = 2;
};

}  // namespace gpu::cutlass_kernel::grouped_gemm
