// SPDX-License-Identifier: Apache-2.0
// Shared GreedyTraits specialization for per-tensor FP8.
#pragma once

#include "../kernel/xe_moe_tile_policy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

template <>
struct GreedyTraits<GreedyDtype::FP8Tensor>
    : GreedyFamily<MoEFp8TensorConfig, 64, 1024, 640> {
  static constexpr int NormalN = 512;
  static constexpr bool AllowMid384 = true, SplitTinyM = true;
  static constexpr bool GeneralTinyN256 = true;
  static constexpr int NarrowNormalN = 256;
  static constexpr bool NarrowNormal384 = true;
  static constexpr int NarrowNormalMinRows = 32;
  static constexpr bool NarrowNormalRagged = true;
  static constexpr bool NarrowNormalUnderfilled = true;
  static constexpr int HalfMaxK = 512;
  static constexpr int HalfMinRowsPerExpert = 1;
  static constexpr int HalfMidMaxK = 768;
  static constexpr int DecodeRotateMinKTiles = 32;
  static constexpr int WholeNMax = 384;
  static constexpr GreedyStore WholeNStore = GreedyStore::Native;
  static constexpr int64_t DecodeNarrowMaxRows320 = INT64_MAX;
  static constexpr int64_t DecodeNarrowMaxRows384 = 80;
};

}  // namespace gpu::cutlass_kernel::grouped_gemm
