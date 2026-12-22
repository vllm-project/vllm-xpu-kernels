// SPDX-License-Identifier: Apache-2.0
// Shared GreedyTraits specialization for W4A8 (e4m3 act x e2m1 weight).
#pragma once

#include "../kernel/xe_moe_tile_policy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

template <>
struct GreedyTraits<GreedyDtype::W4A8>
    : GreedyFamily<MoEW4a8Config, 64, 2048, 512> {
  static constexpr bool AllowMid384 = false;
  static constexpr bool DecodeTile = true;
  static constexpr bool TinySG4x8 = true;
  static constexpr bool GeneralTinyN256 = false;
  static constexpr bool TinyWindowNarrow = false;
  static constexpr int WholeNMax = 0;
  static constexpr int NarrowNormalN = 0;
  static constexpr bool FullTileAWindow = true;
};

}  // namespace gpu::cutlass_kernel::grouped_gemm
