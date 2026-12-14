// SPDX-License-Identifier: Apache-2.0
// Shared GreedyTraits specialization for MXFP8.
#pragma once

#include "../kernel/xe_moe_tile_policy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

template <>
struct GreedyTraits<GreedyDtype::MXFP8>
    : GreedyFamily<MoEMxfp8Config, 64, 2048, 512> {
  static constexpr bool GeneralTinyN256 = true;
  static constexpr int WholeNMax = 384;
  static constexpr int WholeNRotateMaxRowsPerExpert = 128;
  static constexpr int64_t DecodeNarrowMaxRows320 = 160;
  static constexpr int64_t DecodeNarrowMaxRows384 = 80;
  static constexpr int NarrowNormalN = 256;
  static constexpr bool NarrowNormal320 = true;
  static constexpr bool NarrowNormal384 = true;
  static constexpr int NarrowNormalMinRows = 32;
  static constexpr bool NarrowNormalRagged = true;
  static constexpr bool NarrowNormalUnderfilled = true;
  static constexpr bool TinyWindowNarrow = true;
  static constexpr int HalfMaxK = 512;
  static constexpr int HalfMinRowsPerExpert = 16;
  static constexpr int HalfMidMaxK = 1024;
  static constexpr int HalfLongMaxK = 4096;
  static constexpr int HalfLongPaddedMaxK = 4096;
  static constexpr bool HalfMid = false;
  static constexpr bool SplitTail = true;
  static constexpr int MixMinRows = 256;
  static constexpr int MixMinK = 512;
};

}  // namespace gpu::cutlass_kernel::grouped_gemm
