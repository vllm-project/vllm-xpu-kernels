// SPDX-License-Identifier: Apache-2.0
// Shared GreedyTraits specializations for 16-bit (BF16 / FP16) dtypes.
#pragma once

#include "../kernel/xe_moe_tile_policy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

template <>
struct GreedyTraits<GreedyDtype::BF16>
    : GreedyFamily<MoEBf16Config, 32, 0, 768> {
  static constexpr bool GeneralTinyN256 = true;
  static constexpr int WholeNMax = 384;
  static constexpr int WholeN384MinRowsPerExpert = 256;
  static constexpr GreedyStore WholeNStore = GreedyStore::Native;
  static constexpr int HalfMaxK = 512;
  static constexpr int HalfMinRowsPerExpert = 24;
  static constexpr int HalfMidMaxK = 1024;
  static constexpr int HalfLongMaxK = 2048;
  static constexpr int HalfLongPaddedMaxK = 4096;
  static constexpr int NarrowNormalN = 256;
  static constexpr bool NarrowNormal320 = true;
  static constexpr bool NarrowNormal384 = true;
  static constexpr int NarrowNormalMinRows = 32;
  static constexpr bool NarrowNormalRagged = true;
  static constexpr bool NarrowNormalUnderfilled = true;
  static constexpr bool FullTileA = true;
  static constexpr int MixMinRows = 256;
};

template <>
struct GreedyTraits<GreedyDtype::FP16>
    : GreedyFamily<MoEFp16Config, 32, 0, 768> {};

}  // namespace gpu::cutlass_kernel::grouped_gemm
