// SPDX-License-Identifier: Apache-2.0
// MXFP4 greedy traits, shared by the w13 and w2 entries.
#pragma once

#include "../kernel/xe_moe_tile_policy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {
template <>
struct GreedyTraits<GreedyDtype::MXFP4>
    : GreedyFamily<MoEMxfp4Config, 128, 1280, 768> {
  static constexpr int NormalN = 256;
  static constexpr int WideNormalN = 512;
  static constexpr bool AllowMid384 = false;
  static constexpr int PrefillNormalN = 256;
  static constexpr bool PrefillFullTileA = true;
  static constexpr bool PrefillShortKFullTileA = true;
  static constexpr int64_t DecodeNarrowTailMaxRows = 320;
  static constexpr int ShortKDecodeN = 128;
  static constexpr int ShortKDecodeMinExperts = 256;
  static constexpr bool TinyWindowNarrow = true;
  static constexpr bool TinyWindowNarrowRaggedN = true;
};

template <>
struct GreedyTraits<GreedyDtype::MXFP4W2> : GreedyTraits<GreedyDtype::MXFP4> {
  static constexpr int PrefillNormalN = 512;
  static constexpr bool HalfMidFullTileAFromTiny64 = true;
};
}  // namespace gpu::cutlass_kernel::grouped_gemm
