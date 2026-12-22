/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once

#include "cute/tensor.hpp"
#include "cute/atom/copy_atom.hpp"

namespace cutlass::fmha::collective {
// Arch-tagged inline namespace: gives these definitions a mangled name
// distinct from the other Xe architecture's identically named copies,
// while leaving name lookup (cutlass::fmha::...) unchanged.
inline namespace vllm_xpu_xe3 {

using namespace cute;

// GQA fusion: packed Q/O row r is query head r % group of position r / group.
struct GqaPackedRows {
  int group = 1;           // query heads per KV head
  int positions = 0;       // query positions of the sequence
  int64_t pos_stride = 0;  // elements between query positions
};

namespace gqa_detail {

template <
    bool DropTail,
    int NumValDst,
    int N,
    class BaseT,
    class SEngine,
    class SLayout>
CUTE_DEVICE void prepare_packed_row_payloads(
    BaseT const& base,
    Tensor<SEngine, SLayout> const& src,
    Xe2DPreparedPayloads<N, BaseT>& payloads,
    int& index,
    GqaPackedRows const& rows) {
  using Op = typename BaseT::CopyOp;
  constexpr int ValBits = BaseT::ValBits;

  if constexpr (
      SLayout::rank == 1 && decltype(size(SLayout{}))::value == NumValDst) {
#ifdef __SYCL_DEVICE_ONLY__
    using XMode = decltype(BaseT::get_x_mode());
    using YMode = decltype(BaseT::get_y_mode());
    auto coord = src.data().coord_;
    int32_t x = get<XMode::value>(coord) * ValBits / Op::CopyBits;
    int32_t packed_row = get<YMode::value>(coord);
    int32_t y = packed_row % rows.group;
    int32_t pos = packed_row / rows.group;
    // Past the last position, stores leave the surface and loads re-read it.
    if (pos >= rows.positions) {
      y = DropTail ? rows.group : y;
      pos = DropTail ? 0 : rows.positions - 1;
    }
    uint64_t block_base =
        base.base_ptr + ((int64_t(pos) * rows.pos_stride * ValBits) >> 3);

    payloads.payloads[index] =
        __builtin_IB_subgroup_copyBlock2DAddressPayload(base.payload);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBase(
        payloads.payloads[index], block_base);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(
        payloads.payloads[index], x);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(
        payloads.payloads[index], y);
#else
    CUTE_INVALID_CONTROL_PATH(
        "Packed-row payloads require an Intel Xe SYCL device.");
#endif
    ++index;
  } else if constexpr (SLayout::rank > 1) {
    constexpr int Rank = SLayout::rank;
    auto src_values = group_modes<1, Rank>(src);
    auto src_null = nullspace(cute::layout<1>(src_values));
    auto src_atoms =
        zipped_divide(src_values, make_tile(shape<0>(src_values), src_null));
    auto src_columns =
        src_atoms(make_coord(_, Int<0>{}), make_coord(Int<0>{}, _));
    constexpr int Rest = decltype(size<1>(src_columns))::value;
    CUTE_UNROLL
    for (int i = 0; i < Rest; ++i) {
      prepare_packed_row_payloads<DropTail, NumValDst>(
          base, src_columns(_, i), payloads, index, rows);
    }
  } else {
    static_assert(
        is_tuple<decltype(shape<0>(SLayout{}))>::value,
        "Cannot peel the packed-row copy tensor into copy atoms.");
    prepare_packed_row_payloads<DropTail, NumValDst>(
        base, tensor<0>(src), payloads, index, rows);
  }
}

}  // namespace gqa_detail

// Payloads rebased per position (SYCL-TLA FA2 prepare_blhd_q_payloads).
template <bool DropTail, class TiledCopy, class Engine, class TensorLayout>
CUTE_DEVICE auto prepare_packed_row_payloads(
    TiledCopy const& tiled_copy,
    Tensor<Engine, TensorLayout> const& tensor,
    GqaPackedRows const& rows) {
  static_assert(
      is_counting_layout_v<TensorLayout>,
      "Packed-row source must be a coordinate tensor.");
  auto const& base = cute::detail::as_xe2d_base(tiled_copy);
  using BaseT = remove_cvref_t<decltype(base)>;
  constexpr int NumValDst =
      decltype(size<1>(typename BaseT::Traits::DstLayout{}))::value /
      BaseT::ValBits;
  constexpr int Total = decltype(size(TensorLayout{}))::value;
  static_assert(
      Total % NumValDst == 0,
      "Packed-row source size must be a multiple of the copy atom size.");

  Xe2DPreparedPayloads<Total / NumValDst, BaseT> payloads{};
  int index = 0;
  gqa_detail::prepare_packed_row_payloads<DropTail, NumValDst>(
      base, tensor, payloads, index, rows);
  return payloads;
}

}  // namespace vllm_xpu_xe3

}  // namespace cutlass::fmha::collective
