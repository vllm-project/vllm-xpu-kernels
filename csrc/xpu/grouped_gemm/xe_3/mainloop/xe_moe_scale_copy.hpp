// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"

namespace cute {

// Each block is GRF-padded: two 1x32-byte blocks need 128 bytes, not 64.
// Keep one-row loads in one block to preserve the packed scale fragment.
template <int Height, int Width>
struct MoEGreedyScaleLoad
    : MXFP_SCALE_LOAD_2D<8, Height, Width, Height == 1 ? Width : 32> {};

// Aligned-4 variant: padded-4 scale origins always land on a 4-byte x_shift.
template <int Height, int Width>
struct MoEGreedyScaleLoadAligned4
    : MXFP_SCALE_LOAD_2D<8, Height, Width, Height == 1 ? Width : 32> {};

template <
    int Height,
    int Width,
    class XMode,
    class YMode,
    class ValType,
    class TiledStrides>
struct Copy_Traits<
    MoEGreedyScaleLoad<Height, Width>,
    XMode,
    YMode,
    ValType,
    TiledStrides>
    : Xe2DTraitsBase<
          MoEGreedyScaleLoad<Height, Width>,
          XMode,
          YMode,
          ValType,
          TiledStrides> {
  using Op = MoEGreedyScaleLoad<Height, Width>;
  using Super = Xe2DTraitsBase<Op, XMode, YMode, ValType, TiledStrides>;
  using Traits = typename Super::Traits;
  static constexpr int BlockWidth = Op::AtomWidth / Op::BlockCount;
  // GRF padding between blocks breaks the packed fragment, and even a single
  // padded block costs a register copy after every load: cutlass unpacks it
  // from a temporary, so the copy waits for the load to land.
  static_assert(
      (Height * BlockWidth) % 64 == 0,
      "Scale load blocks must fill whole GRFs");
  using Standard = Copy_Traits<
      XE_LOAD_2D<8, Height, Width, BlockWidth>,
      XMode,
      YMode,
      ValType,
      TiledStrides>;
  using DstLayout = typename Standard::DstLayout;
  using SrcLayout = typename Standard::SrcLayout;
  using RefLayout = typename Standard::RefLayout;
  using AtomShape = Shape<Int<Height>, Int<Width>>;
  using BlockShape = Shape<Int<Height>, Int<BlockWidth>>;
  using Super::Super;

  uint64_t scale_ptr;
  int logical_width;
  // Bytes from the aligned surface to the scales, or -1 when 2D x offsets
  // cannot express that shift.
  int x_shift;

  template <class Engine, class Layout>
  CUTE_DEVICE Copy_Traits(Tensor<Engine, Layout> const& tensor) {
    static_assert(sizeof_bits_v<ValType> == 8);
    scale_ptr = reinterpret_cast<uint64_t>(raw_pointer_cast(tensor.data()));
    logical_width = shape<XMode::value>(tensor);
    // The padded4 ABI can place an expert's scales between cache-line
    // boundaries. Load from the nearby aligned surface with the x offset
    // shifted by the gap, and gather the exact bytes below only when the gap
    // is not a valid 2D x offset.
    this->base_ptr = scale_ptr & ~uint64_t(63);
    const int gap = int(scale_ptr - this->base_ptr);
    x_shift = gap % 4 == 0 ? gap : -1;
    this->width = (logical_width + (x_shift > 0 ? x_shift : 0) + 3) & ~3;
    this->height = shape<YMode::value>(tensor);
    this->pitch = stride<YMode::value>(tensor);
    this->tiled_strides = replace<XMode::value>(
        replace<YMode::value>(tensor.stride(), _0{}), _0{});
    this->device_init();
  }

  template <class SE, class SL, class DE, class DL>
  CUTE_DEVICE friend constexpr void copy_unpack(
      Traits const& traits, Tensor<SE, SL> const& src, Tensor<DE, DL>& dst) {
    static_assert(is_counting_layout_v<SL> && is_rmem_v<DE>);
    if (traits.x_shift >= 0) {
      traits.template update_payload<8>(src.data().coord_);
#ifdef __SYCL_DEVICE_ONLY__
      if (traits.x_shift > 0)
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(
            traits.payload,
            get<XMode::value>(src.data().coord_) + traits.x_shift);
#endif
      Op::copy(
          traits.payload, recast_ptr<uint8_t>(raw_pointer_cast(dst.data())));
      return;
    }
    const auto coord = src.data().coord_;
    const int x = get<XMode::value>(coord);
    const int y = get<YMode::value>(coord);
    const auto* data = reinterpret_cast<uint8_t const*>(traits.scale_ptr) +
                       inner_product(coord, traits.tiled_strides);
    auto bytes = recast<uint8_t>(dst);
    const int lane = int(sycl::ext::oneapi::this_work_item::get_nd_item<3>()
                             .get_local_linear_id()) %
                     16;
    CUTE_UNROLL
    for (int i = 0; i < size(bytes); ++i) {
      const int element = DstLayout{}(make_coord(lane, i * 8)) / 8;
      const int sx = x + element % Width;
      const int sy = y + element / Width;
      bytes(i) = sx >= 0 && sx < traits.logical_width && sy >= 0 &&
                         sy < int(traits.height)
                     ? data[int64_t(sy) * traits.pitch + sx]
                     : 0;
    }
  }
};

template <
    int Height,
    int Width,
    class XMode,
    class YMode,
    class ValType,
    class TiledStrides>
struct Copy_Traits<
    MoEGreedyScaleLoadAligned4<Height, Width>,
    XMode,
    YMode,
    ValType,
    TiledStrides>
    : Xe2DTraitsBase<
          MoEGreedyScaleLoadAligned4<Height, Width>,
          XMode,
          YMode,
          ValType,
          TiledStrides> {
  using Op = MoEGreedyScaleLoadAligned4<Height, Width>;
  using Super = Xe2DTraitsBase<Op, XMode, YMode, ValType, TiledStrides>;
  using Traits = typename Super::Traits;
  static constexpr int BlockWidth = Op::AtomWidth / Op::BlockCount;
  static_assert(
      (Height * BlockWidth) % 64 == 0,
      "Scale load blocks must fill whole GRFs");
  using Standard = Copy_Traits<
      XE_LOAD_2D<8, Height, Width, BlockWidth>,
      XMode,
      YMode,
      ValType,
      TiledStrides>;
  using DstLayout = typename Standard::DstLayout;
  using SrcLayout = typename Standard::SrcLayout;
  using RefLayout = typename Standard::RefLayout;
  using AtomShape = Shape<Int<Height>, Int<Width>>;
  using BlockShape = Shape<Int<Height>, Int<BlockWidth>>;
  using Super::Super;

  int x_shift;

  template <class Engine, class Layout>
  CUTE_DEVICE Copy_Traits(Tensor<Engine, Layout> const& tensor) {
    static_assert(sizeof_bits_v<ValType> == 8);
    const uint64_t scale_ptr =
        reinterpret_cast<uint64_t>(raw_pointer_cast(tensor.data()));
    this->base_ptr = scale_ptr & ~uint64_t(63);
    x_shift = int(scale_ptr - this->base_ptr);
    this->width = (int(shape<XMode::value>(tensor)) + x_shift + 3) & ~3;
    this->height = shape<YMode::value>(tensor);
    this->pitch = stride<YMode::value>(tensor);
    this->tiled_strides = replace<XMode::value>(
        replace<YMode::value>(tensor.stride(), _0{}), _0{});
    this->device_init();
  }

  template <class SE, class SL, class DE, class DL>
  CUTE_DEVICE friend constexpr void copy_unpack(
      Traits const& traits, Tensor<SE, SL> const& src, Tensor<DE, DL>& dst) {
    static_assert(is_counting_layout_v<SL> && is_rmem_v<DE>);
    traits.template update_payload<8>(src.data().coord_);
#ifdef __SYCL_DEVICE_ONLY__
    if (traits.x_shift > 0)
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(
          traits.payload,
          get<XMode::value>(src.data().coord_) + traits.x_shift);
#endif
    Op::copy(traits.payload, recast_ptr<uint8_t>(raw_pointer_cast(dst.data())));
  }
};

}  // namespace cute
