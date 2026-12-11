// SPDX-License-Identifier: Apache-2.0
//
// CuTe mainloops for the Xe3 MoE grouped GEMM.
//
// These are plain device functions over CuTe tensors -- there is no
// CollectiveMma, no CollectiveEpilogue and no GemmUniversal wrapper. A tile of
// work is fully described by the (already expert-offset) A/B/C/D tensors, the
// scale operands and an N tile index, exactly like the SYCL-TLA MoE grouped
// GEMM benchmark.
//
// All four scale flavors share one body:
//   * None      -- 16-bit DPAS
//   * MXBlock   -- e8m0 block scales zipped into the block-scaled DPAS
//   * Fp8Block  -- fp32 128x128 scales folded once per scale group
//   * Fp8Tensor -- one fp32 scalar per operand, folded after the K loop
#pragma once

#include <cute/tensor.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/fp8_to_fp16.h"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"

#include "../runner/moe_types.hpp"
#include "xe_moe_prepacked_b.hpp"
#include "xe_moe_scale_copy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

using namespace cute;

namespace detail {

// Subgroup geometry of a TiledMMA built by TiledMMAHelper.
template <class TiledMMA, class WGTile>
struct MoESubgroupShape {
  static constexpr int BLK_M = decltype(get<0>(WGTile{}))::value;
  static constexpr int BLK_N = decltype(get<1>(WGTile{}))::value;
  static constexpr int BLK_K = decltype(get<2>(WGTile{}))::value;
  static constexpr int SG_NUMS_M =
      get<1>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr int SG_NUMS_N =
      get<2>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr int SG_NUMS_K =
      get<3>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr int SG_M = ceil_div(BLK_M, SG_NUMS_M);
  static constexpr int SG_N = ceil_div(BLK_N, SG_NUMS_N);
  static constexpr int SG_K = ceil_div(BLK_K, SG_NUMS_K);
  static constexpr int MMA_K = get<2>(typename TiledMMA::Shape_MNK{});
};

// Check whether two subgroup fragments share the same (thread, value) map.
template <class SrcTensor, class DstTensor>
CUTE_HOST_DEVICE constexpr bool moe_same_order() {
  using SType = typename SrcTensor::element_type;
  using DType = typename DstTensor::element_type;
  using SL = decltype(cute::detail::subbyte_sg_tv_swizzle<SType>(
      project_strides(cute::declval<SrcTensor>().tv_layout())));
  using DL = decltype(cute::detail::subbyte_sg_tv_swizzle<DType>(
      project_strides(cute::declval<DstTensor>().tv_layout())));
  using RL = decltype(coalesce(composition(right_inverse(DL{}), SL{})));
  if constexpr (!is_static_v<RL> || decltype(rank(RL{}))::value != 1) {
    return false;
  } else {
    return is_constant_v<1, decltype(stride<0>(RL{}))> &&
           decltype(size(RL{}))::value == decltype(size(SL{}))::value;
  }
}

template <class LoadFrag, class MmaFrag>
CUTE_HOST_DEVICE constexpr auto moe_value_map() {
  using SType = typename LoadFrag::element_type;
  using DType = typename MmaFrag::element_type;
  using SL = decltype(cute::detail::subbyte_sg_tv_swizzle<SType>(
      project_strides(cute::declval<LoadFrag>().tv_layout())));
  using DL = decltype(cute::detail::subbyte_sg_tv_swizzle<DType>(
      project_strides(cute::declval<MmaFrag>().tv_layout())));
  using SG = intel::_SGSize;
  constexpr int kValues = decltype(size(SL{}))::value / SG::value;
  using RL = decltype(coalesce(composition(right_inverse(SL{}), DL{})));
  return layout<1>(composition(
      composition(Layout<Shape<SG, Int<kValues>>, Stride<_0, _1>>{}, RL{}),
      Layout<Shape<_1, Int<kValues>>, Stride<_0, SG>>{}));
}

template <int SG, class Strides, int... I>
CUTE_HOST_DEVICE constexpr bool
moe_lane_multiples(Strides, cute::int_sequence<I...>) {
  return ((int(get<I>(Strides{})) % SG == 0) && ...);
}

// Check whether LoadFrag -> MmaFrag only permutes values within each work-item.
template <class LoadFrag, class MmaFrag>
CUTE_HOST_DEVICE constexpr bool moe_view_order() {
  using SType = typename LoadFrag::element_type;
  using DType = typename MmaFrag::element_type;
  if constexpr (
      !cute::is_same_v<SType, DType> ||
      decltype(size(cute::declval<LoadFrag>().layout()))::value !=
          decltype(size(cute::declval<MmaFrag>().layout()))::value) {
    return false;
  } else {
    using SL = decltype(cute::detail::subbyte_sg_tv_swizzle<SType>(
        project_strides(cute::declval<LoadFrag>().tv_layout())));
    using DL = decltype(cute::detail::subbyte_sg_tv_swizzle<DType>(
        project_strides(cute::declval<MmaFrag>().tv_layout())));
    using SG = intel::_SGSize;
    if constexpr (
        !is_static_v<SL> || !is_static_v<DL> ||
        decltype(size(SL{}))::value != decltype(size(DL{}))::value) {
      return false;
    } else {
      using RL = decltype(coalesce(composition(right_inverse(SL{}), DL{})));
      using Div = decltype(logical_divide(RL{}, Layout<SG>{}));
      using Lane = decltype(coalesce(layout<0>(Div{})));
      using Val = decltype(flatten(layout<1>(Div{})));
      using ValStrides = decltype(wrap(stride(Val{})));
      if constexpr (
          decltype(rank(Lane{}))::value != 1 ||
          decltype(size(Lane{}))::value != SG::value) {
        return false;
      } else {
        return is_constant_v<1, decltype(stride<0>(Lane{}))> &&
               moe_lane_multiples<SG::value>(
                   ValStrides{},
                   make_int_sequence<cute::tuple_size<ValStrides>::value>{});
      }
    }
  }
}

template <class LoadFrag, class MmaFrag>
inline constexpr bool moe_needs_reorder_v =
    !moe_same_order<LoadFrag, MmaFrag>() &&
    !moe_view_order<LoadFrag, MmaFrag>();

template <class LoadFrag, class MmaFrag>
CUTE_DEVICE auto moe_mma_operand(LoadFrag& load, MmaFrag& mma_frag) {
  if constexpr (moe_same_order<LoadFrag, MmaFrag>()) {
    return make_tensor(load.data(), mma_frag.layout());
  } else if constexpr (moe_view_order<LoadFrag, MmaFrag>()) {
    return make_tensor(
        load.data(),
        composition(moe_value_map<LoadFrag, MmaFrag>(), mma_frag.layout()));
  } else {
    return make_tensor(mma_frag.data(), mma_frag.layout());
  }
}

template <int A, class GLayout>
CUTE_HOST_DEVICE constexpr auto moe_atom_offset() {
  return make_arithmetic_tuple(_0{}, _0{}) + GLayout{}(_0{}, Int<A>{});
}

template <int N>
struct MoeStoreOrder {
  int atom[N];
  int row[N];
  int col[N];
};

template <class GLayout, int XMode, int YMode, int... As>
CUTE_HOST_DEVICE constexpr MoeStoreOrder<int(sizeof...(As))>
moe_store_order(cute::int_sequence<As...>) {
  constexpr int N = int(sizeof...(As));
  MoeStoreOrder<N> o{
      {As...},
      {int(get<YMode>(moe_atom_offset<As, GLayout>()))...},
      {int(get<XMode>(moe_atom_offset<As, GLayout>()))...}};
  for (int i = 1; i < N; ++i) {
    for (int j = i; j > 0; --j) {
      const int a = o.atom[j - 1], b = o.atom[j];
      if (!(o.row[b] < o.row[a] ||
            (o.row[b] == o.row[a] && o.col[b] < o.col[a]))) {
        break;
      }
      o.atom[j - 1] = b;
      o.atom[j] = a;
    }
  }
  return o;
}

template <class Layout>
CUTE_HOST_DEVICE constexpr auto moe_atom_columns(Layout const& layout) {
  auto flat = flatten(layout);
  return group<1, decltype(rank(flat))::value>(flat);
}

}  // namespace detail

// Row-major 8-slot ring buffer D store; completes 64B L1 lines consecutively.
inline constexpr int kMoeStoreRingSlots = 8;

template <
    int NBuf,
    bool HasScale = false,
    class TiledCopyD,
    class AccTensor,
    class DstProto,
    class GTensor>
CUTE_DEVICE void moe_store_acc_ring(
    TiledCopyD const& tiled_copy_d,
    AccTensor const& acc,
    DstProto const& dst_proto,
    GTensor const& tCgD,
    float acc_scale = 1.0f) {
  using DstT = typename DstProto::element_type;
  auto const& base = cute::detail::as_xe2d_base(tiled_copy_d);
  using BaseT = cute::remove_cvref_t<decltype(base)>;
  using Op = typename BaseT::CopyOp;
  using XMode = decltype(BaseT::get_x_mode());
  using YMode = decltype(BaseT::get_y_mode());

  auto fragment_atoms = detail::moe_atom_columns(dst_proto.layout());
  auto gmem_atoms =
      make_tensor(tCgD.data(), detail::moe_atom_columns(tCgD.layout()));
  using FragmentAtoms = decltype(fragment_atoms);
  using GmemAtoms = decltype(gmem_atoms.layout());
  constexpr int kAtomValues = decltype(size<0>(FragmentAtoms{}))::value;
  constexpr int kAtoms = decltype(size<1>(FragmentAtoms{}))::value;
  constexpr int kSlots = cute::min(NBuf, kAtoms);
  constexpr int kGroups = ceil_div(kAtoms, kSlots);
  static_assert(kAtomValues == 8, "ring store expects 8 values per atom");
  static constexpr auto kOrder =
      detail::moe_store_order<GmemAtoms, XMode::value, YMode::value>(
          make_int_sequence<kAtoms>{});

#ifdef __SYCL_DEVICE_ONLY__
  int* payloads[kSlots];
  for_each(make_seq<kSlots>{}, [&](auto jj) {
    constexpr int j = decltype(jj)::value;
    constexpr int a0 = kOrder.atom[j];
    auto coord = gmem_atoms(_, Int<a0>{}).data().coord_;
    const int32_t x =
        int32_t(get<XMode::value>(coord)) * BaseT::ValBits / Op::CopyBits;
    const int32_t y = int32_t(get<YMode::value>(coord));
    payloads[j] = __builtin_IB_subgroup_copyBlock2DAddressPayload(base.payload);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(payloads[j], x);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(payloads[j], y);
  });
#endif

  auto buffers = make_tensor<DstT>(Shape<Int<kAtomValues>, Int<kSlots>>{});
  using AtomTV = Layout<
      Shape<intel::_SGSize, Int<kAtomValues>>,
      Stride<_1, intel::_SGSize>>;
  const float* acc_ptr = raw_pointer_cast(acc.data());

  for_each(make_seq<kGroups>{}, [&](auto gi) {
    constexpr int g = decltype(gi)::value;
    constexpr int g_slots = cute::min(kSlots, kAtoms - g * kSlots);
    for_each(make_seq<g_slots>{}, [&](auto jj) {
      constexpr int j = decltype(jj)::value;
      constexpr int atom_idx = kOrder.atom[g * kSlots + j];
      constexpr int chunk = FragmentAtoms{}(0, atom_idx) / kAtomValues;
      auto dst_sg = make_subgroup_tensor(buffers(_, Int<j>{}), AtomTV{});
      if constexpr (HasScale) {
        auto scaled = make_tensor<float>(Layout<Int<kAtomValues>>{});
        CUTE_UNROLL
        for (int v = 0; v < kAtomValues; ++v) {
          scaled(v) = acc_ptr[chunk * kAtomValues + v] * acc_scale;
        }
        auto src_sg = make_subgroup_tensor(scaled, AtomTV{});
        reorder(src_sg, dst_sg);
      } else {
        auto src_wi = make_tensor(
            acc_ptr + chunk * kAtomValues, Layout<Int<kAtomValues>>{});
        auto src_sg = make_subgroup_tensor(src_wi, AtomTV{});
        reorder(src_sg, dst_sg);
      }
    });
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (g > 0) {
      for_each(make_seq<g_slots>{}, [&](auto jj) {
        constexpr int j = decltype(jj)::value;
        constexpr int prev_a = kOrder.atom[(g - 1) * kSlots + j];
        constexpr int curr_a = kOrder.atom[g * kSlots + j];
        constexpr int dx = (kOrder.col[curr_a] - kOrder.col[prev_a]) *
                           BaseT::ValBits / Op::CopyBits;
        constexpr int dy = kOrder.row[curr_a] - kOrder.row[prev_a];
        if constexpr (dx != 0)
          Xe2DPreparedPayloads<1, BaseT>::template add_payload_field<5>(
              payloads[j], dx);
        if constexpr (dy != 0)
          Xe2DPreparedPayloads<1, BaseT>::template add_payload_field<6>(
              payloads[j], dy);
      });
    }
    using ValT = cute::int_byte_t<cute::bits_to_bytes(BaseT::ValBits)>;
    for_each(make_seq<g_slots>{}, [&](auto jj) {
      constexpr int j = decltype(jj)::value;
      Op::copy(
          payloads[j],
          const_cast<ValT*>(
              recast_ptr<ValT>(raw_pointer_cast(buffers(_, Int<j>{}).data()))));
    });
#endif
  });
}

struct MoeNoDefer {};

template <class TiledMMA>
CUTE_HOST_DEVICE constexpr int moe_acc_values() {
  using Tile = decltype(select<0, 1>(TiledMMA{}.tile_mnk()));
  return decltype(size(
      TiledMMA{}.get_slice(0).partition_fragment_C(
          make_identity_tensor(Tile{}))))::value;
}

template <class... TiledMMAs>
CUTE_HOST_DEVICE constexpr int moe_max_acc_values() {
  int values = 0;
  ((values = cute::max(values, moe_acc_values<TiledMMAs>())), ...);
  return values;
}

// Kernel-lifetime deferred D-store state for full-height Normal256 tiles.
template <int MaxAccValues>
struct MoeDeferredStore {
  using Accumulator = decltype(make_tensor<float>(Int<MaxAccValues>{}));
  Accumulator accumulator{};
  void* d_ptr = nullptr;
  int m = 0;
  int n_tile = 0;
  float scale = 1.0f;
  bool valid = false;

  template <class ThrMma, class GDTensor>
  CUTE_DEVICE auto accumulator_for(ThrMma const& thr_mma, GDTensor const& gD) {
    auto proto = thr_mma.partition_sg_fragment_C(gD);
    static_assert(
        decltype(size(proto.shape()))::value <= MaxAccValues,
        "shared accumulator smaller than tile accumulator");
    return make_subgroup_tensor(
        make_tensor(accumulator.data(), proto.layout()), proto.tv_layout());
  }

  CUTE_DEVICE void park(void* ptr, int m_rows, int wg_n, float s = 1.0f) {
    d_ptr = ptr;
    m = m_rows;
    n_tile = wg_n;
    scale = s;
    valid = true;
  }
};

template <
    bool StoreWB_UC,
    bool HasScale,
    class ElementOutput,
    class StrideD,
    class DeferState,
    class TiledMMA>
CUTE_DEVICE void moe_flush_deferred_store(
    DeferState& defer, int n, TiledMMA const& mma, int local_id) {
  if (!defer.valid) return;
  auto mD_mnl = make_tensor(
      make_gmem_ptr(static_cast<ElementOutput*>(defer.d_ptr)),
      make_layout(
          make_shape(defer.m, n, 1),
          cutlass::make_cute_packed_stride(
              StrideD{}, cute::make_shape(defer.m, n, 1))));
  auto mD = mD_mnl(_, _, 0);
  auto wg_tile = mma.tile_mnk();
  Tensor cD = make_identity_tensor(mD.shape());
  Tensor gD = local_tile(
      cD, wg_tile, make_coord(_0{}, defer.n_tile, 0), Step<_1, _1, X>{});
  auto thr_mma = mma.get_slice(local_id);
  using StoreCache = cute::conditional_t<
      StoreWB_UC,
      cute::C<cute::XeStoreCachePolicy::kWB_UC_UC>,
      void>;
  auto tiled_copy_d = get_block_2d_copy_D<StoreCache>(mma, mD);
  auto thr_copy_d = tiled_copy_d.get_slice(local_id);
  auto tCrD = defer.accumulator_for(thr_mma, gD);
  auto dst_proto = thr_copy_d.partition_sg_fragment_S(gD);
  auto tCgD = thr_copy_d.partition_D(gD);
  if constexpr (
      sizeof_bits_v<ElementOutput> == 16 &&
      detail::moe_same_order<decltype(tCrD), decltype(dst_proto)>()) {
    moe_store_acc_ring<kMoeStoreRingSlots, HasScale>(
        tiled_copy_d, tCrD, dst_proto, tCgD, defer.scale);
  } else {
    if constexpr (HasScale) {
      CUTE_UNROLL
      for (int i = 0; i < decltype(size(tCrD.shape()))::value; ++i)
        tCrD(i) *= defer.scale;
    }
    reorder(tCrD, dst_proto);
    copy(tiled_copy_d, dst_proto, tCgD);
  }
  defer.valid = false;
}

// -----------------------------------------------------------------------------
// Epilogue: optional fp32 bias, convert, store.
// -----------------------------------------------------------------------------
//
// D = convert(accum + C). The bias flavor walks the tile one epilogue tile at a
// time so only a single MMA-atom-sized C fragment is live next to the
// accumulator: materializing the whole bias tile plus its reordered copy costs
// three accumulator-sized fp32 fragments, which overflows the 512-register
// budget on the large (M320/M256) buckets and spills.
template <
    bool AddBias,
    class AccTensor,
    class CTensor,
    class DTensor,
    class GDTensor,
    class TiledMMA>
CUTE_DEVICE void moe_greedy_epilogue_bias(
    AccTensor& accum,
    CTensor const& C,
    DTensor& D,
    GDTensor const& gD,
    TiledMMA const& mma,
    int local_id) {
  using ElementC = cute::remove_const_t<typename CTensor::element_type>;
  using ElementD = cute::remove_const_t<typename DTensor::element_type>;
  using MMATile = decltype(take<0, 2>(typename TiledMMA::AtomShape_MNK{}));

  static constexpr int CopyBitsC = sizeof_bits_v<ElementC>;
  static constexpr int CopyBitsD = sizeof_bits_v<ElementD>;
  // One cache line wide, clipped to the MMA atom so epilogue tiles align with
  // whole accumulator atoms.
  static constexpr int EpiR = cute::gcd(8, get<0>(MMATile{}));
  static constexpr int EpiC =
      cute::gcd(512 / cute::min(CopyBitsC, CopyBitsD), get<1>(MMATile{}));
  using EpilogueTile = Shape<Int<EpiR>, Int<EpiC>>;

  using CopyOpC = XE_LOAD_2D<
      CopyBitsC,
      cute::gcd(8, EpiR),
      cute::gcd(512 / CopyBitsC, EpiC)>;
  using CopyOpD = XE_STORE_2D<
      CopyBitsD,
      cute::gcd(8, EpiR),
      cute::gcd(512 / CopyBitsD, EpiC)>;

  auto thr_mma = mma.get_slice(local_id);
  auto tCDgCD = thr_mma.partition_C(gD);  // (mma_v,mma_m,mma_n) -> coord

  // Retile the accumulator and the subgroup's coordinates into epilogue tiles.
  auto mma_per_epi = shape_div(EpilogueTile{}, MMATile{});
  auto tiled_acc_layout = group<0, 3>(prepend(
      flat_divide(remove<0>(accum.layout()), mma_per_epi),
      get<0>(accum.layout())));
  auto tiled_acc =
      make_tensor(accum.data(), tiled_acc_layout);  // ((v,m,n),epi_m,epi_n)
  auto sg_v_coord = prepend(
      flat_divide(remove<0>(tCDgCD.layout()), mma_per_epi),
      get<0>(tCDgCD.layout()));

  auto copy_c = make_block_2d_copy(CopyOpC{}, C);
  auto copy_d = make_block_2d_copy(CopyOpD{}, D);
  const int wi_idx = local_id % intel::sg_size;
  auto thr_copy_c = copy_c.get_slice(wi_idx);
  auto thr_copy_d = copy_d.get_slice(wi_idx);

  auto gCD_epi_layout = append(
      append(make_identity_layout(EpilogueTile{}), get<3>(sg_v_coord)),
      get<4>(sg_v_coord));
  auto gCD_epi =
      make_tensor(tCDgCD.data(), gCD_epi_layout);  // (m,n,epi_m,epi_n)

  auto tCgC = thr_copy_c.partition_S(gCD_epi);
  auto tDgD = thr_copy_d.partition_D(gCD_epi);
  auto tCrC = thr_copy_c.partition_sg_fragment_D(gCD_epi(_, _, 0, 0));
  auto tDrD = thr_copy_d.partition_sg_fragment_S(gCD_epi(_, _, 0, 0));

  using AccTVLayout = decltype(thr_mma.partition_sg_fragment_C(gD).tv_layout());
  auto cd_compute_tv =
      make_layout(get<0>(AccTVLayout{}), sg_v_coord(_, _, _, _0{}, _0{}));

  auto tCrC_compute_wi = make_fragment_like<ElementC>(tiled_acc(_, _0{}, _0{}));
  auto tCrC_compute = make_subgroup_tensor(tCrC_compute_wi, cd_compute_tv);

  constexpr auto EpiTilesM = size<2>(gCD_epi);
  constexpr auto EpiTilesN = size<3>(gCD_epi);

  CUTE_UNROLL
  for (int epi_m = 0; epi_m < EpiTilesM; ++epi_m) {
    CUTE_UNROLL
    for (int epi_n = 0; epi_n < EpiTilesN; ++epi_n) {
      auto acc_epi_wi = make_tensor(
          tiled_acc(_, epi_m, epi_n).data(), tiled_acc(_, _0{}, _0{}).layout());
      if constexpr (AddBias) {
        copy(copy_c, tCgC(_, _, _, epi_m, epi_n), tCrC);
        reorder(tCrC, tCrC_compute);
        CUTE_UNROLL
        for (int i = 0; i < cute::size(acc_epi_wi.layout()); ++i) {
          acc_epi_wi(i) += tCrC_compute_wi(i);
        }
      }

      auto acc_epi = make_subgroup_tensor(acc_epi_wi, cd_compute_tv);
      reorder(acc_epi, tDrD);
      copy(copy_d, tDrD, tDgD(_, _, _, epi_m, epi_n));
    }
  }
}

// Store a 16-bit D a whole 64 B cache line a row (the layout before the ring
// store). The default atom is one MMA atom wide: 16 columns, half a line a
// row. A whole line a row past every cache reaches DRAM as plain full-line
// writes: HY4 tp8 w2 mxfp8 (N=6144, K=256, 805 MB of D) wrote at 818 GB/s
// against 671, 1620 -> 1428 us at 65536 rows. So the caller streams
// (stream_d, UC) only an output past the LLC; a smaller one keeps `Policy`
// and stays cached for the next kernel to read.
template <
    XeStoreCachePolicy Policy,
    class AccTensor,
    class DTensor,
    class GDTensor,
    class TiledMMA>
CUTE_DEVICE void moe_greedy_epilogue_wide(
    AccTensor& accum,
    DTensor& D,
    GDTensor const& gD,
    TiledMMA const& mma,
    int local_id,
    bool stream_d) {
  auto cached_copy_d =
      get_block_2d_copy_D<XE_STORE_2D<16, 8, 32, Policy>>(mma, D);
  auto stream_copy_d = get_block_2d_copy_D<
      XE_STORE_2D<16, 8, 32, XeStoreCachePolicy::kUC_UC_UC>>(mma, D);
  auto thr_copy_d = cached_copy_d.get_slice(local_id);
  auto tWrD = thr_copy_d.partition_sg_fragment_S(gD);
  reorder(accum, tWrD);
  if (stream_d) {
    copy(
        stream_copy_d, tWrD, stream_copy_d.get_slice(local_id).partition_D(gD));
  } else {
    copy(cached_copy_d, tWrD, thr_copy_d.partition_D(gD));
  }
}

template <
    class StoreCache,
    bool MaybeBias,
    bool Chunked = false,
    bool HasAccScale = false,
    class AccTensor,
    class CTensor,
    class DTensor,
    class GDTensor,
    class TiledMMA>
CUTE_DEVICE void moe_greedy_epilogue(
    AccTensor& accum,
    CTensor const& C,
    DTensor& D,
    GDTensor const& gD,
    TiledMMA const& mma,
    int local_id,
    bool has_bias,
    float acc_scale = 1.0f) {
  using ElementD = cute::remove_const_t<typename DTensor::element_type>;
  constexpr bool UseStoreRing =
      !MaybeBias && is_xe_store_cache_v<StoreCache> &&
      sizeof_bits_v<ElementD> == 16 &&
      cute::is_same_v<typename AccTensor::element_type, float>;
  if constexpr (HasAccScale && !UseStoreRing) {
    CUTE_UNROLL
    for (int i = 0; i < cute::size(accum.layout()); ++i)
      accum(i) *= acc_scale;
  }
  if constexpr (MaybeBias) {
    if (has_bias) {
      moe_greedy_epilogue_bias<true>(accum, C, D, gD, mma, local_id);
      return;
    }
    if constexpr (Chunked) {
      moe_greedy_epilogue_bias<false>(accum, C, D, gD, mma, local_id);
      return;
    }
  }
  auto tiled_copy_d = get_block_2d_copy_D<StoreCache>(mma, D);
  auto thr_copy_d = tiled_copy_d.get_slice(local_id);
  auto dst_proto = thr_copy_d.partition_sg_fragment_S(gD);
  auto tCgD = thr_copy_d.partition_D(gD);
  if constexpr (
      UseStoreRing &&
      detail::moe_same_order<AccTensor, decltype(dst_proto)>()) {
    moe_store_acc_ring<kMoeStoreRingSlots, HasAccScale>(
        tiled_copy_d, accum, dst_proto, tCgD, acc_scale);
  } else {
    if constexpr (HasAccScale && UseStoreRing) {
      CUTE_UNROLL
      for (int i = 0; i < cute::size(accum.layout()); ++i)
        accum(i) *= acc_scale;
    }
    reorder(accum, dst_proto);
    copy(tiled_copy_d, dst_proto, tCgD);
  }
}

// -----------------------------------------------------------------------------
// Greedy tile GEMM.
// -----------------------------------------------------------------------------
//
// A/B/C/D are advanced to the tile's expert and row origin. `Direct` selects
// the aligned scale pipeline, otherwise the alignment-safe one; `RotateK`
// starts the K loop at `k_start`.
//
//   SA/SB are: MX -> (M, scale_k) / (N, scale_k) tensors
//              FP8 -> raw fp32 pointers
//              plain -> unused
template <
    class Cfg,
    bool Direct,
    bool MaybeBias,
    bool Barrier,
    class ScaleCopyA,
    class ScaleCopyB,
    bool RotateK = false,
    int PrefetchDist = 0,
    bool StoreWB_UC = false,
    bool DeferTile = false,
    bool WideStore = false,  // wide D store for 4-bit B too (MXFP4 w2)
    class ATensor,
    class BTensor,
    class SATensor,
    class SBTensor,
    class CTensor,
    class DTensor,
    class TiledMMA,
    class DeferState = MoeNoDefer>
CUTE_DEVICE void moe_greedy_gemm(
    ATensor const& A,
    BTensor const& B,
    SATensor const& SA,
    SBTensor const& SB,
    CTensor const& C,
    DTensor& D,
    int wg_n,
    TiledMMA const& mma,
    bool has_bias,
    int k_start,
    DeferState& defer,
    bool stream_d = false) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = int(item.get_local_linear_id());

  auto wg_tile = mma.tile_mnk();

  Tensor cA = make_identity_tensor(A.shape());  // (M,K)
  Tensor cB = make_identity_tensor(B.shape());  // (N,K)
  Tensor cD = make_identity_tensor(D.shape());  // (M,N)

  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(_0{}, _));
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
  Tensor gD =
      local_tile(cD, wg_tile, make_coord(_0{}, wg_n, 0), Step<_1, _1, X>{});

  auto thr_mma = mma.get_slice(local_id);

  using StoreCache = cute::conditional_t<
      StoreWB_UC,
      cute::C<cute::XeStoreCachePolicy::kWB_UC_UC>,
      void>;

  auto tiled_copy_a = get_block_2d_copy_A<void>(mma, A);
  auto tiled_copy_b = get_block_2d_copy_B<void>(mma, B);

  auto thr_copy_a = tiled_copy_a.get_slice(local_id);
  auto thr_copy_b = tiled_copy_b.get_slice(local_id);

  using Geometry = detail::MoESubgroupShape<TiledMMA, decltype(wg_tile)>;
  constexpr bool kPrepackedB = Cfg::PrepackB;
  constexpr bool kConvertB = sizeof_bits_v<typename Cfg::ElementB> <
                             sizeof_bits_v<typename Cfg::ElementMma>;
  static_assert(
      !kPrepackedB || kConvertB ||
          std::is_same_v<typename Cfg::ElementB, typename Cfg::ElementMma>,
      "prepacked B needs weights the MMA consumes without conversion");
  static_assert(
      !kConvertB || (kPrepackedB && Cfg::PrepackAtomGroup == 1 &&
                     Cfg::ScaleKind == MoEScaleKind::MXBlock),
      "a converted B is read prepacked, in single-atom groups, on the "
      "block-scaled pipeline");
  using PrepackedB = PrepackedBLoaderFor<
      Cfg,
      Geometry::SG_N,
      Geometry::BLK_K,
      Geometry::SG_NUMS_M,
      Geometry::BLK_M,
      Geometry::BLK_N,
      Geometry::SG_NUMS_M * Geometry::SG_NUMS_N>;

  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB =
      PrepackedB::make_fragment(thr_mma.partition_sg_fragment_B(gB(_, _, 0)));
  constexpr bool kSharedAcc = !std::is_same_v<DeferState, MoeNoDefer>;
  constexpr bool kDefer = kSharedAcc && DeferTile;
  constexpr bool kHasDeferScale =
      kConvertB || Cfg::ScaleKind == MoEScaleKind::Fp8Tensor;
  auto make_acc = [&]() {
    if constexpr (kSharedAcc)
      return defer.accumulator_for(thr_mma, gD);
    else
      return thr_mma.partition_sg_fragment_C(gD);
  };
  auto tCrD = make_acc();
  constexpr bool kFp8BlockRescale =
      Cfg::ScaleKind == MoEScaleKind::Fp8Block &&
      int(decltype(tile_size<0>(TiledMMA{}))::value) >= 192;

  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));

  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB = thr_copy_b.partition_S(gB);

  auto prefetch_a = make_block_2d_prefetch(tiled_copy_a);
  auto prefetch_b = make_block_2d_prefetch(tiled_copy_b);

  auto thr_prefetch_A = prefetch_a.get_slice(local_id);
  auto thr_prefetch_B = prefetch_b.get_slice(local_id);

  auto pAgA = thr_prefetch_A.partition_S(gA);
  auto pBgB = thr_prefetch_B.partition_S(gB);

  const int sg_id = int(cutlass::get_sub_group_id());
  PrepackedB prepacked_b(
      raw_pointer_cast(B.data()),
      int(shape<0>(B)),
      int(shape<1>(B)),
      wg_n * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * Geometry::SG_N,
      sg_id / Geometry::SG_NUMS_N,
      wg_n * Geometry::BLK_N,
      sg_id);

  // Flush any parked Normal256 accumulator before reusing shared_acc.
  if constexpr (kDefer) {
    moe_flush_deferred_store<
        StoreWB_UC,
        kHasDeferScale,
        typename Cfg::ElementOutput,
        typename Cfg::StrideD>(defer, int(shape<1>(D)), mma, local_id);
  }

  constexpr bool kPeelFirstKTile =
      !WideStore && !MaybeBias && Cfg::ScaleKind != MoEScaleKind::Fp8Block &&
      Cfg::ScaleKind != MoEScaleKind::None &&
      (kDefer || int(decltype(tile_size<0>(TiledMMA{}))::value) >= 192);
  if constexpr (!kPeelFirstKTile) {
    clear(tCrD);
  }

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  // The benchmark scale pipeline keeps two K-tiles in flight regardless of
  // dtype; deeper prefetch only adds cache pressure on its large uniform
  // tiles. The gather-capable pipeline stays at the per-dtype stage count, or
  // at PrepackStages when B is prepacked and the dtype sets it. A positive
  // PrefetchDist raises either to at least that many K tiles (see
  // launch_decode_tile); a negative one sets the distance to exactly
  // -PrefetchDist (see GreedyFamily::DecodePersistPrefetch).
  constexpr int default_prefetch_dist =
      Direct ? 2
             : (kPrepackedB && Cfg::PrepackStages ? Cfg::PrepackStages
                                                  : Cfg::Stages);
  constexpr int prefetch_dist = PrefetchDist < 0 ? -PrefetchDist
                                : PrefetchDist > default_prefetch_dist
                                    ? PrefetchDist
                                    : default_prefetch_dist;
  const int k_tile_count = ceil_div(int(shape<1>(A)), int(get<2>(wg_tile)));
  int prefetch_k = 0;
  // Loop step to K tile; k_start < k_tile_count.
  auto k_at = [&](int step) {
    if constexpr (RotateK) {
      const int tile = step + k_start;
      return tile >= k_tile_count ? tile - k_tile_count : tile;
    } else {
      return step;
    }
  };

  float epilogue_scale = 1.0f;
  if constexpr (Cfg::ScaleKind == MoEScaleKind::MXBlock) {
    namespace coll = cutlass::gemm::collective;
    using ElementScaleA = typename Cfg::ElementScaleA;
    using ElementScaleB = typename Cfg::ElementScaleB;
    constexpr int GroupK = Cfg::ScaleBlock;
    constexpr int MMA_K = Geometry::MMA_K;
    constexpr int SG_M = Geometry::SG_M;
    constexpr int SG_N = Geometry::SG_N;
    constexpr int SG_K = Geometry::SG_K;
    constexpr int k_reload_factor = cute::max(GroupK / Geometry::BLK_K, 1);

    using GemmIterM = Int<decltype(size<1>(tCrA.shape()))::value>;
    using GemmIterN = Int<decltype(size<1>(tCrB.shape()))::value>;
    using GemmIterK = Int<decltype(size<2>(tCrB.shape()))::value>;

    // A-scale row/B-scale column of this subgroup. The row origin is 0 because
    // the caller already advanced the scale pointer to the tile's first row.
    const int m_coord = (sg_id / Geometry::SG_NUMS_N) * SG_M;
    const int n_coord =
        wg_n * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * SG_N;
    const int l_coord = 0;

    auto [tiled_copy_scaleA, copy_iter_scaleA, fragment_scaleA] =
        coll::make_scaled_copy<ScaleCopyA, ElementScaleA, SG_M, SG_K, GroupK>(
            SA, m_coord, l_coord, k_tile_count);
    auto [tiled_copy_scaleB, copy_iter_scaleB, fragment_scaleB] =
        coll::make_scaled_copy<ScaleCopyB, ElementScaleB, SG_N, SG_K, GroupK>(
            SB, n_coord, l_coord, k_tile_count);
    auto
        [scale_m_offsets, scale_n_offsets, scale_ak_offsets, scale_bk_offsets] =
            coll::make_scaled_offsets<
                GemmIterM::value,
                GemmIterN::value,
                GemmIterK::value,
                MMA_K,
                GroupK,
                typename decltype(tiled_copy_scaleA)::BlockShape,
                typename decltype(tiled_copy_scaleB)::BlockShape>();
    auto [tiled_prefetch_scaleA, prefetch_iter_scaleA] = coll::
        make_scaled_prefetch<decltype(tiled_copy_scaleA), SG_M, SG_K, GroupK>(
            tiled_copy_scaleA, m_coord, l_coord, k_tile_count);
    auto [tiled_prefetch_scaleB, prefetch_iter_scaleB] = coll::
        make_scaled_prefetch<decltype(tiled_copy_scaleB), SG_N, SG_K, GroupK>(
            tiled_copy_scaleB, n_coord, l_coord, k_tile_count);

    using scaleA_vec_t = cute::intel::
        vector_t<ElementScaleA, decltype(size(fragment_scaleA))::value>;
    using scaleB_vec_t = cute::intel::
        vector_t<ElementScaleB, decltype(size(fragment_scaleB))::value>;

    CUTE_UNROLL
    for (; prefetch_k < prefetch_dist; prefetch_k++) {
      const int kp = k_at(prefetch_k);
      prefetch(prefetch_a, pAgA(_, _, _, kp));
      if constexpr (kPrepackedB)
        prepacked_b.prefetch(kp);
      else
        prefetch(prefetch_b, pBgB(_, _, _, kp));
      prefetch(
          tiled_prefetch_scaleA,
          prefetch_iter_scaleA(_, _, _, kp / k_reload_factor));
      prefetch(
          tiled_prefetch_scaleB,
          prefetch_iter_scaleB(_, _, _, kp / k_reload_factor));
    }

#define VXK_MOE_MX_K_STEP(K_STEP, GEMM_MMA)                                    \
  do {                                                                         \
    if constexpr (Barrier) barrier_arrive(barrier_scope);                      \
    const int k_tile = k_at(K_STEP);                                           \
    copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);                           \
    if constexpr (kPrepackedB && kConvertB)                                    \
      prepacked_b.load(k_tile, tBrB);                                          \
    else if constexpr (kPrepackedB)                                            \
      prepacked_b.load(k_tile, tCrB);                                          \
    else                                                                       \
      copy(tiled_copy_b, tBgB(_, _, _, k_tile), tBrB);                         \
    copy(                                                                      \
        tiled_copy_scaleA,                                                     \
        copy_iter_scaleA(_, _, _, k_tile / k_reload_factor),                   \
        fragment_scaleA);                                                      \
    copy(                                                                      \
        tiled_copy_scaleB,                                                     \
        copy_iter_scaleB(_, _, _, k_tile / k_reload_factor),                   \
        fragment_scaleB);                                                      \
    if (prefetch_k < k_tile_count) {                                           \
      const int kp = k_at(prefetch_k);                                         \
      prefetch(prefetch_a, pAgA(_, _, _, kp));                                 \
      if constexpr (kPrepackedB)                                               \
        prepacked_b.prefetch(kp);                                              \
      else                                                                     \
        prefetch(prefetch_b, pBgB(_, _, _, kp));                               \
      prefetch(                                                                \
          tiled_prefetch_scaleA,                                               \
          prefetch_iter_scaleA(_, _, _, kp / k_reload_factor));                \
      prefetch(                                                                \
          tiled_prefetch_scaleB,                                               \
          prefetch_iter_scaleB(_, _, _, kp / k_reload_factor));                \
    }                                                                          \
    if constexpr (detail::moe_needs_reorder_v<decltype(tArA), decltype(tCrA)>) \
      reorder(tArA, tCrA);                                                     \
    if constexpr (kConvertB)                                                   \
      dequantize_b<PrepackedB::kNBlocks, PrepackedB::kAtomsPerTile>(           \
          tBrB, tCrB);                                                         \
    else if constexpr (!kPrepackedB)                                           \
      reorder(tBrB, tCrB);                                                     \
    auto a_op = detail::moe_mma_operand(tArA, tCrA);                           \
    Tensor scaleA = make_tensor(                                               \
        recast<scaleA_vec_t>(fragment_scaleA).data(),                          \
        make_layout(Shape<_1, GemmIterM, _1>{}, Stride<_1, _0, _0>{}));        \
    Tensor scaleB = make_tensor(                                               \
        recast<scaleB_vec_t>(fragment_scaleB).data(),                          \
        make_layout(Shape<_1, GemmIterN, _1>{}, Stride<_1, _0, _0>{}));        \
    cute::gemm(                                                                \
        GEMM_MMA,                                                              \
        make_zip_tensor(a_op, scaleA, scale_m_offsets, scale_ak_offsets),      \
        make_zip_tensor(tCrB, scaleB, scale_n_offsets, scale_bk_offsets),      \
        tCrD);                                                                 \
    if constexpr (Barrier) barrier_wait(barrier_scope);                        \
  } while (false)

    if constexpr (kPeelFirstKTile) {
      if (k_tile_count > 0) {
        VXK_MOE_MX_K_STEP(0, mma.without_acc());
        ++prefetch_k;
        for (int k_step = 1; k_step < k_tile_count; k_step++, prefetch_k++)
          VXK_MOE_MX_K_STEP(k_step, mma);
      } else {
        clear(tCrD);
      }
    } else {
      for (int k_step = 0; k_step < k_tile_count; k_step++, prefetch_k++)
        VXK_MOE_MX_K_STEP(k_step, mma);
    }
#undef VXK_MOE_MX_K_STEP
    if constexpr (kConvertB) {
      using Dequantize =
          Xe_Dequantize_B<typename Cfg::ElementB, typename Cfg::ElementMma>;
      if constexpr (kDefer) {
        defer.park(
            raw_pointer_cast(D.data()),
            int(shape<0>(D)),
            wg_n,
            Dequantize::AccumulatorScale);
        return;
      }
      epilogue_scale = Dequantize::AccumulatorScale;
    } else if constexpr (kDefer) {
      defer.park(raw_pointer_cast(D.data()), int(shape<0>(D)), wg_n, 1.0f);
      return;
    }
  } else if constexpr (Cfg::ScaleKind == MoEScaleKind::Fp8Block) {
    // The fp32 block scales are constant across k_tiles_per_group consecutive
    // K tiles (one GROUP_K group), and differ between groups. Tiles of 192
    // rows and up (kFp8BlockRescale) let the DPAS accumulate straight into
    // `tCrD`, in units of the current group's combined scale: entering the
    // next group multiplies each row by old / new, and the last group's scale
    // is applied once after the loop. That is one multiply per accumulator
    // register a group and no second accumulator, which is what lets block
    // FP8 run the wide tiles the other 8-bit dtypes do. The multiplies go into
    // the group's first K tile, each 8-row accumulator block right before its
    // first DPAS, so they overlap the other blocks' DPAS: applied as one pass
    // between groups they serialize against it (256x512 tiles: +15% on
    // Qwen3-30B-A3B w13). A unit is floored against the largest scale so far,
    // so no switch can overflow (see unit_of). Shorter tiles -- the Tiny
    // buckets and the decode tiles -- keep accumulating each group into
    // `scaler` and promoting it into `tCrD` at the boundary: their K loop is
    // latency bound, and the per-group divide and floor would sit on its
    // critical path (Llama-4-Scout tp8 and DeepSeek-V3.2 tp8ep8 w13 decode,
    // K 8192 / 7168: up to +24%).
    constexpr int GROUP_K = Cfg::ScaleBlock;
    constexpr int SG_K = Geometry::SG_K;
    static_assert(!RotateK, "the block-FP8 pipeline walks K from tile 0");
    static_assert(
        GROUP_K % SG_K == 0,
        "block-FP8 scale folding needs GROUP_K to be a whole number of K "
        "tiles");
    constexpr int k_tiles_per_group = cute::max(GROUP_K / SG_K, 1);
    constexpr int SubgroupSize = 16;
    constexpr int acc_m0 = decltype(cute::size<0>(tCrD.layout()))::value;
    constexpr int acc_m1 = decltype(cute::size<1>(tCrD.layout()))::value;
    constexpr int sg_m_rows = acc_m0 * acc_m1;

    const int m_coord = (sg_id / Geometry::SG_NUMS_N) * Geometry::SG_M;
    const int n_coord =
        wg_n * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * Geometry::SG_N;

    const int scale_M = int(shape<0>(A));
    const int scale_N = int(shape<0>(B));
    const int scale_K_groups = ceil_div(int(shape<1>(A)), GROUP_K);
    // Clamp the scale coordinates once instead of predicating every fetch: a
    // tile that runs past M or N has its accumulator dropped by the store, and
    // its A rows load as zero, so a clamped finite scale is as good as zero --
    // without the branch.
    const int scale_rows =
        cute::min(sg_m_rows, cute::max(1, scale_M - m_coord));
    const int scale_m_base =
        cute::max(0, cute::min(m_coord, scale_M - 1)) * scale_K_groups;
    const int scale_n_base =
        cute::max(
            0, cute::min(n_coord / GROUP_K, ceil_div(scale_N, GROUP_K) - 1)) *
        scale_K_groups;

    // lane l of a scale vector holds the combined scale of accumulator row
    // v * SubgroupSize + l. ptr_SA is row-major [M][K/GROUP_K], so giving each
    // lane its own row turns 16 scalar sends into one gather and shrinks the
    // live scale state from sg_m_rows GRF to ceil(sg_m_rows / 16).
    constexpr int kScaleVecs = ceil_div(sg_m_rows, SubgroupSize);
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    const int scale_lane = int(cutlass::get_sub_group_local_id());
    auto fetch_scales = [&](int k_group, float (&out)[kScaleVecs]) {
      const float scaleB = float(SB[scale_n_base + k_group]);
      const int base = scale_m_base + k_group;
      CUTE_UNROLL
      for (int v = 0; v < kScaleVecs; ++v) {
        const int row = v * SubgroupSize + scale_lane;
        // Rows past the tile's valid extent re-read the last valid row, which
        // is what the scalar walk did by not advancing its offset.
        const int r = row < scale_rows ? row : scale_rows - 1;
        out[v] = float(SA[base + r * scale_K_groups]) * scaleB;
      }
    };
    if constexpr (kFp8BlockRescale) {
      // Multiply each accumulator row by lane `row % 16` of factor[row / 16]:
      // a broadcast register-region operand, not a memory message.
      auto scale_rows_by = [&](float const(&factor)[kScaleVecs]) {
        CUTE_UNROLL
        for (int v = 0; v < kScaleVecs; ++v) {
          CUTE_UNROLL
          for (int lane = 0; lane < SubgroupSize; ++lane) {
            const int row = v * SubgroupSize + lane;
            if (row >= sg_m_rows) {
              continue;
            }
            const float f = sycl::select_from_group(sg, factor[v], lane);
            const int i0 = row % acc_m0;
            const int i1 = row / acc_m0;
            CUTE_UNROLL
            for (int i2 = 0; i2 < cute::size<2>(tCrD.layout()); ++i2) {
              tCrD[make_coord(i0, i1, i2)] *= f;
            }
          }
        }
      };

      // The group's first K tile: rescale each accumulator block by its rows'
      // factor, then run its DPAS.
      constexpr int kIterM = decltype(cute::size<1>(tCrD.layout()))::value;
      constexpr int kIterN = decltype(cute::size<2>(tCrD.layout()))::value;
      constexpr int kIterK = decltype(cute::size<2>(tCrA.layout()))::value;
      auto gemm_rescaled = [&](auto const& a_op,
                               float const(&factor)[kScaleVecs]) {
        CUTE_UNROLL
        for (int k = 0; k < kIterK; ++k) {
          CUTE_UNROLL
          for (int m = 0; m < kIterM; ++m) {
            float f[acc_m0];
            if (k == 0) {
              CUTE_UNROLL
              for (int i0 = 0; i0 < acc_m0; ++i0) {
                const int row = m * acc_m0 + i0;
                f[i0] = sycl::select_from_group(
                    sg, factor[row / SubgroupSize], row % SubgroupSize);
              }
            }
            CUTE_UNROLL
            for (int n = 0; n < kIterN; ++n) {
              if (k == 0) {
                CUTE_UNROLL
                for (int i0 = 0; i0 < acc_m0; ++i0)
                  tCrD(i0, m, n) *= f[i0];
              }
              cute::gemm(mma, a_op(_, m, k), tCrB(_, n, k), tCrD(_, m, n));
            }
          }
        }
      };

      float cur_scale[kScaleVecs], next_scale[kScaleVecs], ratio[kScaleVecs];
      CUTE_UNROLL
      for (int v = 0; v < kScaleVecs; ++v)
        ratio[v] = 1.0f;
      fetch_scales(0, cur_scale);
      if (scale_K_groups > 1) fetch_scales(1, next_scale);
      // The unit of a group is its scale s, floored so that no switch can
      // overflow. A group's DPAS sum is at most kGroupBound = GROUP_K * 448^2
      // in units of that group's unit u_h, so in unit u,
      // |D| <= kGroupBound * groups * max|u_h| / |u|. smax tracks max|s| over
      // the lane's rows, and a unit of at least smax * min_unit (and 2^-126)
      // keeps |D| within kMaxBound and every ratio finite -- a raw zero or
      // tiny scale did not (2^21 at unit 2^10, then a unit of 2^-100, is
      // 2^131). A zero scale (an all-zero block) takes the floor and adds
      // exactly 0. A nonzero scale below the floor, more than 2^71 under the
      // largest of the lane's rows at K 2048, is applied as the floor: off by
      // at most kGroupBound * floor, under what the fp32 sum of the larger
      // groups resolves.
      static_assert(
          std::is_same_v<typename Cfg::ElementA, cutlass::float_e4m3_t> &&
          std::is_same_v<typename Cfg::ElementB, cutlass::float_e4m3_t>);
      constexpr float kGroupBound = float(GROUP_K) * 448.0f * 448.0f;
      constexpr float kMaxBound = 0x1p100f;
      const float min_unit = kGroupBound * float(scale_K_groups) / kMaxBound;
      float smax = 0.0f;
      auto unit_of = [&](float s) {
        const float floor = cute::max(smax * min_unit, 0x1p-126f);
        return sycl::fabs(s) >= floor ? s : floor;
      };

      CUTE_UNROLL
      for (; prefetch_k < prefetch_dist; prefetch_k++) {
        prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
        if constexpr (kPrepackedB)
          prepacked_b.prefetch(prefetch_k);
        else
          prefetch(prefetch_b, pBgB(_, _, _, prefetch_k));
      }

      for (int k_group = 0, k_base = 0; k_base < k_tile_count;
           k_group++, k_base += k_tiles_per_group) {
        CUTE_UNROLL
        for (int t = 0; t < k_tiles_per_group; ++t) {
          const int k_tile = k_base + t;
          // A partial last group (K not a whole number of GROUP_K).
          if (t > 0 && k_tile >= k_tile_count) break;
          if constexpr (Barrier) barrier_arrive(barrier_scope);

          copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);
          if constexpr (kPrepackedB)
            prepacked_b.load(k_tile, tCrB);
          else
            copy(tiled_copy_b, tBgB(_, _, _, k_tile), tBrB);

          if (prefetch_k < k_tile_count) {
            prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
            if constexpr (kPrepackedB)
              prepacked_b.prefetch(prefetch_k);
            else
              prefetch(prefetch_b, pBgB(_, _, _, prefetch_k));
          }
          prefetch_k++;

          if constexpr (detail::
                            moe_needs_reorder_v<decltype(tArA), decltype(tCrA)>)
            reorder(tArA, tCrA);
          if constexpr (!kPrepackedB) reorder(tBrB, tCrB);
          auto a_op = detail::moe_mma_operand(tArA, tCrA);

          if (t == 0)
            gemm_rescaled(a_op, ratio);
          else
            cute::gemm(mma, a_op, tCrB, tCrD);

          if constexpr (Barrier) barrier_wait(barrier_scope);
        }
        // old / new for the next group's first tile; its scales were fetched
        // a group ago, and the group after it is fetched now, a group ahead.
        if (k_group + 1 < scale_K_groups) {
          CUTE_UNROLL
          for (int v = 0; v < kScaleVecs; ++v)
            smax = cute::max(
                smax,
                cute::max(sycl::fabs(cur_scale[v]), sycl::fabs(next_scale[v])));
          CUTE_UNROLL
          for (int v = 0; v < kScaleVecs; ++v) {
            // Group 0's unit is settled here, at its first switch: D holds
            // its raw sum until then.
            const float cur =
                k_group == 0 ? unit_of(cur_scale[v]) : cur_scale[v];
            const float next = unit_of(next_scale[v]);
            ratio[v] = cur / next;
            cur_scale[v] = next;
          }
          if (k_group + 2 < scale_K_groups)
            fetch_scales(k_group + 2, next_scale);
        }
      }
      scale_rows_by(cur_scale);
    } else {
      float packed_scale[kScaleVecs];
      int k_group_idx = 0;
      int k_group_fill = 0;
      Tensor scaler = make_tensor_like(tCrD);
      clear(scaler);
      fetch_scales(k_group_idx, packed_scale);

      CUTE_UNROLL
      for (; prefetch_k < prefetch_dist; prefetch_k++) {
        prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
        if constexpr (kPrepackedB)
          prepacked_b.prefetch(prefetch_k);
        else
          prefetch(prefetch_b, pBgB(_, _, _, prefetch_k));
      }

      for (int k_tile = 0; k_tile < k_tile_count; k_tile++, prefetch_k++) {
        barrier_arrive(barrier_scope);

        copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);
        if constexpr (kPrepackedB)
          prepacked_b.load(k_tile, tCrB);
        else
          copy(tiled_copy_b, tBgB(_, _, _, k_tile), tBrB);

        if (prefetch_k < k_tile_count) {
          prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
          if constexpr (kPrepackedB)
            prepacked_b.prefetch(prefetch_k);
          else
            prefetch(prefetch_b, pBgB(_, _, _, prefetch_k));
        }

        if constexpr (detail::
                          moe_needs_reorder_v<decltype(tArA), decltype(tCrA)>)
          reorder(tArA, tCrA);
        if constexpr (!kPrepackedB) reorder(tBrB, tCrB);
        auto a_op = detail::moe_mma_operand(tArA, tCrA);

        cute::gemm(mma, a_op, tCrB, scaler);

        // One increment and one compare per K tile; no division, no scale
        // addressing, nothing else on the DPAS critical path.
        if (++k_group_fill == k_tiles_per_group || k_tile + 1 == k_tile_count) {
          CUTE_UNROLL
          for (int v = 0; v < kScaleVecs; ++v) {
            CUTE_UNROLL
            for (int lane = 0; lane < SubgroupSize; ++lane) {
              const int row = v * SubgroupSize + lane;
              if (row >= sg_m_rows) {
                continue;
              }
              // Broadcast this row's scale out of the packed vector: a
              // register-region read, not a memory message.
              const float row_scale =
                  sycl::select_from_group(sg, packed_scale[v], lane);
              const int i0 = row % acc_m0;
              const int i1 = row / acc_m0;
              CUTE_UNROLL
              for (int i2 = 0; i2 < cute::size<2>(tCrD.layout()); ++i2) {
                tCrD[make_coord(i0, i1, i2)] +=
                    scaler[make_coord(i0, i1, i2)] * row_scale;
              }
            }
          }

          clear(scaler);
          k_group_fill = 0;
          // Issue the next group's scale loads now: they are not read until
          // the next promotion, k_tiles_per_group DPAS tiles away, which
          // keeps their latency off the critical path.
          if (++k_group_idx < scale_K_groups) {
            fetch_scales(k_group_idx, packed_scale);
          }
        }

        barrier_wait(barrier_scope);
      }
    }
  } else {
    CUTE_UNROLL
    for (; prefetch_k < prefetch_dist; prefetch_k++) {
      const int kp = k_at(prefetch_k);
      prefetch(prefetch_a, pAgA(_, _, _, kp));
      if constexpr (kPrepackedB)
        prepacked_b.prefetch(kp);
      else
        prefetch(prefetch_b, pBgB(_, _, _, kp));
    }

#define VXK_MOE_PLAIN_K_STEP(K_STEP, GEMM_MMA)                                 \
  do {                                                                         \
    barrier_arrive(barrier_scope);                                             \
    const int k_tile = k_at(K_STEP);                                           \
    copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);                           \
    if constexpr (kPrepackedB)                                                 \
      prepacked_b.load(k_tile, tCrB);                                          \
    else                                                                       \
      copy(tiled_copy_b, tBgB(_, _, _, k_tile), tBrB);                         \
    if (prefetch_k < k_tile_count) {                                           \
      const int kp = k_at(prefetch_k);                                         \
      prefetch(prefetch_a, pAgA(_, _, _, kp));                                 \
      if constexpr (kPrepackedB)                                               \
        prepacked_b.prefetch(kp);                                              \
      else                                                                     \
        prefetch(prefetch_b, pBgB(_, _, _, kp));                               \
    }                                                                          \
    if constexpr (detail::moe_needs_reorder_v<decltype(tArA), decltype(tCrA)>) \
      reorder(tArA, tCrA);                                                     \
    if constexpr (!kPrepackedB) reorder(tBrB, tCrB);                           \
    auto a_op = detail::moe_mma_operand(tArA, tCrA);                           \
    cute::gemm(GEMM_MMA, a_op, tCrB, tCrD);                                    \
    barrier_wait(barrier_scope);                                               \
  } while (false)

    if constexpr (kPeelFirstKTile) {
      if (k_tile_count > 0) {
        VXK_MOE_PLAIN_K_STEP(0, mma.without_acc());
        ++prefetch_k;
        for (int k_step = 1; k_step < k_tile_count; k_step++, prefetch_k++)
          VXK_MOE_PLAIN_K_STEP(k_step, mma);
      } else {
        clear(tCrD);
      }
    } else {
      for (int k_step = 0; k_step < k_tile_count; k_step++, prefetch_k++)
        VXK_MOE_PLAIN_K_STEP(k_step, mma);
    }
#undef VXK_MOE_PLAIN_K_STEP

    if constexpr (Cfg::ScaleKind == MoEScaleKind::Fp8Tensor) {
      const float scaleAB = float(SA[0]) * float(SB[0]);
      if constexpr (kDefer) {
        defer.park(raw_pointer_cast(D.data()), int(shape<0>(D)), wg_n, scaleAB);
        return;
      }
      epilogue_scale = scaleAB;
    } else if constexpr (kDefer) {
      defer.park(raw_pointer_cast(D.data()), int(shape<0>(D)), wg_n, 1.0f);
      return;
    }
  }

  constexpr bool ChunkedStore = !Direct && MaybeBias &&
                                Cfg::ScaleKind != MoEScaleKind::MXBlock &&
                                !kFp8BlockRescale;
  constexpr bool HasEpilogueScale =
      kConvertB || Cfg::ScaleKind == MoEScaleKind::Fp8Tensor;
  // Large row tiles store a whole cache line a row (moe_greedy_epilogue_wide):
  // an 8-bit DPAS B (W4A8's converted one included), and the MXFP4 w2 prefill
  // kernel. The ring store had dropped it, which regressed write-bound
  // prefills (e.g. w2 fp8block / mxfp4 K=320).
  constexpr int WideMinTileM = 192;
  using SgLayout = typename TiledMMA::ThrLayoutVMNK;  // (V, M, N, K)
  constexpr int TileM = int(decltype(tile_size<0>(TiledMMA{}))::value);
  constexpr int SgN =
      int(decltype(tile_size<1>(TiledMMA{}))::value) / int(size<2>(SgLayout{}));
  constexpr int SgM = TileM / int(size<1>(SgLayout{}));
  // FP8Tensor is excluded: its tiles are tuned around the ring store, which
  // measured faster (w2 fp8 prefill geomean 0.83x).
  constexpr bool WideD =
      !ChunkedStore && Cfg::ScaleKind != MoEScaleKind::Fp8Tensor &&
      (sizeof_bits_v<typename Cfg::ElementMma> == 8 || WideStore) &&
      sizeof_bits_v<cute::remove_const_t<typename DTensor::element_type>> ==
          16 &&
      TileM >= WideMinTileM && SgN % 32 == 0 && SgM % 8 == 0;
  if constexpr (WideD) {
    if (!(MaybeBias && has_bias)) {
      if constexpr (HasEpilogueScale) {
        CUTE_UNROLL
        for (int i = 0; i < cute::size(tCrD.layout()); ++i)
          tCrD(i) *= epilogue_scale;
      }
      constexpr XeStoreCachePolicy Policy = [] {
        if constexpr (is_xe_store_cache_v<StoreCache>)
          return StoreCache::value;
        else
          return XeStoreCachePolicy::kDefault;
      }();
      moe_greedy_epilogue_wide<Policy>(tCrD, D, gD, mma, local_id, stream_d);
      return;
    }
  }
  moe_greedy_epilogue<StoreCache, MaybeBias, ChunkedStore, HasEpilogueScale>(
      tCrD, C, D, gD, mma, local_id, has_bias, epilogue_scale);
}

template <
    class Cfg,
    bool Direct,
    bool MaybeBias,
    bool Barrier,
    class ScaleCopyA,
    class ScaleCopyB,
    bool RotateK = false,
    int PrefetchDist = 0,
    bool StoreWB_UC = false,
    class ATensor,
    class BTensor,
    class SATensor,
    class SBTensor,
    class CTensor,
    class DTensor,
    class TiledMMA>
CUTE_DEVICE void moe_greedy_gemm(
    ATensor const& A,
    BTensor const& B,
    SATensor const& SA,
    SBTensor const& SB,
    CTensor const& C,
    DTensor& D,
    int wg_n,
    TiledMMA const& mma,
    bool has_bias,
    int k_start = 0) {
  MoeNoDefer no_defer{};
  moe_greedy_gemm<
      Cfg,
      Direct,
      MaybeBias,
      Barrier,
      ScaleCopyA,
      ScaleCopyB,
      RotateK,
      PrefetchDist,
      StoreWB_UC,
      false>(A, B, SA, SB, C, D, wg_n, mma, has_bias, k_start, no_defer);
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
