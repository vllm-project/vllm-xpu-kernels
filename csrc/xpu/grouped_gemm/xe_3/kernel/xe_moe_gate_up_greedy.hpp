// SPDX-License-Identifier: Apache-2.0
//
// Fused gate/up (gemm1 + activation) launcher for the Xe3 MoE grouped GEMM.
// Reuses GreedyTilePolicy with the N tile HALVED so one subgroup computes
// gate+up (two inter-tile accumulators) at the plain kernel's register budget.
// The mainloop takes B1 = gate (N in [0,inter)) and B2 = up (N in [inter,2N)).
#pragma once

#include <cstdint>
#include <type_traits>
#include <c10/util/Exception.h>
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>

#include "../runner/greedy_dispatch.hpp"
#include "../runner/moe_types.hpp"
#include "../mainloop/xe_moe_mainloop_gate_up.hpp"
#include "xe_moe_tile_policy.hpp"
#include "xe_moe_greedy_plan.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

// Map the op's activation enum onto the compile-time activation template.
template <MoEActivationKind Kind>
constexpr MoEActivationType to_activation_type() {
  if constexpr (Kind == MoEActivationKind::Silu)
    return MoEActivationType::SILU;
  else if constexpr (Kind == MoEActivationKind::Gelu)
    return MoEActivationType::GELU;
  else if constexpr (Kind == MoEActivationKind::GeluTanh)
    return MoEActivationType::GELU_TANH;
  else if constexpr (Kind == MoEActivationKind::SwigluOai)
    return MoEActivationType::SWIGLUOAI;
  else if constexpr (Kind == MoEActivationKind::Relu2NoMul)
    return MoEActivationType::RELU2_NO_MUL;
  else
    return MoEActivationType::SWIGLUSTEP;
}

// Triples whose general kernel can write MXFP4 (args.d_scale) on launches the
// half-width kernel does not take: moe_gate_up_store_mxfp4_reg.
template <GreedyDtype Dtype, MoEActivationType Act, bool HasClamp>
inline constexpr bool kGateUpQuantReg =
    Dtype == GreedyDtype::MXFP4 && Act == MoEActivationType::SILU && !HasClamp;

// Run one fused gate/up tile. Mirrors greedy_tile() but builds two B tensors
// (gate, up) and writes the activated inter-wide output.
//
// PlainPrefill (launch_gate_up_half only) runs the MX tile on the plain
// MXFP4 prefill kernel's pipeline (greedy_tile, GreedyStore::Aligned): the
// aligned scale copies (ScaleCopy void) instead of the gather-capable ones --
// the host only takes it on aligned scales -- and no per-K-tile workgroup
// barrier on the wide row tiles (Cfg::WideTileBarrierFree, TileM >= 192, not
// Tiny).
template <
    class Policy,
    MoEActivationType Act,
    bool HasClamp,
    bool PlainPrefill = false,
    bool QuantD = false,
    bool QuantSkipDead = false>
CUTLASS_DEVICE void gate_up_tile(
    GateUpArguments const& args,
    greedy::Work const& work,
    uint16_t* quant_slm = nullptr) {
  using Cfg = typename Policy::Base;
  static_assert(
      Cfg::ScaleKind == MoEScaleKind::None ||
          Cfg::ScaleKind == MoEScaleKind::MXBlock ||
          Cfg::ScaleKind == MoEScaleKind::Fp8Tensor ||
          Cfg::ScaleKind == MoEScaleKind::Fp8Block,
      "fused gate/up supports plain, MXBlock, per-tensor and block FP8 paths");
  using ElementA = typename Cfg::ElementA;
  using ElementB = typename Cfg::ElementB;
  using ElementOutput = typename Cfg::ElementOutput;
  using TiledMma = typename Policy::TiledMma;

  const int m = work.rows - work.tile.offset;
  const int inter = args.n;       // one half (inter width)
  const int gemm_n2 = 2 * inter;  // full 2*inter weight width
  const int k = args.k;
  const int64_t row = work.row_offset + work.tile.offset;
  const int64_t expert = work.expert;
  const int b_k = args.b_k;

  // Sub-byte operands (mxfp4 / w4a8 weight) are packed two per byte.
  constexpr int64_t kPackA = cute::sizeof_bits_v<ElementA> == 4 ? 2 : 1;
  constexpr int64_t kPackB = cute::sizeof_bits_v<ElementB> == 4 ? 2 : 1;
  // MXFP4 output of the general kernel (moe_gate_up_store_mxfp4_reg).
  constexpr bool kQuantReg = QuantD && !PlainPrefill && kPackA == 2;

  // A partial Tiny tile of that kernel reads A at its bucket's height, as
  // far as the surface goes: full-height A loads are cheaper than clipped
  // ones, and the rows past the expert's are computed and dropped.
  int m_a = m;
  if constexpr (kQuantReg && Policy::TinyBucket) {
    if (m < Policy::TileM)
      m_a = int(std::min<int64_t>(Policy::TileM, args.total_rows - row));
  }

  auto mA_mkl = make_tensor(
      make_gmem_ptr(static_cast<ElementA const*>(args.a) + row * k / kPackA),
      make_layout(
          make_shape(m_a, k, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideA{}, cute::make_shape(m_a, k, 1))));
  // Gate (w1) is N in [0,inter), up (w3) is N in [inter,2*inter) of one
  // 2*inter-wide weight. Dense-N (16/8-bit): up is a column offset of inter,
  // K-stride 2N. Dense-K (4-bit): up is a row offset inter*b_k, N-stride b_k.
  // (Prepacked weights use only .data()/shape; the loader addresses the image.)
  constexpr bool kBColMajor = cute::sizeof_bits_v<ElementB> == 4;
  auto make_b = [&](int64_t n_off) {
    if constexpr (kBColMajor) {
      const int64_t base = expert * int64_t(gemm_n2) * b_k + n_off * b_k;
      return make_tensor(
          make_gmem_ptr(static_cast<ElementB const*>(args.b) + base / kPackB),
          make_layout(
              make_shape(inter, b_k, 1),
              make_stride(int64_t(b_k), _1{}, int64_t(gemm_n2) * b_k)));
    } else {
      const int64_t base = expert * int64_t(gemm_n2) * b_k + n_off;
      return make_tensor(
          make_gmem_ptr(static_cast<ElementB const*>(args.b) + base / kPackB),
          make_layout(
              make_shape(inter, b_k, 1),
              make_stride(_1{}, int64_t(gemm_n2), int64_t(gemm_n2) * b_k)));
    }
  };
  auto mB1_nkl = make_b(0);
  auto mB2_nkl = make_b(inter);
  auto mD_mnl = make_tensor(
      make_gmem_ptr(static_cast<ElementOutput*>(args.d) + row * inter),
      make_layout(
          make_shape(m, inter, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideD{}, cute::make_shape(m, inter, 1))));

  auto mA = mA_mkl(_, _, 0);
  auto mB1 = mB1_nkl(_, _, 0);
  auto mB2 = mB2_nkl(_, _, 0);
  auto mD = mD_mnl(_, _, 0);

  const bool has_bias = args.bias != nullptr;
  // Bias is the expanded fp32 [total_M, 2*inter] surface, row-offset per token.
  const float* bias = args.bias ? args.bias + row * gemm_n2 : nullptr;

  if constexpr (Cfg::ScaleKind == MoEScaleKind::MXBlock) {
    using ElementScaleA = typename Cfg::ElementScaleA;
    using ElementScaleB = typename Cfg::ElementScaleB;
    const int64_t scale_k =
        (int64_t(k) + Cfg::ScaleBlock - 1) / Cfg::ScaleBlock;
    // A scales are MN-major with each expert's rows padded to a multiple of 4.
    const int64_t pitch = greedy::padded_rows(work.rows);
    auto mSA = make_tensor(
        make_gmem_ptr(
            static_cast<ElementScaleA const*>(args.sa) +
            work.scale_offset * scale_k + work.tile.offset),
        make_layout(
            make_shape(m, int(scale_k), 1),
            make_stride(_1{}, pitch, pitch * scale_k)));
    // B scales are the gate/up N halves of the 2*inter-wide N-dense scale
    // surface: gate n in [0,inter), up n in [inter,2*inter).
    auto make_sb = [&](int64_t n_off) {
      return make_tensor(
          make_gmem_ptr(
              static_cast<ElementScaleB const*>(args.sb) +
              expert * int64_t(gemm_n2) * scale_k + n_off),
          make_layout(
              make_shape(inter, int(scale_k), 1),
              make_stride(_1{}, int64_t(gemm_n2), int64_t(gemm_n2) * scale_k)));
    };
    auto mSB1 = make_sb(0);
    auto mSB2 = make_sb(inter);
    constexpr bool kBarrier = !PlainPrefill || !Cfg::WideTileBarrierFree ||
                              Policy::TinyBucket || Policy::TileM < 192;
    static_assert(
        !kQuantReg || kBarrier,
        "moe_gate_up_store_mxfp4_reg reuses its scratch tile after tile "
        "behind the K loop's workgroup barrier");
    using ScaleCopyA =
        std::conditional_t<PlainPrefill, void, typename Policy::ScaleCopyA>;
    using ScaleCopyB =
        std::conditional_t<PlainPrefill, void, typename Policy::ScaleCopyB>;
    // Fused MX output: quantized rows at this tile's first row, and the
    // expert's block of the padded MN-major scale surface (the same
    // scale_offset prefix gemm2's plan computes) at this tile's row offset.
    GateUpQuantD quant_d{};
    if constexpr (QuantD) {
      // Output in the recipe's activation format: e2m1 (MXFP4, two a byte)
      // or e4m3 (MXFP8 / W4A8, one a byte).
      constexpr bool kFp4Out = cute::sizeof_bits_v<ElementA> == 4;
      static_assert(
          Cfg::ScaleBlock == 32 &&
              (kFp4Out || cute::sizeof_bits_v<ElementA> == 8),
          "fused output quantization is MXFP4 / MXFP8 / W4A8 only");
      const int64_t ld = greedy::padded_rows(work.rows);
      quant_d.q = static_cast<uint8_t*>(args.d) +
                  row * int64_t(kFp4Out ? inter / 2 : inter);
      quant_d.s = static_cast<uint8_t*>(args.d_scale) +
                  work.scale_offset * int64_t(inter / 32) + work.tile.offset;
      quant_d.ld = int(ld);
      quant_d.m = m;
      quant_d.pad = int(ld - work.rows);
      quant_d.inter = inter;
      if constexpr (kFp4Out)
        quant_d.slm = quant_slm;  // this subgroup's region
      else
        quant_d.wg_slm = quant_slm;  // the workgroup's staging tile
      if constexpr (kQuantReg) {
        quant_d.q0 = static_cast<uint8_t*>(args.d);
        quant_d.row = int(row);
      }
    }
    // SA/SB stay 3D (m/n, scale_k, L) for make_scaled_copy's batch indexing.
    moe_greedy_gemm_gate_up_mxblock<
        Cfg,
        ScaleCopyA,
        ScaleCopyB,
        Act,
        HasClamp,
        kBarrier,
        QuantD,
        QuantSkipDead>(
        mA,
        mB1,
        mB2,
        mSA,
        mSB1,
        mSB2,
        mD,
        bias,
        inter,
        int(work.n_tile),
        TiledMma{},
        has_bias,
        args.clamp_limit,
        quant_d);
  } else if constexpr (Cfg::ScaleKind == MoEScaleKind::Fp8Block) {
    // A-scale [total_M, K/128] per-M-row (row-offset to this tile's first row);
    // B-scale [2*inter/128, K/128] per expert. Both fp32, folded per K group.
    const int64_t scale_k = (int64_t(k) + 127) / 128;
    const int64_t scale_n2 = (int64_t(gemm_n2) + 127) / 128;
    const float* ptr_SA = static_cast<const float*>(args.sa) + row * scale_k;
    const float* ptr_SB =
        static_cast<const float*>(args.sb) + expert * scale_n2 * scale_k;
    moe_greedy_gemm_gate_up_fp8block<Cfg, Act, HasClamp>(
        mA,
        mB1,
        mB2,
        ptr_SA,
        ptr_SB,
        mD,
        bias,
        inter,
        int(work.n_tile),
        TiledMma{},
        has_bias,
        args.clamp_limit);
  } else {
    // Plain 16-bit (no scale), or per-tensor FP8: one global A scalar and one
    // per-expert B scalar (gate and up share the per-tensor B scale).
    const float* sa_ptr = nullptr;
    const float* sb_ptr = nullptr;
    if constexpr (Cfg::ScaleKind == MoEScaleKind::Fp8Tensor) {
      sa_ptr = static_cast<const float*>(args.sa);
      sb_ptr = static_cast<const float*>(args.sb) + expert;
    }
    moe_greedy_gemm_gate_up<Cfg, Act, HasClamp>(
        mA,
        mB1,
        mB2,
        mD,
        bias,
        inter,
        int(work.n_tile),
        TiledMma{},
        has_bias,
        args.clamp_limit,
        sa_ptr,
        sb_ptr);
  }
}

template <
    GreedyDtype Dtype,
    MoEActivationType Act,
    bool HasClamp,
    int NarrowN,
    bool QuantD>
class GateUpKernel;

// launch_gate_up_general's QuantLarge kernel.
template <GreedyDtype Dtype, MoEActivationType Act, bool HasClamp>
class GateUpQuantLargeKernel;

// NarrowN (inter <= NarrowN): 64+ row tiles take N NarrowN on 8x4 subgroups.
template <GreedyDtype Dtype, int M, int N, int K, bool Tiny, int NarrowN>
struct GateUpPolicy {
  static constexpr bool kNarrow = NarrowN > 0 && M >= 64 &&
                                  (Tiny ? M <= 128 : NarrowN <= 64);
  using type = std::conditional_t<
      kNarrow,
      GreedyTilePolicy<Dtype, M, NarrowN, K, Tiny, 8, 4>,
      GreedyTilePolicy<Dtype, M, N, K, Tiny>>;
};

// General fused gate/up launcher: same greedy plan + scheduler as
// launch_greedy_general, but every bucket's N tile is halved.
template <
    GreedyDtype Dtype,
    int MidN,
    MoEActivationType Act,
    bool HasClamp,
    int NarrowN = 0,
    // Fused MXFP8 output quantization (args.d_scale): tiles whose subgroups
    // own 32 columns quantize in registers (moe_gate_up_store_mxfp8_reg),
    // the others stage the tile in SLM (moe_gate_up_store_mxfp8_wg).
    // MXFP4: every tile quantizes in registers (moe_gate_up_store_mxfp4_reg).
    bool QuantD = false,
    // MXFP4 QuantD kernel for launches above kGateUpQuantLargeRows rows an
    // expert: its wide tiles, often partly filled, take the store's SkipDead.
    // A kernel of its own, so that the one smaller launches run stays as it is.
    bool QuantLarge = false>
void launch_gate_up_general(sycl::queue& stream, GateUpArguments args) {
  using Traits = GreedyTraits<Dtype>;
  constexpr int K = Traits::TileK;
  constexpr int TinyK = K;
  constexpr bool kQuantReg = QuantD && Dtype == GreedyDtype::MXFP4;
  static_assert(!QuantLarge || (kQuantReg && NarrowN == 0));
  using Kernel = std::conditional_t<
      QuantLarge,
      GateUpQuantLargeKernel<Dtype, Act, HasClamp>,
      GateUpKernel<Dtype, Act, HasClamp, NarrowN, QuantD>>;
  // Halve N across all buckets so gate+up fits the plain kernel's budget.
  constexpr int NormalN = Traits::NormalN / 2;
  constexpr int MidNw = MidN / 2;
  constexpr int TinyN = greedy::kTinyN / 2;

  using N32 = typename GateUpPolicy<Dtype, 32, NormalN, K, true, NarrowN>::type;
  using N192 =
      typename GateUpPolicy<Dtype, 192, NormalN, K, false, NarrowN>::type;
  using N256 =
      typename GateUpPolicy<Dtype, 256, NormalN, K, false, NarrowN>::type;
  using M192 =
      typename GateUpPolicy<Dtype, 192, MidNw, K, false, NarrowN>::type;
  using M256 =
      typename GateUpPolicy<Dtype, 256, MidNw, K, false, NarrowN>::type;
  using M320 =
      typename GateUpPolicy<Dtype, 320, MidNw, K, false, NarrowN>::type;
  using T32 =
      typename GateUpPolicy<Dtype, 32, TinyN, TinyK, true, NarrowN>::type;
  // QuantD: an 8-row Tiny tile splits 2 subgroup rows below one 8-row MMA
  // atom, so run it as 32 rows; it is an expert's only tile, so its real m
  // bounds A and the stores. The MXFP4 store takes 4-row subgroups as is.
  using T8 = std::conditional_t<
      QuantD && !kQuantReg,
      T32,
      typename GateUpPolicy<Dtype, 8, TinyN, TinyK, true, NarrowN>::type>;
  using T64 =
      typename GateUpPolicy<Dtype, 64, TinyN, TinyK, true, NarrowN>::type;
  using T128 =
      typename GateUpPolicy<Dtype, 128, TinyN, TinyK, true, NarrowN>::type;

  constexpr int threads = N192::Threads;
  static_assert(
      threads == N256::Threads && threads == M192::Threads &&
          threads == M256::Threads && threads == M320::Threads &&
          threads == N32::Threads && threads == T8::Threads &&
          threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads,
      "All buckets of the fused gate/up kernel share one nd_range");

  greedy::MidWindow window = args.k >= Traits::MinK
                                 ? greedy::MidWindow{128, Traits::MidMax}
                                 : greedy::MidWindow{};

  // QuantD staging tile: the largest bucket's BLK_M x BLK_N bf16. MXFP4
  // stages nothing but row exponents (kGateUpQuantScratch dwords).
  auto tile_elems = [](auto policy) {
    using P = decltype(policy);
    using TS = typename P::TileShape;
    return int(cute::size<0>(TS{})) * int(cute::size<1>(TS{}));
  };
  constexpr int kQuantSlmElems =
      kQuantReg ? 2 * kGateUpQuantScratch
      : QuantD  ? cute::max(
                     cute::max(
                         cute::max(tile_elems(N32{}), tile_elems(N192{})),
                         cute::max(tile_elems(N256{}), tile_elems(M192{}))),
                     cute::max(
                         cute::max(tile_elems(M256{}), tile_elems(M320{})),
                         cute::max(
                             tile_elems(T32{}),
                             cute::max(tile_elems(T64{}), tile_elems(T128{})))))
               : 1;
  static_assert(
      size_t(kQuantSlmElems) * 2 <= 192 * 1024,
      "QuantD staging tile must leave SLM for the plan");

  const auto device = stream.get_device();
  const int workers =
      device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      device
          .get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
  TORCH_CHECK(workers > 0, "Cannot determine the Xe3 greedy persistent grid");

  const size_t shared_bytes = greedy::plan_bytes(args.groups);
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, intel::maximum_registers<VLLM_GRF_SIZE>};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<char, 1> storage(
        sycl::range<1>(shared_bytes), handler);
    // Two SLM slots for the dynamic scheduler's tile claim (TileClaim).
    sycl::local_accessor<int32_t, 1> claim_slots(sycl::range<1>(2), handler);
    sycl::local_accessor<uint16_t, 1> quant_storage(
        sycl::range<1>(kQuantSlmElems), handler);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<Kernel>(
        sycl::nd_range<3>(
            {1, 1, size_t(workers) * threads}, {1, 1, size_t(threads)}),
        properties,
        [=](sycl::nd_item<3> item) {
          char* shared =
              storage.template get_multi_ptr<sycl::access::decorated::no>()
                  .get();
          uint16_t* qslm =
              QuantD
                  ? quant_storage
                        .template get_multi_ptr<sycl::access::decorated::no>()
                        .get()
                  : nullptr;
          greedy::PlanStorage plan = greedy::plan_storage(shared, args.groups);
          greedy::build_plan<MidNw, NormalN, TinyN>(
              plan, args.counts, args.groups, args.n, window, item);
          greedy::Scheduler<MidNw, NormalN, false, TinyN> scheduler(
              plan,
              args.counts,
              args.groups,
              args.n,
              window,
              int(item.get_group_linear_id()),
              workers,
              false);
          greedy::TileClaim claim(claim_slots, item);
          for (int64_t linear = scheduler.first_tile();;) {
            auto work = scheduler.work_at(linear);
            if (!work.valid()) break;
            switch (work.tile.bucket) {
              case greedy::Bucket::Tiny8:
                gate_up_tile<T8, Act, HasClamp, false, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Tiny32:
                gate_up_tile<T32, Act, HasClamp, false, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Tiny64:
                gate_up_tile<T64, Act, HasClamp, false, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Tiny128:
                gate_up_tile<T128, Act, HasClamp, false, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Normal32:
                gate_up_tile<N32, Act, HasClamp, false, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Normal192:
                gate_up_tile<N192, Act, HasClamp, false, QuantD, QuantLarge>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Normal256:
                gate_up_tile<N256, Act, HasClamp, false, QuantD, QuantLarge>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Mid192:
                gate_up_tile<M192, Act, HasClamp, false, QuantD, QuantLarge>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Mid256:
                gate_up_tile<M256, Act, HasClamp, false, QuantD, QuantLarge>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Mid320:
                gate_up_tile<M320, Act, HasClamp, false, QuantD, QuantLarge>(
                    args, work, qslm);
                break;
            }
            linear = greedy::advance_tile(
                item,
                linear,
                args.tile_counter,
                workers,
                args.dynamic_scheduler,
                claim);
          }
        });
#pragma clang diagnostic pop
  });
}

template <
    GreedyDtype Dtype,
    MoEActivationType Act,
    bool HasClamp,
    int HalfN,
    bool QuantD>
class GateUpHalfKernel;

// Prefill fused gate/up on the plain MXFP4 prefill kernel's geometry.
//
// launch_gate_up_general halves the plain kernel's full-width tiles: 32
// subgroups (512 threads), one workgroup a XeCore and a 128-wide N tile per
// half. The plain MXFP4 prefill GEMM1 (launch_greedy_config, Mxfp4Prefill)
// instead runs Half: 16 subgroups in 4 x 4, two workgroups a XeCore, a
// 128-wide N tile. Two things cost the fused kernel against it at prefill:
//   * N padding: inter=320 takes 3 x 128 tiles a half (384 columns, 17% of
//     the MMA work thrown away), where the plain GEMM's N=640 is 5 x 128.
//   * One workgroup a XeCore: every tile's plan claim, prologue and the
//     activation epilogue sit on the critical path instead of overlapping
//     the other workgroup's loads and MMA.
// Here every tile covers HalfN columns of gate AND HalfN of up, so with
// HalfN = 64 a tile reads the same 128 weight columns as the plain Half tile
// (same A reuse, same arithmetic intensity) and each subgroup holds one
// 16-wide atom of gate plus one of up -- the plain Half tile's two atoms.
// inter=320 then splits into 5 x 64 with no padding.
// The K loop then runs the plain prefill pipeline too (see gate_up_tile's
// PlainPrefill): aligned scale copies and no barrier on the wide tiles.
template <
    GreedyDtype Dtype,
    MoEActivationType Act,
    bool HasClamp,
    int HalfN = 64,
    // Fused MXFP4 output quantization (args.d_scale): every bucket then runs
    // 32 columns a half a subgroup, one MX group (moe_gate_up_store_mxfp4_slm).
    bool QuantD = false>
void launch_gate_up_half(sycl::queue& stream, GateUpArguments args) {
  using Traits = GreedyTraits<Dtype>;
  constexpr int K = Traits::TileK;
  constexpr int NormalN = HalfN;
  constexpr int MidNw = HalfN;
  // Tiny tiles: 128 columns a half on 2 x 8 subgroups (one atom a half).
  constexpr int TinyN = greedy::kTinyN / 4;
  constexpr int AtomN =
      GreedyTilePolicy<Dtype, 8, greedy::kTinyN, K, true>::AtomN;
  // Wide (>= 192 row) tiles: 16 subgroups as WideSGM (M) x WideSGN (N).
  // QuantD: 8 x 2 subgroups so each owns one 32-column MX group a half;
  // otherwise the 4 x 4 layout (one 16-wide atom a half).
  constexpr int WideSGN = QuantD ? HalfN / 32 : 4;
  static_assert(!QuantD || HalfN % 32 == 0, "QuantD: HalfN in whole groups");
  constexpr int WideSGM = 16 / WideSGN;
  static_assert(WideSGN * WideSGM == 16, "16 subgroups on the wide tiles");
  static_assert(
      HalfN % (WideSGN * AtomN) == 0, "HalfN must split over the SG cols");
  static_assert(
      192 % (WideSGM * 8) == 0 && 256 % (WideSGM * 8) == 0 &&
          320 % (WideSGM * 8) == 0,
      "every wide row tile must split into whole 8-row DPAS atoms a subgroup");
  // QuantD: 32 columns a subgroup on the Tiny tiles too (TinyN 128 -> 4 x
  // 4 subgroups; T32 keeps 8 rows a subgroup).
  constexpr int TinySGN =
      QuantD ? TinyN / 32 : (TinyN / AtomN < 16 ? TinyN / AtomN : 16);
  constexpr int TinySGM = 16 / TinySGN;
  constexpr int N32SGN = NormalN / AtomN < 16 ? NormalN / AtomN : 16;
  constexpr int N32SGM = 16 / N32SGN;
  static_assert(
      !QuantD || (TinyN % 32 == 0 && 32 % (TinySGM * 8) == 0),
      "QuantD Tiny tiles need 32 columns and whole 8-row atoms a subgroup");

  // An 8-row Tiny tile cannot split M over two subgroup rows: run it as 32
  // (the tile's real m bounds A and D, so the extra rows are never touched).
  using T32 = GreedyTilePolicy<Dtype, 32, TinyN, K, true, TinySGM, TinySGN>;
  using T8 = T32;
  using T64 = GreedyTilePolicy<Dtype, 64, TinyN, K, true, TinySGM, TinySGN>;
  using T128 = GreedyTilePolicy<Dtype, 128, TinyN, K, true, TinySGM, TinySGN>;
  // QuantD: a 32-row tile cannot split 16 subgroups into 32-column, 8-row
  // ones, so the Normal32 bucket runs as 64 rows on 8 x 2 subgroups. It is
  // always an expert's last tile (tail_plan's {256, 32}), so its real m
  // bounds A and the stores and the extra rows are never touched.
  using N32 = std::conditional_t<
      QuantD,
      GreedyTilePolicy<Dtype, 64, NormalN, K, true, 8, NormalN / 32>,
      GreedyTilePolicy<Dtype, 32, NormalN, K, true, N32SGM, N32SGN>>;
  using N192 =
      GreedyTilePolicy<Dtype, 192, NormalN, K, false, WideSGM, WideSGN>;
  using N256 =
      GreedyTilePolicy<Dtype, 256, NormalN, K, false, WideSGM, WideSGN>;
  using M192 = GreedyTilePolicy<Dtype, 192, MidNw, K, false, WideSGM, WideSGN>;
  using M256 = GreedyTilePolicy<Dtype, 256, MidNw, K, false, WideSGM, WideSGN>;
  using M320 = GreedyTilePolicy<Dtype, 320, MidNw, K, false, WideSGM, WideSGN>;

  constexpr int threads = N192::Threads;
  static_assert(threads == 256, "half-width gate/up runs 16 subgroups");
  static_assert(
      threads == N256::Threads && threads == M192::Threads &&
          threads == M256::Threads && threads == M320::Threads &&
          threads == N32::Threads && threads == T8::Threads &&
          threads == T32::Threads && threads == T64::Threads &&
          threads == T128::Threads,
      "All buckets of the half-width gate/up kernel share one nd_range");

  greedy::MidWindow window = args.k >= Traits::MinK
                                 ? greedy::MidWindow{128, Traits::MidMax}
                                 : greedy::MidWindow{};

  const auto device = stream.get_device();
  // Two workgroups a XeCore.
  const int workers =
      2 * device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      device
          .get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
  TORCH_CHECK(workers > 0, "Cannot determine the Xe3 greedy persistent grid");

  const size_t shared_bytes = greedy::plan_bytes(args.groups);
  // QuantD: bf16 staging for the row-major MXFP4 epilogue, 32 columns x the
  // tallest subgroup tile (M320 on 8 x 2: 40 rows) for each of 16 subgroups.
  constexpr int kQuantSlmRows = cute::max(
      cute::max(320 / WideSGM, 256 / WideSGM),
      cute::max(128 / TinySGM, 64 / 8));
  constexpr size_t kQuantSlmElems =
      QuantD ? size_t(16) * kQuantSlmRows * 32 : 1;
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, intel::maximum_registers<VLLM_GRF_SIZE>};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<char, 1> storage(
        sycl::range<1>(shared_bytes), handler);
    sycl::local_accessor<int32_t, 1> claim_slots(sycl::range<1>(2), handler);
    sycl::local_accessor<uint16_t, 1> quant_storage(
        sycl::range<1>(kQuantSlmElems), handler);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<GateUpHalfKernel<Dtype, Act, HasClamp, HalfN, QuantD>>(
        sycl::nd_range<3>(
            {1, 1, size_t(workers) * threads}, {1, 1, size_t(threads)}),
        properties,
        [=](sycl::nd_item<3> item) {
          char* shared =
              storage.template get_multi_ptr<sycl::access::decorated::no>()
                  .get();
          // Fixed per-subgroup staging region (see GateUpQuantD::slm).
          uint16_t* qslm =
              QuantD ? quant_storage
                               .template get_multi_ptr<
                                   sycl::access::decorated::no>()
                               .get() +
                           int(item.get_sub_group().get_group_linear_id()) *
                               (kQuantSlmRows * 32)
                     : nullptr;
          greedy::PlanStorage plan = greedy::plan_storage(shared, args.groups);
          greedy::build_plan<MidNw, NormalN, TinyN>(
              plan, args.counts, args.groups, args.n, window, item);
          greedy::Scheduler<MidNw, NormalN, false, TinyN> scheduler(
              plan,
              args.counts,
              args.groups,
              args.n,
              window,
              int(item.get_group_linear_id()),
              workers,
              false);
          greedy::TileClaim claim(claim_slots, item);
          for (int64_t linear = scheduler.first_tile();;) {
            auto work = scheduler.work_at(linear);
            if (!work.valid()) break;
            switch (work.tile.bucket) {
              case greedy::Bucket::Tiny8:
                gate_up_tile<T8, Act, HasClamp, true, QuantD>(args, work, qslm);
                break;
              case greedy::Bucket::Tiny32:
                gate_up_tile<T32, Act, HasClamp, true, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Tiny64:
                gate_up_tile<T64, Act, HasClamp, true, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Tiny128:
                gate_up_tile<T128, Act, HasClamp, true, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Normal32:
                gate_up_tile<N32, Act, HasClamp, true, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Normal192:
                gate_up_tile<N192, Act, HasClamp, true, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Normal256:
                gate_up_tile<N256, Act, HasClamp, true, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Mid192:
                gate_up_tile<M192, Act, HasClamp, true, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Mid256:
                gate_up_tile<M256, Act, HasClamp, true, QuantD>(
                    args, work, qslm);
                break;
              case greedy::Bucket::Mid320:
                gate_up_tile<M320, Act, HasClamp, true, QuantD>(
                    args, work, qslm);
                break;
            }
            linear = greedy::advance_tile(
                item,
                linear,
                args.tile_counter,
                workers,
                args.dynamic_scheduler,
                claim);
          }
        });
#pragma clang diagnostic pop
  });
}

// Launch one fully-specialized fused gate/up kernel: exactly one CuTe kernel
// per (dtype, activation, clamp). Each triple is instantiated in its own
// generated TU (gate_up_instantiation.cpp.in) to avoid build OOM; which triples
// are built comes from the kernel_configs whitelist (xe_3/CMakeLists.txt).
template <GreedyDtype Dtype, MoEActivationType Act, bool HasClamp>
void launch_gate_up_act_clamp(sycl::queue& stream, GateUpArguments args) {
  constexpr int MidN = GreedyTraits<Dtype>::MidN;
  // MXFP4 prefill (the same row gate as the plain MXFP4 prefill kernel):
  // half-width tiles, see launch_gate_up_half.
  if constexpr (Dtype == GreedyDtype::MXFP4) {
    // The direct scale copies need what the plain Aligned store needs
    // (launch_greedy): a scale_k that keeps every padded-4 expert origin on
    // a 16-byte boundary and 64-byte scale bases. inter % 64 also keeps the
    // up half's scale base (SB + inter) on 64 bytes.
    const bool aligned = ((int64_t(args.k) + 31) / 32) % 16 == 0 &&
                         (reinterpret_cast<uintptr_t>(args.sa) & 63) == 0 &&
                         (reinterpret_cast<uintptr_t>(args.sb) & 63) == 0;
    // Only where launch_gate_up_general's 128-wide half tile pads N
    // (inter % 128 != 0). Without padding its tile reads 256 weight columns
    // an A load, twice this one's, and that reuse wins: benchmark_fused_gate_up
    // mxfp4 prefill, inter 192 / 320 / 704 x1.07-1.42, but inter 256 / 384 /
    // 640 / 1280 x0.92-0.97 on the half-width tile.
    const bool half =
        aligned && args.n % 64 == 0 && args.n % 128 != 0 &&
        args.total_rows >= int64_t(args.groups) * greedy::kTinyMaxRows;
    if (args.d_scale != nullptr) {
      // The half-width kernel where it runs; the general kernel otherwise.
      if (half && args.bias == nullptr &&
          (reinterpret_cast<uintptr_t>(args.d) & 15) == 0)
        return launch_gate_up_half<Dtype, Act, HasClamp, 64, true>(
            stream, args);
      if constexpr (kGateUpQuantReg<Dtype, Act, HasClamp>) {
        // Its packed rows go out as 2D block stores: a 64-byte surface base.
        TORCH_CHECK(
            (reinterpret_cast<uintptr_t>(args.d) & 63) == 0,
            "fused MXFP4 gate/up output quantization on the general kernel "
            "needs a 64-byte aligned D");
        if (args.quant_large)
          return launch_gate_up_general<
              Dtype,
              MidN,
              Act,
              HasClamp,
              0,
              true,
              true>(stream, args);
        return launch_gate_up_general<Dtype, MidN, Act, HasClamp, 0, true>(
            stream, args);
      }
      TORCH_CHECK(
          false,
          "fused MXFP4 gate/up output quantization needs the half-width "
          "prefill kernel: (K/32) % 16 == 0, 64-byte aligned A/B scales, "
          "inter % 64 == 0 and inter % 128 != 0, total_rows >= "
          "num_experts * 128, no bias and a 16-byte aligned D; other "
          "launches need SiLU without clamp");
    }
    if (half)
      return launch_gate_up_half<Dtype, Act, HasClamp, 64, false>(stream, args);
  }
  if constexpr (Dtype == GreedyDtype::MXFP8 || Dtype == GreedyDtype::W4A8) {
    // Fused MXFP8 output (MXFP8, and W4A8 whose activations are MXFP8).
    if (args.d_scale != nullptr) {
      TORCH_CHECK(
          args.n % 32 == 0 && (reinterpret_cast<uintptr_t>(args.d) & 15) == 0,
          "fused MXFP8 gate/up output quantization needs inter % 32 == 0 and "
          "a 16-byte aligned D");
      return launch_gate_up_general<Dtype, MidN, Act, HasClamp, 0, true>(
          stream, args);
    }
  }
  TORCH_CHECK(
      args.d_scale == nullptr,
      "fused gate/up output quantization is only implemented for MXFP4, "
      "MXFP8 and W4A8");
  // BF16 inter 64 / 80 at 80-512 rows an expert: 1.05-1.33x on CRI.
  if constexpr (Dtype == GreedyDtype::BF16) {
    if (args.n <= 64)
      return launch_gate_up_general<Dtype, MidN, Act, HasClamp, 64>(
          stream, args);
    if (args.n <= 128)
      return launch_gate_up_general<Dtype, MidN, Act, HasClamp, 128>(
          stream, args);
  }
  launch_gate_up_general<Dtype, MidN, Act, HasClamp>(stream, args);
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
