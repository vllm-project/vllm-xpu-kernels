// SPDX-License-Identifier: Apache-2.0
//
// MXFP4 output of the fused gate/up kernel on 16-column subgroups (the general
// kernel; the half-width kernel's subgroups own a whole 32-column group, see
// moe_gate_up_store_mxfp4_slm). The epilogue quantizes the activated
// accumulators in registers and writes gemm2's input directly: packed e2m1
// rows (inter/2 bytes a row) and their e8m0 scales, one per row and 32
// columns, in the layout the MXFP4 activation quantize kernel produces
// (per_token_group_quant_mxfp4 with the MoE scale layout). Nothing is staged
// in memory but the row exponents two subgroups exchange.
#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>

#include <cute/tensor.hpp>

#include "cutlass/cutlass.h"

namespace gpu::cutlass_kernel::grouped_gemm {

using namespace cute;

// Dwords of workgroup scratch moe_gate_up_store_mxfp4_reg needs at most.
inline constexpr int kGateUpQuantScratch = 2048;

#define VLLM_GUQ_ROW(i, op) \
  ".decl QR" #i " v_type=G type=F num_elts=16 alias=<%" #op ",0>\n"
#define VLLM_GUQ_ROWS                                                         \
  VLLM_GUQ_ROW(0, 1)                                                          \
  VLLM_GUQ_ROW(1, 2) VLLM_GUQ_ROW(2, 3) VLLM_GUQ_ROW(3, 4) VLLM_GUQ_ROW(4, 5) \
      VLLM_GUQ_ROW(5, 6) VLLM_GUQ_ROW(6, 7) VLLM_GUQ_ROW(7, 8)
#define VLLM_GUQ_TMP(name) \
  ".decl " #name " v_type=G type=F num_elts=16 align=wordx32\n"

// |max| of each of eight 16-column accumulator rows, in lanes 0..7. Every
// step halves the candidates of a row and packs two sources into one register.
CUTE_DEVICE float moe_gate_up_quant_rowmax8(
    float r0,
    float r1,
    float r2,
    float r3,
    float r4,
    float r5,
    float r6,
    float r7) {
  float dst = 0.0f;
#if defined(__SYCL_DEVICE_ONLY__)
  #define VLLM_GUQ_MAX1(i, p, o)                      \
    "max (M1_NM, 8) QP" #p "(0," #o ")<1> (abs)QR" #i \
    "(0,0)<1;1,0> "                                   \
    "(abs)QR" #i "(0,8)<1;1,0>\n"
  #define VLLM_GUQ_MAX2(p, y, o)                                      \
    "max (M1_NM, 8) QY" #y "(0," #o ")<1> QP" #p "(0,0)<8;4,1> QP" #p \
    "(0,4)<8;4,1>\n"
  #define VLLM_GUQ_MAX3(y, o)                                                  \
    "max (M1_NM, 8) QZ(0," #o ")<1> QY" #y "(0,0)<4;2,1> QY" #y "(0,2)<4;2,1>" \
                                                                "\n"
  asm("{\n"
      ".decl QRM v_type=G type=F num_elts=16 alias=<%0,0>\n"
      VLLM_GUQ_ROWS
      VLLM_GUQ_TMP(QP0) VLLM_GUQ_TMP(QP1) VLLM_GUQ_TMP(QP2) VLLM_GUQ_TMP(QP3)
      VLLM_GUQ_TMP(QY0) VLLM_GUQ_TMP(QY1) VLLM_GUQ_TMP(QZ)
      VLLM_GUQ_MAX1(0, 0, 0) VLLM_GUQ_MAX1(1, 0, 8) VLLM_GUQ_MAX1(2, 1, 0)
      VLLM_GUQ_MAX1(3, 1, 8) VLLM_GUQ_MAX1(4, 2, 0) VLLM_GUQ_MAX1(5, 2, 8)
      VLLM_GUQ_MAX1(6, 3, 0) VLLM_GUQ_MAX1(7, 3, 8)
      VLLM_GUQ_MAX2(0, 0, 0) VLLM_GUQ_MAX2(1, 0, 8)
      VLLM_GUQ_MAX2(2, 1, 0) VLLM_GUQ_MAX2(3, 1, 8)
      VLLM_GUQ_MAX3(0, 0) VLLM_GUQ_MAX3(1, 8)
      "max (M1_NM, 8) QRM(0,0)<1> QZ(0,0)<2;1,0> QZ(0,1)<2;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3), "rw"(r4), "rw"(r5),
        "rw"(r6), "rw"(r7));
  #undef VLLM_GUQ_MAX1
  #undef VLLM_GUQ_MAX2
  #undef VLLM_GUQ_MAX3
#endif
  return dst;
}

// Eight 16-column accumulator rows, each times its power-of-two inverse scale
// (lanes 0..7 of `inv`), to packed e2m1: dwords 2i and 2i+1 are row i's eight
// bytes. A row is rounded to bf16 as the bf16 store does (ties away from
// zero); the +0 addend turns -0 into the +0 the quantize kernel encodes.
CUTE_DEVICE uint32_t moe_gate_up_quant_pack8(
    float r0,
    float r1,
    float r2,
    float r3,
    float r4,
    float r5,
    float r6,
    float r7,
    float inv) {
  uint32_t dst = 0;
#if defined(__SYCL_DEVICE_ONLY__)
  #define VLLM_GUQ_SCALE(i, g, o)                                \
    "mad (M1_NM, 16) QT(0,0)<1> QR" #i "(0,0)<1;1,0> QINV(0," #i \
    ")<0;1,0> QZR(0,0)<0;1,0>\n"                                 \
    "add (M1_NM, 16) QTD(0,0)<1> QTD(0,0)<1;1,0> 0x8000:ud\n"    \
    "mov (M1_NM, 16) QW" #g "(0," #o ")<1> QTW(0,1)<2;1,0>\n"
  // A register of bf16 pairs to one byte a pair, in byte 0 of each dword.
  #define VLLM_GUQ_E2M1(g, o)                                      \
    "dnscl.bftoe2m1.mode0.rne (M1_NM, 16) QX.0 QWD" #g ".0 QWD" #g \
    ".0 %%null.0\n"                                                \
    "mov (M1_NM, 16) QOB(0," #o ")<1> QXB(0,0)<4;1,0>\n"
  #define VLLM_GUQ_WORDS(g)                         \
    ".decl QW" #g                                   \
    " v_type=G type=UW num_elts=32 align=wordx32\n" \
    ".decl QWD" #g " v_type=G type=UD num_elts=16 alias=<QW" #g ",0>\n"
  asm("{\n"
      ".decl QOB v_type=G type=UB num_elts=64 alias=<%0,0>\n"
      VLLM_GUQ_ROWS
      ".decl QINV v_type=G type=F num_elts=16 alias=<%9,0>\n"
      VLLM_GUQ_TMP(QZR) VLLM_GUQ_TMP(QT)
      ".decl QTD v_type=G type=UD num_elts=16 alias=<QT,0>\n"
      ".decl QTW v_type=G type=UW num_elts=32 alias=<QT,0>\n"
      VLLM_GUQ_WORDS(0) VLLM_GUQ_WORDS(1) VLLM_GUQ_WORDS(2) VLLM_GUQ_WORDS(3)
      ".decl QX v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl QXB v_type=G type=UB num_elts=64 alias=<QX,0>\n"
      "mov (M1_NM, 16) QZR(0,0)<1> 0x0:f\n"
      VLLM_GUQ_SCALE(0, 0, 0) VLLM_GUQ_SCALE(1, 0, 16)
      VLLM_GUQ_SCALE(2, 1, 0) VLLM_GUQ_SCALE(3, 1, 16)
      VLLM_GUQ_SCALE(4, 2, 0) VLLM_GUQ_SCALE(5, 2, 16)
      VLLM_GUQ_SCALE(6, 3, 0) VLLM_GUQ_SCALE(7, 3, 16)
      VLLM_GUQ_E2M1(0, 0) VLLM_GUQ_E2M1(1, 16)
      VLLM_GUQ_E2M1(2, 32) VLLM_GUQ_E2M1(3, 48)
      "}\n"
      : "=rw"(dst)
      : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3), "rw"(r4), "rw"(r5),
        "rw"(r6), "rw"(r7), "rw"(inv));
  #undef VLLM_GUQ_SCALE
  #undef VLLM_GUQ_E2M1
  #undef VLLM_GUQ_WORDS
#endif
  return dst;
}
#undef VLLM_GUQ_ROWS
#undef VLLM_GUQ_ROW
#undef VLLM_GUQ_TMP

// Lanes 0..7 of eight values to 64 bytes: byte 8i+j is lane j of e<i>.
CUTE_DEVICE uint32_t moe_gate_up_quant_bytes64(
    uint32_t e0,
    uint32_t e1,
    uint32_t e2,
    uint32_t e3,
    uint32_t e4,
    uint32_t e5,
    uint32_t e6,
    uint32_t e7) {
  uint32_t dst = 0;
#if defined(__SYCL_DEVICE_ONLY__)
  #define VLLM_GUQ_IN(i, op) \
    ".decl QE" #i " v_type=G type=UB num_elts=64 alias=<%" #op ",0>\n"
  #define VLLM_GUQ_PUT(i, o) \
    "mov (M1_NM, 8) QSO(0," #o ")<1> QE" #i "(0,0)<4;1,0>\n"
  asm("{\n"
      ".decl QSO v_type=G type=UB num_elts=64 alias=<%0,0>\n" VLLM_GUQ_IN(0, 1)
          VLLM_GUQ_IN(1, 2) VLLM_GUQ_IN(2, 3) VLLM_GUQ_IN(3, 4) VLLM_GUQ_IN(
              4, 5) VLLM_GUQ_IN(5, 6) VLLM_GUQ_IN(6, 7) VLLM_GUQ_IN(7, 8)
              VLLM_GUQ_PUT(0, 0) VLLM_GUQ_PUT(1, 8) VLLM_GUQ_PUT(2, 16)
                  VLLM_GUQ_PUT(3, 24) VLLM_GUQ_PUT(4, 32) VLLM_GUQ_PUT(5, 40)
                      VLLM_GUQ_PUT(6, 48) VLLM_GUQ_PUT(7, 56) "}\n"
      : "=rw"(dst)
      : "rw"(e0),
        "rw"(e1),
        "rw"(e2),
        "rw"(e3),
        "rw"(e4),
        "rw"(e5),
        "rw"(e6),
        "rw"(e7));
  #undef VLLM_GUQ_IN
  #undef VLLM_GUQ_PUT
#endif
  return dst;
}

// Bytes 8k..8k+7 of `bytes` to lanes 0..7.
CUTE_DEVICE uint32_t moe_gate_up_quant_get8(uint32_t bytes, int k) {
  uint32_t dst = 0;
#if defined(__SYCL_DEVICE_ONLY__)
  #define VLLM_GUQ_GET(o)                                       \
    asm("{\n"                                                   \
        ".decl QGO v_type=G type=UD num_elts=16 alias=<%0,0>\n" \
        ".decl QGI v_type=G type=UB num_elts=64 alias=<%1,0>\n" \
        "mov (M1_NM, 8) QGO(0,0)<1> QGI(0," #o                  \
        ")<1;1,0>\n"                                            \
        "}\n"                                                   \
        : "=rw"(dst)                                            \
        : "rw"(bytes))
  switch (k) {
    case 0:
      VLLM_GUQ_GET(0);
      break;
    case 1:
      VLLM_GUQ_GET(8);
      break;
    case 2:
      VLLM_GUQ_GET(16);
      break;
    case 3:
      VLLM_GUQ_GET(24);
      break;
    case 4:
      VLLM_GUQ_GET(32);
      break;
    case 5:
      VLLM_GUQ_GET(40);
      break;
    case 6:
      VLLM_GUQ_GET(48);
      break;
    default:
      VLLM_GUQ_GET(56);
      break;
  }
  #undef VLLM_GUQ_GET
#endif
  return dst;
}

// f(std::integral_constant<int, i>) for each i of the sequence. The chunk
// loops are expanded at compile time: their indices select registers, and an
// unroll pragma does not expand loops of this size.
template <class F, std::size_t... I>
CUTE_DEVICE void moe_gate_up_quant_each(F&& f, std::index_sequence<I...>) {
  (f(std::integral_constant<int, int(I)>{}), ...);
}

// Quantizes the activated accumulators of one subgroup (SG_M rows of 16
// columns, row i in accum(i)) and stores them; `out` is the tile's
// GateUpQuantD (q0, row, s, ld, m, inter, slm). A 32-column scale group spans
// two N-adjacent subgroups, which exchange their row exponents through the
// scratch. The scratch is reused by the next tile: its K loop must hold a
// workgroup barrier, so that every subgroup has read its partner's exponents
// before either writes again.
//
// SkipDead: a subgroup with nothing to store skips its row exponents too.
// That pays on partly filled wide tiles; without it the exchange is free of
// control flow, which measured faster on full Tiny tiles.
template <class Geometry, bool SkipDead = false, class AccTensor, class Out>
CUTE_DEVICE void moe_gate_up_store_mxfp4_reg(
    AccTensor& accum, Out const& out, int sg_id, int wg_n) {
  const int rows = out.m;
  const int inter = out.inter;
  constexpr int SG_M = Geometry::SG_M;
  constexpr int kChunks = (SG_M + 7) / 8;
  // 64 rows of scale bytes a set.
  constexpr int kSets = (kChunks + 7) / 8;
  constexpr int kBlockRows = SG_M < 8 ? SG_M : 8;
  static_assert(Geometry::SG_N == 16 && Geometry::SG_NUMS_N % 2 == 0);
  static_assert(Geometry::BLK_N % 32 == 0 && SG_M % 4 == 0);
  static_assert(SG_M % kBlockRows == 0 && (kBlockRows == 8 || kBlockRows == 4));
  static_assert(
      Geometry::SG_NUMS_M * Geometry::SG_NUMS_N * kSets * 16 <=
      kGateUpQuantScratch);
  const int lane = int(cutlass::get_sub_group_local_id());
  const int m_coord = (sg_id / Geometry::SG_NUMS_N) * SG_M;
  const int n_coord =
      wg_n * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * 16;
  const int valid = std::min(rows - m_coord, SG_M);
  // A subgroup wholly past the tile's valid rows or columns has nothing to
  // store. inter % 32 == 0, so both subgroups of a scale group agree.
  const bool live = n_coord < inter && valid > 0;
  uint8_t* s = out.s + int64_t(n_coord / 32) * out.ld + m_coord;
  // Copies of the last row pad the last chunk.
  auto row = [&](int i) __attribute__((always_inline)) {
    return float(accum(i < SG_M ? i : SG_M - 1));
  };
  struct __attribute__((packed)) Unaligned {
    uint32_t v;
  };

  // Lanes are rows from here on: lane i of chunk c is row 8c+i.
  uint32_t own[kSets * 8];
  auto* shared = reinterpret_cast<uint32_t*>(out.slm);
  if (!SkipDead || live) {
    moe_gate_up_quant_each(
        [&](auto index) __attribute__((always_inline)) {
          constexpr int c = decltype(index)::value;
          if constexpr (c >= kChunks) {
            own[c] = own[kChunks - 1];
          } else {
            const float amax = moe_gate_up_quant_rowmax8(
                row(8 * c),
                row(8 * c + 1),
                row(8 * c + 2),
                row(8 * c + 3),
                row(8 * c + 4),
                row(8 * c + 5),
                row(8 * c + 6),
                row(8 * c + 7));
            // The maximum as the bf16 store would have rounded it.
            const float amax_bf = sycl::bit_cast<float>(
                (sycl::bit_cast<uint32_t>(amax) + 0x8000u) & 0xFFFF0000u);
            const float y = sycl::fmax(amax_bf / 6.0f, 1e-10f);
            // e8m0 exponent of the next power of two at or above y.
            own[c] = (sycl::bit_cast<uint32_t>(y) + 0x007FFFFFu) >> 23;
          }
        },
        std::make_index_sequence<kSets * 8>{});

    moe_gate_up_quant_each(
        [&](auto index) __attribute__((always_inline)) {
          constexpr int a = decltype(index)::value;
          shared[(sg_id * kSets + a) * 16 + lane] = moe_gate_up_quant_bytes64(
              own[8 * a],
              own[8 * a + 1],
              own[8 * a + 2],
              own[8 * a + 3],
              own[8 * a + 4],
              own[8 * a + 5],
              own[8 * a + 6],
              own[8 * a + 7]);
        },
        std::make_index_sequence<kSets>{});
  }
  sycl::group_barrier(
      sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group());
  if (!live) return;
  uint32_t other[kSets];
  moe_gate_up_quant_each(
      [&](auto index) __attribute__((always_inline)) {
        constexpr int a = decltype(index)::value;
        other[a] = shared[((sg_id ^ 1) * kSets + a) * 16 + lane];
      },
      std::make_index_sequence<kSets>{});

  // The packed rows go out as blocks of eight rows of eight bytes; the surface
  // ends at the tile's last valid row and column, which clips the rest. The
  // stores keep the device's default cache controls: a workgroup writes less
  // than a cache line of a packed row, and uncached stores of such pieces are
  // several times slower.
  [[maybe_unused]] int* payload = nullptr;
#if defined(__SYCL_DEVICE_ONLY__)
  payload = __builtin_IB_subgroup_createBlock2DAddressPayload(
      long(reinterpret_cast<uint64_t>(out.q0)),
      inter / 2 - 1,
      out.row + rows - 1,
      inter / 2 - 1,
      n_coord / 2,
      out.row + m_coord,
      8,
      kBlockRows,
      1);
#endif
  uint32_t both[kSets * 8];
  moe_gate_up_quant_each(
      [&](auto index) __attribute__((always_inline)) {
        constexpr int c = decltype(index)::value;
        if constexpr (c >= kChunks) {
          both[c] = both[kChunks - 1];
        } else {
          both[c] =
              sycl::max(own[c], moe_gate_up_quant_get8(other[c / 8], c % 8));
          const float inv = sycl::bit_cast<float>((254u - both[c]) << 23);
          [[maybe_unused]] const uint32_t bytes = moe_gate_up_quant_pack8(
              row(8 * c),
              row(8 * c + 1),
              row(8 * c + 2),
              row(8 * c + 3),
              row(8 * c + 4),
              row(8 * c + 5),
              row(8 * c + 6),
              row(8 * c + 7),
              inv);
#if defined(__SYCL_DEVICE_ONLY__)
          if constexpr (c > 0) {
            __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(
                payload, out.row + m_coord + 8 * c);
          }
          if constexpr (kBlockRows == 8) {
            asm("lsc_store_block2d.ugm (M1, 1) flat[%1+(0,0)] %0:d8.8x8nn" ::
                    "rw"(bytes),
                "rw.u"(payload));
          } else {
            asm("lsc_store_block2d.ugm (M1, 1) flat[%1+(0,0)] %0:d8.8x4nn" ::
                    "rw"(bytes),
                "rw.u"(payload));
          }
#endif
        }
      },
      std::make_index_sequence<kSets * 8>{});

  // The lower subgroup of a pair stores the scales, four rows a lane; rows
  // past the valid ones are the expert's padding and get zero.
  const bool lower = (sg_id & 1) == 0;
  moe_gate_up_quant_each(
      [&](auto index) __attribute__((always_inline)) {
        constexpr int a = decltype(index)::value;
        const uint32_t bytes = moe_gate_up_quant_bytes64(
            both[8 * a],
            both[8 * a + 1],
            both[8 * a + 2],
            both[8 * a + 3],
            both[8 * a + 4],
            both[8 * a + 5],
            both[8 * a + 6],
            both[8 * a + 7]);
        const int left = valid - (64 * a + 4 * lane);
        const uint32_t mask = left >= 4   ? 0xFFFFFFFFu
                              : left <= 0 ? 0u
                                          : (1u << (8 * left)) - 1u;
        if (lower && left > 0) {
          reinterpret_cast<Unaligned*>(s + (64 * a + 4 * lane))->v =
              bytes & mask;
        }
      },
      std::make_index_sequence<kSets>{});
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
