// SPDX-License-Identifier: Apache-2.0
//
// Fused "gate/up" CuTe mainloop for the Xe3 MoE grouped GEMM: gemm1 (w13
// gate+up projection) with the activation folded into the epilogue, so the
// 2*inter-wide intermediate never hits HBM. One tile runs gate (B1) and up
// (B2) into two accumulators; the N tile is HALVED so the two BLK_N/2
// accumulators cost the same as the plain kernel's single BLK_N one.
#pragma once

#include <cstdint>

#include <cute/tensor.hpp>

#include "cutlass/cutlass.h"

#include "../runner/moe_types.hpp"
#include "xe_moe_activation.hpp"
#include "xe_moe_gate_up_quant.hpp"
#include "xe_moe_mainloop.hpp"
#include "xe_moe_prepacked_b.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

using namespace cute;

// Store the activated inter-wide result; `accum` holds the activated gate*up
// value in the gate accumulator's layout.
template <
    class StoreCache,
    class AccTensor,
    class DTensor,
    class GDTensor,
    class TiledMMA>
CUTE_DEVICE void moe_gate_up_store(
    AccTensor& accum,
    DTensor& D,
    GDTensor const& gD,
    TiledMMA const& mma,
    int local_id) {
  auto tiled_copy_d = get_block_2d_copy_D<StoreCache>(mma, D);
  auto thr_copy_d = tiled_copy_d.get_slice(local_id);
  auto tCrD_final = thr_copy_d.partition_sg_fragment_S(gD);
  auto tCgD = thr_copy_d.partition_D(gD);
  reorder(accum, tCrD_final);
  copy(tiled_copy_d, tCrD_final, tCgD);
}

// Fused MXFP4 output quantization (gemm2's activation quant folded into the
// gate/up epilogue). Numerics match per_token_group_quant_mxfp4_moe_slm on the
// bf16 activation: round to bf16, absmax over 32 columns, scale
// exp2(ceil(log2(max(absmax / 6, eps)))), clamp, RNE to e2m1.
struct GateUpQuantD {
  uint8_t* q = nullptr;  // packed e2m1 [rows, inter/2] at the tile's first row
  uint8_t* s = nullptr;  // e8m0 surface at this expert's block + tile offset;
                         // group k of local row r is s[k * ld + r]
  int ld = 0;            // padded (multiple of 4) row count of the expert
  int m = 0;             // valid rows from the tile's first row
  int pad = 0;           // ld - expert rows: pad rows zeroed by the last tile
  int inter = 0;
  // This subgroup's SLM staging for the row-major re-layout
  // (moe_gate_up_store_mxfp4_slm), >= SG_M * 32 bf16. It must be a fixed
  // region per subgroup, independent of the tile's bucket: consecutive tiles
  // of one persistent workgroup may have different SG_M and there is no
  // workgroup barrier between them, so a per-tile offset like sg * SG_M * 32
  // would let one subgroup overwrite another's still-unread rows.
  uint16_t* slm = nullptr;
  // MXFP8 (moe_gate_up_store_mxfp8_wg): the workgroup's BLK_M x BLK_N bf16
  // staging tile, shared by all subgroups.
  uint16_t* wg_slm = nullptr;
  // MXFP4 on 16-column subgroups (moe_gate_up_store_mxfp4_reg): row 0 of the
  // packed surface and the tile's first row in it, for its 2D block stores;
  // slm is then the workgroup's scratch (kGateUpQuantScratch dwords).
  uint8_t* q0 = nullptr;
  int row = 0;
};

// e2m1 via the Xe3p dnscl instruction, SIMD16 form of
// vllm::mxfp4::dnscl_bf16x8_to_e2m1: per lane, four dwords of two bf16 each
// (values 0..7 in order) -> one dword of eight packed e2m1 codes.
CUTE_DEVICE uint32_t
gate_up_dnscl_bf16x8_to_e2m1(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
#if defined(__SYCL_DEVICE_ONLY__)
  uint32_t dst;
  asm("{\n"
      ".decl OUT_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl A_UD   v_type=G type=UD num_elts=16 alias=<%1,0>\n"
      ".decl B_UD   v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl C_UD   v_type=G type=UD num_elts=16 alias=<%3,0>\n"
      ".decl D_UD   v_type=G type=UD num_elts=16 alias=<%4,0>\n"
      ".decl T0_UD  v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl T1_UD  v_type=G type=UD num_elts=16 align=wordx32\n"
      "dnscl.bftoe2m1.mode0.rne (M1_NM, 16) T0_UD.0 A_UD.0 C_UD.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1_NM, 16) T1_UD.0 B_UD.0 D_UD.0 %%null.0\n"
      "or (M1_NM, 16) OUT_UD(0,0)<1> T0_UD(0,0)<1;1,0> T1_UD(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(a), "rw"(b), "rw"(c), "rw"(d));
  return dst;
#else
  (void)a;
  (void)b;
  (void)c;
  (void)d;
  return 0;
#endif
}

// exp2(ceil(log2(x))) and its reciprocal from the exponent bits
// (vllm::mxfp4::pow2_ceil_scale; x = max(absmax / 6, eps) > 0).
CUTE_DEVICE float gate_up_pow2_ceil_scale(float x, float& inv_scale) {
  const uint32_t xb = sycl::bit_cast<uint32_t>(x);
  const uint32_t e = (xb >> 23) + ((xb & 0x007FFFFFu) != 0u);
  float y_s;
  if (xb >= 0x00800000u && e <= 253u) {
    y_s = sycl::bit_cast<float>(e << 23);
    inv_scale = sycl::bit_cast<float>((254u - e) << 23);
  } else {
    const bool tiny = xb < 0x00800000u;
    const uint32_t sb = sycl::bit_cast<uint32_t>(tiny ? x * 0x1p64f : x);
    const uint32_t se =
        sycl::min((sb >> 23) + ((sb & 0x007FFFFFu) != 0u), 255u);
    y_s = sycl::bit_cast<float>(se << 23) * (tiny ? 0x1p-64f : 1.0f);
    if (sycl::isnan(x)) y_s = x;
    inv_scale = 1.0f / y_s;
  }
  return y_s;
}

// MXFP4 output quantization for the half-width kernel (each subgroup owns one
// 32-column group: SG_N == 32). The column-per-lane accumulator is
// staged as bf16 rows in SLM and read back row-major: lane L then owns half
// h = L % 2 (16 columns) of one row, so the 32-column absmax is a 16-value
// in-lane max plus one xor-1 shuffle, the scale is pure bit math, and the
// e2m1 conversion is two dnscl per 8 values. Same numerics as the reference
// quant (bf16 values; for a bf16 x and a power-of-two 1/scale, x * inv is
// exact in bf16 so its upper 16 bits feed dnscl without rounding).
template <class Geometry, class AccTensor>
CUTE_DEVICE void moe_gate_up_store_mxfp4_slm(
    AccTensor& acc, GateUpQuantD const& qd, int sg_id, int wg_n) {
  constexpr int SG_M = Geometry::SG_M;
  static_assert(Geometry::SG_N == 32, "MXFP4 store: one 32-column group a SG");
  static_assert(SG_M % 8 == 0, "MXFP4 store: 2*SG_M row halves over 16 lanes");
  constexpr float kFp4Max = 6.0f;
  constexpr float kEps = 1e-10f;

  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int lane = int(sg.get_local_linear_id());
  const int m0 = (sg_id / Geometry::SG_NUMS_N) * SG_M;
  const int n0 =
      wg_n * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * Geometry::SG_N;
  // An N tile can run past inter (the 128-wide Tiny tiles at inter 320): the
  // bf16 D store is clipped by D's shape, but these raw stores are not, and a
  // group past inter would land in the next row and the next scale column.
  // inter % 32 == 0, so a subgroup's group is wholly in or out (uniform).
  if (n0 >= qd.inter) return;
  uint16_t* slm = qd.slm;

  // 1) Stage: row sm, column sn*16 + lane.
  CUTLASS_PRAGMA_UNROLL
  for (int sn = 0; sn < 2; ++sn) {
    CUTLASS_PRAGMA_UNROLL
    for (int sm = 0; sm < SG_M; ++sm) {
      slm[sm * 32 + sn * 16 + lane] = sycl::bit_cast<uint16_t>(
          cutlass::bfloat16_t(float(acc(sn * SG_M + sm))));
    }
  }
  sycl::group_barrier(sg);

  // 2) Row-major quant: item = (row, half), 16 items per pass.
  const int64_t row_bytes = qd.inter / 2;
  uint8_t* q_base = qd.q + n0 / 2;
  uint8_t* s_col = qd.s + int64_t(n0 / 32) * qd.ld;
  const int h = lane & 1;
  CUTLASS_PRAGMA_UNROLL
  for (int pass = 0; pass < SG_M / 8; ++pass) {
    const int r = pass * 8 + (lane >> 1);
    const uint32_t* src =
        reinterpret_cast<const uint32_t*>(slm + r * 32 + h * 16);
    uint32_t w[8];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i)
      w[i] = src[i];
    float v[16];
    float amax = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i) {
      v[2 * i] = sycl::bit_cast<float>(w[i] << 16);
      v[2 * i + 1] = sycl::bit_cast<float>(w[i] & 0xFFFF0000u);
      amax = sycl::fmax(
          amax, sycl::fmax(sycl::fabs(v[2 * i]), sycl::fabs(v[2 * i + 1])));
    }
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
    float inv;
    const float ys =
        gate_up_pow2_ceil_scale(sycl::fmax(amax / kFp4Max, kEps), inv);
    uint32_t p[8];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i) {
      const float s0 =
          sycl::fmax(-kFp4Max, sycl::fmin(v[2 * i] * inv, kFp4Max));
      const float s1 =
          sycl::fmax(-kFp4Max, sycl::fmin(v[2 * i + 1] * inv, kFp4Max));
      p[i] = (sycl::bit_cast<uint32_t>(s1) & 0xFFFF0000u) |
             (sycl::bit_cast<uint32_t>(s0) >> 16);
    }
    const uint32_t o0 = gate_up_dnscl_bf16x8_to_e2m1(p[0], p[1], p[2], p[3]);
    const uint32_t o1 = gate_up_dnscl_bf16x8_to_e2m1(p[4], p[5], p[6], p[7]);
    const int row = m0 + r;
    if (row < qd.m) {
      uint32_t* dst = reinterpret_cast<uint32_t*>(
          q_base + int64_t(row) * row_bytes + h * 8);
      dst[0] = o0;
      dst[1] = o1;
      if (h == 0)
        s_col[row] = uint8_t((sycl::bit_cast<uint32_t>(ys) >> 23) & 0xFFu);
    }
  }

  const int last = qd.m - 1;
  if (qd.m <= Geometry::BLK_M && last >= m0 && last < m0 + SG_M &&
      lane < qd.pad)
    s_col[qd.m + lane] = 0;
  // The staging region is reused by this subgroup's next tile.
  sycl::group_barrier(sg);
}

// fp16 -> e4m3 via the Xe3 fcvt instruction, SIMD16 form of
// vllm::fp8::fcvt_half_e4m3 (fp8_quant_asm.h).
CUTE_DEVICE uint8_t gate_up_fcvt_half_e4m3(sycl::half h) {
#if defined(__SYCL_DEVICE_ONLY__)
  uint8_t dst;
  asm("{\n"
      ".decl IN_HF v_type=G type=HF num_elts=16 alias=<%1,0>\n"
      ".decl OUT_B v_type=G type=B  num_elts=16 alias=<%0,0>\n"
      "fcvt (M1_NM, 16) OUT_B(0,0)<1>  IN_HF(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(h));
  return dst;
#else
  (void)h;
  return 0;
#endif
}

// Fused MXFP8 (e4m3 + e8m0 per 32) output quantization for the general
// (32-subgroup) gate/up kernel, whose subgroups may own only 16 columns, so
// a 32-column group spans subgroups. The whole tile is staged in SLM:
//   1) every subgroup writes its bf16 values row-major into wg_slm
//      (BLK_M x BLK_N), workgroup barrier;
//   2) all threads quantize (row, group, half) items: two adjacent lanes own
//      the 16 + 16 values of one group (in-lane absmax + one xor shuffle);
//   3) workgroup barrier so the next tile may reuse the staging tile.
// Numerics match per_token_group_quant_mxfp8_kernel on the bf16 activation:
// absmax = max(eps, |x|), scale = pow2_ceil(max(absmax / 448, 1/(448*512))),
// clamp(x * inv, +-448) -> fp16 (exact) -> fcvt e4m3.
// Must be called by every thread of the workgroup (uniform control flow).
template <class Geometry, class AccTensor>
CUTE_DEVICE void moe_gate_up_store_mxfp8_wg(
    AccTensor& acc, GateUpQuantD const& qd, int sg_id, int wg_n) {
  constexpr int BLK_M = Geometry::BLK_M;
  constexpr int BLK_N = Geometry::BLK_N;
  constexpr int SG_M = Geometry::SG_M;
  constexpr int SG_N = Geometry::SG_N;
  constexpr int kThreads = Geometry::SG_NUMS_M * Geometry::SG_NUMS_N * 16;
  constexpr int kGroupsPerRow = BLK_N / 32;
  static_assert(SG_N % 16 == 0 && SG_M % 8 == 0, "MXFP8 store: whole atoms");
  static_assert(BLK_N % 32 == 0, "MXFP8 store: whole 32-column groups");
  constexpr float kFp8Max = 448.0f;
  constexpr float kMinScale = 1.0f / (448.0f * 512.0f);
  constexpr float kEps = 1e-10f;  // quant_mxfp_act_xpu's eps

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int lane = int(sg.get_local_linear_id());
  const int tid = int(item.get_local_linear_id());
  uint16_t* tile = qd.wg_slm;

  // 1) Stage: fragment index sn * SG_M + sm is (row sm, atom sn).
  {
    const int m0 = (sg_id / Geometry::SG_NUMS_N) * SG_M;
    const int n0 = (sg_id % Geometry::SG_NUMS_N) * SG_N;
    CUTLASS_PRAGMA_UNROLL
    for (int sn = 0; sn < SG_N / 16; ++sn) {
      CUTLASS_PRAGMA_UNROLL
      for (int sm = 0; sm < SG_M; ++sm) {
        tile[(m0 + sm) * BLK_N + n0 + sn * 16 + lane] =
            sycl::bit_cast<uint16_t>(
                cutlass::bfloat16_t(float(acc(sn * SG_M + sm))));
      }
    }
  }
  sycl::group_barrier(item.get_group());

  // 2) Quantize. Not unrolled: the epilogue runs right after a mainloop that
  // fills the 512-register file, and unrolled passes let the scheduler hoist
  // several passes' SLM loads at once, which spilled ~19 KB and made IGC fall
  // back to a slow private-memory recompile.
  // Only the tile's valid rows (< m) and groups (< inter) are numbered, so no
  // pass is spent on padding (a 256-wide N tile at inter 320 holds 64 valid
  // columns). In isolation a full-row numbering (all groups, padding
  // predicated off) avoids SLM bank conflicts and is faster, but in this
  // kernel it measured ~380 us slower on the N192 / N256 tiles of
  // tokens=32768, inter=320, E=512, which do not even run this path: it
  // changes the whole kernel's code generation. Keep this form.
  const int col_base = wg_n * BLK_N;
  const int64_t row_bytes = qd.inter;
  const int valid_rows = qd.m < BLK_M ? qd.m : BLK_M;
  const int valid_groups_raw = (qd.inter - col_base) / 32;
  const int valid_groups =
      valid_groups_raw < kGroupsPerRow ? valid_groups_raw : kGroupsPerRow;
  const int items = valid_rows * valid_groups * 2;
  // grp / valid_groups without an integer divide: valid_groups <= 16 and
  // grp < 2^16, so a ceil(2^32 / d) multiply-high is exact.
  const uint64_t div_magic =
      (uint64_t(1) << 32) / uint64_t(valid_groups > 0 ? valid_groups : 1) + 1;
#pragma unroll 1
  for (int base = 0; base < items; base += kThreads) {
    // Every lane runs the pass (the xor shuffle needs the full subgroup);
    // lanes past the end work on the last item and do not store.
    const int it_raw = base + tid;
    const bool active = it_raw < items;
    const int it = active ? it_raw : items - 1 - (tid & 1 ^ (items - 1) & 1);
    const int h = it & 1;
    const int grp = it >> 1;
    const int r = int((uint64_t(grp) * div_magic) >> 32);
    const int g = grp - r * valid_groups;
    const uint32_t* src =
        reinterpret_cast<const uint32_t*>(tile + r * BLK_N + g * 32 + h * 16);
    float v[16];
    float amax = kEps;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i) {
      const uint32_t w = src[i];
      v[2 * i] = sycl::bit_cast<float>(w << 16);
      v[2 * i + 1] = sycl::bit_cast<float>(w & 0xFFFF0000u);
      amax = sycl::fmax(
          amax, sycl::fmax(sycl::fabs(v[2 * i]), sycl::fabs(v[2 * i + 1])));
    }
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
    float inv;
    const float ys =
        gate_up_pow2_ceil_scale(sycl::fmax(amax / kFp8Max, kMinScale), inv);
    uint32_t o[4];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i) {
      uint32_t word = 0;
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j) {
        const float x =
            sycl::fmax(-kFp8Max, sycl::fmin(v[4 * i + j] * inv, kFp8Max));
        word |= uint32_t(gate_up_fcvt_half_e4m3(sycl::half(x))) << (8 * j);
      }
      o[i] = word;
    }
    if (active) {
      const int col = col_base + g * 32 + h * 16;
      uint32_t* dst =
          reinterpret_cast<uint32_t*>(qd.q + int64_t(r) * row_bytes + col);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i)
        dst[i] = o[i];
      if (h == 0)
        qd.s[int64_t(col / 32) * qd.ld + r] =
            uint8_t((sycl::bit_cast<uint32_t>(ys) >> 23) & 0xFFu);
    }
  }

  // Zero each group's M padding on the expert's last tile.
  if (qd.m <= BLK_M && tid < kGroupsPerRow * 4) {
    const int g = tid / 4, p = tid % 4;
    const int col = col_base + g * 32;
    if (p < qd.pad && col < qd.inter)
      qd.s[int64_t(col / 32) * qd.ld + qd.m + p] = 0;
  }
  // 3) The next tile reuses the staging tile.
  sycl::group_barrier(item.get_group());
}

// MXFP8 output quantization fully in registers, for tiles whose subgroups
// own whole 32-column groups (SG_N % 32 == 0: the general kernel's Normal
// N192 / N256 tiles). Per 8-row chunk the 32-column absmax of each row is a
// transposed butterfly (lane L then owns row 4*b3 + 2*b2 + b1), the owner
// computes the row's scale, and every element is quantized in place
// (bf16 -> scale/clamp -> fp16 -> fcvt e4m3, the reference numerics). The
// codes go into a 1-byte fragment in the accumulator's layout and out
// through the regular block-2D D store typed e4m3. No SLM, no barriers.
template <class Geometry, class AccTensor, class GDTensor, class TiledMMA>
CUTE_DEVICE void moe_gate_up_store_mxfp8_reg(
    AccTensor& acc,
    GateUpQuantD const& qd,
    GDTensor const& gD,
    TiledMMA const& mma,
    int local_id,
    int sg_id,
    int wg_n) {
  constexpr int SG_M = Geometry::SG_M;
  constexpr int SG_N = Geometry::SG_N;
  static_assert(SG_N % 32 == 0 && SG_M % 8 == 0, "whole groups and atoms");
  constexpr float kFp8Max = 448.0f;
  constexpr float kMinScale = 1.0f / (448.0f * 512.0f);
  constexpr float kEps = 1e-10f;

  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int lane = int(sg.get_local_linear_id());
  const int m0 = (sg_id / Geometry::SG_NUMS_N) * SG_M;
  const int n0 = wg_n * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * SG_N;
  const int own_row =
      ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
  // The e4m3 codes in the accumulator's (logical and register) layout, so
  // reorder() maps them to the D-store fragment exactly as it maps the
  // accumulator. 1 byte a value: the accumulator stays read-only and can die
  // early (writing it back spilled ~17 KB).
  auto q8 = make_subgroup_tensor(
      make_tensor<cutlass::float_e4m3_t>(acc.layout()), acc.tv_layout());

  CUTLASS_PRAGMA_UNROLL
  for (int grp = 0; grp < SG_N / 32; ++grp) {
    const int col = n0 + grp * 32;
    const bool grp_valid = col < qd.inter;  // uniform
    uint8_t* s_col = qd.s + int64_t(col / 32) * qd.ld;
    const int a0 = (2 * grp) * SG_M, a1 = (2 * grp + 1) * SG_M;
    CUTLASS_PRAGMA_UNROLL
    for (int sm = 0; sm < SG_M; sm += 8) {
      float a[8], v[2][8];
      CUTLASS_PRAGMA_UNROLL
      for (int r = 0; r < 8; ++r) {
        // Quantize the bf16 activation, as the non-fused path does. The
        // accumulator is only read: writing it back made IGC keep both
        // accumulators in private memory.
        v[0][r] = float(cutlass::bfloat16_t(float(acc(a0 + sm + r))));
        v[1][r] = float(cutlass::bfloat16_t(float(acc(a1 + sm + r))));
        a[r] = sycl::fmax(
            kEps, sycl::fmax(sycl::fabs(v[0][r]), sycl::fabs(v[1][r])));
      }
      // Transposed butterfly: lanes L and L^h exchange the same row slot and
      // the lower-half lane keeps the lower rows. Each step reduces both
      // halves, then selects; selecting a[r] vs a[r + h] *before* the shuffle
      // lets LLVM fold it into a runtime-indexed load, which puts the array
      // (and then both accumulators) in private memory.
      {
        const bool up = (lane & 8) != 0;
        CUTLASS_PRAGMA_UNROLL
        for (int r = 0; r < 4; ++r) {
          const float lo =
              sycl::fmax(a[r], sycl::permute_group_by_xor(sg, a[r], 8));
          const float hi =
              sycl::fmax(a[r + 4], sycl::permute_group_by_xor(sg, a[r + 4], 8));
          a[r] = up ? hi : lo;
        }
      }
      {
        const bool up = (lane & 4) != 0;
        CUTLASS_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
          const float lo =
              sycl::fmax(a[r], sycl::permute_group_by_xor(sg, a[r], 4));
          const float hi =
              sycl::fmax(a[r + 2], sycl::permute_group_by_xor(sg, a[r + 2], 4));
          a[r] = up ? hi : lo;
        }
      }
      {
        const bool up = (lane & 2) != 0;
        const float lo =
            sycl::fmax(a[0], sycl::permute_group_by_xor(sg, a[0], 2));
        const float hi =
            sycl::fmax(a[1], sycl::permute_group_by_xor(sg, a[1], 2));
        a[0] = up ? hi : lo;
      }
      const float amax =
          sycl::fmax(a[0], sycl::permute_group_by_xor(sg, a[0], 1));
      float inv_own;
      const float ys = gate_up_pow2_ceil_scale(
          sycl::fmax(amax / kFp8Max, kMinScale), inv_own);
      const int srow = m0 + sm + own_row;
      if (grp_valid && (lane & 1) == 0 && srow < qd.m)
        s_col[srow] = uint8_t((sycl::bit_cast<uint32_t>(ys) >> 23) & 0xFFu);
      CUTLASS_PRAGMA_UNROLL
      for (int r = 0; r < 8; ++r) {
        const int owner = ((r >> 2) & 1) * 8 + ((r >> 1) & 1) * 4 + (r & 1) * 2;
        const float inv = sycl::group_broadcast(sg, inv_own, owner);
        CUTLASS_PRAGMA_UNROLL
        for (int t = 0; t < 2; ++t) {
          const float x =
              sycl::fmax(-kFp8Max, sycl::fmin(v[t][r] * inv, kFp8Max));
          const uint8_t b = gate_up_fcvt_half_e4m3(sycl::half(x));
          q8((t ? a1 : a0) + sm + r) = cutlass::float_e4m3_t::bitcast(b);
        }
      }
    }
    const int last = qd.m - 1;
    if (grp_valid && qd.m <= Geometry::BLK_M && last >= m0 &&
        last < m0 + SG_M && lane < qd.pad)
      s_col[qd.m + lane] = 0;
  }

  // Block-2D store of the (exactly representable) e4m3 values; D's shape
  // clips rows >= m and columns >= inter.
  auto mQ = make_tensor(
      make_gmem_ptr(reinterpret_cast<cutlass::float_e4m3_t*>(qd.q)),
      make_layout(
          make_shape(qd.m, qd.inter), make_stride(int64_t(qd.inter), _1{})));
  auto tiled_copy = get_block_2d_copy_D<void>(mma, mQ);
  auto thr_copy = tiled_copy.get_slice(local_id);
  auto frag = thr_copy.partition_sg_fragment_S(gD);
  reorder(q8, frag);
  copy(tiled_copy, frag, thr_copy.partition_D(gD));
}

// Shared fused epilogue: optional bias, optional SwiGLU clamp, the gate/up
// activation, and the inter-wide store. tCrC1/tCrC2 are the gate/up
// accumulators; the activated value overwrites tCrC1.
//
// QuantD writes MXFP4 (packed e2m1 + e8m0 scales, see GateUpQuantD) instead
// of the bf16 D.
template <
    class Cfg,
    MoEActivationType Act,
    bool HasClamp,
    class Geometry,
    bool QuantD = false,
    // MXFP4 on 16-column subgroups: moe_gate_up_store_mxfp4_reg's SkipDead.
    bool QuantSkipDead = false,
    class AccTensor,
    class DTensor,
    class GDTensor,
    class BiasT,
    class TiledMMA>
CUTE_DEVICE void moe_gate_up_epilogue(
    AccTensor& tCrC1,
    AccTensor& tCrC2,
    DTensor& D,
    GDTensor const& gD,
    TiledMMA const& mma,
    int local_id,
    int sg_id,
    int wg_n,
    int gemm_n,
    BiasT const* bias,
    bool has_bias,
    float clamp_limit,
    GateUpQuantD const& quant_d = GateUpQuantD{}) {
  if (has_bias && bias != nullptr) {
    constexpr int ATOM_N = Geometry::SG_NUMS_N;
    constexpr int SG_M = Geometry::SG_M;
    constexpr int SG_N = Geometry::SG_N;
    constexpr int sg_local_range = 16;
    const int sg_local_n_coord = sg_id % ATOM_N;
    const int n_sg_start = wg_n * Geometry::BLK_N + sg_local_n_coord * SG_N;
    const int sg_local_id = int(cutlass::get_sub_group_local_id());
    CUTLASS_PRAGMA_UNROLL
    for (int sn = 0; sn < SG_N / sg_local_range; ++sn) {
      const int col = sn * sg_local_range + sg_local_id;
      const float b1 = float(bias[n_sg_start + col]);
      const float b2 = float(bias[gemm_n + n_sg_start + col]);
      CUTLASS_PRAGMA_UNROLL
      for (int sm = 0; sm < SG_M; ++sm) {
        tCrC1(sn * SG_M + sm) += b1;
        tCrC2(sn * SG_M + sm) += b2;
      }
    }
  }

  if constexpr (HasClamp) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < int(tCrC1.size()); ++i) {
      tCrC1(i) = sycl::fmin(tCrC1(i), clamp_limit);
      tCrC2(i) = sycl::fmax(tCrC2(i), -clamp_limit);
      tCrC2(i) = sycl::fmin(tCrC2(i), clamp_limit);
    }
  }

  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < int(tCrC1.size()); ++i) {
    tCrC1(i) = moe_apply_activation<Act>(tCrC1(i), tCrC2(i));
  }

  using StoreCache = typename Cfg::StoreCache;
  if constexpr (QuantD) {
    // The output takes the activation format of the recipe: e2m1 for MXFP4,
    // e4m3 for MXFP8 and W4A8.
    if constexpr (sizeof_bits_v<typename Cfg::ElementA> == 4) {
      if constexpr (Geometry::SG_N == 32)
        moe_gate_up_store_mxfp4_slm<Geometry>(tCrC1, quant_d, sg_id, wg_n);
      else
        moe_gate_up_store_mxfp4_reg<Geometry, QuantSkipDead>(
            tCrC1, quant_d, sg_id, wg_n);
    } else if constexpr (Geometry::SG_N % 32 == 0 && Geometry::SG_M % 8 == 0)
      moe_gate_up_store_mxfp8_reg<Geometry>(
          tCrC1, quant_d, gD, mma, local_id, sg_id, wg_n);
    else
      moe_gate_up_store_mxfp8_wg<Geometry>(tCrC1, quant_d, sg_id, wg_n);
  } else {
    moe_gate_up_store<StoreCache>(tCrC1, D, gD, mma, local_id);
  }
}

// Fused gate/up tile GEMM (plain 16-bit and per-tensor FP8). B1/B2 are each
// (N,K) at the halved inter tile width; D is the activated (M,N) output. For
// Fp8Tensor, sa_ptr/sb_ptr are the global A and per-expert B scalars (gate and
// up share one B scale), folded once after the K loop; ignored for 16-bit.
template <
    class Cfg,
    MoEActivationType Act,
    bool HasClamp,
    class ATensor,
    class B1Tensor,
    class B2Tensor,
    class DTensor,
    class BiasT,
    class TiledMMA>
CUTE_DEVICE void moe_greedy_gemm_gate_up(
    ATensor const& A,
    B1Tensor const& B1,
    B2Tensor const& B2,
    DTensor& D,
    BiasT const* bias,  // fp32 [total_M, 2*inter], already row-offset
    int gemm_n,         // inter (one half of the 2*inter weight width)
    int wg_n,
    TiledMMA const& mma,
    bool has_bias,
    float clamp_limit,
    const float* sa_ptr = nullptr,
    const float* sb_ptr = nullptr) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = int(item.get_local_linear_id());

  auto wg_tile = mma.tile_mnk();

  Tensor cA = make_identity_tensor(A.shape());   // (M,K)
  Tensor cB = make_identity_tensor(B1.shape());  // (N,K)
  Tensor cD = make_identity_tensor(D.shape());   // (M,N)

  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(_0{}, _));
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
  Tensor gD =
      local_tile(cD, wg_tile, make_coord(_0{}, wg_n, 0), Step<_1, _1, X>{});

  auto thr_mma = mma.get_slice(local_id);

  auto tiled_copy_a = get_block_2d_copy_A<void>(mma, A);
  auto tiled_copy_b1 = get_block_2d_copy_B<void>(mma, B1);
  auto tiled_copy_b2 = get_block_2d_copy_B<void>(mma, B2);

  auto thr_copy_a = tiled_copy_a.get_slice(local_id);
  auto thr_copy_b1 = tiled_copy_b1.get_slice(local_id);
  auto thr_copy_b2 = tiled_copy_b2.get_slice(local_id);

  using Geometry = detail::MoESubgroupShape<TiledMMA, decltype(wg_tile)>;
  constexpr bool kPrepackedB = Cfg::PrepackB;
  static_assert(
      !kPrepackedB ||
          std::is_same_v<typename Cfg::ElementB, typename Cfg::ElementMma>,
      "prepacked B needs weights the MMA consumes without conversion");
  using PrepackedB = PrepackedBLoaderFor<
      Cfg,
      Geometry::SG_N,
      Geometry::BLK_K,
      Geometry::SG_NUMS_M,
      Geometry::BLK_M,
      Geometry::BLK_N,
      Geometry::SG_NUMS_M * Geometry::SG_NUMS_N>;

  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB1 =
      PrepackedB::make_fragment(thr_mma.partition_sg_fragment_B(gB(_, _, 0)));
  auto tCrB2 =
      PrepackedB::make_fragment(thr_mma.partition_sg_fragment_B(gB(_, _, 0)));
  auto tCrC1 = thr_mma.partition_sg_fragment_C(gD);
  auto tCrC2 = thr_mma.partition_sg_fragment_C(gD);

  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB1 = thr_copy_b1.partition_sg_fragment_D(gB(_, _, 0));
  auto tBrB2 = thr_copy_b2.partition_sg_fragment_D(gB(_, _, 0));

  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB1 = thr_copy_b1.partition_S(gB);
  Tensor tBgB2 = thr_copy_b2.partition_S(gB);

  auto prefetch_a = make_block_2d_prefetch(tiled_copy_a);
  auto prefetch_b1 = make_block_2d_prefetch(tiled_copy_b1);
  auto prefetch_b2 = make_block_2d_prefetch(tiled_copy_b2);

  auto thr_prefetch_A = prefetch_a.get_slice(local_id);
  auto thr_prefetch_B1 = prefetch_b1.get_slice(local_id);
  auto thr_prefetch_B2 = prefetch_b2.get_slice(local_id);

  auto pAgA = thr_prefetch_A.partition_S(gA);
  auto pBgB1 = thr_prefetch_B1.partition_S(gB);
  auto pBgB2 = thr_prefetch_B2.partition_S(gB);

  const int sg_id = int(cutlass::get_sub_group_id());
  const int n_sg_base =
      wg_n * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * Geometry::SG_N;
  // Prepacked B is one 2*inter-wide image per expert (gate in [0,inter), up in
  // [inter,2*inter)); both loaders read the same base (B1.data()) at full width
  // and the up loader shifts its N origin by `inter`.
  const int full_n = 2 * gemm_n;  // 2*inter
  const int sg_m = sg_id / Geometry::SG_NUMS_N;
  PrepackedB prepacked_b1(
      raw_pointer_cast(B1.data()),
      full_n,
      int(shape<1>(B1)),
      n_sg_base,
      sg_m,
      wg_n * Geometry::BLK_N,
      sg_id);
  PrepackedB prepacked_b2(
      raw_pointer_cast(B1.data()),
      full_n,
      int(shape<1>(B1)),
      gemm_n + n_sg_base,
      sg_m,
      gemm_n + wg_n * Geometry::BLK_N,
      sg_id);

  clear(tCrC1);
  clear(tCrC2);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  constexpr int prefetch_dist =
      kPrepackedB && Cfg::PrepackStages ? Cfg::PrepackStages : Cfg::Stages;
  const int k_tile_count = ceil_div(int(shape<1>(A)), int(get<2>(wg_tile)));
  int prefetch_k = 0;

  CUTE_UNROLL
  for (; prefetch_k < prefetch_dist; prefetch_k++) {
    prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
    if constexpr (kPrepackedB) {
      prepacked_b1.prefetch(prefetch_k);
      prepacked_b2.prefetch(prefetch_k);
    } else {
      prefetch(prefetch_b1, pBgB1(_, _, _, prefetch_k));
      prefetch(prefetch_b2, pBgB2(_, _, _, prefetch_k));
    }
  }

  for (int k_tile = 0; k_tile < k_tile_count; k_tile++, prefetch_k++) {
    barrier_arrive(barrier_scope);

    copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);
    if constexpr (kPrepackedB) {
      prepacked_b1.load(k_tile, tCrB1);
      prepacked_b2.load(k_tile, tCrB2);
    } else {
      copy(tiled_copy_b1, tBgB1(_, _, _, k_tile), tBrB1);
      copy(tiled_copy_b2, tBgB2(_, _, _, k_tile), tBrB2);
    }

    if (prefetch_k < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
      if constexpr (kPrepackedB) {
        prepacked_b1.prefetch(prefetch_k);
        prepacked_b2.prefetch(prefetch_k);
      } else {
        prefetch(prefetch_b1, pBgB1(_, _, _, prefetch_k));
        prefetch(prefetch_b2, pBgB2(_, _, _, prefetch_k));
      }
    }

    reorder(tArA, tCrA);
    if constexpr (!kPrepackedB) {
      reorder(tBrB1, tCrB1);
      reorder(tBrB2, tCrB2);
    }

    cute::gemm(mma, tCrA, tCrB1, tCrC1);
    cute::gemm(mma, tCrA, tCrB2, tCrC2);

    barrier_wait(barrier_scope);
  }

  // Per-tensor FP8: one global A scalar x one per-expert B scalar, folded once
  // after the K loop. Gate and up share the same B scale (whole w13 has one
  // per-tensor scale).
  if constexpr (Cfg::ScaleKind == MoEScaleKind::Fp8Tensor) {
    const float scaleAB =
        (sa_ptr ? sa_ptr[0] : 1.0f) * (sb_ptr ? sb_ptr[0] : 1.0f);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < int(tCrC1.size()); ++i) {
      tCrC1(i) *= scaleAB;
      tCrC2(i) *= scaleAB;
    }
  }

  moe_gate_up_epilogue<Cfg, Act, HasClamp, Geometry>(
      tCrC1,
      tCrC2,
      D,
      gD,
      mma,
      local_id,
      sg_id,
      wg_n,
      gemm_n,
      bias,
      has_bias,
      clamp_limit);
}

// Fused gate/up tile GEMM, MXBlock scales (MXFP8 / MXFP4 / W4A8). e8m0 block
// scales applied in-silicon by the DPAS. A-scale is shared; SB1/SB2 are the
// gate/up N halves of the 2*inter-wide weight scale surface.
template <
    class Cfg,
    class ScaleCopyA,
    class ScaleCopyB,
    MoEActivationType Act,
    bool HasClamp,
    // Per-K-tile workgroup barrier. The plain MXFP4 prefill kernel drops it
    // on its wide tiles (Cfg::WideTileBarrierFree); the half-width fused
    // launcher does the same. ScaleCopyA/B may be void: the aligned (direct)
    // scale pipeline of the plain Aligned store.
    bool Barrier = true,
    // Fused MXFP4 output quantization, see moe_gate_up_store_mxfp4.
    bool QuantD = false,
    bool QuantSkipDead = false,
    class ATensor,
    class B1Tensor,
    class B2Tensor,
    class SATensor,
    class SBTensor,
    class DTensor,
    class BiasT,
    class TiledMMA>
CUTE_DEVICE void moe_greedy_gemm_gate_up_mxblock(
    ATensor const& A,
    B1Tensor const& B1,
    B2Tensor const& B2,
    SATensor const& SA,
    SBTensor const& SB1,
    SBTensor const& SB2,
    DTensor& D,
    BiasT const* bias,
    int gemm_n,
    int wg_n,
    TiledMMA const& mma,
    bool has_bias,
    float clamp_limit,
    GateUpQuantD const& quant_d = GateUpQuantD{}) {
  namespace coll = cutlass::gemm::collective;
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = int(item.get_local_linear_id());
  auto wg_tile = mma.tile_mnk();

  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B1.shape());
  Tensor cD = make_identity_tensor(D.shape());
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(_0{}, _));
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
  Tensor gD =
      local_tile(cD, wg_tile, make_coord(_0{}, wg_n, 0), Step<_1, _1, X>{});

  auto thr_mma = mma.get_slice(local_id);
  auto tiled_copy_a = get_block_2d_copy_A<void>(mma, A);
  auto tiled_copy_b1 = get_block_2d_copy_B<void>(mma, B1);
  auto tiled_copy_b2 = get_block_2d_copy_B<void>(mma, B2);
  auto thr_copy_a = tiled_copy_a.get_slice(local_id);
  auto thr_copy_b1 = tiled_copy_b1.get_slice(local_id);
  auto thr_copy_b2 = tiled_copy_b2.get_slice(local_id);

  using Geometry = detail::MoESubgroupShape<TiledMMA, decltype(wg_tile)>;
  constexpr bool kPrepackedB = Cfg::PrepackB;
  // W4A8: 4-bit B is narrower than the MMA's bf16, so the prepacked
  // load lands in tBrB{1,2} and cute::dequantize_b converts it into tCrB{1,2}
  // for both gate and up.
  constexpr bool kConvertB = sizeof_bits_v<typename Cfg::ElementB> <
                             sizeof_bits_v<typename Cfg::ElementMma>;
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
  auto tCrB1 =
      PrepackedB::make_fragment(thr_mma.partition_sg_fragment_B(gB(_, _, 0)));
  auto tCrB2 =
      PrepackedB::make_fragment(thr_mma.partition_sg_fragment_B(gB(_, _, 0)));
  auto tCrC1 = thr_mma.partition_sg_fragment_C(gD);
  auto tCrC2 = thr_mma.partition_sg_fragment_C(gD);

  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB1 = thr_copy_b1.partition_sg_fragment_D(gB(_, _, 0));
  auto tBrB2 = thr_copy_b2.partition_sg_fragment_D(gB(_, _, 0));
  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB1 = thr_copy_b1.partition_S(gB);
  Tensor tBgB2 = thr_copy_b2.partition_S(gB);

  auto prefetch_a = make_block_2d_prefetch(tiled_copy_a);
  auto prefetch_b1 = make_block_2d_prefetch(tiled_copy_b1);
  auto prefetch_b2 = make_block_2d_prefetch(tiled_copy_b2);
  auto pAgA = prefetch_a.get_slice(local_id).partition_S(gA);
  auto pBgB1 = prefetch_b1.get_slice(local_id).partition_S(gB);
  auto pBgB2 = prefetch_b2.get_slice(local_id).partition_S(gB);

  const int sg_id = int(cutlass::get_sub_group_id());
  const int n_sg_base =
      wg_n * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * Geometry::SG_N;
  const int full_n = 2 * gemm_n;
  const int sg_m = sg_id / Geometry::SG_NUMS_N;
  PrepackedB prepacked_b1(
      raw_pointer_cast(B1.data()),
      full_n,
      int(shape<1>(B1)),
      n_sg_base,
      sg_m,
      wg_n * Geometry::BLK_N,
      sg_id);
  PrepackedB prepacked_b2(
      raw_pointer_cast(B1.data()),
      full_n,
      int(shape<1>(B1)),
      gemm_n + n_sg_base,
      sg_m,
      gemm_n + wg_n * Geometry::BLK_N,
      sg_id);

  clear(tCrC1);
  clear(tCrC2);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  constexpr int prefetch_dist =
      kPrepackedB && Cfg::PrepackStages ? Cfg::PrepackStages : Cfg::Stages;
  const int k_tile_count = ceil_div(int(shape<1>(A)), int(get<2>(wg_tile)));
  int prefetch_k = 0;

  // -- MXBlock scale setup (mirrors mainline moe_greedy_gemm) ----------------
  using ElementScaleA = typename Cfg::ElementScaleA;
  using ElementScaleB = typename Cfg::ElementScaleB;
  constexpr int GroupK = Cfg::ScaleBlock;
  constexpr int MMA_K = Geometry::MMA_K;
  constexpr int SG_M = Geometry::SG_M;
  constexpr int SG_N = Geometry::SG_N;
  constexpr int SG_K = Geometry::SG_K;
  constexpr int k_reload_factor = cute::max(GroupK / Geometry::BLK_K, 1);

  using GemmIterM = Int<decltype(size<1>(tCrA.shape()))::value>;
  using GemmIterN = Int<decltype(size<1>(tCrB1.shape()))::value>;
  using GemmIterK = Int<decltype(size<2>(tCrB1.shape()))::value>;

  const int m_coord = (sg_id / Geometry::SG_NUMS_N) * SG_M;
  const int n_coord =
      wg_n * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * SG_N;
  const int l_coord = 0;

  auto [tiled_copy_scaleA, copy_iter_scaleA, fragment_scaleA] =
      coll::make_scaled_copy<ScaleCopyA, ElementScaleA, SG_M, SG_K, GroupK>(
          SA, m_coord, l_coord, k_tile_count);
  auto [tiled_copy_scaleB1, copy_iter_scaleB1, fragment_scaleB1] =
      coll::make_scaled_copy<ScaleCopyB, ElementScaleB, SG_N, SG_K, GroupK>(
          SB1, n_coord, l_coord, k_tile_count);
  auto [tiled_copy_scaleB2, copy_iter_scaleB2, fragment_scaleB2] =
      coll::make_scaled_copy<ScaleCopyB, ElementScaleB, SG_N, SG_K, GroupK>(
          SB2, n_coord, l_coord, k_tile_count);
  auto [scale_m_offsets, scale_n_offsets, scale_ak_offsets, scale_bk_offsets] =
      coll::make_scaled_offsets<
          GemmIterM::value,
          GemmIterN::value,
          GemmIterK::value,
          MMA_K,
          GroupK,
          typename decltype(tiled_copy_scaleA)::BlockShape,
          typename decltype(tiled_copy_scaleB1)::BlockShape>();
  auto [tiled_prefetch_scaleA, prefetch_iter_scaleA] = coll::
      make_scaled_prefetch<decltype(tiled_copy_scaleA), SG_M, SG_K, GroupK>(
          tiled_copy_scaleA, m_coord, l_coord, k_tile_count);
  auto [tiled_prefetch_scaleB1, prefetch_iter_scaleB1] = coll::
      make_scaled_prefetch<decltype(tiled_copy_scaleB1), SG_N, SG_K, GroupK>(
          tiled_copy_scaleB1, n_coord, l_coord, k_tile_count);
  auto [tiled_prefetch_scaleB2, prefetch_iter_scaleB2] = coll::
      make_scaled_prefetch<decltype(tiled_copy_scaleB2), SG_N, SG_K, GroupK>(
          tiled_copy_scaleB2, n_coord, l_coord, k_tile_count);

  using scaleA_vec_t = cute::intel::
      vector_t<ElementScaleA, decltype(size(fragment_scaleA))::value>;
  using scaleB_vec_t = cute::intel::
      vector_t<ElementScaleB, decltype(size(fragment_scaleB1))::value>;

  CUTE_UNROLL
  for (; prefetch_k < prefetch_dist; prefetch_k++) {
    prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
    if constexpr (kPrepackedB) {
      prepacked_b1.prefetch(prefetch_k);
      prepacked_b2.prefetch(prefetch_k);
    } else {
      prefetch(prefetch_b1, pBgB1(_, _, _, prefetch_k));
      prefetch(prefetch_b2, pBgB2(_, _, _, prefetch_k));
    }
    prefetch(
        tiled_prefetch_scaleA,
        prefetch_iter_scaleA(_, _, _, prefetch_k / k_reload_factor));
    prefetch(
        tiled_prefetch_scaleB1,
        prefetch_iter_scaleB1(_, _, _, prefetch_k / k_reload_factor));
    prefetch(
        tiled_prefetch_scaleB2,
        prefetch_iter_scaleB2(_, _, _, prefetch_k / k_reload_factor));
  }

  for (int k_tile = 0; k_tile < k_tile_count; k_tile++, prefetch_k++) {
    if constexpr (Barrier) barrier_arrive(barrier_scope);

    copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);
    if constexpr (kPrepackedB && kConvertB) {
      // W4A8: load prepacked 4-bit B into the copy fragments; dequantize_b
      // converts them into the MMA fragments below.
      prepacked_b1.load(k_tile, tBrB1);
      prepacked_b2.load(k_tile, tBrB2);
    } else if constexpr (kPrepackedB) {
      prepacked_b1.load(k_tile, tCrB1);
      prepacked_b2.load(k_tile, tCrB2);
    } else {
      copy(tiled_copy_b1, tBgB1(_, _, _, k_tile), tBrB1);
      copy(tiled_copy_b2, tBgB2(_, _, _, k_tile), tBrB2);
    }
    copy(
        tiled_copy_scaleA,
        copy_iter_scaleA(_, _, _, k_tile / k_reload_factor),
        fragment_scaleA);
    copy(
        tiled_copy_scaleB1,
        copy_iter_scaleB1(_, _, _, k_tile / k_reload_factor),
        fragment_scaleB1);
    copy(
        tiled_copy_scaleB2,
        copy_iter_scaleB2(_, _, _, k_tile / k_reload_factor),
        fragment_scaleB2);

    if (prefetch_k < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
      if constexpr (kPrepackedB) {
        prepacked_b1.prefetch(prefetch_k);
        prepacked_b2.prefetch(prefetch_k);
      } else {
        prefetch(prefetch_b1, pBgB1(_, _, _, prefetch_k));
        prefetch(prefetch_b2, pBgB2(_, _, _, prefetch_k));
      }
      prefetch(
          tiled_prefetch_scaleA,
          prefetch_iter_scaleA(_, _, _, prefetch_k / k_reload_factor));
      prefetch(
          tiled_prefetch_scaleB1,
          prefetch_iter_scaleB1(_, _, _, prefetch_k / k_reload_factor));
      prefetch(
          tiled_prefetch_scaleB2,
          prefetch_iter_scaleB2(_, _, _, prefetch_k / k_reload_factor));
    }

    reorder(tArA, tCrA);
    if constexpr (kConvertB) {
      // W4A8: convert the prepacked 4-bit copy fragments into the MMA's bf16
      // fragments (gate and up), reading as B * 2^-6 (undone after the loop).
      dequantize_b<PrepackedB::kNBlocks, PrepackedB::kAtomsPerTile>(
          tBrB1, tCrB1);
      dequantize_b<PrepackedB::kNBlocks, PrepackedB::kAtomsPerTile>(
          tBrB2, tCrB2);
    } else if constexpr (!kPrepackedB) {
      reorder(tBrB1, tCrB1);
      reorder(tBrB2, tCrB2);
    }

    Tensor scaleA = make_tensor(
        recast<scaleA_vec_t>(fragment_scaleA).data(),
        make_layout(Shape<_1, GemmIterM, _1>{}, Stride<_1, _0, _0>{}));
    Tensor scaleB1 = make_tensor(
        recast<scaleB_vec_t>(fragment_scaleB1).data(),
        make_layout(Shape<_1, GemmIterN, _1>{}, Stride<_1, _0, _0>{}));
    Tensor scaleB2 = make_tensor(
        recast<scaleB_vec_t>(fragment_scaleB2).data(),
        make_layout(Shape<_1, GemmIterN, _1>{}, Stride<_1, _0, _0>{}));

    cute::gemm(
        mma,
        make_zip_tensor(tCrA, scaleA, scale_m_offsets, scale_ak_offsets),
        make_zip_tensor(tCrB1, scaleB1, scale_n_offsets, scale_bk_offsets),
        tCrC1);
    cute::gemm(
        mma,
        make_zip_tensor(tCrA, scaleA, scale_m_offsets, scale_ak_offsets),
        make_zip_tensor(tCrB2, scaleB2, scale_n_offsets, scale_bk_offsets),
        tCrC2);

    if constexpr (Barrier) barrier_wait(barrier_scope);
  }

  if constexpr (kConvertB) {
    // dequantize_b's bf16 image of B reads as B * 2^-6; undo it once on both
    // accumulators (AccumulatorScale = 2^6, exact). Mirrors
    // xe_moe_mainloop.hpp.
    using Dequantize =
        Xe_Dequantize_B<typename Cfg::ElementB, typename Cfg::ElementMma>;
    CUTE_UNROLL
    for (int i = 0; i < int(tCrC1.size()); ++i) {
      tCrC1(i) *= Dequantize::AccumulatorScale;
      tCrC2(i) *= Dequantize::AccumulatorScale;
    }
  }

  moe_gate_up_epilogue<Cfg, Act, HasClamp, Geometry, QuantD, QuantSkipDead>(
      tCrC1,
      tCrC2,
      D,
      gD,
      mma,
      local_id,
      sg_id,
      wg_n,
      gemm_n,
      bias,
      has_bias,
      clamp_limit,
      quant_d);
}

// Fused gate/up tile GEMM, FP8 128x128 block scales. e4m3 DPAS; fp32 scales
// are constant across a 128-K group, so the raw product accumulates into a
// scaler and is folded at group end. A-scale per-M-row (shared), B-scale per
// expert with gate N blocks [0,inter/128) and up [inter/128,2*inter/128).
template <
    class Cfg,
    MoEActivationType Act,
    bool HasClamp,
    class ATensor,
    class B1Tensor,
    class B2Tensor,
    class DTensor,
    class BiasT,
    class TiledMMA>
CUTE_DEVICE void moe_greedy_gemm_gate_up_fp8block(
    ATensor const& A,
    B1Tensor const& B1,
    B2Tensor const& B2,
    const float* SA,  // [total_M, K/128], row-offset to this tile's first row
    const float* SB,  // [expert][2*inter/128, K/128], expert-offset
    DTensor& D,
    BiasT const* bias,
    int gemm_n,
    int wg_n,
    TiledMMA const& mma,
    bool has_bias,
    float clamp_limit) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = int(item.get_local_linear_id());
  auto wg_tile = mma.tile_mnk();

  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B1.shape());
  Tensor cD = make_identity_tensor(D.shape());
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(_0{}, _));
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
  Tensor gD =
      local_tile(cD, wg_tile, make_coord(_0{}, wg_n, 0), Step<_1, _1, X>{});

  auto thr_mma = mma.get_slice(local_id);
  auto tiled_copy_a = get_block_2d_copy_A<void>(mma, A);
  auto tiled_copy_b1 = get_block_2d_copy_B<void>(mma, B1);
  auto tiled_copy_b2 = get_block_2d_copy_B<void>(mma, B2);
  auto thr_copy_a = tiled_copy_a.get_slice(local_id);
  auto thr_copy_b1 = tiled_copy_b1.get_slice(local_id);
  auto thr_copy_b2 = tiled_copy_b2.get_slice(local_id);

  using Geometry = detail::MoESubgroupShape<TiledMMA, decltype(wg_tile)>;
  constexpr bool kPrepackedB = Cfg::PrepackB;
  using PrepackedB = PrepackedBLoaderFor<
      Cfg,
      Geometry::SG_N,
      Geometry::BLK_K,
      Geometry::SG_NUMS_M,
      Geometry::BLK_M,
      Geometry::BLK_N,
      Geometry::SG_NUMS_M * Geometry::SG_NUMS_N>;

  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB1 =
      PrepackedB::make_fragment(thr_mma.partition_sg_fragment_B(gB(_, _, 0)));
  auto tCrB2 =
      PrepackedB::make_fragment(thr_mma.partition_sg_fragment_B(gB(_, _, 0)));
  auto tCrC1 = thr_mma.partition_sg_fragment_C(gD);
  auto tCrC2 = thr_mma.partition_sg_fragment_C(gD);
  auto scaler1 = make_tensor_like(tCrC1);
  auto scaler2 = make_tensor_like(tCrC2);

  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB1 = thr_copy_b1.partition_sg_fragment_D(gB(_, _, 0));
  auto tBrB2 = thr_copy_b2.partition_sg_fragment_D(gB(_, _, 0));
  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB1 = thr_copy_b1.partition_S(gB);
  Tensor tBgB2 = thr_copy_b2.partition_S(gB);

  auto prefetch_a = make_block_2d_prefetch(tiled_copy_a);
  auto prefetch_b1 = make_block_2d_prefetch(tiled_copy_b1);
  auto prefetch_b2 = make_block_2d_prefetch(tiled_copy_b2);
  auto pAgA = prefetch_a.get_slice(local_id).partition_S(gA);
  auto pBgB1 = prefetch_b1.get_slice(local_id).partition_S(gB);
  auto pBgB2 = prefetch_b2.get_slice(local_id).partition_S(gB);

  const int sg_id = int(cutlass::get_sub_group_id());
  const int n_sg_base =
      wg_n * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * Geometry::SG_N;
  const int full_n = 2 * gemm_n;
  const int sg_m = sg_id / Geometry::SG_NUMS_N;
  PrepackedB prepacked_b1(
      raw_pointer_cast(B1.data()),
      full_n,
      int(shape<1>(B1)),
      n_sg_base,
      sg_m,
      wg_n * Geometry::BLK_N,
      sg_id);
  PrepackedB prepacked_b2(
      raw_pointer_cast(B1.data()),
      full_n,
      int(shape<1>(B1)),
      gemm_n + n_sg_base,
      sg_m,
      gemm_n + wg_n * Geometry::BLK_N,
      sg_id);

  clear(tCrC1);
  clear(tCrC2);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  // Barrier-free K loop on wide tiles (TileM >= 192), like the plain kernel's
  // WideTileBarrierFree: their long K loops hide their own 2D block loads, so
  // the per-K-tile barrier is pure cost. Shorter tiles keep it.
  constexpr bool kBarrier =
      !Cfg::WideTileBarrierFree ||
      int(decltype(tile_size<0>(TiledMMA{}))::value) < 192;
  constexpr int prefetch_dist =
      kPrepackedB && Cfg::PrepackStages ? Cfg::PrepackStages : Cfg::Stages;
  const int k_tile_count = ceil_div(int(shape<1>(A)), int(get<2>(wg_tile)));
  int prefetch_k = 0;

  // -- Block-scale geometry (mirrors mainline Fp8Block) ----------------------
  constexpr int GROUP_K = Cfg::ScaleBlock;  // 128
  constexpr int SG_K = Geometry::SG_K;
  static_assert(
      GROUP_K % SG_K == 0, "block-FP8 needs GROUP_K a whole number of K tiles");
  constexpr int k_tiles_per_group = cute::max(GROUP_K / SG_K, 1);
  constexpr int SubgroupSize = 16;
  constexpr int acc_m0 = decltype(cute::size<0>(tCrC1.layout()))::value;
  constexpr int acc_m1 = decltype(cute::size<1>(tCrC1.layout()))::value;
  constexpr int sg_m_rows = acc_m0 * acc_m1;

  const int m_coord = (sg_id / Geometry::SG_NUMS_N) * Geometry::SG_M;
  const int n_coord =
      wg_n * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * Geometry::SG_N;

  const int scale_M = int(shape<0>(A));
  const int scale_N2 = full_n;  // 2*inter
  const int scale_K_groups = ceil_div(int(shape<1>(A)), GROUP_K);
  const int scale_rows = cute::min(sg_m_rows, cute::max(1, scale_M - m_coord));
  const int scale_m_base =
      cute::max(0, cute::min(m_coord, scale_M - 1)) * scale_K_groups;
  // Gate N block for this subgroup, and the up block (shifted by
  // inter/GROUP_K).
  const int gate_nblk = cute::max(
      0, cute::min(n_coord / GROUP_K, ceil_div(scale_N2, GROUP_K) - 1));
  const int up_nblk = (gemm_n / GROUP_K) + gate_nblk;
  const int scale_n1_base = gate_nblk * scale_K_groups;
  const int scale_n2_base = up_nblk * scale_K_groups;

  constexpr int kScaleVecs = ceil_div(sg_m_rows, SubgroupSize);
  float packed1[kScaleVecs];
  float packed2[kScaleVecs];
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int scale_lane = int(cutlass::get_sub_group_local_id());
  auto fetch_scales = [&](int kg) {
    const float sb1 = SB[scale_n1_base + kg];
    const float sb2 = SB[scale_n2_base + kg];
    const int base = scale_m_base + kg;
    CUTE_UNROLL
    for (int v = 0; v < kScaleVecs; ++v) {
      const int row = v * SubgroupSize + scale_lane;
      const int r = row < scale_rows ? row : scale_rows - 1;
      const float sa = SA[base + r * scale_K_groups];
      packed1[v] = sa * sb1;
      packed2[v] = sa * sb2;
    }
  };

  int k_group_idx = 0;
  int k_group_fill = 0;
  clear(scaler1);
  clear(scaler2);
  fetch_scales(0);

  CUTE_UNROLL
  for (; prefetch_k < prefetch_dist; prefetch_k++) {
    prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
    if constexpr (kPrepackedB) {
      prepacked_b1.prefetch(prefetch_k);
      prepacked_b2.prefetch(prefetch_k);
    } else {
      prefetch(prefetch_b1, pBgB1(_, _, _, prefetch_k));
      prefetch(prefetch_b2, pBgB2(_, _, _, prefetch_k));
    }
  }

  for (int k_tile = 0; k_tile < k_tile_count; k_tile++, prefetch_k++) {
    if constexpr (kBarrier) barrier_arrive(barrier_scope);

    copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);
    if constexpr (kPrepackedB) {
      prepacked_b1.load(k_tile, tCrB1);
      prepacked_b2.load(k_tile, tCrB2);
    } else {
      copy(tiled_copy_b1, tBgB1(_, _, _, k_tile), tBrB1);
      copy(tiled_copy_b2, tBgB2(_, _, _, k_tile), tBrB2);
    }

    if (prefetch_k < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
      if constexpr (kPrepackedB) {
        prepacked_b1.prefetch(prefetch_k);
        prepacked_b2.prefetch(prefetch_k);
      } else {
        prefetch(prefetch_b1, pBgB1(_, _, _, prefetch_k));
        prefetch(prefetch_b2, pBgB2(_, _, _, prefetch_k));
      }
    }

    reorder(tArA, tCrA);
    if constexpr (!kPrepackedB) {
      reorder(tBrB1, tCrB1);
      reorder(tBrB2, tCrB2);
    }

    cute::gemm(mma, tCrA, tCrB1, scaler1);
    cute::gemm(mma, tCrA, tCrB2, scaler2);

    if (++k_group_fill == k_tiles_per_group || k_tile + 1 == k_tile_count) {
      CUTE_UNROLL
      for (int v = 0; v < kScaleVecs; ++v) {
        CUTE_UNROLL
        for (int lane = 0; lane < SubgroupSize; ++lane) {
          const int row = v * SubgroupSize + lane;
          if (row >= sg_m_rows) continue;
          const float s1 = sycl::select_from_group(sg, packed1[v], lane);
          const float s2 = sycl::select_from_group(sg, packed2[v], lane);
          const int i0 = row % acc_m0;
          const int i1 = row / acc_m0;
          CUTE_UNROLL
          for (int i2 = 0; i2 < cute::size<2>(tCrC1.layout()); ++i2) {
            tCrC1(make_coord(i0, i1, i2)) +=
                scaler1(make_coord(i0, i1, i2)) * s1;
            tCrC2(make_coord(i0, i1, i2)) +=
                scaler2(make_coord(i0, i1, i2)) * s2;
          }
        }
      }
      clear(scaler1);
      clear(scaler2);
      k_group_fill = 0;
      if (++k_group_idx < scale_K_groups) fetch_scales(k_group_idx);
    }

    if constexpr (kBarrier) barrier_wait(barrier_scope);
  }

  moe_gate_up_epilogue<Cfg, Act, HasClamp, Geometry>(
      tCrC1,
      tCrC2,
      D,
      gD,
      mma,
      local_id,
      sg_id,
      wg_n,
      gemm_n,
      bias,
      has_bias,
      clamp_limit);
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
