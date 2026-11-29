/***************************************************************************************************
 * Copyright (C) 2025 — FA2 int4-KV greenfield (fork-local).
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Shared INT4 per-token-head dequant helpers for Xe FA2.
 * Must match vLLM Triton write/read semantics in
 * vllm/v1/attention/ops/int4_per_token_head.py:
 *   - two int4 values per uint8 (lo nibble, hi nibble)
 *   - asymmetric quant; 4-bit zero-point steganographed in low 4 bits of
 *     the float32 scale mantissa (cleared with & ~0xF before use as scale)
 *   - dequant: (q_u4 - zp) * scale
 *
 * JOB5 bans (hot path): NEVER dequant_row_to / full-row ElementQ expand;
 * NEVER sink-memcpy soft-prefetch.
 **************************************************************************************************/

#pragma once

#include <cstdint>
#include <cstring>

namespace vllm::xpu::int4_kv {

inline constexpr int kInt4PackingFactor = 2;
inline constexpr int kScalePadU8 = 4;  // sizeof(float) / sizeof(uint8_t)
inline constexpr int kPackedHsHd128 = 64;  // hd=128 Cute int4 path

/// Bytes of packed int4 data per head for logical head_size (e.g. 128 → 64).
inline constexpr int packed_hs(int head_size) { return head_size / kInt4PackingFactor; }

/// Content bytes per (token, kv_head): [K|Ks|V|Vs] — 136 for D=128.
inline constexpr int content_bytes(int head_size) {
  return 2 * (packed_hs(head_size) + kScalePadU8);
}

struct ScaleZp {
  float scale;
  float zp;
};

/// Split packed scale float: zp in low 4 mantissa bits, scale with those bits cleared.
inline ScaleZp unpack_scale_zp(float packed_scale) {
  uint32_t bits;
  static_assert(sizeof(float) == sizeof(uint32_t));
  std::memcpy(&bits, &packed_scale, sizeof(bits));
  const uint32_t zp_u = bits & 0xFu;
  const uint32_t scale_bits = bits & ~0xFu;
  float scale;
  std::memcpy(&scale, &scale_bits, sizeof(scale));
  return ScaleZp{scale, static_cast<float>(zp_u)};
}

inline void unpack_nibbles(uint8_t packed, uint8_t& lo, uint8_t& hi) {
  lo = static_cast<uint8_t>(packed & 0x0F);
  hi = static_cast<uint8_t>((packed >> 4) & 0x0F);
}

/// Dequantize one packed byte → two float values (even, odd lanes).
inline void dequant_byte(uint8_t packed, float scale, float zp, float& even,
                         float& odd) {
  uint8_t lo, hi;
  unpack_nibbles(packed, lo, hi);
  even = (static_cast<float>(lo) - zp) * scale;
  odd = (static_cast<float>(hi) - zp) * scale;
}

/// Expand ``packed_hs`` uint8 bytes into ``head_size`` floats (D=2*packed_hs).
inline void dequant_head(const uint8_t* packed, int packed_hs_len, float packed_scale,
                         float* out /* head_size */) {
  const ScaleZp sz = unpack_scale_zp(packed_scale);
  for (int i = 0; i < packed_hs_len; ++i) {
    float even, odd;
    dequant_byte(packed[i], sz.scale, sz.zp, even, odd);
    out[2 * i] = even;
    out[2 * i + 1] = odd;
  }
}

/// Host/test helper: vector load ``n`` packed bytes (n multiple of 4).
/// **Hot-path ban (JOB8 STOP_TILE_ROW):** full-row load in decode FE caused
/// KEY ~54→~7 vs per-byte scalar gathers. Do not call from mainloop.
inline void load_packed_u8_row(uint8_t const* src, uint8_t* dst, int n) {
  for (int i = 0; i < n; i += 4) {
    uint32_t w;
    std::memcpy(&w, src + i, sizeof(w));
    std::memcpy(dst + i, &w, sizeof(w));
  }
}

/// R5 Phase A: load one aligned u32 word from a packed row (needed-words only).
/// word_idx in [0, packed_hs/4). Never pulls a full packed_hs row.
inline uint32_t load_packed_u32_word(uint8_t const* row_base, int word_idx) {
  uint32_t w;
  std::memcpy(&w, row_base + (word_idx << 2), sizeof(w));
  return w;
}

inline uint8_t extract_u8_from_u32(uint32_t word, int byte_off /* 0..3 */) {
  return static_cast<uint8_t>((word >> (byte_off * 8)) & 0xFFu);
}

/// Needed-byte load: touches only the u32 containing ``byte_idx``.
inline uint8_t load_packed_byte_needed(uint8_t const* row_base, int byte_idx) {
  return extract_u8_from_u32(
      load_packed_u32_word(row_base, byte_idx >> 2), byte_idx & 3);
}

/// Sparse: one MMA lane from a packed byte (no full-row ElementQ expand).
template <typename ElementOut>
inline ElementOut dequant_lane(uint8_t packed_b, int d_pos, ScaleZp sz) {
  float even, odd;
  dequant_byte(packed_b, sz.scale, sz.zp, even, odd);
  return static_cast<ElementOut>((d_pos & 1) ? odd : even);
}

/// Sparse: lane from a packed-u8 row buffer at logical ``d_pos``.
template <typename ElementOut>
inline ElementOut dequant_lane_from_row(uint8_t const* packed_row, int d_pos,
                                        ScaleZp sz) {
  return dequant_lane<ElementOut>(packed_row[d_pos >> 1], d_pos, sz);
}

/// Host/oracle only: full-row ElementOut expand. **Hot-path ban (JOB5).**
template <typename ElementOut>
inline void dequant_row_to(uint8_t const* packed, int packed_hs_len, ScaleZp sz,
                           ElementOut* out /* head_size */) {
  for (int i = 0; i < packed_hs_len; ++i) {
    float even, odd;
    dequant_byte(packed[i], sz.scale, sz.zp, even, odd);
    out[2 * i] = static_cast<ElementOut>(even);
    out[2 * i + 1] = static_cast<ElementOut>(odd);
  }
}

// Soft-prefetch helpers removed permanently: blocking memcpy-into-sink doubled
// KV traffic on decode (JOB5 tg ~2×). Use Cute XE_PREFETCH_2D / %%null LSC on
// packed-u8 surfaces instead (VLLM_XPU_FA_INT4_LSC_PREFETCH).

}  // namespace vllm::xpu::int4_kv
