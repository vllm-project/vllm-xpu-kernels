// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <cstdint>

namespace vllm::minicpm5::mono {
using scalar_t = sycl::ext::oneapi::bfloat16;
using Float8 = float __attribute__((ext_vector_type(8)));
using UInt8 = unsigned int __attribute__((ext_vector_type(8)));
using UInt4 = unsigned int __attribute__((ext_vector_type(4)));
using UInt2 = unsigned int __attribute__((ext_vector_type(2)));
using Int2 = int __attribute__((ext_vector_type(2)));

constexpr int operand_row(int lane, int word) { return 2 * word + lane / 8; }

constexpr int operand_column(int lane) { return 2 * (lane % 8); }

inline uint32_t pack16(scalar_t a, scalar_t b) {
  return uint32_t(sycl::bit_cast<uint16_t>(a)) |
         (uint32_t(sycl::bit_cast<uint16_t>(b)) << 16);
}

inline uint32_t pack_scaled_half(scalar_t a, scalar_t b, float scale) {
  using sycl::half;
  return uint32_t(sycl::bit_cast<uint16_t>(half(float(a) * scale))) |
         (uint32_t(sycl::bit_cast<uint16_t>(half(float(b) * scale))) << 16);
}

// The largest BF16 magnitude in each row maps to exponent 13 in FP16.
// Keep both the multiplier and its inverse, including FP8's factor of 256,
// representable in FP32 even for the extreme finite BF16 exponents.
inline float row_half_scale(uint16_t max_bits) {
  const int exponent = int(max_bits >> 7) - 127;
  const int shift = max_bits == 0 ? 0 : sycl::clamp(13 - exponent, -114, 118);
  return sycl::bit_cast<float>(uint32_t(127 + shift) << 23);
}

// Recover the row scaling and FP8's exact 2^8 expansion without division.
inline float fp8_restore(float row_scale) {
  const uint32_t exponent = sycl::bit_cast<uint32_t>(row_scale) >> 23;
  return sycl::bit_cast<float>((262u - exponent) << 23);
}

inline uint32_t scaled_fp8_lanes(uint32_t lanes) {
  return ((lanes & 0x00800080u) << 8) | ((lanes & 0x007f007fu) << 7);
}

inline uint32_t scaled_fp8_pair(uint32_t bytes) {
  return scaled_fp8_lanes((bytes & 255u) | ((bytes & 0xff00u) << 8));
}

// E4M3 maps exactly to FP16/256, including signed zeros and subnormals.
template <int Rows, bool Half = false>
inline void dpas_rows(Float8& out, const UInt4& a, const UInt8& b) {
  static_assert(Rows >= 1 && Rows <= 8);
  if constexpr (Rows == 3) {
    dpas_rows<4, Half>(out, a, b);
  } else if constexpr (Rows > 4 && Rows < 8) {
    dpas_rows<8, Half>(out, a, b);
  } else {
    using Accumulator = float __attribute__((ext_vector_type(Rows)));
    Accumulator values;
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      values[r] = out[r];
#ifdef __SYCL_DEVICE_ONLY__
  #define MINICPM5_DPAS(KIND, R, N)                                         \
    asm("{\n"                                                               \
        ".decl DST v_type=G type=f num_elts=" #N                            \
        " alias=<%0,0>\n"                                                   \
        ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"        \
        ".decl SRC2_UD v_type=G type=UD num_elts=64 alias=<%1,0>\n" KIND #R \
        " (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n}\n"                 \
        : "+rw"(values)                                                     \
        : "rw"(a), "rw"(b))
  #define MINICPM5_DPAS_REPEAT(R, N)          \
    if constexpr (Rows == R) {                \
      if constexpr (Half)                     \
        MINICPM5_DPAS("dpas.hf.hf.8.", R, N); \
      else                                    \
        MINICPM5_DPAS("dpas.bf.bf.8.", R, N); \
    }
    MINICPM5_DPAS_REPEAT(1, 16)
    MINICPM5_DPAS_REPEAT(2, 32)
    MINICPM5_DPAS_REPEAT(4, 64)
    MINICPM5_DPAS_REPEAT(8, 128)
  #undef MINICPM5_DPAS_REPEAT
  #undef MINICPM5_DPAS
#else
    (void)a;
    (void)b;
#endif
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      out[r] = values[r];
  }
}

inline void dpas16(Float8& out, const UInt4& a, const UInt8& b) {
  dpas_rows<8>(out, a, b);
}

}  // namespace vllm::minicpm5::mono
