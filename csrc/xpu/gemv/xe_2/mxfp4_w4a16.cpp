// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "mxfp4_w4a16.h"

#include <type_traits>
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>
#include <cstdint>

namespace vllm::xpu {
namespace {

using Coord = int __attribute__((ext_vector_type(2)));
template <class T, int N>
using Reg = T __attribute__((ext_vector_type(N)));
using BTile = Reg<uint32_t, 8>;
using ATile = Reg<uint16_t, 8>;
using DTile = Reg<float, 8>;
using Line = Reg<uint32_t, 16>;

#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" Reg<uint16_t, 16>
__builtin_IB_subgroup_block_read_flat_u16_m8k16v2(
    intptr_t, int, int, int, Coord);
SYCL_EXTERNAL extern "C" Reg<uint16_t, 32>
__builtin_IB_subgroup_block_read_flat_u16_m16k16v2(
    intptr_t, int, int, int, Coord);
#endif

// Reorder the eight adjacent nibbles of a raw weight word. After two
// swaps k=0,2,4,6 occupy its low half, k=1,3,5,7 the high half.
inline uint32_t zip_pairs(uint32_t x) {
  uint32_t t = (x ^ (x >> 4)) & 0x00f000f0u;
  x ^= t ^ (t << 4);
  t = (x ^ (x >> 8)) & 0x0000ff00u;
  return x ^ t ^ (t << 8);
}

template <bool BF>
inline BTile expand(const Reg<uint32_t, 2>& src, uint32_t base) {
  BTile b;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto x = zip_pairs(src[i]);
    // For BF16, codes 0 and 1 require a zero exponent increment.
    // 0 has no base exponent either. Packed lanes use independent masks.
    const uint32_t mag = x & 0x77777777u;
    const uint32_t bits =
        BF ? mag & (0x66666666u | (mag >> 1) | (mag >> 2)) : mag;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t sign = (x << (12 - 4 * j)) & 0x80008000u;
      uint32_t value = ((bits >> (4 * j)) & 0x00070007u) << (BF ? 6 : 9);
      if constexpr (BF) {
        // Add seven to each unsigned magnitude to test for nonzero, then
        // broadcast each halfword's sign bit independently.
        auto flags = (mag + 0x77777777u) << (12 - 4 * j);
        uint32_t mask = 0;
#ifdef __SYCL_DEVICE_ONLY__
        asm("{\n"
            ".decl f v_type=G type=W num_elts=32 alias=<%1,0>\n"
            ".decl m v_type=G type=W num_elts=32 alias=<%0,0>\n"
            "asr (M1_NM,32) m(0,0)<1> f(0,0)<1;1,0> 15:w\n"
            "}\n"
            : "=rw"(mask)
            : "rw"(flags));
#endif
        value += mask & base;
      }
      b[i * 4 + j] = value | sign;
    }
  }
  return b;
}

// Each DPAS consumes an 8x16 activation tile across the subgroup and
// eight VNNI pairs per lane. Accumulate both halves of one scale group
// before applying its E8M0 multiplier.
template <bool BF>
inline DTile dot32(ATile a0, ATile a1, BTile b0, BTile b1) {
  DTile acc{};
#ifdef __SYCL_DEVICE_ONLY__
  #define MX_DOT(t)                                            \
    asm("{\n"                                                  \
        ".decl A0 v_type=G type=UD num_elts=64 alias=<%1,0>\n" \
        "dpas." t "." t                                        \
        ".8.8 (M1,16) %0.0 %%null.0 %2.0 A0(0,0)\n"            \
        "}\n"                                                  \
        : "=rw"(acc)                                           \
        : "rw"(a0), "rw"(b0));                                 \
    asm("{\n"                                                  \
        ".decl A1 v_type=G type=UD num_elts=64 alias=<%1,0>\n" \
        "dpas." t "." t                                        \
        ".8.8 (M1,16) %0.0 %0.0 %2.0 A1(0,0)\n"                \
        "}\n"                                                  \
        : "+rw"(acc)                                           \
        : "rw"(a1), "rw"(b1))
  if constexpr (BF) {
    MX_DOT("bf");
  } else {
    MX_DOT("hf");
  }
  #undef MX_DOT
#endif
  return acc;
}

template <bool BF, int Panels>
inline void update(
    const void* a,
    int k,
    int m,
    int group,
    Reg<uint32_t, 4> w,
    unsigned e,
    DTile (&sum)[Panels]) {
#ifdef __SYCL_DEVICE_ONLY__
  // Scale down BF16 weights when we can compensate in FP32. The FP16
  // nibble expansion uses the half subnormal range and is scaled by 2^-14.
  // A BF16 group can sum 32 * 6 times its largest activation. Reserve
  // eight exponent bits unless the compensating scale would overflow.
  // E8M0 bytes 0 and 255 mean 2^-127 and NaN, respectively.
  const bool adjust = BF && e <= 246;
  uint32_t bias = adjust ? 0x3b003b00u : 0x3f003f00u;
  unsigned exp = e + (adjust ? 8 : 0);
  float scale = sycl::bit_cast<float>(
      exp == 255 ? 0x7fc00000u
      : exp == 0 ? 0x00400000u
                 : exp << 23);
  BTile b0 = expand<BF>(w.lo, bias);
  BTile b1 = expand<BF>(w.hi, bias);
  // Hardware supplies zero for rows beyond m in the last 2D read.
  const int pitch = k * 2 - 1;
  auto ptr = reinterpret_cast<intptr_t>(a);
  #pragma unroll
  for (int p = 0; p < Panels / 2; ++p) {
    auto x = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(
        ptr, pitch, m - 1, pitch, Coord{32 * group, 16 * p});
    DTile lo = dot32<BF>(x.lo.lo, x.hi.lo, b0, b1);
    DTile hi = dot32<BF>(x.lo.hi, x.hi.hi, b0, b1);
    if constexpr (!BF) {
      lo *= 16384.0f;
      hi *= 16384.0f;
    }
    sum[2 * p] += lo * scale;
    sum[2 * p + 1] += hi * scale;
  }
  if constexpr (Panels % 2) {
    auto x = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(
        ptr, pitch, m - 1, pitch, Coord{32 * group, 8 * (Panels - 1)});
    DTile v = dot32<BF>(x.lo, x.hi, b0, b1);
    if constexpr (!BF) v *= 16384.0f;
    sum[Panels - 1] += v * scale;
  }
#endif
}

template <typename F>
struct SIMD16 {
  F fn;
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::maximum_registers<128>,
        sycl::ext::oneapi::experimental::sub_group_size<16>};
  }
  void operator()(sycl::nd_item<1> it) const { fn(it); }
};

template <bool BF, int Panels>
class MXFP4W4A16;

template <bool BF, int Panels>
void submit(
    sycl::queue& q,
    const void* a,
    const uint8_t* w,
    const uint8_t* s,
    void* out,
    int m,
    int n,
    int k) {
  using Type = std::conditional_t<BF, sycl::ext::oneapi::bfloat16, sycl::half>;
  auto weights = reinterpret_cast<const Line*>(w);
  auto dst = static_cast<Type*>(out);
  // Each group owns 16 columns. Eight subgroups stripe the K axis,
  // then reduce their FP32 partials in shared local memory.
  constexpr int parts = 8;
  constexpr int size = parts * 16;
  constexpr int rows = Panels * 8;
  const int lines = k / 128;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float> scratch(rows * size, h);
    auto kernel = [=](sycl::nd_item<1> it) {
      const int part = it.get_sub_group().get_group_linear_id();
      const int lane = it.get_sub_group().get_local_linear_id();
      const int col = it.get_group_linear_id() * 16 + lane;
      DTile sum[Panels] = {};
      // Each lane owns one raw column. A full cache line serves four
      // independent 32-element groups, each with a contiguous scale row.
      const Line* row = weights + static_cast<size_t>(col) * lines;
      for (int i = part; i < lines; i += parts) {
        Line data = row[i];
        const uint8_t* scale = s + 4 * size_t(i) * size_t(n) + col;
        update<BF>(a, k, m, 4 * i, data.lo.lo, scale[0], sum);
        update<BF>(a, k, m, 4 * i + 1, data.lo.hi, scale[size_t(n)], sum);
        update<BF>(a, k, m, 4 * i + 2, data.hi.lo, scale[2 * size_t(n)], sum);
        update<BF>(a, k, m, 4 * i + 3, data.hi.hi, scale[3 * size_t(n)], sum);
      }
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        scratch[r * size + part * 16 + lane] = sum[r / 8][r % 8];
      }
      sycl::group_barrier(it.get_group());
      for (int r = part; r < rows && r < m; r += parts) {
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < parts; ++p) {
          acc += scratch[r * size + p * 16 + lane];
        }
        dst[size_t(r) * n + col] = Type(acc);
      }
    };
    h.parallel_for<MXFP4W4A16<BF, Panels>>(
        sycl::nd_range<1>(size_t(n) * parts, size), SIMD16{kernel});
  });
}

}  // namespace

void mxfp4_w4a16_bmg(
    sycl::queue& q,
    const void* a,
    const uint8_t* b,
    const uint8_t* scales,
    void* out,
    int m,
    int n,
    int k,
    bool bf16) {
  if (m <= 16) {
    if (bf16) {
      submit<true, 2>(q, a, b, scales, out, m, n, k);
    } else {
      submit<false, 2>(q, a, b, scales, out, m, n, k);
    }
  } else if (bf16) {
    submit<true, 3>(q, a, b, scales, out, m, n, k);
  } else {
    submit<false, 3>(q, a, b, scales, out, m, n, k);
  }
}
}  // namespace vllm::xpu
