// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "decode.h"
#include "wait_clock.h"

namespace vllm::xpu::qwen4_mono {

namespace sx = sycl::ext::oneapi::experimental;
namespace ix = sycl::ext::intel::experimental;
using Item = sycl::nd_item<1>;
using Float8 = float __attribute__((ext_vector_type(8)));
using UInt16 = uint32_t __attribute__((ext_vector_type(16)));
using UInt8 = uint32_t __attribute__((ext_vector_type(8)));
using UInt4 = uint32_t __attribute__((ext_vector_type(4)));
using Int2 = int __attribute__((ext_vector_type(2)));
using Health = sycl::atomic_ref<
    int32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;
using Arrival = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;
using Mailbox = sycl::atomic_ref<
    uint64_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::system,
    sycl::access::address_space::global_space>;

inline float sigmoid(float x) { return 1.f / (1.f + sycl::exp(-x)); }

#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL uint32_t __builtin_IB_lsc_load_global_uint(
    __attribute__((opencl_global)) const uint32_t*, int, int);
#endif

// L1-uncached load through the explicit LSC builtin (cache control 2). The
// annotated_ptr read hint can be dropped once the pointer passes through the
// generic address space in a large kernel (stale L1, stuck counter).
inline uint32_t load_uncached(const uint32_t* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
  const auto g =
      sx::static_address_cast<sycl::access::address_space::global_space>(ptr);
  return __builtin_IB_lsc_load_global_uint(g.get_decorated(), 0, 2);
#else
  return *ptr;
#endif
}

inline uint32_t poll_uncached(const uint32_t* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
  const auto g =
      sx::static_address_cast<sycl::access::address_space::global_space>(ptr);
  asm volatile("" ::: "memory");
  return __builtin_IB_lsc_load_global_uint(g.get_decorated(), 0, 2);
#else
  return *ptr;
#endif
}

inline bool failed(const Step& step) {
  return poll_uncached(reinterpret_cast<const uint32_t*>(step.health)) != 0;
}

inline void record_failure(const Step& step, int point) {
  // Zero is healthy. A zero upper field also decodes the older raw point codes.
  const int32_t code = int32_t(((step.layer_slot + 1u) << 8) | uint32_t(point));
  int32_t healthy = 0;
  Health(*step.health).compare_exchange_strong(healthy, code);
}

// A cohort of Groups arrivals completes a hand-off. Every work-group
// advances together, so short QSA steps can omit the scoring hand-offs.
struct Grid {
  Item item;
  const Step& step;
  int phase = 0;
  const uint32_t* tags = nullptr;
  float* extra = nullptr;  // QSA one-row scratch (ExtraSlmFloats)

  template <typename BeforeWait>
  bool sync(BeforeWait before_wait) {
    auto group = item.get_group();
    ++phase;
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
    item.barrier(sycl::access::fence_space::local_space);
    Arrival count(step.control->arrivals);
    uint32_t target = 0;
    if (group.leader()) {
      static_assert((Groups & (Groups - 1)) == 0);
      const uint32_t previous = count.fetch_add(1, sycl::memory_order::acq_rel);
      target = (previous | (Groups - 1)) + 1;
    }
    before_wait();
    if (group.leader()) {
      WaitClock clock{sx::clock<sx::clock_scope::sub_group>()};
      uint32_t polls = 0;
      while (int32_t(poll_uncached(&step.control->arrivals) - target) < 0) {
        if ((++polls & 255u) == 0 &&
            (failed(step) ||
             clock.expired(sx::clock<sx::clock_scope::sub_group>()))) {
          record_failure(step, phase);
          break;
        }
      }
    }
    bool healthy = false;
    if (group.leader()) {
      sycl::atomic_fence(
          sycl::memory_order::acquire, sycl::memory_scope::device);
      healthy = !failed(step);
    }
    item.barrier(sycl::access::fence_space::global_and_local);
    return sycl::group_broadcast(group, healthy);
  }

  bool sync() {
    return sync([] {});
  }

  void finish() {
    if (item.get_group_linear_id() == 0) {
      const int lane = item.get_local_linear_id();
      if (lane < step.rows) step.control->launches[lane]++;
      if (lane == 0) step.control->generation++;
    }
  }
};

inline void publish_hc_m1(Item item, uint32_t& arrivals) {
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  item.barrier(sycl::access::fence_space::local_space);
  if (item.get_group().leader())
    Arrival(arrivals).fetch_add(1, sycl::memory_order::acq_rel);
}

inline bool await_hc_m1(
    Item item,
    const Step& p,
    uint32_t& arrivals,
    const uint32_t* tags,
    uint32_t producers,
    int code) {
  const auto group = item.get_group();
  bool ready = false;
  if (group.leader()) {
    const uint32_t target = tags[1] * producers;
    WaitClock clock{sx::clock<sx::clock_scope::sub_group>()};
    uint32_t polls = 0;
    while (true) {
      if (int32_t(poll_uncached(&arrivals) - target) >= 0) {
        sycl::atomic_fence(
            sycl::memory_order::acquire, sycl::memory_scope::device);
        ready = true;
        break;
      }
      if ((++polls & 255u) == 0 &&
          (failed(p) ||
           clock.expired(sx::clock<sx::clock_scope::sub_group>()))) {
        record_failure(p, code);
        break;
      }
    }
  }
  item.barrier(sycl::access::fence_space::global_and_local);
  return sycl::group_broadcast(group, ready);
}

// Fire-and-forget L2 prefetch of a contiguous byte range, spread over `workers`
// work-items.
inline void
prefetch_l2(const void* base, size_t bytes, int worker, int workers) {
  constexpr int Line = 64;
  const auto* b = static_cast<const uint8_t*>(base);
  for (size_t off = size_t(worker) * Line; off < bytes;
       off += size_t(workers) * Line) {
    const auto global = sycl::address_space_cast<
        sycl::access::address_space::global_space,
        sycl::access::decorated::yes>(b + off);
    sx::prefetch(global, Line, sx::properties{sx::prefetch_hint_L2});
  }
}

inline uint32_t pair(Bf16 lo, Bf16 hi) {
  return uint32_t(sycl::bit_cast<uint16_t>(lo)) |
         (uint32_t(sycl::bit_cast<uint16_t>(hi)) << 16);
}

inline float unpack(uint32_t bits, int word) {
  return float(sycl::bit_cast<Bf16>(uint16_t(bits >> (16 * word))));
}

inline uint64_t tagged(uint32_t value, uint32_t tag) {
  return (uint64_t(tag) << 48) | (uint64_t(value >> 16) << 32) |
         (uint64_t(tag) << 16) | (value & 0xffffu);
}

inline bool matches(uint64_t value, uint32_t tag) {
  return value >> 48 == tag && ((value >> 16) & 0xffffu) == tag;
}

template <bool PrefetchNextHc = false, typename Input>
inline void all_reduce(
    Item item,
    const Step& p,
    const uint32_t* tags,
    Input input,
    Bf16* output,
    int phase) {
  constexpr int Columns = Hidden / 2;
  constexpr int Owned = Columns / Groups;
  const int group = item.get_group_linear_id();
  const size_t base = size_t(phase) * Rows * Columns;
  const int lid = item.get_local_linear_id();
  const int values = p.rows * Owned;
  for (int first = 0; first < values; first += Threads) {
    const int j = first + lid, row = j / Owned;
    const int col = group * Owned + j % Owned;
    const int i = row * Columns + col;
    uint32_t tag = 0;
    Bf16 a{}, b{};
    if (j < values) {
      tag = tags[row];
      a = input(row, 2 * col);
      b = input(row, 2 * col + 1);
      Mailbox(p.peer[base + i]).store(tagged(pair(a, b), tag));
    }
    if constexpr (PrefetchNextHc) {
      if (p.rows <= 8) {
        // Send every local payload before using the spare lanes for L2 reads.
        item.barrier(sycl::access::fence_space::local_space);
        static_assert(8 * Owned < Threads);
        if (lid >= values) {
          constexpr int PrefetchBytes = 1 << 20;
          constexpr int Line = 64;
          const auto* down =
              static_cast<const uint8_t*>(p.weights.hc[1].down.data);
          const int spare = Threads - values;
          const int worker = group * spare + lid - values;
          for (int line = worker; line < PrefetchBytes / Line;
               line += Groups * spare) {
            const auto global = sycl::address_space_cast<
                sycl::access::address_space::global_space,
                sycl::access::decorated::yes>(down + line * Line);
            sx::prefetch(global, Line, sx::properties{sx::prefetch_hint_L2});
          }
        }
      }
    }
    if (j >= values) continue;
    auto word = Mailbox(p.own[base + i]);
    uint64_t value = word.load();
    if (!matches(value, tag)) {
      WaitClock clock{sx::clock<sx::clock_scope::sub_group>()};
      uint32_t polls = 0;
      do {
        if ((++polls & 255u) == 0 &&
            (failed(p) ||
             clock.expired(sx::clock<sx::clock_scope::sub_group>()))) {
          record_failure(p, 100 + phase);
          break;
        }
        value = word.load();
      } while (!matches(value, tag));
    }
    const uint32_t data =
        uint32_t((value >> 16) & 0xffff0000u) | (uint32_t(value) & 0xffffu);
    output[2 * i] = Bf16(float(a) + unpack(data, 0));
    output[2 * i + 1] = Bf16(float(b) + unpack(data, 1));
  }
}

// Convert E4M3FN to BF16 at 1/256 scale, including subnormals and signed
// zero. Restore the power of two once after the FP32 dot product.
inline uint32_t fp8_pair(uint32_t bytes) {
  const uint32_t lanes = (bytes & 255u) | ((bytes & 0xff00u) << 8);
  const uint32_t magnitude = lanes & 0x007f007fu;
  const uint32_t half_bits = ((lanes & 0x00800080u) << 8) | (magnitude << 7);
  const auto half = sycl::bit_cast<sycl::vec<sycl::half, 2>>(half_bits);
  const auto bits = half.convert<float>().as<sycl::uint2>();
  return (bits[0] >> 16) | (bits[1] & 0xffff0000u);
}

inline float fp8_dot_result(float dot, float scale) {
  return (dot * 256.f) * scale;
}

// A: lane l, word j packs row (2*j+l/8), columns (2*(l%8), +1).
// B: lane l owns an output column, word j packs input columns (2*j, +1).
template <int Repeat = 8>
using DpasAccumulator = float __attribute__((ext_vector_type(Repeat)));

template <int Repeat = 8>
inline void mma(DpasAccumulator<Repeat>& product, UInt4 a, UInt8 b) {
#ifdef __SYCL_DEVICE_ONLY__
  #define QWEN4_DPAS(R, N)                                     \
    asm("{\n"                                                  \
        ".decl DST v_type=G type=f num_elts=" #N               \
        " alias=<%0,0>\n"                                      \
        ".decl B v_type=G type=UD num_elts=128 alias=<%2,0>\n" \
        ".decl A v_type=G type=UD num_elts=64 alias=<%1,0>\n"  \
        "dpas.bf.bf.8." #R                                     \
        " (M1, 16) DST.0 DST.0 B.0 A(0,0)\n"                   \
        "}\n"                                                  \
        : "+rw"(product)                                       \
        : "rw"(a), "rw"(b))
  if constexpr (Repeat == 1) QWEN4_DPAS(1, 16);
  if constexpr (Repeat == 2) QWEN4_DPAS(2, 32);
  if constexpr (Repeat == 4) QWEN4_DPAS(4, 64);
  if constexpr (Repeat == 8) QWEN4_DPAS(8, 128);
  #undef QWEN4_DPAS
#else
  (void)product;
  (void)a;
  (void)b;
#endif
}

inline void mma_fp16(DpasAccumulator<1>& product, UInt4 a, UInt8 b) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl DST v_type=G type=f num_elts=16 alias=<%0,0>\n"
      ".decl B v_type=G type=UD num_elts=128 alias=<%2,0>\n"
      ".decl A v_type=G type=UD num_elts=64 alias=<%1,0>\n"
      "dpas.hf.hf.8.1 (M1, 16) DST.0 DST.0 B.0 A(0,0)\n"
      "}\n"
      : "+rw"(product)
      : "rw"(a), "rw"(b));
#else
  (void)product;
  (void)a;
  (void)b;
#endif
}

inline uint32_t fp8_permuted_half(uint32_t lanes) {
  return ((lanes & 0x00800080u) << 8) | ((lanes & 0x007f007fu) << 7);
}

template <int Offset, typename Tile>
inline UInt8 expand_fp8_permuted_half(Tile words) {
  UInt8 result;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t bytes = words[Offset + j];
    result[2 * j] = fp8_permuted_half(bytes);
    result[2 * j + 1] = fp8_permuted_half(bytes >> 8);
  }
  return result;
}

inline float fp16_input_scale(float largest, int target_exponent = 13) {
  if (!(largest > 0.f && sycl::isfinite(largest))) return 1.f;
  const int shift =
      sycl::clamp(target_exponent - sycl::ilogb(largest), -110, 110);
  return sycl::ldexp(1.f, shift);
}

inline uint32_t scaled_half_pair(float a, float b, float scale) {
  const sycl::vec<float, 2> values(a * scale, b * scale);
  return sycl::bit_cast<uint32_t>(values.convert<sycl::half>());
}

inline float pack_fp16_row_m1(Item item, const Bf16* input, uint32_t* packed) {
  static_assert(Hidden == 4 * Threads);
  const int thread = item.get_local_linear_id();
  const auto* values = input + 4 * thread;
  const float a = float(values[0]), b = float(values[1]);
  const float c = float(values[2]), d = float(values[3]);
  const float largest = sycl::fmax(
      sycl::fmax(sycl::fabs(a), sycl::fabs(b)),
      sycl::fmax(sycl::fabs(c), sycl::fabs(d)));
  const float scale = fp16_input_scale(
      sycl::reduce_over_group(
          item.get_group(), largest, sycl::maximum<float>()));
  packed[2 * thread] = scaled_half_pair(a, c, scale);
  packed[2 * thread + 1] = scaled_half_pair(b, d, scale);
  item.barrier(sycl::access::fence_space::local_space);
  return 1.f / scale;
}

#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL UInt8
__builtin_IB_subgroup_block_read_flat_transform_u8_k32(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, Int2 xy);
extern "C" SYCL_EXTERNAL UInt16
__builtin_IB_subgroup_block_read_flat_transform_u8_k32v2(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, Int2 xy);
extern "C" SYCL_EXTERNAL UInt8
__builtin_IB_subgroup_block_read_flat_transform_u16_k16(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, Int2 xy);
extern "C" SYCL_EXTERNAL UInt8
__builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, Int2 xy);
#endif

// Xe2 block load from [K, N] storage. Each dword contains consecutive
// K entries for the output column owned by this lane.
template <bool Fp8>
inline UInt8 kn_tile(Matrix weight, int k_size, int output, int k) {
#ifdef __SYCL_DEVICE_ONLY__
  const auto address = reinterpret_cast<intptr_t>(weight.data);
  if constexpr (Fp8)
    return __builtin_IB_subgroup_block_read_flat_transform_u8_k32(
        address,
        weight.k_stride - 1,
        k_size - 1,
        weight.k_stride - 1,
        Int2{output, k});
  const int pitch = weight.k_stride * sizeof(Bf16);
  return __builtin_IB_subgroup_block_read_flat_transform_u16_k16(
      address, pitch - 1, k_size - 1, pitch - 1, Int2{output, k});
#else
  return {};
#endif
}

inline UInt16 kn_tile_pair(Matrix weight, int k_size, int output, int k) {
#ifdef __SYCL_DEVICE_ONLY__
  return __builtin_IB_subgroup_block_read_flat_transform_u8_k32v2(
      reinterpret_cast<intptr_t>(weight.data),
      weight.k_stride - 1,
      k_size - 1,
      weight.k_stride - 1,
      Int2{output, k});
#else
  (void)weight;
  (void)k_size;
  (void)output;
  (void)k;
  return {};
#endif
}

template <int Offset, typename Tile>
inline UInt8 expand_fp8(Tile words) {
  UInt8 result;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    result[j] = fp8_pair(words[Offset + j / 2] >> (16 * (j % 2)));
  return result;
}

template <
    int Repeat,
    int K,
    int Split,
    bool Fp8,
    bool Preloaded = false,
    bool HalfInput = false,
    int PrefetchDepth = 4,
    typename Input,
    typename Output,
    typename PackInput = std::nullptr_t>
inline void project_rows(
    Item item,
    float* slm,
    Matrix weight,
    int col_start,
    int col_count,
    int rows,
    Input input,
    Output output,
    const UInt8* first_tiles = nullptr,
    PackInput pack_input = nullptr,
    const float* split_scale = nullptr) {
  if (col_count <= 0) return;
  static_assert(!HalfInput || (Fp8 && Repeat == 1 && K == Hidden));
  constexpr bool CacheInput = Fp8;
  static_assert(!CacheInput || K <= Hidden);
  constexpr int Depth = Fp8 ? 32 : 16;
  static_assert((K / Split) % Depth == 0);
  constexpr int Words = (Repeat + 1) / 2;
  const auto sg = item.get_sub_group();
  const int sub = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int split = sub % Split;
  const int tile = sub / Split;
  const int col = tile * Subgroup + lane;
  auto* packed = reinterpret_cast<uint32_t*>(slm + SlmReductionFloats);
  const float scale = Fp8 ? weight.scale[0] : 1.f;
  float restore_input = 1.f;
  const auto finish = [&](float dot) {
    if constexpr (HalfInput) return fp8_dot_result(dot * restore_input, scale);
    if constexpr (Fp8) return fp8_dot_result(dot, scale);
    return dot;
  };
  for (int start = 0; start < rows; start += Repeat) {
    if constexpr (HalfInput) {
      restore_input = pack_fp16_row_m1(item, input(start), packed);
    } else if constexpr (CacheInput) {
      if constexpr (std::is_same_v<PackInput, std::nullptr_t>) {
        for (int i = item.get_local_linear_id(); i < K * Words; i += Threads) {
          const int l = i / Words % Subgroup;
          const int r = start + 2 * (i % Words) + l / 8;
          const int k = (i / (Words * Subgroup)) * 16 + 2 * (l % 8);
          uint32_t a = 0;
          if (r < rows) {
            const auto* x = input(r);
            a = pair(x[k], x[k + 1]);
          }
          packed[i] = a;
        }
      } else {
        static_assert(K == Hidden && Repeat == 1);
        pack_input(packed);
      }
      item.barrier(sycl::access::fence_space::local_space);
    }
    auto input_tile = [&](int k) -> UInt4 {
      if constexpr (HalfInput) {
        return UInt4{packed[k / 2 + lane % 8], 0, 0, 0};
      } else if constexpr (CacheInput) {
        const auto* x = packed + (k / 16 * Subgroup + lane) * Words;
        if constexpr (Words == 4) return *reinterpret_cast<const UInt4*>(x);
        if constexpr (Words == 2) return UInt4{x[0], x[1], 0, 0};
        return UInt4{x[0], 0, 0, 0};
      } else if constexpr (Repeat == 1) {
        // Repeat one consumes the lower A lane rows. Replicate the
        // operand to remove the half-subgroup predicate from the DPAS.
        const int dim = k + 2 * (lane % 8);
        const auto* x = input(start);
        return UInt4{pair(x[dim], x[dim + 1]), 0, 0, 0};
      } else {
        UInt4 a{};
        const int dim = k + 2 * (lane % 8);
#pragma unroll
        for (int j = 0; j < Words; ++j) {
          const int row = start + 2 * j + lane / 8;
          if (row < rows) {
            const auto* x = input(row);
            a[j] = pair(x[dim], x[dim + 1]);
          }
        }
        return a;
      }
    };
    for (int base = 0; base < col_count; base += Threads / Split) {
      const int out = col_start + base + col;
      const bool active = base + col < col_count;
      DpasAccumulator<Repeat> acc{};
      if (base + tile * Subgroup < col_count) {
        const int stop = (split + 1) * (K / Split);
        constexpr int Blocks = K / Split / Depth;
        constexpr int Prefetch =
            Blocks < PrefetchDepth ? Blocks : PrefetchDepth;
        static_assert(Blocks % Prefetch == 0);
        for (int first = split * (K / Split); first < stop;
             first += Prefetch * Depth) {
          UInt8 tiles[Prefetch];
#pragma unroll
          for (int t = 0; t < Prefetch; ++t) {
            if constexpr (Preloaded) {
              // callers preload 4 tiles; deeper prefetch loads the rest
              // normally
              if (t < 4 && base == 0 && first == split * (K / Split)) {
                tiles[t] = first_tiles[t];
                continue;
              }
            }
            tiles[t] = kn_tile<Fp8>(weight, K, out - lane, first + Depth * t);
          }
#pragma unroll
          for (int t = 0; t < Prefetch; ++t) {
            const int k = first + Depth * t;
            if constexpr (HalfInput) {
              mma_fp16(
                  acc, input_tile(k), expand_fp8_permuted_half<0>(tiles[t]));
              mma_fp16(
                  acc,
                  input_tile(k + 16),
                  expand_fp8_permuted_half<4>(tiles[t]));
            } else if constexpr (Fp8) {
              mma<Repeat>(acc, input_tile(k), expand_fp8<0>(tiles[t]));
              mma<Repeat>(acc, input_tile(k + 16), expand_fp8<4>(tiles[t]));
            } else {
              mma<Repeat>(acc, input_tile(k), tiles[t]);
            }
          }
        }
      }
      if constexpr (Split == 1) {
        if (active)
          for (int j = 0; j < sycl::min(Repeat, rows - start); ++j)
            output(start + j, out, finish(acc[j]));
      } else {
        const float sc = split_scale ? split_scale[split] : 1.f;
#pragma unroll
        for (int j = 0; j < Repeat; ++j)
          slm[(sub * Repeat + j) * Subgroup + lane] = acc[j] * sc;
        item.barrier(sycl::access::fence_space::local_space);
        if (split == 0 && active) {
          for (int j = 0; j < sycl::min(Repeat, rows - start); ++j) {
            float sum = 0;
#pragma unroll
            for (int s = 0; s < Split; ++s)
              sum += slm[((sub + s) * Repeat + j) * Subgroup + lane];
            output(start + j, out, finish(sum));
          }
        }
        item.barrier(sycl::access::fence_space::local_space);
      }
    }
    if constexpr (CacheInput)
      item.barrier(sycl::access::fence_space::local_space);
  }
}

template <int K, int Split, bool Fp8, typename Input, typename Output>
inline void projection(
    Item item,
    float* slm,
    Matrix weight,
    int col_start,
    int col_count,
    int rows,
    Input input,
    Output output) {
  if (rows == 1)
    project_rows<1, K, Split, Fp8>(
        item, slm, weight, col_start, col_count, rows, input, output);
  else if (rows == 2)
    project_rows<2, K, Split, Fp8>(
        item, slm, weight, col_start, col_count, rows, input, output);
  else if (rows <= 4)
    project_rows<4, K, Split, Fp8>(
        item, slm, weight, col_start, col_count, rows, input, output);
  else
    project_rows<8, K, Split, Fp8>(
        item, slm, weight, col_start, col_count, rows, input, output);
}

template <int K, int N, int Split, bool Fp8>
inline void dense(
    Item item,
    float* slm,
    Matrix weight,
    const Bf16* input,
    Bf16* output,
    int rows,
    int input_stride = K,
    int output_stride = N) {
  constexpr int Block =
      ((N + Groups * Subgroup - 1) / (Groups * Subgroup)) * Subgroup;
  const int first = item.get_group_linear_id() * Block;
  projection<K, Split, Fp8>(
      item,
      slm,
      weight,
      first,
      sycl::min(Block, N - first),
      rows,
      [&](int row) { return input + row * input_stride; },
      [&](int row, int n, float x) {
        output[row * output_stride + n] = Bf16(x);
      });
}

// Match the router's existing 32 K splits. The second HC produces
// this group's 64 mixed columns, so only the final expert merge is global.
inline void route_partial_m1(Item item, const Step& p, const Bf16* mixed) {
  constexpr int Slice = Hidden / Groups;
  static_assert(Slice % 16 == 0);
  const auto sg = item.get_sub_group();
  const int group = item.get_group_linear_id();
  const int sub = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  const int expert = sub * Subgroup;
  if (expert >= Experts) return;
  UInt8 blocks[Slice / 16];
#pragma unroll
  for (int i = 0; i < Slice / 16; ++i)
    blocks[i] = kn_tile<false>(
        p.weights.router, Hidden, expert, group * Slice + 16 * i);
  DpasAccumulator<1> accum{};
#pragma unroll
  for (int i = 0; i < Slice / 16; ++i) {
    const int k = 16 * i + 2 * (lane % 8);
    // Repeat=1 consumes the first A row. Replicate it for the upper lanes
    // so all 16 output lanes execute every DPAS under the same mask.
    const UInt4 a{pair(mixed[k], mixed[k + 1]), 0, 0, 0};
    mma(accum, a, blocks[i]);
  }
  p.work->router_partial[group][expert + lane] = accum[0];
}

// The output projection and the mailbox own the same 64 columns.
constexpr int OutSplit = 8;
constexpr int OutColumns = Hidden / Groups;
constexpr int OutPrefetch = 4;

template <int N>
constexpr int dense_columns() {
  return ((N + Groups * Subgroup - 1) / (Groups * Subgroup)) * Subgroup;
}

template <int N, int Split>
inline void preload_dense_m1(Item item, Matrix weight, UInt8* prefix) {
  constexpr int Columns = dense_columns<N>();
  const int sub = item.get_sub_group().get_group_linear_id();
  const int offset = sub / Split * Subgroup;
  const int col = item.get_group_linear_id() * Columns + offset;
  if (offset >= Columns || col >= N) return;
  const int k = (sub % Split) * (Hidden / Split);
#pragma unroll
  for (int i = 0; i < OutPrefetch; ++i)
    prefix[i] = kn_tile<true>(weight, Hidden, col, k + 32 * i);
}

template <int N>
inline void
project_front_m1(Item item, float* slm, const Step& p, const UInt8*) {
  auto& w = *p.work;
  constexpr int Split = 2;
  constexpr int Columns = dense_columns<N>();
  const int col = item.get_group_linear_id() * Columns;
  project_rows<1, Hidden, Split, true, false, true>(
      item,
      slm,
      p.weights.projection,
      col,
      sycl::min(Columns, N - col),
      1,
      [&](int row) { return w.mixed[row]; },
      [&](int row, int n, float x) { w.projection[row][n] = Bf16(x); });
}

template <typename PackInput = std::nullptr_t>
inline void project_out_m1(
    Item item,
    float* slm,
    const Step& p,
    const UInt8* prefix,
    PackInput pack_input = nullptr) {
  auto& w = *p.work;
#ifndef Q4_OUT_DEPTH
  #define Q4_OUT_DEPTH 4
#endif
  project_rows<1, Hidden, OutSplit, true, true, false, Q4_OUT_DEPTH>(
      item,
      slm,
      p.weights.out,
      item.get_group_linear_id() * OutColumns,
      OutColumns,
      1,
      [&](int row) { return w.mixer[row]; },
      [&](int row, int col, float x) { w.reduced[row][col] = Bf16(x); },
      prefix,
      pack_input);
}

struct HcM1NormInputs {
  Bf16 weight[2][Hidden / Threads];
  Bf16 combined[Hidden / Threads];
  float injection_factor[2];
};

inline Bf16 preload_bf16(const Bf16* value) {
#ifdef Q4_PRELOAD_PLAIN  // plain loads: the volatile form serializes the round
                         // trips
  return *value;
#else
  using Bits = uint16_t __attribute__((may_alias));
  const uint16_t bits = *reinterpret_cast<const volatile Bits*>(value);
  return sycl::bit_cast<Bf16>(bits);
#endif
}

inline void preload_hc_m1(Item item, const Step& p, HcM1NormInputs& input) {
  const int branch = item.get_group_linear_id();
  if (branch >= Branches) return;
  const int lid = item.get_local_linear_id();
#pragma unroll
  for (int i = 0; i < Hidden / Threads; ++i) {
    const int col = branch * Hidden + lid + i * Threads;
    input.weight[0][i] = preload_bf16(p.weights.hc[0].norm + col);
    input.weight[1][i] = preload_bf16(p.weights.hc[1].norm + col);
  }
  input.injection_factor[0] =
      p.injection
          ? 2.f * sigmoid(float(preload_bf16(p.injection + branch)) / Branches)
          : 1.f;
}

// The delayed combine, BF16 rounding boundaries and two HC projections follow
// the Qwen3.8 mono layer. Injection logits are carried in checkpoint order.
template <bool SingleRow, typename BeforeWait>
inline bool
hc(Grid& grid,
   float* slm,
   int stage,
   const Bf16* input,
   const Bf16* feedback,
   const Bf16* injection,
   int injection_stride,
   Bf16* combined,
   BeforeWait before_wait,
   const uint32_t* tags,
   HcM1NormInputs* local_inputs) {
  const auto& p = grid.step;
  auto item = grid.item;
  auto& w = *p.work;
  const HcWeights hc = p.weights.hc[stage];
  const int lid = item.get_local_linear_id();
  const int gid = item.get_group_linear_id();
  for (int task = gid; task < p.rows * Branches; task += Groups) {
    const int row = task / Branches, branch = task % Branches;
    const float factor =
        SingleRow ? local_inputs->injection_factor[stage]
        : injection
            ? 2.f * sigmoid(
                        float(injection[row * injection_stride + branch]) /
                        Branches)
            : 1.f;
    Bf16 x[Hidden / Threads];
    float squares = 0;
    // All loads first: the combined[] stores may alias input/feedback
    // (generic pointers), which otherwise pins each iteration's loads behind
    // the previous store.
    Bf16 src[Hidden / Threads], fb[Hidden / Threads];
#pragma unroll
    for (int i = 0; i < Hidden / Threads; ++i) {
      const int j = lid + i * Threads;
      const int index = row * Streams + branch * Hidden + j;
      src[i] =
          SingleRow && stage == 1 ? local_inputs->combined[i] : input[index];
      fb[i] = feedback ? feedback[row * Hidden + j] : Bf16(0.f);
    }
#pragma unroll
    for (int i = 0; i < Hidden / Threads; ++i) {
      x[i] = feedback ? Bf16(float(src[i]) + float(fb[i]) * factor) : src[i];
      squares += float(x[i]) * float(x[i]);
    }
#pragma unroll
    for (int i = 0; i < Hidden / Threads; ++i) {
      const int index = row * Streams + branch * Hidden + lid + i * Threads;
      combined[index] = x[i];
      if constexpr (SingleRow)
        if (stage == 0) local_inputs->combined[i] = x[i];
    }
    const float inv = sycl::rsqrt(
        sycl::reduce_over_group(
            item.get_group(), squares, sycl::plus<float>()) /
            Hidden +
        p.epsilon);
#pragma unroll
    for (int i = 0; i < Hidden / Threads; ++i) {
      const int j = lid + i * Threads + branch * Hidden;
      w.normalized[row][j] = Bf16(
          float(x[i]) * inv *
          (1.f +
           float(SingleRow ? local_inputs->weight[stage][i] : hc.norm[j])));
    }
  }
  constexpr int DownSplit = 32, UpSplit = 2;
  const int down_first = gid * Subgroup;
  const int down_cols = sycl::min(Subgroup, MergeWidth - down_first);
  const auto down_input = [&](int row) { return w.normalized[row]; };
  const auto down_output = [&](int row, int col, float out) {
    const Bf16 rounded = Bf16(out);
    const float x = float(rounded) / Branches;
    w.lowrank[row][col] = col < Rank ? Bf16(x * sigmoid(x)) : rounded;
    if (stage == 1 && col >= Rank && col < Rank + Branches)
      p.next_injection[row * Branches + col - Rank] = rounded;
  };
  const int sub = item.get_sub_group().get_group_linear_id();
  if constexpr (SingleRow) {
    UInt8 prefix[4];
    auto& norm_arrived = p.control->hc_norm_arrived[stage];
    if (gid < Branches) publish_hc_m1(item, norm_arrived);
    if (down_cols > 0) {
      const int depth = sub * (Streams / DownSplit);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        prefix[i] =
            kn_tile<false>(hc.down, Streams, down_first, depth + 16 * i);
      if (!await_hc_m1(item, p, norm_arrived, tags, Branches, 130 + 2 * stage))
        return false;
      project_rows<1, Streams, DownSplit, false, true>(
          item,
          slm,
          hc.down,
          down_first,
          down_cols,
          p.rows,
          down_input,
          down_output,
          prefix);
    }
  } else {
    if (!grid.sync()) return false;
    projection<Streams, DownSplit, false>(
        item,
        slm,
        hc.down,
        down_first,
        down_cols,
        p.rows,
        down_input,
        down_output);
  }

  // The up weights put the four branches for these hidden columns in one
  // tile. Keep the gates in SLM and apply them before publishing the mix.
  constexpr int Columns = HcColumns / Branches;
  const int up_first = gid * HcColumns;
  auto* gates = reinterpret_cast<Bf16*>(slm + SlmReductionFloats);
  auto* mixed_for_router = gates + HcColumns;
  const auto up_input = [&](int row) { return w.lowrank[row]; };
  const auto up_output = [&](int row, int col, float x) {
    gates[row * HcColumns + col % HcColumns] = Bf16(x);
  };
  if constexpr (SingleRow) {
    UInt8 prefix[4];
    if (!grid.sync([&] {
          const int column = up_first + sub / UpSplit * Subgroup;
          const int depth = (sub % UpSplit) * (Rank / UpSplit);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            prefix[i] = kn_tile<false>(hc.up, Rank, column, depth + 16 * i);
        }))
      return false;
    if (stage == 0 && gid < Branches)
      local_inputs->injection_factor[1] =
          2.f *
          sigmoid(float(preload_bf16(&w.lowrank[0][Rank + gid])) / Branches);
    project_rows<1, Rank, UpSplit, false, true>(
        item,
        slm,
        hc.up,
        up_first,
        HcColumns,
        p.rows,
        up_input,
        up_output,
        prefix);
  } else {
    if (!grid.sync()) return false;
    projection<Rank, UpSplit, false>(
        item, slm, hc.up, up_first, HcColumns, p.rows, up_input, up_output);
  }
  item.barrier(sycl::access::fence_space::local_space);
  for (int i = lid; i < p.rows * Columns; i += Threads) {
    const int row = i / Columns, tile_col = i % Columns;
    const int col = gid * Columns + tile_col;
    float value = 0;
#pragma unroll
    for (int j = 0; j < Branches; ++j) {
      const int off = j * Hidden + col;
      const float gate = float(gates[row * HcColumns + j * Columns + tile_col]);
      value += sigmoid(gate) * float(w.normalized[row][off]);
    }
    const Bf16 mix = Bf16(value / Branches);
    w.mixed[row][col] = mix;
    if constexpr (SingleRow) {
      if (stage == 1) mixed_for_router[tile_col] = mix;
    }
  }
  if constexpr (SingleRow) {
    if (stage == 1) {
      item.barrier(sycl::access::fence_space::local_space);
      route_partial_m1(item, p, mixed_for_router);
    }
  }
  return grid.sync(before_wait);
}

}  // namespace vllm::xpu::qwen4_mono
