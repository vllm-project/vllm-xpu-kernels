// SPDX-License-Identifier: Apache-2.0
#include "../grouped_gemm_xe3.h"
#include <c10/xpu/XPUStream.h>
#include <cute/tensor.hpp>
#include <cute/arch/mma_xe.hpp>

namespace gpu::cutlass_kernel::grouped_gemm {
namespace {
// Decode four signed INT4 values in parallel, one low nibble per byte.
// All magnitudes are <= 8, so byte sums below never carry into a neighbor.
inline uint32_t int4x4_to_e4m3(uint32_t packed) {
  constexpr uint32_t ones = 0x01010101u;
  const uint32_t codes = packed & 0x0f0f0f0fu;
  const uint32_t sign = (codes >> 3) & ones;
  const uint32_t mag = (codes ^ (sign * 15)) + sign;

  // Adding (16 - threshold) sets bit 4 for magnitudes >= threshold.
  // Expand those bits to byte masks and encode the three E4M3 ranges:
  // 0,1 -> 0x00,0x38; 2,3 -> 0x40,0x44; 4..8 -> 0x48..0x50.
  const uint32_t ge4 = (((mag + 12 * ones) >> 4) & ones) * 255;
  const uint32_t ge2 = (((mag + 14 * ones) >> 4) & ones) * 255;
  return (sign << 7) | (ge4 & (0x40404040u + (mag << 1))) |
         (~ge4 & ge2 & (0x38383838u + (mag << 2))) | ((~ge2 & mag) * 0x38);
}

template <typename T, int Tile, bool GroupSize32, bool SplitK, bool Prepacked>
void int4_fp8(
    sycl::queue& queue,
    const uint8_t* x,
    const float* activation_scales,
    const int8_t* w,
    const T* scales,
    const T* bias,
    T* y,
    const int64_t* records,
    int64_t tiles,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t experts,
    int64_t weight_groups) {
  constexpr int Rows = Tile < 8 ? Tile : 8;
  // Dense tiles load two adjacent E4M3 activations per lane. Match that
  // order in B by grouping the even and odd K values of each 8-value slice.
  // Keep the original register order for short, latency-sensitive tiles.
  constexpr bool PairLoad = Tile == 16;
  using Mma = cute::XE_DPAS_TT<Rows, float, cute::float_e4m3_t>;
  using Operand = std::remove_cvref_t<decltype(typename Mma::AVector{}[0])>;
  const int64_t groups = k / 32;
  const int64_t groups_per_scale = groups / weight_groups;
  const int64_t stride = (n + 15) / 16 * 16;
  // Split short row tiles across four subgroups. Each subgroup writes
  // its partial sums once, with the first subgroup reducing in registers.
  constexpr int parts = SplitK ? 4 : 1;
  // Two subgroups per workgroup for dense, interleaved INT4 tiles.
  constexpr int width = Prepacked ? 32 : 128;
  const int local = SplitK ? parts * 16 : (stride % width == 0 ? width : 16);
  auto submit = [&](sycl::handler& cgh, auto partial) {
    cgh.parallel_for(
        sycl::nd_range<1>(tiles * stride * parts, local),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
          const auto sg = item.get_sub_group();
          const int lane = sg.get_local_linear_id();
          const int part = SplitK ? sg.get_group_linear_id() : 0;
          const int64_t idx = SplitK ? item.get_group_linear_id() * 16 + lane
                                     : item.get_global_linear_id();
          const auto* record = records + 3 * (idx / stride);
          const int64_t e = record[0], row = record[1];
          if (e < 0 || e >= experts || row < 0 || row >= m) return;
          const int64_t valid = sycl::min(record[2], m - row);
          const int64_t col = idx % stride;
          const int64_t channel = e * n + sycl::min(col, n - 1);
          auto compute = [&]<int Height>() {
            float acc[Height] = {};
            for (int64_t g = part; g < groups; g += parts) {
              typename Mma::BVector b;
          // VNNI lane l owns eight weights starting at (l % 4) * 8.
#pragma unroll
              for (int h = 0; h < 4; ++h) {
                int64_t offset;
                if constexpr (Prepacked) {
                  // [E, N/16, K/32, 16, 16 bytes]. Each h reads 64 adjacent
                  // bytes.
                  offset = ((channel - lane) * groups + g * 16 + h * 4) * 16 +
                           lane * 4;
                } else {
                  const int64_t src =
                      e * n + sycl::min(col - lane + lane / 4 + 4 * h, n - 1);
                  offset = src * (k / 2) + g * 16 + (lane % 4) * 4;
                }
                uint32_t packed;
                __builtin_memcpy(&packed, w + offset, sizeof(packed));
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                  const uint32_t bits = int4x4_to_e4m3(packed >> (4 * p));
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    const auto value = static_cast<uint8_t>(bits >> (8 * j));
                    const int slot = PairLoad ? j + 4 * p : 2 * j + p;
                    b[4 * slot + h] = sycl::bit_cast<Operand>(value);
                  }
                }
              }
              const int64_t wg = GroupSize32 ? g : g / groups_per_scale;
              const float sw = scales
                  [Prepacked
                       ? ((channel - lane) * weight_groups + wg * 16 + lane)
                       : channel * weight_groups + wg];
              const float row_scale = activation_scales
                  [(row + (lane < valid ? lane : 0)) * groups + g];
#pragma unroll
              for (int block = 0; block < Height / Rows; ++block) {
                typename Mma::AVector a;
#pragma unroll
                for (int i = 0; i < Rows; ++i) {
                  const int r = block * Rows + i;
                  const int64_t base =
                      (row + (r < valid ? r : 0)) * k + g * 32 + (lane % 4) * 8;
                  if constexpr (PairLoad) {
                    uint16_t pair;
                    __builtin_memcpy(
                        &pair, x + base + 2 * (lane / 4), sizeof(pair));
                    a[2 * i] =
                        sycl::bit_cast<Operand>(static_cast<uint8_t>(pair));
                    a[2 * i + 1] = sycl::bit_cast<Operand>(
                        static_cast<uint8_t>(pair >> 8));
                  } else {
                    a[2 * i] = sycl::bit_cast<Operand>(x[base + lane / 4]);
                    a[2 * i + 1] =
                        sycl::bit_cast<Operand>(x[base + lane / 4 + 4]);
                  }
                }
                typename Mma::DVector dot;
                Mma::fma(dot, a, b);
#pragma unroll
                for (int i = 0; i < Rows; ++i) {
                  const int r = block * Rows + i;
                  const float sx = sycl::group_broadcast(sg, row_scale, r);
                  acc[r] += dot[i] * (sx * sw);
                }
              }
            }
            if constexpr (SplitK) {
              if (part != 0) {
#pragma unroll
                for (int r = 0; r < Height; ++r)
                  partial[((part - 1) * Height + r) * 16 + lane] = acc[r];
              }
              sycl::group_barrier(item.get_group());
              if (part != 0) return;
              for (int p = 0; p < parts - 1; ++p)
#pragma unroll
                for (int r = 0; r < Height; ++r)
                  acc[r] += partial[(p * Height + r) * 16 + lane];
            }
            if (col >= n) return;
#pragma unroll
            for (int r = 0; r < Height; ++r)
              if (r < valid)
                y[(row + r) * n + col] =
                    T(acc[r] + (bias ? float(bias[channel]) : 0.f));
          };
          if constexpr (Tile == 16) {
            // Decide per record on device. Hot experts retain 16-row weight
            // reuse while short tails need only one 8-row DPAS block.
            if (valid <= 8) return compute.template operator()<8>();
          }
          compute.template operator()<Tile>();
        });
  };
  queue.submit([&](sycl::handler& cgh) {
    if constexpr (SplitK) {
      sycl::local_accessor<float, 1> partial((parts - 1) * Tile * 16, cgh);
      submit(cgh, partial);
    } else {
      submit(cgh, nullptr);
    }
  });
}

// One subgroup produces 16 rows by 16 columns.
template <typename T, bool GroupSize32>
void prefill(
    sycl::queue& queue,
    const T* x,
    const int8_t* w,
    const T* scales,
    const T* bias,
    T* y,
    const int64_t* records,
    int64_t tiles,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t experts,
    int64_t scale_group_size) {
  const int64_t group_size = GroupSize32 ? 32 : scale_group_size;
  using Element = std::conditional_t<
      std::is_same_v<T, sycl::half>,
      cute::half_t,
      cute::bfloat16_t>;
  using Mma = cute::XE_DPAS_TT<8, float, Element>;
  using Operand = std::remove_cvref_t<decltype(typename Mma::AVector{}[0])>;
  queue.parallel_for(
      sycl::nd_range<1>(tiles * n, n % 128 == 0 ? 128 : 16),
      [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg = item.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int64_t idx =
            item.get_group_linear_id() * item.get_local_range(0) +
            sg.get_group_linear_id() * 16 + lane;
        const auto* record = records + 3 * (idx / n);
        const int64_t e = record[0], row = record[1];
        if (e < 0 || e >= experts || row < 0 || row >= m) return;
        const int64_t valid = sycl::min(record[2], m - row);
        const int64_t col = idx % n;
        const int64_t channel = e * n + col;
        typename Mma::DVector acc[2] = {};
        for (int64_t g = 0; g < k / group_size; ++g) {
          typename Mma::DVector dot[2] = {};
          for (int64_t offset = 0; offset < group_size; offset += 16) {
            const int64_t p = g * group_size + offset;
            typename Mma::BVector b;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              // DPAS interleaves the two K values of each VNNI pair
              // across adjacent lanes, with eight columns per half.
              const int64_t src = channel - lane + lane / 2 + 8 * h;
              int8_t packed[8];
              __builtin_memcpy(packed, w + (src * k + p) / 2, sizeof(packed));
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                const int byte = packed[j];
                const int q = (lane & 1) ? byte >> 4 : ((byte & 15) ^ 8) - 8;
                b[2 * j + h] = sycl::bit_cast<Operand>(T(float(q)));
              }
            }
#pragma unroll
            for (int block = 0; block < 2; ++block) {
              typename Mma::AVector a = {};
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                const int r = block * 8 + i;
                // Redirect inactive rows to the first valid row. Stores
                // stay masked, and all lanes execute the same DPAS.
                const int64_t src_row = row + (r < valid ? r : 0);
                a[i] = sycl::bit_cast<Operand>(x[src_row * k + p + lane]);
              }
              Mma::fma(dot[block], a, b, dot[block]);
            }
          }
          // Scale the FP32 dot product to avoid rounding dequantized weights.
          const float scale = scales[channel * (k / group_size) + g];
#pragma unroll
          for (int block = 0; block < 2; ++block)
            acc[block] += dot[block] * scale;
        }
#pragma unroll
        for (int r = 0; r < 16; ++r)
          if (r < valid)
            y[(row + r) * n + col] =
                T(acc[r / 8][r % 8] + (bias ? float(bias[channel]) : 0.f));
      });
}

// Each subgroup computes one column for Tile rows. Consecutive lanes load
// consecutive packed bytes, sharing the same scale for each 32-element group.
template <typename T, int Tile, bool GroupSize32>
void launch(
    const at::Tensor& a,
    const std::optional<at::Tensor>& a_scale,
    const at::Tensor& b,
    const at::Tensor& scales,
    const std::optional<at::Tensor>& bias,
    at::Tensor& d,
    const at::Tensor& counts,
    int64_t n,
    int64_t k,
    int64_t experts,
    const std::optional<at::Tensor>& expert_plan,
    bool expert_plan_ready,
    bool b_prepacked) {
  const auto* x = static_cast<const T*>(a.data_ptr());
  auto* w = b.data_ptr<int8_t>();
  auto* s = static_cast<const T*>(scales.data_ptr());
  auto* add = bias ? static_cast<const T*>(bias->data_ptr()) : nullptr;
  auto* y = static_cast<T*>(d.data_ptr());
  auto* rows = counts.data_ptr<int32_t>();
  // A 16-lane subgroup consumes exactly 32 weights in one pass.
  const int64_t group_size = GroupSize32 ? 32 : k / scales.size(2);
  auto& queue = c10::xpu::getCurrentXPUStream(a.get_device()).queue();
  // At most one partial tile per expert. Keep the grid independent of
  // device-resident counts for graph capture.
  const int64_t m = a.size(0);
  const int64_t tiles = (m + (Tile - 1) * experts) / Tile;
  // Each tile has one (expert, first row, valid rows) record shared by
  // all N columns. A standalone GEMM builds its own plan on this stream.
  const auto plan =
      expert_plan ? *expert_plan
                  : at::empty({tiles, 3}, counts.options().dtype(at::kLong));
  TORCH_CHECK(
      plan.device() == a.device() && plan.scalar_type() == at::kLong &&
          plan.is_contiguous() && plan.dim() == 2 && plan.size(0) == tiles &&
          plan.size(1) == 3,
      "INT4 expert_plan must be contiguous int64 [tiles, 3] on A's device");
  auto* records = plan.data_ptr<int64_t>();
  if (!expert_plan || !expert_plan_ready) {
    queue.parallel_for(sycl::range<1>(tiles), [=](sycl::id<1> id) {
      auto* record = records + 3 * id[0];
      int64_t tile = id[0], row = 0;
      for (int64_t e = 0; e < experts && row < m; ++e) {
        const int64_t count = rows[e];
        if (count < 0) break;
        const int64_t blocks = (count + Tile - 1) / Tile;
        if (tile < blocks) {
          record[0] = e;
          record[1] = row + tile * Tile;
          record[2] = sycl::min(int64_t(Tile), count - tile * Tile);
          return;
        }
        row += count;
        tile -= blocks;
      }
      // Overwrite unused tiles too, including on graph replay.
      record[0] = -1;
      record[1] = record[2] = 0;
    });
  }
  if (a_scale) {
    auto run = [&]<bool SplitK>() {
      auto kernel = b_prepacked ? int4_fp8<T, Tile, GroupSize32, SplitK, true>
                                : int4_fp8<T, Tile, GroupSize32, SplitK, false>;
      kernel(
          queue,
          static_cast<const uint8_t*>(a.data_ptr()),
          a_scale->data_ptr<float>(),
          w,
          s,
          add,
          y,
          records,
          tiles,
          m,
          n,
          k,
          experts,
          scales.size(2));
    };
    if constexpr (Tile <= 4)
      if (k >= 128) return run.template operator()<true>();
    return run.template operator()<false>();
  }
  if constexpr (Tile == 16) {
    if (n % 16 == 0)
      return prefill<T, GroupSize32>(
          queue, x, w, s, add, y, records, tiles, m, n, k, experts, group_size);
  }
  queue.parallel_for(
      sycl::nd_range<1>(tiles * n * 16, 128),
      [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int64_t idx =
            item.get_group_linear_id() * 8 + sg.get_group_linear_id();
        const auto* record = records + 3 * (idx / n);
        const int64_t e = record[0], row = record[1];
        // Bound A, B and D even when a caller supplies a malformed plan.
        if (e < 0 || e >= experts || row < 0 || row >= m) return;
        const int64_t valid = sycl::min(record[2], m - row);
        const int64_t col = idx % n;
        const int64_t channel = e * n + col;
        float acc[Tile] = {};
        const int64_t groups = k / group_size;
        for (int64_t g = 0; g < groups; ++g) {
          const float scale = s[channel * groups + g];
          for (int j = lane * 2; j < group_size; j += 32) {
            const int64_t p = g * group_size + j;
            const int byte = w[(channel * k + p) / 2];
            // implement_zp stores signed nibbles, low K first.
            const float lo = (((byte & 15) ^ 8) - 8) * scale;
            const float hi = (byte >> 4) * scale;
#pragma unroll
            for (int r = 0; r < Tile; ++r) {
              if (r < valid) {
                const int64_t offset = (row + r) * k + p;
                acc[r] += float(x[offset]) * lo + float(x[offset + 1]) * hi;
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < Tile; ++r) {
          if (r < valid) {
            float sum =
                sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
            if (lane == 0)
              y[(row + r) * n + col] =
                  T(sum + (add ? float(add[channel]) : 0.f));
          }
        }
      });
}
}  // namespace

at::Tensor run_int4(
    const at::Tensor& a,
    const std::optional<at::Tensor>& a_scale,
    const at::Tensor& b,
    const at::Tensor& scales,
    const std::optional<at::Tensor>& bias,
    at::Tensor d,
    const at::Tensor& counts,
    int64_t n,
    int64_t k,
    int64_t experts,
    const std::optional<at::Tensor>& expert_plan,
    bool expert_plan_ready,
    bool b_prepacked) {
  const bool fp8 = a.scalar_type() == at::kFloat8_e4m3fn;
  const auto type = fp8 ? d.scalar_type() : a.scalar_type();
  TORCH_CHECK(
      a.is_xpu() && (type == at::kBFloat16 || type == at::kHalf),
      "INT4 requires XPU inputs and BF16 or FP16 output");
  auto check =
      [&](const at::Tensor& t, at::ScalarType type, at::IntArrayRef shape) {
        TORCH_CHECK(
            t.device() == a.device() && t.scalar_type() == type &&
                t.is_contiguous() && t.sizes() == shape,
            "INT4 expected contiguous ",
            type,
            " ",
            shape,
            " on ",
            a.device(),
            ", got ",
            t.scalar_type(),
            " ",
            t.sizes());
      };
  TORCH_CHECK(
      experts > 0 && n > 0 && n % 8 == 0 && k > 0 && k % 32 == 0 &&
          a.dim() == 2,
      "INT4 requires 2D A, positive experts, N divisible by 8 and K divisible "
      "by 32");
  TORCH_CHECK(
      !b_prepacked || (fp8 && n % 16 == 0),
      "INT4 prepack requires E4M3 activations and N divisible by 16");
  if (fp8) {
    TORCH_CHECK(a_scale, "INT4+FP8 requires activation scales");
    check(*a_scale, at::kFloat, {a.size(0), k / 32});
  }
  check(a, a.scalar_type(), {a.size(0), k});
  check(b, at::kChar, {experts, n, k / 2});
  check(counts, at::kInt, {experts});
  check(d, type, {a.size(0), n});
  TORCH_CHECK(
      scales.dim() == 3 && scales.size(2) > 0 && k % scales.size(2) == 0 &&
          (k / scales.size(2)) % 32 == 0,
      "INT4 group size must be a multiple of 32");
  check(scales, type, {experts, n, scales.size(2)});
  if (bias) check(*bias, type, {experts, n});
  if (!d.numel()) return d;
  // Match the INT4 plan allocation in XpuFusedMoe.apply_experts. Keep
  // sparse decode at one row and reuse weights as routing gets denser.
  auto run = [&]<typename T, bool GroupSize32>() {
    auto submit = [&]<int Tile>() {
      launch<T, Tile, GroupSize32>(
          a,
          a_scale,
          b,
          scales,
          bias,
          d,
          counts,
          n,
          k,
          experts,
          expert_plan,
          expert_plan_ready,
          b_prepacked);
    };
    // FP8 benefits from weight reuse even at half a row per expert.
    // Use one 8-row DPAS block before switching to two for dense tiles.
    const int64_t m = a.size(0);
    if (m < (fp8 ? (experts + 1) / 2 : experts))
      submit.template operator()<1>();
    else if (m < (fp8 ? 3 : 4) * experts)
      submit.template operator()<4>();
    else
      submit.template operator()<16>();
  };
  auto dispatch = [&]<typename T>() {
    if (k / scales.size(2) == 32)
      run.template operator()<T, true>();
    else
      run.template operator()<T, false>();
  };
  if (type == at::kHalf)
    dispatch.template operator()<sycl::half>();
  else
    dispatch.template operator()<sycl::ext::oneapi::bfloat16>();
  return d;
}
}  // namespace gpu::cutlass_kernel::grouped_gemm
