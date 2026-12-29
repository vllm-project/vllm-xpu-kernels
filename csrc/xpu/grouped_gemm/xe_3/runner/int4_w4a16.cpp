// SPDX-License-Identifier: Apache-2.0
#include "../grouped_gemm_xe3.h"
#include <c10/xpu/XPUStream.h>

namespace gpu::cutlass_kernel::grouped_gemm {
namespace {
// Each subgroup computes one column for Tile rows. Consecutive lanes load
// consecutive packed bytes, sharing the same scale for each 32-element group.
template <typename T, int Tile>
void launch(
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& scales,
    const std::optional<at::Tensor>& bias,
    at::Tensor& d,
    const at::Tensor& counts,
    int64_t n,
    int64_t k,
    int64_t experts) {
  auto* x = static_cast<const T*>(a.data_ptr());
  auto* w = b.data_ptr<int8_t>();
  auto* s = static_cast<const T*>(scales.data_ptr());
  auto* add = bias ? static_cast<const T*>(bias->data_ptr()) : nullptr;
  auto* y = static_cast<T*>(d.data_ptr());
  auto* rows = counts.data_ptr<int32_t>();
  const int64_t group_size = k / scales.size(2);
  auto& queue = c10::xpu::getCurrentXPUStream(a.get_device()).queue();
  // At most one partial tile per expert. Keep the grid independent of
  // device-resident counts for graph capture.
  const int64_t m = a.size(0);
  const int64_t tiles = (m + (Tile - 1) * experts) / Tile;
  queue.parallel_for(
      sycl::nd_range<1>(tiles * n * 16, 128),
      [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = item.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int64_t idx =
            item.get_group_linear_id() * 8 + sg.get_group_linear_id();
        int64_t tile = idx / n;
        int64_t row = 0, e = 0;
        int valid = 0;
        for (; e < experts; ++e) {
          const int count = rows[e];
          if (count < 0) return;
          const int64_t blocks = (int64_t(count) + Tile - 1) / Tile;
          if (tile < blocks) {
            row += tile * Tile;
            valid = sycl::min(int64_t(Tile), count - tile * Tile);
            break;
          }
          row += count;
          tile -= blocks;
        }
        // Bound both A and D on device. EP may leave trailing rows unused.
        if (e == experts || row >= m) return;
        valid = sycl::min(int64_t(valid), m - row);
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

at::Tensor run_w4a16(
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& scales,
    const std::optional<at::Tensor>& bias,
    at::Tensor d,
    const at::Tensor& counts,
    int64_t n,
    int64_t k,
    int64_t experts) {
  TORCH_CHECK(
      a.is_xpu() &&
          (a.scalar_type() == at::kBFloat16 || a.scalar_type() == at::kHalf),
      "W4A16 requires BF16 or FP16 XPU activations");
  auto check =
      [&](const at::Tensor& t, at::ScalarType type, at::IntArrayRef shape) {
        TORCH_CHECK(
            t.device() == a.device() && t.scalar_type() == type &&
                t.is_contiguous() && t.sizes() == shape,
            "W4A16 expected contiguous ",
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
      "W4A16 requires 2D A, positive experts, N divisible by 8 and K divisible "
      "by 32");
  const auto type = a.scalar_type();
  check(a, type, {a.size(0), k});
  check(b, at::kChar, {experts, n, k / 2});
  check(counts, at::kInt, {experts});
  check(d, type, {a.size(0), n});
  TORCH_CHECK(
      scales.dim() == 3 && scales.size(2) > 0 && k % scales.size(2) == 0 &&
          (k / scales.size(2)) % 32 == 0,
      "W4A16 group size must be a multiple of 32");
  check(scales, type, {experts, n, scales.size(2)});
  if (bias) check(*bias, type, {experts, n});
  if (!d.numel()) return d;
  auto run = [&]<typename T>() {
    if (a.size(0) >= 4 * experts)
      launch<T, 8>(a, b, scales, bias, d, counts, n, k, experts);
    else
      launch<T, 1>(a, b, scales, bias, d, counts, n, k, experts);
  };
  if (type == at::kHalf)
    run.template operator()<sycl::half>();
  else
    run.template operator()<sycl::ext::oneapi::bfloat16>();
  return d;
}
}  // namespace gpu::cutlass_kernel::grouped_gemm
