// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#include "dispatch_utils.h"
#include "utils.h"
#include "quantization/mx_quant_utils.h"
#include "quantization/utils.h"
#include "quant_ns.h"
#include "sycl_launch.h"

namespace vllm {
inline namespace VLLM_QUANT_KERNEL_NS {

// Same formulas as gelu_kernel / gelu_tanh_kernel in activation.cpp.
// Keep the result in float for the fused absmax and quantization steps,
// consistent with the fused SiLU MXFP8 kernel.
template <bool TANH_APPROX>
inline float fused_gelu_mxfp8_value(float x) {
  if constexpr (TANH_APPROX) {
    // PyTorch GELU, approximate="tanh":
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    constexpr float BETA = 0.7978845608028654f;
    constexpr float KAPPA = 0.044715f;
    const float x_cube = x * x * x;
    const float inner = BETA * (x + KAPPA * x_cube);
    return 0.5f * x * (1.0f + sycl::tanh(inner));
  } else {
    // PyTorch GELU, approximate="none":
    // 0.5 * x * (1 + erf(x / sqrt(2)))
    constexpr float ALPHA = 0.7071067811865475f;
    return 0.5f * x * (1.0f + sycl::erf(x * ALPHA));
  }
}

// One lane reads eight FP16/BF16 values as a 16-byte vector and writes eight
// FP8 values as one packed store. Four adjacent lanes form a 32-value MX group.
template <
    typename scalar_t,
    typename out_t,
    mx::ScaleLayout LAYOUT,
    bool TANH_APPROX,
    typename scale_t>
class fused_gelu_mxfp8_quant_kernel {
 public:
  fused_gelu_mxfp8_quant_kernel(
      out_t* __restrict__ out_,
      scale_t* __restrict__ scales_,
      const scalar_t* __restrict__ input_,
      int num_vecs_,
      int vecs_per_row_,
      int num_tokens_)
      : out(out_),
        scales(scales_),
        input(input_),
        num_vecs(num_vecs_),
        vecs_per_row(vecs_per_row_),
        num_tokens(num_tokens_) {}

  void operator()
      [[sycl::reqd_sub_group_size(32),
        sycl::reqd_work_group_size(mx::kWorkGroupSize)]] (
          sycl::nd_item<1> item) const {
    constexpr int VEC = mx::kVec;
    const int v = mx::flat_index(item);
    const bool active = v < num_vecs;

    float res[VEC];
    float absmax = 0.0f;

    if (active) {
      const auto x = reinterpret_cast<const vec_n_t<scalar_t, VEC>*>(input)[v];

#pragma unroll
      for (int k = 0; k < VEC; ++k) {
        const float xf = static_cast<float>(x.val[k]);
        res[k] = fused_gelu_mxfp8_value<TANH_APPROX>(xf);
        absmax = sycl::fmax(absmax, sycl::fabs(res[k]));
      }
    }

    // Inactive lanes also participate in subgroup operations, as in the
    // fused SiLU MXFP8 kernel.
    auto sg = item.get_sub_group();
    absmax = mx::group_absmax(sg, absmax, mx::kLanesPerGroup);

    float inv_scale;
    const float y_s = mx::mxfp8_scale<out_t>(absmax, inv_scale);

    if constexpr (
        LAYOUT == mx::ScaleLayout::kRowMajor &&
        std::is_same_v<scale_t, uint8_t>) {
      // Avoid scattered byte stores: pack four adjacent e8m0 scales into
      // one uint32 store where possible. All subgroup lanes must call this,
      // including inactive lanes at the end of the tensor.
      mx::store_e8m0_row_major_packed(sg, scales, v, num_vecs, y_s);

      if (!active) return;

      reinterpret_cast<mx::fp8x8_t*>(out)[v] =
          mx::mxfp8_pack8<out_t>(res, inv_scale);
      return;
    }

    if (!active) return;

    if (v % mx::kLanesPerGroup == 0) {
      if constexpr (LAYOUT == mx::ScaleLayout::kColMajor) {
        const int token = v / vecs_per_row;
        const int col = v - token * vecs_per_row;
        const int group = col / mx::kLanesPerGroup;

        scales[static_cast<int64_t>(group) * num_tokens + token] =
            mx::encode_scale<scale_t>(y_s);
      } else {
        scales[v / mx::kLanesPerGroup] = mx::encode_scale<scale_t>(y_s);
      }
    }

    reinterpret_cast<mx::fp8x8_t*>(out)[v] =
        mx::mxfp8_pack8<out_t>(res, inv_scale);
  }

 private:
  out_t* __restrict__ out;
  scale_t* __restrict__ scales;
  const scalar_t* __restrict__ input;
  const int num_vecs;
  const int vecs_per_row;
  const int num_tokens;
};

}  // namespace VLLM_QUANT_KERNEL_NS
}  // namespace vllm

namespace VLLM_QUANT_NS {

// Dense-only GELU + MXFP8 quantization.
// input/out: [num_tokens, hidden_size]
// scales:    logical [num_tokens, hidden_size / 32], float8_e8m0fnu
//
// The op schema supplies approximate="none" and
// is_scale_transposed=False as their defaults.
void fused_gelu_mxfp8_quant(
    torch::Tensor& out,
    const torch::Tensor& input,
    torch::Tensor& scales,
    int64_t group_size,
    const std::string& approximate,
    bool is_scale_transposed) {
  TORCH_CHECK(
      approximate == "none" || approximate == "tanh",
      "approximate must be 'none' or 'tanh'");
  TORCH_CHECK(
      group_size == vllm::mx::kGroupSize, "MXFP8 group_size must be 32");
  TORCH_CHECK(
      input.dtype() == torch::kFloat16 || input.dtype() == torch::kBFloat16,
      "input must be float16 or bfloat16");
  TORCH_CHECK(
      out.dtype() == torch::kFloat8_e4m3fn ||
          out.dtype() == torch::kFloat8_e5m2,
      "out must be float8_e4m3fn or float8_e5m2");
  TORCH_CHECK(
      input.dim() == 2 && out.dim() == 2,
      "input and out must be 2-dimensional");
  TORCH_CHECK(
      input.is_contiguous() && out.is_contiguous(),
      "input and out must be contiguous");
  TORCH_CHECK(
      input.sizes() == out.sizes(), "out must have the same shape as input");
  TORCH_CHECK(
      input.device() == out.device() && input.device() == scales.device(),
      "input, out, and scales must be on the same device");

  const int64_t num_tokens = input.size(0);
  const int64_t hidden_size = input.size(1);
  TORCH_CHECK(
      hidden_size > 0 && hidden_size % group_size == 0,
      "hidden_size must be positive and divisible by 32");

  const int64_t num_groups = hidden_size / group_size;
  TORCH_CHECK(
      scales.scalar_type() == torch::kFloat8_e8m0fnu,
      "scales must be float8_e8m0fnu");
  TORCH_CHECK(
      scales.dim() == 2 && scales.size(0) == num_tokens &&
          scales.size(1) == num_groups,
      "scales must have logical shape "
      "[num_tokens, hidden_size / 32]");
  TORCH_CHECK(
      is_scale_transposed ? scales.t().is_contiguous() : scales.is_contiguous(),
      "scales must have the layout specified by is_scale_transposed");

  const int64_t vecs_per_row = hidden_size / vllm::mx::kVec;

  // mx::flat_index and kernel indexing use int. Keep the same conservative
  // num_vecs bound as the existing fused SiLU MXFP8 launch.
  TORCH_CHECK(
      num_tokens <= std::numeric_limits<int>::max() &&
          vecs_per_row <= std::numeric_limits<int>::max() &&
          (num_tokens == 0 ||
           vecs_per_row <= std::numeric_limits<int>::max() / (2 * num_tokens)),
      "input is too large for the MXFP8 kernel");

  const int64_t num_vecs = num_tokens * vecs_per_row;

  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
      "input must be 16-byte aligned and out must be 8-byte aligned");

  if (num_tokens == 0) return;

  const at::DeviceGuard device_guard(input.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  const int64_t wg_size = vllm::mx::kWorkGroupSize;
  const int64_t num_wgs = (num_vecs + wg_size - 1) / wg_size;

  VLLM_DISPATCH_HALF_TYPES(input.scalar_type(), "fused_gelu_mxfp8_quant", [&] {
    using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type;
    const auto* input_ptr =
        reinterpret_cast<const sycl_t*>(input.data_ptr<scalar_t>());

    auto launch =
        [&](auto out_ptr, auto layout_tag, auto mode_tag, auto* scales_ptr) {
          using out_t = std::remove_pointer_t<decltype(out_ptr)>;
          using scale_t = std::remove_pointer_t<decltype(scales_ptr)>;

          vllm::xpu::sycl_kernel_submit(
              queue,
              sycl::nd_range<1>(num_wgs * wg_size, wg_size),
              vllm::fused_gelu_mxfp8_quant_kernel<
                  sycl_t,
                  out_t,
                  decltype(layout_tag)::value,
                  decltype(mode_tag)::value,
                  scale_t>(
                  out_ptr,
                  scales_ptr,
                  input_ptr,
                  static_cast<int>(num_vecs),
                  static_cast<int>(vecs_per_row),
                  static_cast<int>(num_tokens)));
        };

    auto dispatch = [&](auto out_ptr, auto mode_tag) {
      using L = vllm::mx::ScaleLayout;

      auto by_layout = [&](auto* scales_ptr) {
        if (is_scale_transposed) {
          launch(
              out_ptr,
              std::integral_constant<L, L::kColMajor>{},
              mode_tag,
              scales_ptr);
        } else {
          launch(
              out_ptr,
              std::integral_constant<L, L::kRowMajor>{},
              mode_tag,
              scales_ptr);
        }
      };

      by_layout(reinterpret_cast<uint8_t*>(scales.data_ptr()));
    };

    auto by_mode = [&](auto out_ptr) {
      if (approximate == "tanh") {
        dispatch(out_ptr, std::true_type{});
      } else {
        dispatch(out_ptr, std::false_type{});
      }
    };

    if (out.dtype() == torch::kFloat8_e4m3fn) {
      by_mode(out.data_ptr<at::Float8_e4m3fn>());
    } else {
      by_mode(out.data_ptr<at::Float8_e5m2>());
    }
  });
}

}  // namespace VLLM_QUANT_NS
