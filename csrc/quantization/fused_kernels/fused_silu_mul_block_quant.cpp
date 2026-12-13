// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include <limits>
#include <type_traits>

#include "dispatch_utils.h"
#include "utils.h"
#include "quantization/fp8/quant_utils.h"
#include "quantization/fused_kernels/quant_conversions.h"
#include "quantization/moe_scale_layout.h"
#include "quantization/swiglu_limit.h"
#include "quantization/mx_quant_utils.h"
#include "quantization/utils.h"
#include "quant_ns.h"

namespace vllm {
inline namespace VLLM_QUANT_KERNEL_NS {
template <typename scalar_t, typename out_t, int CPT, bool CLAMP = false>
class silu_and_mul_per_block_quant_kernel {
 public:
  silu_and_mul_per_block_quant_kernel(
      out_t* __restrict__ out_,
      float* __restrict__ scales_,
      const scalar_t* __restrict__ input_,
      const float* scale_ub_,
      const int hidden_size_,
      const int num_groups_,
      const int group_size_,
      const int chunks_shift_,
      const int lanes_per_group_,
      const int lanes_per_group_mask_,
      const int64_t scale_stride_token_,
      const int64_t scale_stride_group_,
      const bool scale_ue8m0_,
      const MoEScaleLayout moe_layout_ = {},
      const float swiglu_limit_ = kSwigluLimitDisabled)
      : out(out_),
        scales(scales_),
        input(input_),
        scale_ub(scale_ub_),
        hidden_size(hidden_size_),
        num_groups(num_groups_),
        group_size(group_size_),
        chunks_shift(chunks_shift_),
        lanes_per_group(lanes_per_group_),
        lanes_per_group_mask(lanes_per_group_mask_),
        scale_stride_token(scale_stride_token_),
        scale_stride_group(scale_stride_group_),
        scale_ue8m0(scale_ue8m0_),
        moe_layout(moe_layout_),
        swiglu_limit(swiglu_limit_) {}

  void operator()
      [[sycl::reqd_sub_group_size(32)]] (sycl::nd_item<2> item) const {
    const int col_tile = static_cast<int>(item.get_group(0));
    const int col_tiles = static_cast<int>(item.get_group_range(0));
    const int token_idx = static_cast<int>(item.get_group(1));
    const int tid = static_cast<int>(item.get_local_id(1));
    const int local_range = static_cast<int>(item.get_local_range(1));
    const int grid_cols = col_tiles * local_range;
    auto sg = item.get_sub_group();
    const int lane = sg.get_local_id()[0];

    constexpr int VEC = 16 / sizeof(scalar_t);
    const int num_chunks = hidden_size / VEC;
    const int threads_per_row = num_chunks / CPT;

    const scalar_t* token_gate =
        input + static_cast<int64_t>(token_idx) * hidden_size * 2;
    const scalar_t* token_up = token_gate + hidden_size;
    out_t* token_output = out + static_cast<int64_t>(token_idx) * hidden_size;
    const auto* vgate =
        reinterpret_cast<const vec_n_t<scalar_t, VEC>*>(token_gate);
    const auto* vup = reinterpret_cast<const vec_n_t<scalar_t, VEC>*>(token_up);
    auto* vout = reinterpret_cast<vec_n_t<out_t, VEC>*>(token_output);

    for (int base = col_tile * local_range; base < threads_per_row;
         base += grid_cols) {
      const int t = base + tid;
      const bool active = t < threads_per_row;
      const int c0 = t * CPT;

      float res[CPT][VEC];
      float lane_absmax = 0.0f;
      if (active) {
#pragma unroll
        for (int j = 0; j < CPT; ++j) {
          vec_n_t<scalar_t, VEC> g = vgate[c0 + j];
          vec_n_t<scalar_t, VEC> u = vup[c0 + j];
#pragma unroll
          for (int k = 0; k < VEC; ++k) {
            float gf = static_cast<float>(g.val[k]);
            float uf = static_cast<float>(u.val[k]);
            if constexpr (CLAMP) {
              gf = swiglu_clamp_gate(gf, swiglu_limit);
              uf = swiglu_clamp_up(uf, swiglu_limit);
            }
            const float r = (gf / (1.0f + sycl::exp(-gf))) * uf;
            res[j][k] = r;
            lane_absmax = sycl::max(lane_absmax, sycl::fabs(r));
          }
        }
      }

      // Segmented max over the lanes_per_group consecutive lanes of a group.
      float gmax = lane_absmax;
      if (lanes_per_group > 1) {
        gmax = sycl::max(gmax, sycl::permute_group_by_xor(sg, gmax, 1));
      }
      if (lanes_per_group > 2) {
        gmax = sycl::max(gmax, sycl::permute_group_by_xor(sg, gmax, 2));
      }
      if (lanes_per_group > 4) {
        gmax = sycl::max(gmax, sycl::permute_group_by_xor(sg, gmax, 4));
      }
      if (lanes_per_group > 8) {
        gmax = sycl::max(gmax, sycl::permute_group_by_xor(sg, gmax, 8));
      }

      float group_scale;
      float inv_scale;
      if constexpr (std::is_same_v<out_t, int8_t>) {
        group_scale =
            std::max(gmax / 127.0f, std::numeric_limits<float>::epsilon());
        inv_scale = 1.0f / group_scale;
      } else {
        const float fp8_max = static_cast<float>(fp8::quant_type_max_v<out_t>);
        group_scale =
            sycl::max(gmax / fp8_max, fp8::min_scaling_factor<out_t>::val());
        if (scale_ub != nullptr) {
          group_scale = sycl::min(group_scale, *scale_ub);
          group_scale =
              sycl::max(group_scale, fp8::min_scaling_factor<out_t>::val());
        }
        if (scale_ue8m0) {
          const float pow2_exp = sycl::ceil(
              sycl::log2(sycl::fmax(sycl::fabs(group_scale), 1e-10f)));
          group_scale = sycl::exp2(pow2_exp);
          inv_scale = sycl::exp2(-pow2_exp);
        } else {
          inv_scale = 1.0f / group_scale;
        }
      }

      if (active) {
#pragma unroll
        for (int j = 0; j < CPT; ++j) {
          PackedBytes<VEC> packed;
#pragma unroll
          for (int k = 0; k < VEC; ++k) {
            const out_t q =
                vllm::ScaledQuant<out_t, true>::quant_fn(res[j][k], inv_scale);
            packed.set(k, sycl::bit_cast<uint8_t>(q));
          }
          packed.store(vout + c0 + j);
        }
      }

      if (active && (lane & lanes_per_group_mask) == 0) {
        const int g_idx = c0 >> chunks_shift;
        if (moe_layout.enabled()) {
          moe_layout.store(token_idx, g_idx, group_scale);
        } else {
          const int64_t scale_idx =
              static_cast<int64_t>(token_idx) * scale_stride_token +
              static_cast<int64_t>(g_idx) * scale_stride_group;
          scales[scale_idx] = group_scale;
        }
      }
    }
  }

 private:
  out_t* __restrict__ out;
  float* __restrict__ scales;
  const scalar_t* __restrict__ input;
  const float* scale_ub;
  const int hidden_size;
  const int num_groups;
  const int group_size;
  const int chunks_shift;
  const int lanes_per_group;
  const int lanes_per_group_mask;
  const int64_t scale_stride_token;
  const int64_t scale_stride_group;
  const bool scale_ue8m0;
  const MoEScaleLayout moe_layout;
  const float swiglu_limit;
};

// MXFP8, one lane per 16-byte vector of the output. kMoE selects the routed
// MoE scale surface; row- vs column-major is a uniform runtime switch.
template <typename scalar_t, typename out_t, bool kMoE, bool CLAMP = false>
class silu_and_mul_mxfp8_quant_kernel {
 public:
  silu_and_mul_mxfp8_quant_kernel(
      out_t* __restrict__ out_,
      float* __restrict__ scales_,
      const scalar_t* __restrict__ input_,
      const int num_vecs_,
      const int vecs_per_row_,
      const int num_tokens_,
      const MoEScaleLayout moe_layout_,
      const bool col_major_,
      const float swiglu_limit_ = kSwigluLimitDisabled)
      : input(input_),
        num_vecs(num_vecs_),
        vecs_per_row(vecs_per_row_),
        out(out_),
        scales(scales_),
        num_tokens(num_tokens_),
        moe_layout(moe_layout_),
        col_major(col_major_),
        swiglu_limit(swiglu_limit_) {}

  void operator()
      [[sycl::reqd_sub_group_size(32),
        sycl::reqd_work_group_size(mx::kWorkGroupSize)]] (
          sycl::nd_item<1> item) const {
    constexpr int VEC = mx::kVec;
    const int v = mx::flat_index(item);
    const bool active = v < num_vecs;
    const int token = v / vecs_per_row;
    const int col = v - token * vecs_per_row;

    float res[VEC];
    float absmax = 0.0f;
    if (active) {
      const auto* vin = reinterpret_cast<const vec_n_t<scalar_t, VEC>*>(input);
      const int gate = 2 * token * vecs_per_row + col;
      const vec_n_t<scalar_t, VEC> g = vin[gate];
      const vec_n_t<scalar_t, VEC> u = vin[gate + vecs_per_row];
#pragma unroll
      for (int k = 0; k < VEC; ++k) {
        float gf = static_cast<float>(g.val[k]);
        float uf = static_cast<float>(u.val[k]);
        if constexpr (CLAMP) {
          gf = swiglu_clamp_gate(gf, swiglu_limit);
          uf = swiglu_clamp_up(uf, swiglu_limit);
        }
        res[k] = (gf / (1.0f + sycl::exp(-gf))) * uf;
        absmax = sycl::fmax(absmax, sycl::fabs(res[k]));
      }
    }
    absmax = mx::group_absmax(item.get_sub_group(), absmax, mx::kLanesPerGroup);
    float inv_scale;
    const float y_s = mx::mxfp8_scale<out_t>(absmax, inv_scale);
    if (!active) return;

    if (col % mx::kLanesPerGroup == 0) {
      if constexpr (kMoE) {
        moe_layout.store(token, col / mx::kLanesPerGroup, y_s);
      } else if (col_major) {
        scales[(col / mx::kLanesPerGroup) * num_tokens + token] = y_s;
      } else {
        // Row-major: group v / 4.
        scales[v / mx::kLanesPerGroup] = y_s;
      }
    }
    reinterpret_cast<mx::fp8x8_t*>(out)[v] =
        mx::mxfp8_pack8<out_t>(res, inv_scale);
  }

 private:
  const scalar_t* __restrict__ input;
  const int num_vecs;
  const int vecs_per_row;
  out_t* __restrict__ out;
  float* __restrict__ scales;
  const int num_tokens;
  const MoEScaleLayout moe_layout;
  const bool col_major;
  const float swiglu_limit;
};

}  // namespace VLLM_QUANT_KERNEL_NS
}  // namespace vllm

namespace VLLM_QUANT_NS {

void silu_and_mul_per_block_quant(
    torch::Tensor& out,
    torch::Tensor const& input,
    torch::Tensor& scales,
    int64_t group_size,
    std::optional<torch::Tensor> scale_ub,
    bool is_scale_transposed,
    bool scale_ue8m0,
    std::optional<torch::Tensor> expert_scale_desc,
    std::optional<double> swiglu_limit) {
  TORCH_CHECK(
      out.dtype() == torch::kFloat8_e4m3fn ||
          out.dtype() == torch::kFloat8_e5m2 || out.dtype() == torch::kInt8,
      "out must be float8_e4m3fn, float8_e5m2, or int8");
  TORCH_CHECK(
      input.dtype() == torch::kFloat16 || input.dtype() == torch::kBFloat16,
      "input must be float16 or bfloat16");
  TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(
      expert_scale_desc.has_value() || scales.dtype() == torch::kFloat32,
      "scales must be float32");
  TORCH_CHECK(
      !expert_scale_desc.has_value() || scale_ue8m0,
      "expert_scale_desc emits raw e8m0 scales, so scale_ue8m0 must be set");
  TORCH_CHECK(
      !expert_scale_desc.has_value() || !is_scale_transposed,
      "expert_scale_desc owns the scale layout, so is_scale_transposed must "
      "be false");
  TORCH_CHECK(
      group_size == 32 || group_size == 64 || group_size == 128,
      "group_size must be 32, 64, or 128, got ",
      group_size);
  if (scale_ub.has_value()) {
    TORCH_CHECK(
        out.dtype() == torch::kFloat8_e4m3fn ||
            out.dtype() == torch::kFloat8_e5m2,
        "scale_ub is only supported for FP8 output");
  }

  const int64_t num_tokens = input.size(0);
  const int64_t hidden_size = out.size(-1);
  const int64_t num_groups = hidden_size / group_size;
  TORCH_CHECK(input.dim() == 2, "input must be 2-dimensional");
  TORCH_CHECK(out.dim() == 2, "out must be 2-dimensional");
  TORCH_CHECK(
      input.size(-1) == hidden_size * 2,
      "input last dim must be 2 * hidden_size");
  TORCH_CHECK(
      hidden_size % group_size == 0,
      "hidden_size must be divisible by group_size");
  TORCH_CHECK(
      out.size(0) == num_tokens,
      "out.size(0) must equal num_tokens (input.size(0))");
  TORCH_CHECK(
      scales.size(1) == num_groups &&
          (expert_scale_desc.has_value() ? scales.size(0) >= num_tokens
                                         : scales.size(0) == num_tokens),
      "scales must have logical shape [num_tokens, num_groups], or "
      "[padded_scale_rows, num_groups] with expert_scale_desc");

  const float limit = vllm::swiglu_limit_value(swiglu_limit);
  if (num_tokens == 0) return;

  const auto moe_layout = vllm::make_moe_scale_layout(
      scales, expert_scale_desc, static_cast<int>(num_groups), num_tokens);

  const int64_t scale_stride_token =
      is_scale_transposed ? 1LL : static_cast<int64_t>(num_groups);
  const int64_t scale_stride_group = is_scale_transposed ? num_tokens : 1LL;

  const at::DeviceGuard device_guard(input.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  const float* scale_ub_ptr =
      scale_ub.has_value() ? scale_ub->data_ptr<float>() : nullptr;

  const int64_t mx_num_vecs = num_tokens * hidden_size / vllm::mx::kVec;
  const bool use_mx = group_size == vllm::mx::kGroupSize && scale_ue8m0 &&
                      out.dtype() != torch::kInt8 && !scale_ub.has_value() &&
                      mx_num_vecs <= std::numeric_limits<int>::max() / 2 &&
                      reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
                      reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0;
  if (use_mx) {
    const int64_t wg_size = vllm::mx::kWorkGroupSize;
    const int64_t mx_num_wgs = (mx_num_vecs + wg_size - 1) / wg_size;
    VLLM_DISPATCH_HALF_TYPES(
        input.scalar_type(), "silu_and_mul_mxfp8_quant", [&] {
          using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type;
          const auto* input_ptr =
              reinterpret_cast<const sycl_t*>(input.data_ptr<scalar_t>());
          float* scales_ptr =
              moe_layout.enabled() ? nullptr : scales.data_ptr<float>();
          auto launch = [&](auto out_ptr, auto moe_tag) {
            using out_t = std::remove_pointer_t<decltype(out_ptr)>;
            vllm::dispatch_swiglu_limit(limit, [&](auto clamp_tag) {
              queue.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::nd_range<1>(mx_num_wgs * wg_size, wg_size),
                    vllm::silu_and_mul_mxfp8_quant_kernel<
                        sycl_t,
                        out_t,
                        decltype(moe_tag)::value,
                        decltype(clamp_tag)::value>(
                        out_ptr,
                        scales_ptr,
                        input_ptr,
                        static_cast<int>(mx_num_vecs),
                        static_cast<int>(hidden_size / vllm::mx::kVec),
                        static_cast<int>(num_tokens),
                        moe_layout,
                        is_scale_transposed,
                        vllm::swiglu_limit_as<scalar_t>(limit)));
              });
            });
          };
          auto dispatch = [&](auto out_ptr) {
            if (moe_layout.enabled()) {
              launch(out_ptr, std::true_type{});
            } else {
              launch(out_ptr, std::false_type{});
            }
          };
          if (out.dtype() == torch::kFloat8_e4m3fn) {
            dispatch(out.data_ptr<at::Float8_e4m3fn>());
          } else {
            dispatch(out.data_ptr<at::Float8_e5m2>());
          }
        });
    return;
  }

  // The kernel is instantiated for half types only, so a 16-byte access is
  // always 8 elements wide.
  constexpr int vec_width = 8;
  const int64_t num_chunks = hidden_size / vec_width;
  const int64_t chunks_per_group = group_size / vec_width;
  const int chunks_shift = (group_size == 32) ? 2 : (group_size == 64 ? 3 : 4);
  const int eu_count = static_cast<int>(
      queue.get_device().get_info<sycl::info::device::max_compute_units>());

  VLLM_DISPATCH_HALF_TYPES(
      input.scalar_type(), "silu_and_mul_per_block_quant", [&] {
        using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type;
        const auto* input_ptr =
            reinterpret_cast<const sycl_t*>(input.data_ptr<scalar_t>());
        float* scales_ptr =
            moe_layout.enabled() ? nullptr : scales.data_ptr<float>();

        auto launch = [&](auto out_ptr, auto cpt_tag) {
          using out_t = std::remove_pointer_t<decltype(out_ptr)>;
          vllm::dispatch_swiglu_limit(limit, [&](auto clamp_tag) {
            // The clamped path is rare, so it only gets the CPT = 1
            // instantiation (binary size).
            constexpr int CPT =
                decltype(clamp_tag)::value ? 1 : decltype(cpt_tag)::value;
            const int64_t threads_per_row = num_chunks / CPT;
            const int lanes_per_group =
                static_cast<int>(chunks_per_group / CPT);
            const int lanes_per_group_mask = lanes_per_group - 1;
            int64_t wg_size =
                vllm::fused_quant_block_size(threads_per_row, 1, false);
            int64_t col_tiles = 1;
            if (num_tokens < 32 && threads_per_row > 32) {
              const int64_t tile_wg = (num_tokens <= 8) ? 32 : 64;
              if (threads_per_row > tile_wg) {
                wg_size = tile_wg;
                col_tiles = (threads_per_row + wg_size - 1) / wg_size;
              }
            }
            queue.submit([&](sycl::handler& h) {
              h.parallel_for(
                  sycl::nd_range<2>(
                      sycl::range<2>(col_tiles, num_tokens * wg_size),
                      sycl::range<2>(1, wg_size)),
                  vllm::silu_and_mul_per_block_quant_kernel<
                      sycl_t,
                      out_t,
                      CPT,
                      decltype(clamp_tag)::value>(
                      out_ptr,
                      scales_ptr,
                      input_ptr,
                      scale_ub_ptr,
                      static_cast<int>(hidden_size),
                      static_cast<int>(num_groups),
                      static_cast<int>(group_size),
                      chunks_shift,
                      lanes_per_group,
                      lanes_per_group_mask,
                      scale_stride_token,
                      scale_stride_group,
                      scale_ue8m0,
                      moe_layout,
                      vllm::swiglu_limit_as<scalar_t>(limit)));
            });
          });
        };

        auto dispatch = [&](auto out_ptr) {
          vllm::dispatch_quant_chunks(
              num_tokens,
              num_chunks,
              chunks_per_group,
              eu_count,
              [&](auto cpt_tag) { launch(out_ptr, cpt_tag); });
        };

        if (out.dtype() == torch::kFloat8_e4m3fn) {
          dispatch(out.data_ptr<at::Float8_e4m3fn>());
        } else if (out.dtype() == torch::kFloat8_e5m2) {
          dispatch(out.data_ptr<at::Float8_e5m2>());
        } else {
          dispatch(out.data_ptr<int8_t>());
        }
      });
}

}  // namespace VLLM_QUANT_NS
