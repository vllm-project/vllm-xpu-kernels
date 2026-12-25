#include <sycl/sycl.hpp>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <optional>
#include <string>
#include "utils.h"
#include "dispatch_utils.h"

#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/Float8_e5m2.h>
#include "quantization/fp8/quant_utils.h"
#include "quantization/utils.h"
#include "sycl_launch.h"

#define VLLM_LDG(arg) *(arg)

namespace vllm {

template <typename T>
inline T silu_kernel(const T& x) {
  // x * sigmoid(x)
  return (T)(((float)x) / (1.0f + sycl::exp((float)-x)));
}

template <typename T>
inline T gelu_fast_kernel(const T& x) {
  const float f = (float)x;
  const T t =
      (T)tanhf(((T)(f * 0.79788456f)) * (((T)1.0) + (T)(0.044715f * f) * x));
  return ((T)0.5) * x * (((T)1.0) + t);
}

template <typename T>
inline T gelu_new_kernel(const T& x) {
  // 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
  const float x3 = (float)(x * x * x);
  const T t = (T)tanhf((T)(0.79788456f * (float)(x + (T)(0.044715f * x3))));
  return ((T)0.5) * x * (((T)1.0) + t);
}

template <typename T>
inline T gelu_quick_kernel(const T& x) {
  // x * sigmoid(1.702 * x)
  return (T)(((float)x) / (1.0f + (T)sycl::exp(-1.702f * (float)x)));
}

template <typename T>
inline T relu2_no_mul_kernel(const T& x) {
  // square(relu(x))
  const float f = (float)x;
  const float r = f > 0.0f ? f : 0.0f;
  return (T)(r * r);
}

template <typename T>
inline T clamped_relu2_no_mul_kernel(const T& x, float limit) {
  const float clamped = limit * sycl::tanh(static_cast<float>(x) / limit);
  const T rounded = static_cast<T>(clamped);
  return sycl::isnan(clamped) ? rounded : relu2_no_mul_kernel(rounded);
}

template <typename T>
inline T gelu_kernel(const T& x) {
  // Equivalent to PyTorch GELU with 'none' approximation.
  // Refer to:
  // https://github.com/pytorch/pytorch/blob/8ac9b20d4b090c213799e81acf48a55ea8d437d6/aten/src/ATen/native/cuda/ActivationGeluKernel.cu#L36-L38
  const float f = (float)x;
  constexpr float ALPHA = M_SQRT1_2;
  return (T)(f * 0.5f * (1.0f + sycl::erf(f * ALPHA)));
}

template <typename T>
inline T gelu_tanh_kernel(const T& x) {
  // Equivalent to PyTorch GELU with 'tanh' approximation.
  // Refer to:
  // https://github.com/pytorch/pytorch/blob/8ac9b20d4b090c213799e81acf48a55ea8d437d6/aten/src/ATen/native/cuda/ActivationGeluKernel.cu#L25-L30
  const float f = (float)x;
  constexpr float BETA = M_SQRT2 * M_2_SQRTPI * 0.5f;
  constexpr float KAPPA = 0.044715;
  float x_cube = f * f * f;
  float inner = BETA * (f + KAPPA * x_cube);
  return (T)(0.5f * f * (1.0f + sycl::tanh(inner)));
}

template <typename T>
inline T fatrelu_kernel(const T& x, const float threshold) {
  const float f = (float)x;
  return (T)(f > threshold ? f : 0.0f);
}

template <
    typename scalar_t,
    scalar_t (*ACT_FN)(const scalar_t&),
    bool act_first>
inline scalar_t compute(const scalar_t& x, const scalar_t& y) {
  return act_first ? ACT_FN(x) * y : x * ACT_FN(y);
}

template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&)>
class act_kernel {
 public:
  act_kernel(
      scalar_t* __restrict__ out,          // [..., d]
      const scalar_t* __restrict__ input,  // [..., d]
      const int d)
      : out_(out), input_(input), d_(d) {}

  void operator() [[sycl::reqd_sub_group_size(32)]] (
      const sycl::nd_item<3>& item_ct1) const {
    const int64_t token_idx = item_ct1.get_group(2);
    for (int64_t idx = item_ct1.get_local_id(2); idx < d_;
         idx += item_ct1.get_local_range(2)) {
      const scalar_t x = input_[token_idx * d_ + idx];
      out_[token_idx * d_ + idx] = ACT_FN(x);
    }
  }

 private:
  scalar_t* __restrict__ out_;          // [..., d]
  const scalar_t* __restrict__ input_;  // [..., d]
  const int d_;
};

template <
    typename scalar_t,
    scalar_t (*ACT_FN)(const scalar_t&),
    bool act_first>
class act_and_mul_kernel {
 public:
  act_and_mul_kernel(
      scalar_t* __restrict__ out,          // [..., d]
      const scalar_t* __restrict__ input,  // [..., 2, d]
      const int d)
      : out_(out), input_(input), d_(d) {}

  void operator() [[sycl::reqd_sub_group_size(32)]] (
      const sycl::nd_item<3>& item_ct1) const {
    const int64_t token_idx = item_ct1.get_group(2);
    for (int64_t idx = item_ct1.get_local_id(2); idx < d_;
         idx += item_ct1.get_local_range(2)) {
      const scalar_t x = input_[token_idx * 2 * d_ + idx];
      const scalar_t y = input_[token_idx * 2 * d_ + d_ + idx];
      out_[token_idx * d_ + idx] = compute<scalar_t, ACT_FN, act_first>(x, y);
    }
  }

 private:
  scalar_t* __restrict__ out_;          // [..., d]
  const scalar_t* __restrict__ input_;  // [..., 2, d]
  const int d_;
};

// Vectorized version of act_and_mul_kernel using aligned vector loads/stores.
// Each work-item processes VEC_SIZE elements per iteration, reducing memory
// transactions and improving bandwidth utilization.
template <
    typename scalar_t,
    scalar_t (*ACT_FN)(const scalar_t&),
    bool act_first,
    int VEC_SIZE>
class act_and_mul_vec_kernel {
 public:
  act_and_mul_vec_kernel(
      scalar_t* __restrict__ out,
      const scalar_t* __restrict__ input,
      const int d)
      : out_(out), input_(input), d_(d) {}

  void operator()(sycl::nd_item<1> item) const {
    using vec_t = vllm::xpu::aligned_vec<scalar_t, VEC_SIZE>;
    const int64_t token_idx = item.get_group(0);
    const int64_t offset = item.get_local_linear_id();
    const int64_t step = item.get_local_range(0);
    const int64_t bound = d_ / VEC_SIZE;

    for (int64_t i = offset; i < bound; i += step) {
      auto x_vec =
          reinterpret_cast<const vec_t*>(input_)[token_idx * bound * 2 + i];
      auto y_vec = reinterpret_cast<const vec_t*>(
          input_)[token_idx * bound * 2 + i + bound];
      vec_t out_vec;
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        out_vec[j] = compute<scalar_t, ACT_FN, act_first>(x_vec[j], y_vec[j]);
      }
      reinterpret_cast<vec_t*>(out_)[token_idx * bound + i] = out_vec;
    }
  }

 private:
  scalar_t* __restrict__ out_;
  const scalar_t* __restrict__ input_;
  const int d_;
};

template <
    typename scalar_t,
    scalar_t (*ACT_FN)(const scalar_t&),
    typename fp8_type,
    int VEC_SIZE,
    bool kBounded = false>
class act_and_mul_quant_vec_kernel {
 public:
  act_and_mul_quant_vec_kernel(
      fp8_type* __restrict__ out,          // [..., d]
      const scalar_t* __restrict__ input,  // [..., 2 * d]
      const float* __restrict__ scale,     // [1]
      const int d,
      const int64_t num_tokens,
      const int* __restrict__ num_valid_tokens_ptr)
      : out_(out),
        input_(input),
        scale_(scale),
        d_(d),
        num_tokens_(num_tokens),
        num_valid_tokens_ptr_(num_valid_tokens_ptr) {}

  void operator()(sycl::nd_item<1> item) const {
    if constexpr (kBounded) {
      // Device-filling grid striding over the routed rows.
      const int64_t row_bound =
          std::min<int64_t>(std::max(*num_valid_tokens_ptr_, 0), num_tokens_);
      for (int64_t token_idx = item.get_group(0); token_idx < row_bound;
           token_idx += item.get_group_range(0)) {
        quant_row(item, token_idx);
      }
    } else {
      // One work-group per row; a bounded launch without its own
      // instantiation exits the work-groups of unrouted rows.
      const int64_t token_idx = item.get_group(0);
      if (num_valid_tokens_ptr_ != nullptr &&
          token_idx >= std::min<int64_t>(
                           std::max(*num_valid_tokens_ptr_, 0), num_tokens_)) {
        return;
      }
      quant_row(item, token_idx);
    }
  }

 private:
  void quant_row(const sycl::nd_item<1>& item, const int64_t token_idx) const {
    using vec_t = vllm::xpu::aligned_vec<scalar_t, VEC_SIZE>;

    const int64_t offset = item.get_local_linear_id();
    const int64_t step = item.get_local_range(0);
    const int64_t bound = d_ / VEC_SIZE;

    const float inv_scale = 1.0f / (*scale_);
    const float fp8_max = static_cast<float>(fp8::quant_type_max_v<fp8_type>);

    // x and y halves are laid out contiguously: [x0..xd-1, y0..yd-1]
    const auto* v_x =
        reinterpret_cast<const vec_t*>(input_) + token_idx * bound * 2;
    const auto* v_y = v_x + bound;

    for (int64_t i = offset; i < bound; i += step) {
      vec_t xv = v_x[i];
      vec_t yv = v_y[i];
      // Pack VEC_SIZE fp8 results into an aligned vector for a single
      // coalesced store instead of VEC_SIZE scalar byte stores.
      vllm::xpu::aligned_vec<fp8_type, VEC_SIZE> out_vec;
#pragma unroll
      for (int j = 0; j < VEC_SIZE; j++) {
        float val = static_cast<float>(ACT_FN(xv[j]) * yv[j]) * inv_scale;
        float clamped = sycl::fmax(-fp8_max, sycl::fmin(val, fp8_max));
        out_vec[j] = static_cast<fp8_type>(clamped);
      }
      reinterpret_cast<vllm::xpu::aligned_vec<fp8_type, VEC_SIZE>*>(
          out_)[token_idx * bound + i] = out_vec;
    }
  }

  fp8_type* __restrict__ out_;          // [..., d]
  const scalar_t* __restrict__ input_;  // [..., 2 * d]
  const float* __restrict__ scale_;     // [1]
  const int d_;
  const int64_t num_tokens_;
  const int* __restrict__ num_valid_tokens_ptr_;
};

template <
    typename scalar_t,
    scalar_t (*ACT_FN)(const scalar_t&, const float),
    int VEC_SIZE>
class act_and_mul_with_param_vec_kernel {
 public:
  act_and_mul_with_param_vec_kernel(
      scalar_t* __restrict__ out,
      const scalar_t* __restrict__ input,
      const int d,
      const float param)
      : out_(out), input_(input), d_(d), param_(param) {}

  void operator()(sycl::nd_item<1> item) const {
    using vec_t = vllm::xpu::aligned_vec<scalar_t, VEC_SIZE>;
    const int64_t token_idx = item.get_group(0);
    const int64_t offset = item.get_local_linear_id();
    const int64_t step = item.get_local_range(0);
    const int64_t bound = d_ / VEC_SIZE;

    for (int64_t i = offset; i < bound; i += step) {
      auto x_vec =
          reinterpret_cast<const vec_t*>(input_)[token_idx * bound * 2 + i];
      auto y_vec = reinterpret_cast<const vec_t*>(
          input_)[token_idx * bound * 2 + i + bound];
      vec_t out_vec;
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        out_vec[j] = ACT_FN(x_vec[j], param_) * y_vec[j];
      }
      reinterpret_cast<vec_t*>(out_)[token_idx * bound + i] = out_vec;
    }
  }

 private:
  scalar_t* __restrict__ out_;
  const scalar_t* __restrict__ input_;
  const int d_;
  const float param_;
};

// Clamped SwiGLU used by DeepSeek-V4 style MoE shared experts. Unlike
// swigluoai_and_mul (interleaved gate/up and a hardcoded up bias of 1.0) this
// takes the split layout gate = input[..., :d], up = input[..., d:] and a
// configurable bias:
//   gate = clamp(gate, max=limit)
//   up   = clamp(up, min=-limit, max=limit)
//   out  = gate * sigmoid(alpha * gate) * (up + beta)
template <typename scalar_t, int VEC_SIZE>
class silu_and_mul_with_clamp_vec_kernel {
 public:
  silu_and_mul_with_clamp_vec_kernel(
      scalar_t* __restrict__ out,          // [..., d]
      const scalar_t* __restrict__ input,  // [..., 2 * d]
      const int d,
      const float limit,
      const float alpha,
      const float beta)
      : out_(out),
        input_(input),
        d_(d),
        limit_(limit),
        alpha_(alpha),
        beta_(beta) {}

  void operator()(sycl::nd_item<1> item) const {
    using vec_t = vllm::xpu::aligned_vec<scalar_t, VEC_SIZE>;
    const int64_t token_idx = item.get_group(0);
    const int64_t offset = item.get_local_linear_id();
    const int64_t step = item.get_local_range(0);
    const int64_t bound = d_ / VEC_SIZE;

    for (int64_t i = offset; i < bound; i += step) {
      auto gate_vec =
          reinterpret_cast<const vec_t*>(input_)[token_idx * bound * 2 + i];
      auto up_vec = reinterpret_cast<const vec_t*>(
          input_)[token_idx * bound * 2 + i + bound];
      vec_t out_vec;
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        float gate = static_cast<float>(gate_vec[j]);
        gate = gate > limit_ ? limit_ : gate;
        float up = static_cast<float>(up_vec[j]);
        up = up > limit_ ? limit_ : (up < -limit_ ? -limit_ : up);
        const float glu = gate / (1.0f + sycl::exp(-alpha_ * gate));
        out_vec[j] = static_cast<scalar_t>(glu * (up + beta_));
      }
      reinterpret_cast<vec_t*>(out_)[token_idx * bound + i] = out_vec;
    }
  }

 private:
  scalar_t* __restrict__ out_;          // [..., d]
  const scalar_t* __restrict__ input_;  // [..., 2 * d]
  const int d_;
  const float limit_;
  const float alpha_;
  const float beta_;
};

template <typename T>
[[intel::device_indirectly_callable]] inline __attribute__((always_inline)) T
swigluoai_and_mul(const T& gate, const T& up, float alpha, float limit) {
  // clamp gate: min=None, max=limit
  const float gate_f = (float)gate;
  const float clamped_gate = gate_f > limit ? limit : gate_f;

  // clamp up: min=-limit, max=limit
  const float up_f = (float)up;
  const float clamped_up =
      up_f > limit ? limit : (up_f < -limit ? -limit : up_f);

  // glu = gate * sigmoid(gate * alpha)
  const float sigmoid_val = 1.0f / (1.0f + sycl::exp(-clamped_gate * alpha));
  const float glu = clamped_gate * sigmoid_val;

  // (up + 1) * glu
  return (T)((clamped_up + 1.0f) * glu);
}

template <typename T>
[[intel::device_indirectly_callable]] inline __attribute__((always_inline)) T
swiglustep_and_mul(const T& gate, const T& up, float limit) {
  // gate = silu(gate).clamp(max=limit)
  const float gate_f = (float)gate;
  const float silu_gate = gate_f / (1.0f + sycl::exp(-gate_f));
  const float clamped_gate = silu_gate > limit ? limit : silu_gate;

  // up = up.clamp(min=-limit, max=limit)
  const float up_f = (float)up;
  const float clamped_up =
      up_f > limit ? limit : (up_f < -limit ? -limit : up_f);

  return (T)(clamped_gate * clamped_up);
}

template <typename T>
[[intel::device_indirectly_callable]] inline __attribute__((always_inline)) T
situ_and_mul(const T& gate, const T& up, float beta, float linear_beta) {
  const float gate_f = static_cast<float>(gate);
  const float up_f = static_cast<float>(up);
  const float activated_gate =
      beta * sycl::tanh(gate_f / beta) / (1.0f + sycl::exp(-gate_f));
  const float activated_up =
      linear_beta > 0.0f ? linear_beta * sycl::tanh(up_f / linear_beta) : up_f;
  return static_cast<T>(activated_gate * activated_up);
}

template <
    typename scalar_t,
    scalar_t (*ACT_FN)(
        const scalar_t&, const scalar_t&, const float, const float)>
class swigluoai_and_mul_kernel {
 public:
  swigluoai_and_mul_kernel(
      scalar_t* __restrict__ out,          // [..., d]
      const scalar_t* __restrict__ input,  // [..., 2, d]
      const int d,
      const float alpha,
      const float limit)
      : out(out), input(input), d(d), alpha(alpha), limit(limit) {}

  void operator()(sycl::nd_item<1> item) const {
    const int64_t token_idx = item.get_group(0);
    for (int64_t idx = item.get_local_id(0); idx < d;
         idx += item.get_local_range(0)) {
      // gate = x[..., ::2]  (even indices)
      const scalar_t gate = VLLM_LDG(&input[token_idx * 2 * d + 2 * idx]);
      // up = x[..., 1::2]   (odd indices)
      const scalar_t up = VLLM_LDG(&input[token_idx * 2 * d + 2 * idx + 1]);

      out[token_idx * d + idx] = ACT_FN(gate, up, alpha, limit);
    }
  }

 private:
  scalar_t* out;          // [..., d]
  const scalar_t* input;  // [..., topk, d]
  const int d;
  const float alpha;
  const float limit;
};

template <
    typename scalar_t,
    scalar_t (*ACT_FN)(const scalar_t&, const scalar_t&, const float)>
class swiglustep_and_mul_kernel {
 public:
  swiglustep_and_mul_kernel(
      scalar_t* __restrict__ out,          // [..., d]
      const scalar_t* __restrict__ input,  // [..., 2 * d]
      const int d,
      const float limit)
      : out(out), input(input), d(d), limit(limit) {}

  void operator()(sycl::nd_item<1> item) const {
    const int64_t token_idx = item.get_group(0);
    for (int64_t idx = item.get_local_id(0); idx < d;
         idx += item.get_local_range(0)) {
      // gate = first half, up = second half (contiguous chunks)
      const scalar_t gate = VLLM_LDG(&input[token_idx * 2 * d + idx]);
      const scalar_t up = VLLM_LDG(&input[token_idx * 2 * d + d + idx]);

      out[token_idx * d + idx] = ACT_FN(gate, up, limit);
    }
  }

 private:
  scalar_t* out;
  const scalar_t* input;
  const int d;
  const float limit;
};

template <typename scalar_t, int VEC_SIZE>
class situ_and_mul_kernel {
 public:
  situ_and_mul_kernel(
      scalar_t* __restrict__ out,
      const scalar_t* __restrict__ input,
      const int d,
      const float beta,
      const float linear_beta)
      : out(out), input(input), d(d), beta(beta), linear_beta(linear_beta) {}

  void operator()(sycl::nd_item<1> item) const {
    using vec_t = vllm::xpu::aligned_vec<scalar_t, VEC_SIZE>;
    const int64_t token_idx = item.get_group(0);
    const int64_t offset = item.get_local_linear_id();
    const int64_t step = item.get_local_range(0);
    const int64_t bound = d / VEC_SIZE;
    const auto* gate =
        reinterpret_cast<const vec_t*>(input) + token_idx * bound * 2;
    const auto* up = gate + bound;

    for (int64_t i = offset; i < bound; i += step) {
      const vec_t gate_vec = gate[i];
      const vec_t up_vec = up[i];
      vec_t out_vec;
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        out_vec[j] =
            vllm::situ_and_mul(gate_vec[j], up_vec[j], beta, linear_beta);
      }
      reinterpret_cast<vec_t*>(out)[token_idx * bound + i] = out_vec;
    }
  }

 private:
  scalar_t* out;
  const scalar_t* input;
  const int d;
  const float beta;
  const float linear_beta;
};

// Ops for masked_act_vec_kernel. Each computes one output element with the
// math of the matching unmasked op. A = kAny picks the activation with a
// uniform runtime switch, so activations sharing a layout share one kernel
// (binary size); any other A compiles that activation alone.
enum class MaskedAct {
  kAny,
  kSilu,
  kGelu,
  kGeluTanh,
  kSiluClamp,
  kSitu,
  kRelu2
};

template <typename T, MaskedAct A = MaskedAct::kAny>
struct masked_act_and_mul_op {
  static constexpr bool kGated = true;
  static constexpr bool kInterleaved = false;
  MaskedAct act;
  float p0;  // silu_with_clamp: limit; situ: beta
  float p1;  // silu_with_clamp: alpha; situ: linear_beta
  float p2;  // silu_with_clamp: beta
  // Calls f with the per-element functor of the activation; the switch is
  // hoisted out of the kernel loops.
  template <typename F>
  void visit(F&& f) const {
    if constexpr (A != MaskedAct::kAny) {
      apply<A>(f);
    } else {
      switch (act) {
        case MaskedAct::kSilu:
          return apply<MaskedAct::kSilu>(f);
        case MaskedAct::kGelu:
          return apply<MaskedAct::kGelu>(f);
        case MaskedAct::kGeluTanh:
          return apply<MaskedAct::kGeluTanh>(f);
        case MaskedAct::kSiluClamp:
          return apply<MaskedAct::kSiluClamp>(f);
        default:
          return apply<MaskedAct::kSitu>(f);
      }
    }
  }

 private:
  template <MaskedAct B, typename F>
  void apply(F& f) const {
    if constexpr (B == MaskedAct::kSilu) {
      f([](const T& x, const T& y) {
        return compute<T, silu_kernel, true>(x, y);
      });
    } else if constexpr (B == MaskedAct::kGelu) {
      f([](const T& x, const T& y) {
        return compute<T, gelu_kernel, true>(x, y);
      });
    } else if constexpr (B == MaskedAct::kGeluTanh) {
      f([](const T& x, const T& y) {
        return compute<T, gelu_tanh_kernel, true>(x, y);
      });
    } else if constexpr (B == MaskedAct::kSiluClamp) {
      const float limit = p0, alpha = p1, beta = p2;
      // Same math as silu_and_mul_with_clamp_vec_kernel.
      f([=](const T& x, const T& y) {
        float gate = static_cast<float>(x);
        gate = gate > limit ? limit : gate;
        float up = static_cast<float>(y);
        up = up > limit ? limit : (up < -limit ? -limit : up);
        const float glu = gate / (1.0f + sycl::exp(-alpha * gate));
        return static_cast<T>(glu * (up + beta));
      });
    } else {
      // SITU: (beta / 2) * tanh(gate / beta) * (1 + tanh(gate / 2)), times
      // up soft-capped to linear_beta * tanh(up / linear_beta) when
      // linear_beta > 0.
      const float beta = p0, linear_beta = p1;
      f([=](const T& x, const T& y) {
        const float g = static_cast<float>(x);
        const float u = static_cast<float>(y);
        const float gate = (0.5f * beta) * sycl::tanh(g / beta) *
                           (1.0f + sycl::tanh(g * 0.5f));
        const float up =
            linear_beta > 0.0f ? linear_beta * sycl::tanh(u / linear_beta) : u;
        return static_cast<T>(gate * up);
      });
    }
  }
};

template <typename T, MaskedAct A = MaskedAct::kAny>
struct masked_act_op {
  static constexpr bool kGated = false;
  static constexpr bool kInterleaved = false;
  MaskedAct act;
  template <typename F>
  void visit(F&& f) const {
    if constexpr (A != MaskedAct::kAny) {
      apply<A>(f);
    } else {
      switch (act) {
        case MaskedAct::kSilu:
          return apply<MaskedAct::kSilu>(f);
        case MaskedAct::kGelu:
          return apply<MaskedAct::kGelu>(f);
        case MaskedAct::kGeluTanh:
          return apply<MaskedAct::kGeluTanh>(f);
        default:
          return apply<MaskedAct::kRelu2>(f);
      }
    }
  }

 private:
  template <MaskedAct B, typename F>
  void apply(F& f) const {
    if constexpr (B == MaskedAct::kSilu) {
      f([](const T& x) { return silu_kernel(x); });
    } else if constexpr (B == MaskedAct::kGelu) {
      f([](const T& x) { return gelu_kernel(x); });
    } else if constexpr (B == MaskedAct::kGeluTanh) {
      f([](const T& x) { return gelu_tanh_kernel(x); });
    } else {
      f([](const T& x) { return relu2_no_mul_kernel(x); });
    }
  }
};

template <typename T>
struct masked_swigluoai_op {
  static constexpr bool kGated = true;
  static constexpr bool kInterleaved = true;  // gate = x[::2], up = x[1::2]
  float alpha;
  float limit;
  T operator()(const T& gate, const T& up) const {
    return swigluoai_and_mul(gate, up, alpha, limit);
  }
  template <typename F>
  void visit(F&& f) const {
    f(*this);
  }
};

template <typename T>
struct masked_swiglustep_op {
  static constexpr bool kGated = true;
  static constexpr bool kInterleaved = false;
  float limit;
  T operator()(const T& gate, const T& up) const {
    return swiglustep_and_mul(gate, up, limit);
  }
  template <typename F>
  void visit(F&& f) const {
    f(*this);
  }
};

template <typename T>
struct masked_clamped_relu2_op {
  static constexpr bool kGated = false;
  static constexpr bool kInterleaved = false;
  float limit;
  T operator()(const T& x) const {
    return clamped_relu2_no_mul_kernel(x, limit);
  }
  template <typename F>
  void visit(F&& f) const {
    f(*this);
  }
};

// Activation over only the valid token prefix of each expert: rows
// [0, valid_token_counts[e]) of expert e's [max_num_tokens, D] slice. A 2-D
// [T, D] input is a single expert. Later rows are left untouched. Work-group
// (e, j) strides over expert e's valid rows, one row at a time.
template <typename scalar_t, typename Op, int VEC_SIZE>
class masked_act_vec_kernel {
 public:
  masked_act_vec_kernel(
      scalar_t* __restrict__ out,          // [E, T, d]
      const scalar_t* __restrict__ input,  // [E, T, d], or [E, T, 2 * d] gated
      const int* __restrict__ valid_token_counts,  // [E]
      const int64_t max_num_tokens,
      const int d,
      const Op op)
      : out_(out),
        input_(input),
        valid_token_counts_(valid_token_counts),
        max_num_tokens_(max_num_tokens),
        d_(d),
        op_(op) {}

  void operator()(sycl::nd_item<2> item) const {
    using vec_t = vllm::xpu::aligned_vec<scalar_t, VEC_SIZE>;
    constexpr int64_t in_mult = Op::kGated ? 2 : 1;
    const int64_t expert = item.get_group(0);
    const int64_t first_row = expert * max_num_tokens_;
    const int64_t end_row =
        first_row +
        std::min<int64_t>(
            std::max(valid_token_counts_[expert], 0), max_num_tokens_);
    const int64_t vecs = d_ / VEC_SIZE;
    const auto* in = reinterpret_cast<const vec_t*>(input_);
    auto* out = reinterpret_cast<vec_t*>(out_);

    op_.visit([&](const auto& fn) {
      for (int64_t row = first_row + item.get_group(1); row < end_row;
           row += item.get_group_range(1)) {
        const vec_t* in_row = in + row * in_mult * vecs;
        for (int64_t i = item.get_local_id(1); i < vecs;
             i += item.get_local_range(1)) {
          vec_t r;
          if constexpr (!Op::kGated) {
            const vec_t x = in_row[i];
#pragma unroll
            for (int j = 0; j < VEC_SIZE; ++j) {
              r[j] = fn(x[j]);
            }
          } else if constexpr (Op::kInterleaved) {
            // Output elements [i * VEC, (i + 1) * VEC) read the 2 * VEC
            // interleaved gate/up inputs held by vectors 2i and 2i + 1.
            const vec_t a = in_row[2 * i];
            const vec_t b = in_row[2 * i + 1];
#pragma unroll
            for (int j = 0; j < VEC_SIZE; ++j) {
              const int e = 2 * j;
              const scalar_t gate = e < VEC_SIZE ? a[e] : b[e - VEC_SIZE];
              const scalar_t up =
                  e + 1 < VEC_SIZE ? a[e + 1] : b[e + 1 - VEC_SIZE];
              r[j] = fn(gate, up);
            }
          } else {
            const vec_t x = in_row[i];
            const vec_t y = in_row[vecs + i];
#pragma unroll
            for (int j = 0; j < VEC_SIZE; ++j) {
              r[j] = fn(x[j], y[j]);
            }
          }
          out[row * vecs + i] = r;
        }
      }
    });
  }

 private:
  scalar_t* __restrict__ out_;
  const scalar_t* __restrict__ input_;
  const int* __restrict__ valid_token_counts_;
  const int64_t max_num_tokens_;
  const int d_;
  const Op op_;
};

}  // namespace vllm

// Launch activation and gating kernel.
// Use ACT_FIRST (bool) indicating whether to apply the activation function
// first.
#define LAUNCH_ACTIVATION_GATE_KERNEL(KERNEL, ACT_FIRST)     \
  using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type;   \
  int d = input.size(-1) / 2;                                \
  int64_t num_tokens = input.numel() / input.size(-1);       \
  sycl::range<3> grid(1, 1, num_tokens);                     \
  sycl::range<3> block(1, 1, std::min(d, 1024));             \
  if (num_tokens == 0) {                                     \
    return;                                                  \
  }                                                          \
  auto out_ptr = out.data_ptr<scalar_t>();                   \
  auto input_ptr = input.data_ptr<scalar_t>();               \
  at::DeviceGuard device_guard(input.device());              \
  auto& queue = vllm::xpu::vllmGetQueue();                   \
  queue.submit([&](sycl::handler& cgh) {                     \
    cgh.parallel_for(                                        \
        sycl::nd_range<3>(grid * block, block),              \
        vllm::act_and_mul_kernel<sycl_t, KERNEL, ACT_FIRST>( \
            (sycl_t*)out_ptr, (sycl_t*)input_ptr, d));       \
  });

// Vectorized launch: dispatch to vec_size=1,2,4,8,16 based on d and dtype.
#define VEC_LAUNCH_ACT_AND_MUL(KERNEL, ACT_FIRST, N)                  \
  case N: {                                                           \
    queue.submit([&](sycl::handler& cgh) {                            \
      cgh.parallel_for(                                               \
          sycl::nd_range<1>(num_tokens * wg_size, wg_size),           \
          vllm::act_and_mul_vec_kernel<sycl_t, KERNEL, ACT_FIRST, N>( \
              (sycl_t*)out_ptr, (sycl_t*)input_ptr, d));              \
    });                                                               \
    break;                                                            \
  }

#define VEC_LAUNCH_ACT_AND_MUL_WITH_PARAM(KERNEL, N)                  \
  case N: {                                                           \
    queue.submit([&](sycl::handler& cgh) {                            \
      cgh.parallel_for(                                               \
          sycl::nd_range<1>(num_tokens * wg_size, wg_size),           \
          vllm::act_and_mul_with_param_vec_kernel<sycl_t, KERNEL, N>( \
              (sycl_t*)out_ptr, (sycl_t*)input_ptr, d, param));       \
    });                                                               \
    break;                                                            \
  }

#define LAUNCH_ACTIVATION_GATE_KERNEL_VEC(KERNEL, ACT_FIRST)                 \
  using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type;                   \
  int d = input.size(-1) / 2;                                                \
  int64_t num_tokens = input.numel() / input.size(-1);                       \
  if (num_tokens == 0) {                                                     \
    return;                                                                  \
  }                                                                          \
  auto out_ptr = out.data_ptr<scalar_t>();                                   \
  auto input_ptr = input.data_ptr<scalar_t>();                               \
  at::DeviceGuard device_guard(input.device());                              \
  auto& queue = vllm::xpu::vllmGetQueue();                                   \
  /* Vectorized memory-access width for this bandwidth-bound act_and_mul.    \
     Prefer the widest vector that still divides d (16B/thread for bf16).    \
     The work-group size below is capped at 1024, so large d is handled by   \
     the in-kernel loop rather than by shrinking the vector width. Picking   \
     the widest width maximizes HBM bandwidth: on real MoE/dense expert      \
     intermediate sizes this raises memory-bandwidth utilization from        \
     ~40-60% (previous shrink-to-1 heuristic) to ~85-89% across dGPU/BMG. */ \
  int vec_size = static_cast<int>(sizeof(float) * 4 / sizeof(scalar_t));     \
  while (vec_size > 1 && d % vec_size != 0) {                                \
    vec_size = vec_size >> 1;                                                \
  }                                                                          \
  int64_t wg_size = std::min(                                                \
      static_cast<int64_t>(d / vec_size), static_cast<int64_t>(1024));       \
  switch (vec_size) {                                                        \
    VEC_LAUNCH_ACT_AND_MUL(KERNEL, ACT_FIRST, 1);                            \
    VEC_LAUNCH_ACT_AND_MUL(KERNEL, ACT_FIRST, 2);                            \
    VEC_LAUNCH_ACT_AND_MUL(KERNEL, ACT_FIRST, 4);                            \
    VEC_LAUNCH_ACT_AND_MUL(KERNEL, ACT_FIRST, 8);                            \
    VEC_LAUNCH_ACT_AND_MUL(KERNEL, ACT_FIRST, 16);                           \
    default:                                                                 \
      TORCH_CHECK(false, "Unsupported vector size: ", vec_size);             \
  }

#define LAUNCH_ACTIVATION_GATE_KERNEL_WITH_PARAM_VEC(KERNEL, PARAM)       \
  using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type;                \
  int d = input.size(-1) / 2;                                             \
  int64_t num_tokens = input.numel() / input.size(-1);                    \
  if (num_tokens == 0) {                                                  \
    return;                                                               \
  }                                                                       \
  auto out_ptr = out.data_ptr<scalar_t>();                                \
  auto input_ptr = input.data_ptr<scalar_t>();                            \
  const float param = static_cast<float>(PARAM);                          \
  at::DeviceGuard device_guard(input.device());                           \
  auto& queue = vllm::xpu::vllmGetQueue();                                \
  /* Prefer the widest vector that divides d (see act_and_mul note): wide \
     vectorized access maximizes HBM bandwidth on this memory-bound op.   \
     Large d is handled by the 1024-capped work-group loop below. */      \
  int vec_size = static_cast<int>(sizeof(float) * 4 / sizeof(scalar_t));  \
  while (vec_size > 1 && d % vec_size != 0) {                             \
    vec_size = vec_size >> 1;                                             \
  }                                                                       \
  int64_t wg_size = std::min(                                             \
      static_cast<int64_t>(d / vec_size), static_cast<int64_t>(1024));    \
  switch (vec_size) {                                                     \
    VEC_LAUNCH_ACT_AND_MUL_WITH_PARAM(KERNEL, 1);                         \
    VEC_LAUNCH_ACT_AND_MUL_WITH_PARAM(KERNEL, 2);                         \
    VEC_LAUNCH_ACT_AND_MUL_WITH_PARAM(KERNEL, 4);                         \
    VEC_LAUNCH_ACT_AND_MUL_WITH_PARAM(KERNEL, 8);                         \
    VEC_LAUNCH_ACT_AND_MUL_WITH_PARAM(KERNEL, 16);                        \
    default:                                                              \
      TORCH_CHECK(false, "Unsupported vector size: ", vec_size);          \
  }

void silu_and_mul(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input)  // [..., 2 * d]
{
  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "silu_and_mul", [&] {
    LAUNCH_ACTIVATION_GATE_KERNEL_VEC(vllm::silu_kernel, true);
  });
}

// Fused SiLU + Mul + FP8 Quantization
// Input: [..., 2*d] in FP16/BF16, Output: [..., d] in FP8
// Dispatches to the vectorized kernel (VEC_SIZE=1..8) based on alignment.
#define LAUNCH_ACT_AND_MUL_QUANT_VEC(KERNEL, N)                              \
  case N: {                                                                  \
    int64_t wg_size = vllm::fused_quant_block_size(d / N, 2, false);         \
    VLLM_DISPATCH_FP8_TYPES(                                                 \
        out.scalar_type(), "act_and_mul_quant_vec_kernel_fp8", [&] {         \
          auto out_ptr = out.data_ptr<fp8_t>();                              \
          auto submit = [&](auto bounded_tag, int64_t num_wgs) {             \
            vllm::xpu::sycl_kernel_submit(                                   \
                queue,                                                       \
                sycl::nd_range<1>(num_wgs * wg_size, wg_size),               \
                vllm::act_and_mul_quant_vec_kernel<                          \
                    sycl_t,                                                  \
                    KERNEL,                                                  \
                    fp8_t,                                                   \
                    N,                                                       \
                    decltype(bounded_tag)::value>(                           \
                    out_ptr,                                                 \
                    (sycl_t*)input_ptr,                                      \
                    scale_ptr,                                               \
                    d,                                                       \
                    num_tokens,                                              \
                    num_valid_tokens_ptr));                                  \
          };                                                                 \
          /* Only the common bf16 -> e4m3 routed case gets the dedicated     \
             bounded kernel (binary size); the rest exit unrouted groups. */ \
          auto dispatch = [&](auto n_tag) {                                  \
            if constexpr (                                                   \
                decltype(n_tag)::value == 8 &&                               \
                std::is_same_v<scalar_t, at::BFloat16> &&                    \
                std::is_same_v<fp8_t, at::Float8_e4m3fn>) {                  \
              if (num_valid_tokens_ptr != nullptr) {                         \
                const int64_t eu_count =                                     \
                    queue.get_device()                                       \
                        .get_info<sycl::info::device::max_compute_units>();  \
                submit(                                                      \
                    std::true_type{},                                        \
                    std::clamp<int64_t>(                                     \
                        eu_count * 2048 / wg_size, 1, num_tokens));          \
                return;                                                      \
              }                                                              \
            }                                                                \
            submit(std::false_type{}, num_tokens);                           \
          };                                                                 \
          dispatch(std::integral_constant<int, N>{});                        \
        });                                                                  \
    break;                                                                   \
  }

#define LAUNCH_ACTIVATION_GATE_QUANT_KERNEL(KERNEL)                            \
  using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type;                     \
  int d = input.size(-1) / 2;                                                  \
  int64_t num_tokens = input.numel() / input.size(-1);                         \
  if (num_tokens == 0) {                                                       \
    return;                                                                    \
  }                                                                            \
  auto input_ptr = input.data_ptr<scalar_t>();                                 \
  auto scale_ptr = scale.data_ptr<float>();                                    \
  at::DeviceGuard device_guard(input.device());                                \
  auto& queue = vllm::xpu::vllmGetQueue();                                     \
  /* Use the widest vector the row divides by: the kernel already strides over \
     the row, and shrinking vec_size just so every work-item runs exactly one  \
     iteration narrows each access from 16B to 8B and costs ~30% of peak. */   \
  int vec_size = static_cast<int>(sizeof(float) * 4 / sizeof(sycl_t));         \
  while (vec_size > 1 && d % vec_size != 0) {                                  \
    vec_size = vec_size >> 1;                                                  \
  }                                                                            \
  switch (vec_size) {                                                          \
    LAUNCH_ACT_AND_MUL_QUANT_VEC(KERNEL, 1);                                   \
    LAUNCH_ACT_AND_MUL_QUANT_VEC(KERNEL, 2);                                   \
    LAUNCH_ACT_AND_MUL_QUANT_VEC(KERNEL, 4);                                   \
    LAUNCH_ACT_AND_MUL_QUANT_VEC(KERNEL, 8);                                   \
    default:                                                                   \
      TORCH_CHECK(false, "Unsupported vector size: ", vec_size);               \
  }

namespace {

// A null num_valid_tokens_ptr processes every row.
void silu_and_mul_quant_impl(
    torch::Tensor& out,
    torch::Tensor& input,
    torch::Tensor& scale,
    const int* num_valid_tokens_ptr) {
  TORCH_CHECK(
      out.dtype() == torch::kFloat8_e4m3fn ||
      out.dtype() == torch::kFloat8_e5m2);
  TORCH_CHECK(
      input.dtype() == torch::kFloat16 || input.dtype() == torch::kBFloat16);
  TORCH_CHECK(input.size(-1) % 2 == 0);
  VLLM_DISPATCH_HALF_TYPES(input.scalar_type(), "silu_and_mul_quant", [&] {
    LAUNCH_ACTIVATION_GATE_QUANT_KERNEL(vllm::silu_kernel);
  });
}

}  // namespace

void silu_and_mul_quant(
    torch::Tensor& out,    // [..., d] FP8
    torch::Tensor& input,  // [..., 2 * d] FP16/BF16
    torch::Tensor& scale)  // [1] FP32
{
  silu_and_mul_quant_impl(out, input, scale, nullptr);
}

// Under EP only the leading valid_token_counts[0] rows hold routed tokens;
// the rest are skipped and left untouched.
void masked_silu_and_mul_quant(
    torch::Tensor& out,    // [T, d] FP8
    torch::Tensor& input,  // [T, 2 * d] FP16/BF16
    torch::Tensor& scale,  // [1] FP32
    const torch::Tensor& valid_token_counts) {
  TORCH_CHECK(
      input.dim() == 2, "masked_silu_and_mul_quant expects a [T, 2 * d] input");
  TORCH_CHECK(
      valid_token_counts.scalar_type() == torch::kInt32 &&
          valid_token_counts.numel() == 1 &&
          valid_token_counts.device() == input.device(),
      "valid_token_counts must be a one-element int32 tensor on the input "
      "device");
  silu_and_mul_quant_impl(
      out, input, scale, valid_token_counts.data_ptr<int>());
}

void mul_and_silu(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input)  // [..., 2 * d]
{
  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "mul_and_silu", [&] {
    LAUNCH_ACTIVATION_GATE_KERNEL_VEC(vllm::silu_kernel, false);
  });
}

void gelu_and_mul(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input)  // [..., 2 * d]
{
  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "gelu_and_mul", [&] {
    LAUNCH_ACTIVATION_GATE_KERNEL_VEC(vllm::gelu_kernel, true);
  });
}

void gelu_tanh_and_mul(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input)  // [..., 2 * d]
{
  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "gelu_tanh_and_mul", [&] {
    LAUNCH_ACTIVATION_GATE_KERNEL_VEC(vllm::gelu_tanh_kernel, true);
  });
}

void fatrelu_and_mul(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input,  // [..., 2 * d]
    double threshold) {
  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "fatrelu_and_mul", [&] {
    LAUNCH_ACTIVATION_GATE_KERNEL_WITH_PARAM_VEC(
        vllm::fatrelu_kernel, threshold);
  });
}

// Launch element-wise activation kernel.
#define LAUNCH_ACTIVATION_KERNEL(KERNEL)                   \
  using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type; \
  int d = input.size(-1);                                  \
  int64_t num_tokens = input.numel() / input.size(-1);     \
  sycl::range<3> grid(1, 1, num_tokens);                   \
  sycl::range<3> block(1, 1, std::min(d, 1024));           \
  if (num_tokens == 0) {                                   \
    return;                                                \
  }                                                        \
  auto out_ptr = out.data_ptr<scalar_t>();                 \
  auto input_ptr = input.data_ptr<scalar_t>();             \
  at::DeviceGuard device_guard(input.device());            \
  auto& queue = vllm::xpu::vllmGetQueue();                 \
  queue.submit([&](sycl::handler& cgh) {                   \
    cgh.parallel_for(                                      \
        sycl::nd_range<3>(grid * block, block),            \
        vllm::act_kernel<sycl_t, KERNEL>(                  \
            (sycl_t*)out_ptr, (sycl_t*)input_ptr, d));     \
  });

#define LAUNCH_SWIGLUOAI_AND_MUL(KERNEL, ALPHA, LIMIT)                    \
  int d = input.size(-1) / 2;                                             \
  int64_t num_tokens = input.numel() / input.size(-1);                    \
  sycl::range<1> grid(num_tokens);                                        \
  sycl::range<1> block(std::min(d, 1024));                                \
  at::DeviceGuard device_guard(input.device());                           \
  auto& queue = vllm::xpu::vllmGetQueue();                                \
  VLLM_DISPATCH_FLOATING_TYPES(                                           \
      input.scalar_type(), "clamp_swiglu_kernel_with_params", [&] {       \
        queue.submit([&](sycl::handler& cgh) {                            \
          cgh.parallel_for(                                               \
              sycl::nd_range<1>(grid * block, block),                     \
              vllm::swigluoai_and_mul_kernel<scalar_t, KERNEL<scalar_t>>( \
                  out.data_ptr<scalar_t>(),                               \
                  input.data_ptr<scalar_t>(),                             \
                  d,                                                      \
                  ALPHA,                                                  \
                  LIMIT));                                                \
        });                                                               \
      });

void gelu_new(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input)  // [..., d]
{
  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "gelu_new", [&] {
    LAUNCH_ACTIVATION_KERNEL(vllm::gelu_new_kernel);
  });
}

void gelu_fast(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input)  // [..., d]
{
  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "gelu_fast", [&] {
    LAUNCH_ACTIVATION_KERNEL(vllm::gelu_fast_kernel);
  });
}

void gelu_quick(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input)  // [..., d]
{
  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "gelu_quick", [&] {
    LAUNCH_ACTIVATION_KERNEL(vllm::gelu_quick_kernel);
  });
}

void relu2_no_mul(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input)  // [..., d]
{
  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "relu2_no_mul", [&] {
    LAUNCH_ACTIVATION_KERNEL(vllm::relu2_no_mul_kernel);
  });
}

void clamped_relu2_no_mul(
    torch::Tensor& out,          // contiguous [..., d]
    const torch::Tensor& input,  // contiguous [..., d]
    double limit) {
  const float clamp_limit = static_cast<float>(limit);
  TORCH_CHECK(
      std::isfinite(clamp_limit) && clamp_limit > 0.0f,
      "clamped_relu2_no_mul requires a finite positive FP32 limit");
  TORCH_CHECK(
      input.is_xpu() && out.device() == input.device(),
      "clamped_relu2_no_mul requires input and output on the same XPU device");
  TORCH_CHECK(
      input.scalar_type() == out.scalar_type(),
      "clamped_relu2_no_mul requires matching input and output dtypes");
  TORCH_CHECK(
      input.is_contiguous() && out.is_contiguous(),
      "clamped_relu2_no_mul requires contiguous input and output");
  TORCH_CHECK(
      input.sizes() == out.sizes(),
      "clamped_relu2_no_mul requires matching input and output shapes");
  if (input.numel() == 0) {
    return;
  }
  at::DeviceGuard device_guard(input.device());
  auto& queue = vllm::xpu::vllmGetQueue();
  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "clamped_relu2_no_mul", [&] {
        using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type;
        const auto* src =
            reinterpret_cast<const sycl_t*>(input.const_data_ptr<scalar_t>());
        auto* dst = reinterpret_cast<sycl_t*>(out.data_ptr<scalar_t>());
        vllm::xpu::sycl_kernel_submit(
            queue, sycl::range<1>(input.numel()), [=](sycl::id<1> i) {
              dst[i[0]] =
                  vllm::clamped_relu2_no_mul_kernel(src[i[0]], clamp_limit);
            });
      });
}

void swigluoai_and_mul(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input,  // [..., 2 * d]
    double alpha,
    double limit) {
  LAUNCH_SWIGLUOAI_AND_MUL(vllm::swigluoai_and_mul, alpha, limit);
}

#define LAUNCH_SWIGLUSTEP_AND_MUL(KERNEL, LIMIT)                           \
  int d = input.size(-1) / 2;                                              \
  int64_t num_tokens = input.numel() / input.size(-1);                     \
  sycl::range<1> grid(num_tokens);                                         \
  sycl::range<1> block(std::min(d, 1024));                                 \
  at::DeviceGuard device_guard(input.device());                            \
  auto& queue = vllm::xpu::vllmGetQueue();                                 \
  VLLM_DISPATCH_FLOATING_TYPES(                                            \
      input.scalar_type(), "swiglustep_and_mul_kernel", [&] {              \
        queue.submit([&](sycl::handler& cgh) {                             \
          cgh.parallel_for(                                                \
              sycl::nd_range<1>(grid * block, block),                      \
              vllm::swiglustep_and_mul_kernel<scalar_t, KERNEL<scalar_t>>( \
                  out.data_ptr<scalar_t>(),                                \
                  input.data_ptr<scalar_t>(),                              \
                  d,                                                       \
                  LIMIT));                                                 \
        });                                                                \
      });

void swiglustep_and_mul(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input,  // [..., 2 * d]
    double limit) {
  LAUNCH_SWIGLUSTEP_AND_MUL(vllm::swiglustep_and_mul, limit);
}

void situ_and_mul(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input,  // [..., 2 * d]
    double beta,
    double linear_beta) {
  TORCH_CHECK(
      std::isfinite(beta) && beta > 0.0,
      "SITU beta must be finite and greater than zero");
  TORCH_CHECK(std::isfinite(linear_beta), "SITU linear_beta must be finite");
  TORCH_CHECK(input.dim() >= 1, "SITU input must have at least one dimension");
  TORCH_CHECK(
      input.size(-1) > 0 && input.size(-1) % 2 == 0,
      "SITU input last dimension must be positive and even");
  TORCH_CHECK(input.is_contiguous(), "SITU input must be contiguous");
  TORCH_CHECK(out.is_contiguous(), "SITU output must be contiguous");
  TORCH_CHECK(
      out.device() == input.device(),
      "SITU input and output must be on the same device");
  TORCH_CHECK(
      out.scalar_type() == input.scalar_type(),
      "SITU input and output must have the same dtype");
  TORCH_CHECK(
      out.dim() == input.dim(),
      "SITU input and output must have the same number of dimensions");
  for (int64_t dim = 0; dim < input.dim() - 1; ++dim) {
    TORCH_CHECK(
        out.size(dim) == input.size(dim),
        "SITU input and output leading dimensions must match");
  }
  TORCH_CHECK(
      out.size(-1) * 2 == input.size(-1),
      "SITU output last dimension must be half the input last dimension");

  const int d = input.size(-1) / 2;
  const int64_t num_tokens = input.numel() / input.size(-1);
  if (num_tokens == 0) {
    return;
  }
  at::DeviceGuard device_guard(input.device());
  auto& queue = vllm::xpu::vllmGetQueue();
  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "situ_and_mul", [&] {
    using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type;
    int vec_size = static_cast<int>(sizeof(float) * 4 / sizeof(sycl_t));
    int64_t tmp_wg =
        std::min(static_cast<int64_t>(d), static_cast<int64_t>(1024));
    while (vec_size > 1 && (vec_size >> 1) * tmp_wg >= d) {
      vec_size >>= 1;
    }
    if (d % vec_size != 0) {
      vec_size = 1;
    }
    const int64_t wg_size = std::min(
        static_cast<int64_t>(d / vec_size), static_cast<int64_t>(1024));

    auto launch = [&]<int N>() {
      queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(num_tokens * wg_size, wg_size),
            vllm::situ_and_mul_kernel<sycl_t, N>(
                reinterpret_cast<sycl_t*>(out.data_ptr<scalar_t>()),
                reinterpret_cast<const sycl_t*>(input.data_ptr<scalar_t>()),
                d,
                static_cast<float>(beta),
                static_cast<float>(linear_beta)));
      });
    };

    switch (vec_size) {
      case 1:
        launch.template operator()<1>();
        break;
      case 2:
        launch.template operator()<2>();
        break;
      case 4:
        launch.template operator()<4>();
        break;
      case 8:
        launch.template operator()<8>();
        break;
      case 16:
        launch.template operator()<16>();
        break;
      default:
        TORCH_CHECK(false, "Unsupported vector size: ", vec_size);
    }
  });
}

#define VEC_LAUNCH_MASKED_ACT(T, OP, N)                           \
  vllm::xpu::sycl_kernel_submit(                                  \
      queue,                                                      \
      sycl::nd_range<2>(                                          \
          sycl::range<2>(num_experts, wgs_per_expert * wg_size),  \
          sycl::range<2>(1, wg_size)),                            \
      vllm::masked_act_vec_kernel<T, decltype(OP), N>(            \
          reinterpret_cast<T*>(out.data_ptr<scalar_t>()),         \
          reinterpret_cast<const T*>(input.data_ptr<scalar_t>()), \
          valid_token_counts.data_ptr<int>(),                     \
          max_num_tokens,                                         \
          d,                                                      \
          OP))

// Only the full 16-byte vector and the scalar fallback are instantiated
// (binary size); d is a multiple of the full vector for real models.
#define LAUNCH_MASKED_ACT(T, OP)                         \
  if (vec_size == 1) {                                   \
    VEC_LAUNCH_MASKED_ACT(T, OP, 1);                     \
  } else {                                               \
    VEC_LAUNCH_MASKED_ACT(T, OP, 16 / sizeof(scalar_t)); \
  }

// MoE activation over only the valid token prefix: the first
// valid_token_counts[0] rows of a [T, D] input, or the first
// valid_token_counts[e] rows of each expert of an [E, T, D] input. Later rows
// are left untouched.
void masked_moe_activation(
    torch::Tensor& out,    // [T, d] or [E, T, d]
    torch::Tensor& input,  // [T, d] or [E, T, d], gated has 2 * d
    const torch::Tensor& valid_token_counts,
    const std::string& activation,
    double clamp_limit,
    double alpha,
    double beta,
    double situ_beta,
    double situ_linear_beta) {
  TORCH_CHECK(
      (input.dim() == 2 || input.dim() == 3) && out.dim() == input.dim() &&
          input.is_contiguous() && out.is_contiguous(),
      "masked_moe_activation expects contiguous [T, D] or [E, T, D] tensors");
  TORCH_CHECK(
      input.scalar_type() == out.scalar_type() &&
          input.sizes().slice(0, input.dim() - 1) ==
              out.sizes().slice(0, out.dim() - 1),
      "input and out must match in dtype and leading dims");
  const bool batched_experts = input.dim() == 3;
  const int64_t num_experts = batched_experts ? input.size(0) : 1;
  TORCH_CHECK(
      valid_token_counts.scalar_type() == torch::kInt32 &&
          valid_token_counts.dim() == 1 &&
          valid_token_counts.numel() == num_experts &&
          valid_token_counts.is_contiguous() &&
          valid_token_counts.device() == input.device(),
      "valid_token_counts must be a contiguous 1-D int32 tensor with one "
      "count per expert on the input device");
  TORCH_CHECK(
      input.is_xpu() && out.device() == input.device(),
      "masked_moe_activation expects input and out on the same XPU device");
  const std::string no_mul = "_no_mul";
  const bool gated =
      activation.size() < no_mul.size() ||
      activation.compare(
          activation.size() - no_mul.size(), no_mul.size(), no_mul) != 0;
  const int d = out.size(-1);
  TORCH_CHECK(
      input.size(-1) == (gated ? 2 * d : d),
      "input last dim must be ",
      gated ? "2 * d" : "d",
      " for activation ",
      activation);
  const float limit = static_cast<float>(clamp_limit);
  if (activation == "clamped_relu2_no_mul") {
    TORCH_CHECK(
        std::isfinite(limit) && limit > 0.0f,
        "clamped_relu2_no_mul requires a finite positive FP32 limit");
  }
  const int64_t max_num_tokens = input.size(-2);
  if (num_experts == 0 || max_num_tokens == 0 || d == 0) {
    return;
  }

  at::DeviceGuard device_guard(input.device());
  auto& queue = vllm::xpu::vllmGetQueue();
  // Full 16-byte vectors when they divide d and both base pointers are
  // 16-byte aligned (a storage offset can break alignment), else scalar.
  int vec_size = static_cast<int>(16 / input.element_size());
  if (d % vec_size != 0 ||
      reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 != 0) {
    vec_size = 1;
  }
  const int64_t wg_size =
      std::min<int64_t>(d / vec_size, static_cast<int64_t>(1024));
  // Work-groups stride over the valid rows, so the grid only needs to fill
  // the device instead of exiting one work-group per unrouted row.
  const int64_t eu_count =
      queue.get_device().get_info<sycl::info::device::max_compute_units>();
  const int64_t wgs_per_expert = std::clamp<int64_t>(
      eu_count * 4096 / wg_size / num_experts, 1, max_num_tokens);
  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "masked_moe_activation", [&] {
        using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type;
        using vllm::MaskedAct;
        // Per-activation kernels only for the 16-bit full-vector path; fp32
        // and the scalar fallback share one kernel per layout (binary size).
        auto launch_op = [&](auto spec_op, auto any_op) {
          // Dependent on the op type, so the fp32 branch never instantiates
          // the per-activation kernel.
          constexpr bool kSpec =
              sizeof(scalar_t) == 2 &&
              !std::is_same_v<decltype(spec_op), decltype(any_op)>;
          if (vec_size == 1) {
            VEC_LAUNCH_MASKED_ACT(sycl_t, any_op, 1);
          } else if constexpr (kSpec) {
            VEC_LAUNCH_MASKED_ACT(sycl_t, spec_op, 16 / sizeof(scalar_t));
          } else {
            VEC_LAUNCH_MASKED_ACT(sycl_t, any_op, 16 / sizeof(scalar_t));
          }
        };
        auto gated = [&](auto act_tag, float p0, float p1, float p2) {
          constexpr MaskedAct act = decltype(act_tag)::value;
          launch_op(
              vllm::masked_act_and_mul_op<sycl_t, act>{act, p0, p1, p2},
              vllm::masked_act_and_mul_op<sycl_t>{act, p0, p1, p2});
        };
        auto no_mul = [&](auto act_tag) {
          constexpr MaskedAct act = decltype(act_tag)::value;
          launch_op(
              vllm::masked_act_op<sycl_t, act>{act},
              vllm::masked_act_op<sycl_t>{act});
        };
        using AS = std::integral_constant<MaskedAct, MaskedAct::kSilu>;
        using AG = std::integral_constant<MaskedAct, MaskedAct::kGelu>;
        using AGT = std::integral_constant<MaskedAct, MaskedAct::kGeluTanh>;
        using ASC = std::integral_constant<MaskedAct, MaskedAct::kSiluClamp>;
        using AST = std::integral_constant<MaskedAct, MaskedAct::kSitu>;
        using AR2 = std::integral_constant<MaskedAct, MaskedAct::kRelu2>;
        if (activation == "silu") {
          gated(AS{}, 0.0f, 0.0f, 0.0f);
        } else if (
            activation == "silu_with_clamp" ||
            activation == "swigluoai_uninterleave") {
          gated(
              ASC{},
              limit,
              static_cast<float>(alpha),
              static_cast<float>(beta));
        } else if (activation == "gelu") {
          gated(AG{}, 0.0f, 0.0f, 0.0f);
        } else if (activation == "gelu_tanh") {
          gated(AGT{}, 0.0f, 0.0f, 0.0f);
        } else if (activation == "situ") {
          gated(
              AST{},
              static_cast<float>(situ_beta),
              static_cast<float>(situ_linear_beta),
              0.0f);
        } else if (activation == "swigluoai") {
          LAUNCH_MASKED_ACT(
              scalar_t,
              (vllm::masked_swigluoai_op<scalar_t>{
                  static_cast<float>(alpha), limit}));
        } else if (activation == "swiglustep") {
          LAUNCH_MASKED_ACT(
              scalar_t, (vllm::masked_swiglustep_op<scalar_t>{limit}));
        } else if (activation == "silu_no_mul") {
          no_mul(AS{});
        } else if (activation == "gelu_no_mul") {
          no_mul(AG{});
        } else if (activation == "gelu_tanh_no_mul") {
          no_mul(AGT{});
        } else if (activation == "relu2_no_mul") {
          no_mul(AR2{});
        } else if (activation == "clamped_relu2_no_mul") {
          LAUNCH_MASKED_ACT(
              sycl_t, (vllm::masked_clamped_relu2_op<sycl_t>{limit}));
        } else {
          TORCH_CHECK(false, "Unsupported masked MoE activation: ", activation);
        }
      });
}

#define VEC_LAUNCH_SILU_AND_MUL_WITH_CLAMP(N)                \
  case N: {                                                  \
    vllm::xpu::sycl_kernel_submit(                           \
        queue,                                               \
        sycl::nd_range<1>(num_tokens * wg_size, wg_size),    \
        vllm::silu_and_mul_with_clamp_vec_kernel<sycl_t, N>( \
            (sycl_t*)out_ptr,                                \
            (sycl_t*)input_ptr,                              \
            d,                                               \
            static_cast<float>(limit),                       \
            static_cast<float>(alpha),                       \
            static_cast<float>(beta)));                      \
    break;                                                   \
  }

void silu_and_mul_with_clamp(
    torch::Tensor& out,    // [..., d]
    torch::Tensor& input,  // [..., 2 * d]
    double limit,
    double alpha,
    double beta) {
  CHECK_DEVICE(input);
  CHECK_DEVICE(out);
  TORCH_CHECK(
      input.device() == out.device(),
      "input and out must be on the same device");
  TORCH_CHECK(
      input.scalar_type() == out.scalar_type(),
      "input and out must have the same dtype");
  TORCH_CHECK(
      input.is_contiguous() && out.is_contiguous(),
      "input and out must be contiguous");
  TORCH_CHECK(
      input.dim() > 0 && input.size(-1) > 0 && input.size(-1) % 2 == 0,
      "input must have a positive even last dimension");
  TORCH_CHECK(
      out.dim() == input.dim() && out.size(-1) * 2 == input.size(-1) &&
          out.numel() * 2 == input.numel(),
      "out must be shaped [..., d] for input [..., 2 * d]");
  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "silu_and_mul_with_clamp", [&] {
        using sycl_t = vllm::xpu::SyclTypeTrait<scalar_t>::Type;
        const int d = input.size(-1) / 2;
        const int64_t num_tokens = input.numel() / input.size(-1);
        if (num_tokens == 0) {
          return;
        }
        auto out_ptr = out.data_ptr<scalar_t>();
        auto input_ptr = input.data_ptr<scalar_t>();
        at::DeviceGuard device_guard(input.device());
        auto& queue = vllm::xpu::vllmGetQueue();
        // Widest vector that still divides d and keeps both pointers aligned
        // (see act_and_mul note): this op is purely memory bound, so wide
        // access maximizes HBM bandwidth.
        int vec_size = static_cast<int>(sizeof(float) * 4 / sizeof(scalar_t));
        auto aligned = [&](int n) {
          const uintptr_t bytes = n * sizeof(scalar_t);
          return reinterpret_cast<uintptr_t>(out_ptr) % bytes == 0 &&
                 reinterpret_cast<uintptr_t>(input_ptr) % bytes == 0;
        };
        while (vec_size > 1 && (d % vec_size != 0 || !aligned(vec_size))) {
          vec_size = vec_size >> 1;
        }
        const int64_t wg_size = std::min(
            static_cast<int64_t>(d / vec_size), static_cast<int64_t>(1024));
        switch (vec_size) {
          VEC_LAUNCH_SILU_AND_MUL_WITH_CLAMP(1);
          VEC_LAUNCH_SILU_AND_MUL_WITH_CLAMP(2);
          VEC_LAUNCH_SILU_AND_MUL_WITH_CLAMP(4);
          VEC_LAUNCH_SILU_AND_MUL_WITH_CLAMP(8);
          default:
            TORCH_CHECK(false, "Unsupported vector size: ", vec_size);
        }
      });
}
