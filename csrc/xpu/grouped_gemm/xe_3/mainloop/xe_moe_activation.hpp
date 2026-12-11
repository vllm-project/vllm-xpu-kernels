// SPDX-License-Identifier: Apache-2.0
//
// Fused MoE "gate/up" activations for the Xe3 grouped GEMM.
//
// These are the pointwise activations applied in-register, right after the
// fused gemm1 (gate = w1, up = w3) accumulators are built and before the single
// activated `inter`-wide output is stored. Ported from the moe-up fork's
// csrc/xpu/fused_moe/common/activation_utils.h; kept here so the fused gate/up
// mainloop (xe_moe_mainloop_gate_up.hpp) can reuse the grouped-GEMM machinery.
#pragma once

#include <sycl/sycl.hpp>

#include <cute/config.hpp>  // CUTE_DEVICE

namespace gpu::cutlass_kernel::grouped_gemm {

// Which activation the fused gate/up epilogue applies. NONE means the kernel
// must not be instantiated for a fused path; every other value multiplies the
// activated gate by the (optionally clamped) up, except RELU2_NO_MUL which does
// not multiply by up (it is used by gated-delta style layers).
enum class MoEActivationType {
  NONE = -1,
  SILU = 0,
  GELU = 1,
  GELU_TANH = 2,
  SWIGLUOAI = 3,
  RELU2_NO_MUL = 4,
  SWIGLUSTEP = 5,
};

template <typename T>
CUTE_DEVICE T moe_silu(const T& x) {
  return (T)(((float)x) / (1.0f + sycl::exp((float)-x)));
}

template <typename T>
CUTE_DEVICE T moe_gelu(const T& x) {
  // PyTorch GELU 'none' approximation.
  const float f = (float)x;
  constexpr float ALPHA = M_SQRT1_2;
  return (T)(f * 0.5f * (1.0f + sycl::erf(f * ALPHA)));
}

template <typename T>
CUTE_DEVICE T moe_gelu_tanh(const T& x) {
  // PyTorch GELU 'tanh' approximation.
  const float f = (float)x;
  constexpr float BETA = M_SQRT2 * M_2_SQRTPI * 0.5f;
  constexpr float KAPPA = 0.044715f;
  const float x_cube = f * f * f;
  const float inner = BETA * (f + KAPPA * x_cube);
  return (T)(0.5f * f * (1.0f + sycl::tanh(inner)));
}

template <typename T>
CUTE_DEVICE T moe_relu2_no_mul(const T& x) {
  const float f = (float)x;
  const float r = f > 0.0f ? f : 0.0f;
  return (T)(r * r);
}

template <typename T>
CUTE_DEVICE T
moe_swigluoai_and_mul(const T& gate, const T& up, float alpha, float limit) {
  const float gate_f = (float)gate;
  const float clamped_gate = gate_f > limit ? limit : gate_f;

  const float up_f = (float)up;
  const float clamped_up =
      up_f > limit ? limit : (up_f < -limit ? -limit : up_f);

  const float sigmoid_val = 1.0f / (1.0f + sycl::exp(-clamped_gate * alpha));
  const float glu = clamped_gate * sigmoid_val;

  return (T)((clamped_up + 1.0f) * glu);
}

template <typename T>
CUTE_DEVICE T moe_swiglustep_and_mul(const T& gate, const T& up, float limit) {
  const float gate_f = (float)gate;
  const float silu_gate = gate_f / (1.0f + sycl::exp(-gate_f));
  const float clamped_gate = silu_gate > limit ? limit : silu_gate;

  const float up_f = (float)up;
  const float clamped_up =
      up_f > limit ? limit : (up_f < -limit ? -limit : up_f);

  return (T)(clamped_gate * clamped_up);
}

// Combine one gate/up accumulator pair into the activated value. `gate` and
// `up` are the fp32 accumulators for the same (m, n) of the inter-wide output;
// the result overwrites the gate slot (what the store then reads). RELU2_NO_MUL
// ignores `up` here (the caller keeps up separate).
template <MoEActivationType Act, typename T>
CUTE_DEVICE T moe_apply_activation(const T& gate, const T& up) {
  if constexpr (Act == MoEActivationType::SILU) {
    return moe_silu(gate) * up;
  } else if constexpr (Act == MoEActivationType::GELU) {
    return moe_gelu(gate) * up;
  } else if constexpr (Act == MoEActivationType::GELU_TANH) {
    return moe_gelu_tanh(gate) * up;
  } else if constexpr (Act == MoEActivationType::SWIGLUOAI) {
    return moe_swigluoai_and_mul(gate, up, 1.702f, 7.0f);
  } else if constexpr (Act == MoEActivationType::SWIGLUSTEP) {
    return moe_swiglustep_and_mul(gate, up, 7.0f);
  } else if constexpr (Act == MoEActivationType::RELU2_NO_MUL) {
    return moe_relu2_no_mul(gate);
  } else {
    return gate;
  }
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
