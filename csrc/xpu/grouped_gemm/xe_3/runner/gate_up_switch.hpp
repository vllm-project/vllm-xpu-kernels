// SPDX-License-Identifier: Apache-2.0
//
// Lightweight activation + clamp switch for the fused gate/up launcher. Sees
// only the *declaration* of launch_gate_up_act_clamp, so it instantiates no
// kernel (each (dtype,act,clamp) triple lives in its own generated TU to bound
// compile memory). The build defines GATE_UP_HAS_<ACT>_<CLAMP> on each dtype's
// switch TU (runner/gate_up_<dtype>.cpp) for exactly that dtype's whitelisted
// triples; the switch only references those, and the Python side falls back to
// the non-fused path for anything not built.
#pragma once

#include <c10/util/Exception.h>

#include "greedy_dispatch.hpp"
#include "../mainloop/xe_moe_activation.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

// Emit a clamp case for (ACT_KIND -> ACT_ENUM) only if its triple was built;
// the two clamp variants are guarded independently.
#define GATE_UP_CLAMP_CASE(DTYPE, ACT_ENUM, CLAMP_TAG, HAS_CLAMP)          \
  launch_gate_up_act_clamp<DTYPE, MoEActivationType::ACT_ENUM, HAS_CLAMP>( \
      stream, args)

template <GreedyDtype Dtype>
void launch_gate_up(sycl::queue& stream, GateUpArguments args) {
  // Decode shapes are filtered out on the host before reaching here.
  const bool clamp = args.has_clamp;
  switch (args.activation) {
#if defined(GATE_UP_HAS_SILU_CLAMP) || defined(GATE_UP_HAS_SILU_NOCLAMP)
    case MoEActivationKind::Silu:
      if (clamp) {
  #ifdef GATE_UP_HAS_SILU_CLAMP
        GATE_UP_CLAMP_CASE(Dtype, SILU, CLAMP, true);
        break;
  #endif
      } else {
  #ifdef GATE_UP_HAS_SILU_NOCLAMP
        GATE_UP_CLAMP_CASE(Dtype, SILU, NOCLAMP, false);
        break;
  #endif
      }
      goto gate_up_unbuilt;
#endif
#if defined(GATE_UP_HAS_GELU_CLAMP) || defined(GATE_UP_HAS_GELU_NOCLAMP)
    case MoEActivationKind::Gelu:
      if (clamp) {
  #ifdef GATE_UP_HAS_GELU_CLAMP
        GATE_UP_CLAMP_CASE(Dtype, GELU, CLAMP, true);
        break;
  #endif
      } else {
  #ifdef GATE_UP_HAS_GELU_NOCLAMP
        GATE_UP_CLAMP_CASE(Dtype, GELU, NOCLAMP, false);
        break;
  #endif
      }
      goto gate_up_unbuilt;
#endif
#if defined(GATE_UP_HAS_GELU_TANH_CLAMP) || \
    defined(GATE_UP_HAS_GELU_TANH_NOCLAMP)
    case MoEActivationKind::GeluTanh:
      if (clamp) {
  #ifdef GATE_UP_HAS_GELU_TANH_CLAMP
        GATE_UP_CLAMP_CASE(Dtype, GELU_TANH, CLAMP, true);
        break;
  #endif
      } else {
  #ifdef GATE_UP_HAS_GELU_TANH_NOCLAMP
        GATE_UP_CLAMP_CASE(Dtype, GELU_TANH, NOCLAMP, false);
        break;
  #endif
      }
      goto gate_up_unbuilt;
#endif
#if defined(GATE_UP_HAS_SWIGLUOAI_CLAMP) || \
    defined(GATE_UP_HAS_SWIGLUOAI_NOCLAMP)
    case MoEActivationKind::SwigluOai:
      if (clamp) {
  #ifdef GATE_UP_HAS_SWIGLUOAI_CLAMP
        GATE_UP_CLAMP_CASE(Dtype, SWIGLUOAI, CLAMP, true);
        break;
  #endif
      } else {
  #ifdef GATE_UP_HAS_SWIGLUOAI_NOCLAMP
        GATE_UP_CLAMP_CASE(Dtype, SWIGLUOAI, NOCLAMP, false);
        break;
  #endif
      }
      goto gate_up_unbuilt;
#endif
#if defined(GATE_UP_HAS_SWIGLUSTEP_CLAMP) || \
    defined(GATE_UP_HAS_SWIGLUSTEP_NOCLAMP)
    case MoEActivationKind::SwigluStep:
      if (clamp) {
  #ifdef GATE_UP_HAS_SWIGLUSTEP_CLAMP
        GATE_UP_CLAMP_CASE(Dtype, SWIGLUSTEP, CLAMP, true);
        break;
  #endif
      } else {
  #ifdef GATE_UP_HAS_SWIGLUSTEP_NOCLAMP
        GATE_UP_CLAMP_CASE(Dtype, SWIGLUSTEP, NOCLAMP, false);
        break;
  #endif
      }
      goto gate_up_unbuilt;
#endif
    default:
      goto gate_up_unbuilt;
  }
  return;

gate_up_unbuilt:
  TORCH_CHECK(
      false,
      "Fused gate/up kernel was not built for activation ",
      int(args.activation),
      " with clamp=",
      args.has_clamp,
      ". Add this (dtype, activation, clamp) to the kernel_configs whitelist "
      "and rebuild, or let the Python fused path fall back to the non-fused "
      "kernel (cutlass_grouped_gemm_gate_up_supported reports the built set).");
}

#undef GATE_UP_CLAMP_CASE

// The fused plan always runs the prefill-sized grid, so tiles are handed out
// dynamically, mirroring greedy_wants_dynamic()'s prefill answer.
template <GreedyDtype Dtype>
bool gate_up_wants_dynamic(
    sycl::queue& /*stream*/,
    int /*n*/,
    int /*k*/,
    int /*groups*/,
    int64_t /*total_rows*/,
    int /*num_tokens*/) {
  return true;
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
