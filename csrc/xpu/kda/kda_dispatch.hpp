#pragma once

#include <torch/all.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>

#include "kda_validation.hpp"
#include "utils.h"

#ifdef VLLM_XPU_ENABLE_XE2
  #include "xe_2/flash_kda_xe2.h"
#endif

// Prefill backend selection: the `VLLM_XPU_KDA_PREFILL_BACKEND` override, the
// device and shape requirements of the Xe2 FlashKDA pipeline and the heuristic
// that picks it in `auto` mode. Host-only; never touches tensors.

namespace kda::host {

enum class PrefillBackend { Auto, Serial, Flash };

inline PrefillBackend prefill_backend() {
  static const PrefillBackend backend = [] {
    const char* raw = std::getenv("VLLM_XPU_KDA_PREFILL_BACKEND");
    const std::string value = raw == nullptr ? "auto" : raw;
    if (value == "serial") {
      return PrefillBackend::Serial;
    }
    if (value == "flash") {
#ifndef VLLM_XPU_ENABLE_XE2
      TORCH_CHECK(
          false,
          "VLLM_XPU_KDA_PREFILL_BACKEND=flash, but this build has no FlashKDA "
          "prefill (it needs VLLM_XPU_ENABLE_XE2 and SYCL-TLA kernels)");
#endif
      return PrefillBackend::Flash;
    }
    TORCH_CHECK(
        value == "auto",
        "VLLM_XPU_KDA_PREFILL_BACKEND must be auto, flash or serial, got ",
        value);
    return PrefillBackend::Auto;
  }();
  return backend;
}

#ifdef VLLM_XPU_ENABLE_XE2
// The 16-token FlashKDA pipeline takes every gate (the unbounded ones through
// its exact intra-tile kernel) and its fixed cost is small: on B70 it
// overtakes the token-serial kernel from about 4 tokens per sequence with a
// bound in [-5, 0), and from about 10 with the other gates, whose extra
// checks and precise state products cost more. Its kernels are compiled for
// and validated on BMG only; other devices, head_dims and activation dtypes
// run the token-serial kernel.
constexpr int64_t flash_min_avg_seqlen = 8;
constexpr int64_t flash_checked_min_avg_seqlen = 12;

// Gates other than a bound in [-5, 0) go through FlashKDA's range check,
// exact intra-tile kernel and precise state products.
inline bool flash_checked_gate(float lower_bound) {
  return !kda_gate::use_lower_bound(lower_bound) ||
         lower_bound < flash_kda_xe2_min_lower_bound;
}

// The checked gates rely on L2-normalized keys: unnormalized ones can
// overflow the factorized operand k * 2^-G or the inverse of (I + L), which
// grows like (beta |k|^2)^16 over a tile. Those prefills stay token-serial.
// Bounds in [-5, 0) keep their existing selection.
inline bool flash_prefill_supported(
    const torch::Tensor& q,
    const Shape& shape,
    float lower_bound,
    bool use_qk_l2norm) {
  if (flash_checked_gate(lower_bound) && !use_qk_l2norm) {
    return false;
  }
  // A contiguous copy can fix pitch, but cannot reduce the 24-bit
  // block-2D surface height (encoded as tokens - 1).
  if (shape.tokens > (int64_t{1} << 24)) {
    return false;
  }
  static thread_local std::unordered_map<int, bool> bmg;
  const int index = q.device().index();
  auto it = bmg.find(index);
  if (it == bmg.end()) {
    it = bmg.emplace(index, vllm::xpu::is_bmg(index)).first;
  }
  return q.scalar_type() == at::kBFloat16 &&
         flash_kda_xe2_supported(shape.dim) && it->second;
}
#endif

// True when the prefill should run on the FlashKDA pipeline. Throws when the
// backend override is invalid or forces `flash` where it cannot run, so it
// must be called before any output is written.
inline bool use_flash_prefill(
    const torch::Tensor& q,
    const Shape& shape,
    int64_t num_seqs,
    float lower_bound,
    bool use_qk_l2norm) {
  const PrefillBackend backend = prefill_backend();
#ifndef VLLM_XPU_ENABLE_XE2
  // Only `serial` and `auto` parse in this build, and both run serially.
  (void)backend;
  (void)q;
  (void)shape;
  (void)num_seqs;
  (void)lower_bound;
  (void)use_qk_l2norm;
  return false;
#else
  const bool supported =
      flash_prefill_supported(q, shape, lower_bound, use_qk_l2norm);
  TORCH_CHECK(
      backend != PrefillBackend::Flash || supported,
      "VLLM_XPU_KDA_PREFILL_BACKEND=flash needs bfloat16 activations, "
      "head_dim 64 or 128, a BMG device and, unless the gate has a lower "
      "bound in [-5, 0), use_qk_l2norm");
  if (backend == PrefillBackend::Serial || !supported) {
    return false;
  }
  return backend == PrefillBackend::Flash ||
         shape.tokens / num_seqs >= (flash_checked_gate(lower_bound)
                                         ? flash_checked_min_avg_seqlen
                                         : flash_min_avg_seqlen);
#endif
}

}  // namespace kda::host
