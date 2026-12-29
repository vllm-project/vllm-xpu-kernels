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

// A step that mixes prompts with decodes reaches the prefill as one call,
// its decodes as 1-token sequences, so the average can sit far below the
// thresholds above while a prompt keeps the token-serial kernel walking
// hundreds of tokens in a row. Such a call still takes FlashKDA when it
// carries at least 64 tokens beyond one per sequence and averages 3 tokens
// per sequence. On B70 that is up to 4x faster with a prompt in the call, for
// every gate. It costs up to 15 % where the state traffic both backends share
// dominates, and up to 60 us on calls of short sequences only. Below 3 the
// call is mostly decodes and short tails, whose 16-token tiles FlashKDA would
// leave nearly empty.
constexpr int64_t flash_mixed_min_extra_tokens = 64;
constexpr int64_t flash_mixed_min_avg_seqlen = 3;

// Gates other than a bound in [-5, 0) go through FlashKDA's range check,
// exact intra-tile kernel and precise state products.
inline bool flash_checked_gate(float lower_bound) {
  return !kda_gate::use_lower_bound(lower_bound) ||
         lower_bound < flash_kda_xe2_min_lower_bound;
}

// FlashKDA relies on L2-normalized keys for every gate: unnormalized ones
// can overflow the factorized operand k * 2^-G (up to 2^115 k at a bound of
// -5) or the inverse of (I + L), which grows like (beta |k|^2)^16 over a
// tile. Those prefills stay token-serial.
inline bool flash_prefill_supported(
    const torch::Tensor& q,
    const Shape& shape,
    float lower_bound,
    bool use_qk_l2norm) {
  if (!use_qk_l2norm) {
    return false;
  }
  // Its scratch budget must hold at least one tile of all heads.
  if (flash_kda_xe2_segment_tiles(1, shape.heads, shape.dim, lower_bound) ==
      0) {
    return false;
  }
  // A contiguous copy can fix a pitch, but neither reduce the 24-bit
  // block-2D surface height (encoded as tokens - 1) nor bring its own pitch,
  // heads * dim bf16 values, under the 24-bit limit.
  if (shape.tokens > (int64_t{1} << 24) ||
      shape.heads * shape.dim * 2 > (int64_t{1} << 24)) {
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
      "head_dim 64 or 128, a BMG device and use_qk_l2norm");
  if (backend == PrefillBackend::Serial || !supported) {
    return false;
  }
  // Host values only: per-sequence lengths would need a device sync.
  const int64_t avg = shape.tokens / num_seqs;
  return backend == PrefillBackend::Flash ||
         avg >= (flash_checked_gate(lower_bound) ? flash_checked_min_avg_seqlen
                                                 : flash_min_avg_seqlen) ||
         (shape.tokens - num_seqs >= flash_mixed_min_extra_tokens &&
          avg >= flash_mixed_min_avg_seqlen);
#endif
}

}  // namespace kda::host
