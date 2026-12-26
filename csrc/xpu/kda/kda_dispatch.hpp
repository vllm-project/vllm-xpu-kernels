#pragma once

#include <torch/all.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>

#include "kda_validation.hpp"
#include "utils.h"

#ifdef VLLM_XPU_ENABLE_XE2
  #include "xe_2/chunk_kda_xe2.h"
  #include "xe_2/flash_kda_xe2.h"
#endif

// Prefill backend selection: the `VLLM_XPU_KDA_PREFILL_BACKEND` override, the
// device and shape requirements of the Xe2 chunked pipeline and the
// heuristics that pick it in `auto` mode. Host-only; never touches tensors.

namespace kda::host {

enum class PrefillBackend { Auto, Serial, Chunk };

inline PrefillBackend prefill_backend() {
  static const PrefillBackend backend = [] {
    const char* raw = std::getenv("VLLM_XPU_KDA_PREFILL_BACKEND");
    const std::string value = raw == nullptr ? "auto" : raw;
    if (value == "serial") {
      return PrefillBackend::Serial;
    }
    if (value == "chunk") {
#ifndef VLLM_XPU_ENABLE_XE2
      TORCH_CHECK(
          false,
          "VLLM_XPU_KDA_PREFILL_BACKEND=chunk, but this build has no chunked "
          "KDA prefill (it needs VLLM_XPU_ENABLE_XE2 and SYCL-TLA kernels)");
#endif
      return PrefillBackend::Chunk;
    }
    TORCH_CHECK(
        value == "auto",
        "VLLM_XPU_KDA_PREFILL_BACKEND must be auto, chunk or serial, got ",
        value);
    return PrefillBackend::Auto;
  }();
  return backend;
}

#ifdef VLLM_XPU_ENABLE_XE2
// Below this average sequence length the chunked pipeline's fixed cost (five
// launches plus its workspace) outweighs its throughput.
constexpr int64_t chunk_min_avg_seqlen = 128;
// Prefills whose scratch would exceed this run on the token-serial kernel
// instead. The workspace grows with heads * tokens (about 150 KiB per token at
// 96 heads of 128), so this caps a single-rank call at roughly 14K tokens for
// that shape; tensor parallelism divides the per-token cost.
constexpr int64_t chunk_max_workspace_bytes = int64_t{2} << 30;

// The chunked kernels are compiled ahead of time for the Xe2 targets only, so
// they may only run on those devices; anything else uses the token-serial
// kernel. The answer is cached per device.
inline bool chunk_device_supported(at::DeviceIndex index) {
  static thread_local std::unordered_map<int, bool> cache;
  auto it = cache.find(index);
  if (it == cache.end()) {
    it = cache
             .emplace(
                 index, vllm::xpu::is_bmg(index) || vllm::xpu::is_pvc(index))
             .first;
  }
  return it->second;
}

// The 16-token FlashKDA pipeline (bounded gate in [-5, 0) only) needs no decay
// clamp, so it serves every bounded-gate sequence the 64-token one would hand
// back, and its fixed cost is small: on B70 it overtakes the token-serial
// kernel from about 4 tokens per sequence. It is validated on BMG only; other
// Xe2 devices keep the 64-token pipeline. Steeper bounds keep the existing
// selection (their 16-token tiles could overflow 2^-G).
constexpr int64_t flash_min_avg_seqlen = 8;

inline bool use_flash_prefill(
    const torch::Tensor& q, const Shape& shape, float lower_bound) {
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
         flash_kda_xe2_supported(shape.dim, lower_bound) && it->second;
}
#endif

// True when the prefill should run on the chunked pipeline. Throws when the
// backend override is invalid or forces `chunk` where it cannot run, so it
// must be called before any output is written.
inline bool use_chunk_prefill(
    const torch::Tensor& q,
    const Shape& shape,
    int64_t num_seqs,
    float lower_bound) {
  const PrefillBackend backend = prefill_backend();
#ifndef VLLM_XPU_ENABLE_XE2
  // Only `serial` and `auto` parse in this build, and both run serially.
  (void)backend;
  (void)q;
  (void)shape;
  (void)num_seqs;
  (void)lower_bound;
  return false;
#else
  const bool chunk_supported = q.scalar_type() == at::kBFloat16 &&
                               chunk_kda_xe2_supported(shape.dim) &&
                               chunk_device_supported(q.device().index());
  TORCH_CHECK(
      backend != PrefillBackend::Chunk || chunk_supported,
      "VLLM_XPU_KDA_PREFILL_BACKEND=chunk needs bfloat16 activations, a "
      "head_dim that is a multiple of 64 and an Xe2 device");
  if (backend == PrefillBackend::Serial || !chunk_supported) {
    return false;
  }
  if (backend == PrefillBackend::Chunk) {
    return true;
  }
  const int64_t avg_seqlen = shape.tokens / num_seqs;
  if (use_flash_prefill(q, shape, lower_bound)) {
    return avg_seqlen >= flash_min_avg_seqlen;
  }
  // A bounded gate the 16-token pipeline does not take that can cross the
  // 64-token pipeline's decay clamp within one chunk
  // (chunk_size * -lower_bound > -g_floor) gets sequences flagged and
  // recomputed token by token, in practice all of them, so `auto` runs the
  // token-serial kernel up front.
  if (kda_gate::use_lower_bound(lower_bound) &&
      chunk_kda_xe2_decay_range_reachable(lower_bound)) {
    return false;
  }
  return avg_seqlen >= chunk_min_avg_seqlen &&
         chunk_kda_xe2_workspace_bytes(
             num_seqs,
             shape.tokens,
             shape.heads,
             shape.dim,
             q.element_size()) <= chunk_max_workspace_bytes;
#endif
}

}  // namespace kda::host
