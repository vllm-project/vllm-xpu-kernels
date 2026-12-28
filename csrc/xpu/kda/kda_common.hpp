#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

#include "kda_gate.hpp"

// Types shared by the token-serial KDA kernel (kda_recurrent.hpp) and the
// FlashKDA Xe2 prefill pipeline (xe_2/).

namespace kda {

// The token-serial kernel splits a head's key dimension across the lanes of
// one 32-wide sub-group so its reductions stay intra-sub-group.
static constexpr int sub_group_size = 32;
static constexpr int work_group_size = 256;
// Value rows a single sub-group of the token-serial kernel keeps in registers.
static constexpr int values_per_sub_group = 4;
static constexpr int values_per_work_group =
    work_group_size / sub_group_size * values_per_sub_group;
// Same epsilon as FLA's `l2norm_fwd`.
static constexpr float l2norm_eps = 1e-6f;
// Prefill checkpoints sit on boundaries of FLA's 64-token chunks.
static constexpr int checkpoint_alignment = 64;

// Storage dtype of a tensor read or written through `RawBeta`/`StateSink`.
enum class Dtype : int { f32 = 0, bf16 = 1, f16 = 2 };

// `raw_beta` as vLLM hands it over: a `[1, tokens, heads]` view sliced out of
// the input projection, so the head stride is 1 but the token stride is the
// projection's row pitch, and the dtype is the activation dtype (or fp32).
// Reading it in place spares the caller a gather and a conversion pass. The
// dtype switch is uniform across a launch.
struct RawBeta {
  const void* ptr;
  int64_t token_stride;
  Dtype dtype;

  inline float load(int64_t token, int head) const {
    const int64_t offset = token * token_stride + head;
    switch (dtype) {
      case Dtype::bf16:
        return static_cast<float>(
            static_cast<const sycl::ext::oneapi::bfloat16*>(ptr)[offset]);
      case Dtype::f16:
        return static_cast<float>(static_cast<const sycl::half*>(ptr)[offset]);
      default:
        return static_cast<const float*>(ptr)[offset];
    }
  }
};

// A `[N, heads, dim, dim]` per-sequence state output (final or checkpoint
// state) whose rows are dense but whose dtype is only known at run time.
struct StateSink {
  void* ptr = nullptr;
  int64_t row_stride = 0;
  Dtype dtype = Dtype::f32;

  inline void store(int64_t row, int64_t offset, float value) const {
    const int64_t index = row * row_stride + offset;
    switch (dtype) {
      case Dtype::bf16:
        static_cast<sycl::ext::oneapi::bfloat16*>(ptr)[index] =
            static_cast<sycl::ext::oneapi::bfloat16>(value);
        break;
      case Dtype::f16:
        static_cast<sycl::half*>(ptr)[index] = static_cast<sycl::half>(value);
        break;
      default:
        static_cast<float*>(ptr)[index] = value;
    }
  }
};

// Prefill checkpoints with the contract of vLLM's Triton
// `chunk_kda_with_fused_gate`: row `n` of `state` receives sequence `n`'s state
// after `offsets[n]` tokens. Only offsets that are positive multiples of the
// 64-token chunk and lie strictly inside the sequence are stored; every other
// row (including offset 0, "none") is left untouched.
struct PrefillCheckpoints {
  const int* offsets = nullptr;
  StateSink state;

  // Number of leading tokens to checkpoint for `row`, 0 for none.
  inline int resolve(int row, int seq_len) const {
    if (offsets == nullptr) {
      return 0;
    }
    const int offset = offsets[row];
    return offset > 0 && offset % checkpoint_alignment == 0 && offset < seq_len
               ? offset
               : 0;
  }
};

}  // namespace kda
