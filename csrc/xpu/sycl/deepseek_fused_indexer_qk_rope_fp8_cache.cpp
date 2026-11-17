// SPDX-License-Identifier: Apache-2.0
// Fused sparse-attention indexer prep (DeepSeek-V3.2-style lightning indexer,
// e.g. HY V4, GLM-5), in one launch:
//   K: LayerNorm -> GPT-J RoPE -> per-token FP8 quant -> paged-cache insert
//   Q: GPT-J RoPE -> per-head FP8 quant -> weight fold
// It replaces the unfused vLLM sequence LayerNorm + rotary_embedding (q, k) +
// per_token_group_fp8_quant (q) + weight scaling + indexer_k_quant_and_cache,
// and reproduces its numerics:
//   * the normalized K is rounded to bf16 before RoPE and quantization;
//   * RoPE uses bf16 arithmetic (each product and the sum rounded to bf16),
//     like rotary_embedding on bf16 tensors;
//   * scales are ue8m0 (power of two, rounded up). Q uses
//     max(amax / 448, 1 / (448 * 512)) like per_token_group_fp8_quant, K uses
//     max(amax, 1e-4) / 448 like indexer_k_quant_and_cache;
//   * FP8 E4M3FN conversion saturates to +-448 and rounds to nearest even.
//
// Launch: per token, one sub-group (16 lanes) per 2 Q heads plus one extra
// sub-group for K. Lane l owns elements {32j + 2l, 32j + 2l + 1} of every
// 32-element quarter j of a 128-wide row. The rope dims are quarters 2 and 3
// ([nope | rope], HY V4) or, with rope_first, quarters 0 and 1 ([rope | nope],
// DeepSeek-V3.2 / GLM-5); either way lane l rotates pairs l and 16 + l.

#include <sycl/sycl.hpp>
#include "utils.h"
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <type_traits>
#include <torch/all.h>
#include "sycl_launch.h"

namespace vllm {
namespace fused_indexer_qk {

using bf16_t = sycl::ext::oneapi::bfloat16;

constexpr int SG_SIZE = 16;
constexpr int HEAD_DIM = 128;
constexpr int ROPE_DIM = 64;
constexpr int NOPE_DIM = HEAD_DIM - ROPE_DIM;
constexpr int HALF_ROPE = ROPE_DIM / 2;
constexpr int QUARTER = 2 * SG_SIZE;
constexpr int HEADS_PER_SG = 2;
constexpr int CACHE_SCALE_BYTES = 4;
constexpr float FP8_MAX = 448.0f;
// min_scaling_factor of per_token_group_fp8_quant.
constexpr float Q_MIN_SCALE = 1.0f / (FP8_MAX * 512.0f);
// amax floor of indexer_k_quant_and_cache.
constexpr float K_MIN_AMAX = 1e-4f;
static_assert(
    HEAD_DIM == 4 * QUARTER && NOPE_DIM == 2 * QUARTER,
    "lane layout needs head_dim = 128 with 64 rope dims");
static_assert(HALF_ROPE == 2 * SG_SIZE, "each lane rotates 2 rope pairs");

inline float bf16_round(float x) { return static_cast<float>(bf16_t(x)); }

inline float bf16_lo(uint32_t v) {
  return static_cast<float>(sycl::bit_cast<bf16_t>(static_cast<uint16_t>(v)));
}

inline float bf16_hi(uint32_t v) {
  return static_cast<float>(
      sycl::bit_cast<bf16_t>(static_cast<uint16_t>(v >> 16)));
}

inline uint32_t pack_bf16x2(float lo, float hi) {
  return static_cast<uint32_t>(sycl::bit_cast<uint16_t>(bf16_t(lo))) |
         (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(bf16_t(hi))) << 16);
}

// Smallest power of two >= x (x > 0, finite): an exact form of the ue8m0
// rounding exp2(ceil(log2(x))).
inline float ceil_pow2(float x) {
  uint32_t bits = sycl::bit_cast<uint32_t>(x);
  if (bits & 0x7FFFFFu) bits = (bits & 0xFF800000u) + 0x00800000u;
  return sycl::bit_cast<float>(bits);
}

// Exact reciprocal of a normal power of two.
inline float pow2_reciprocal(float p) {
  const uint32_t exp = (sycl::bit_cast<uint32_t>(p) >> 23) & 0xFFu;
  return sycl::bit_cast<float>((254u - exp) << 23);
}

// |x| <= 448 -> FP8 E4M3FN byte, round to nearest even. A branchless form of
// c10::Float8_e4m3fn's conversion (used by the unfused quant kernels); the two
// agree on every float with |x| <= 448.
inline uint32_t fp8_e4m3_rne(float x) {
  const uint32_t bits = sycl::bit_cast<uint32_t>(x);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const uint32_t mag = bits & 0x7FFFFFFFu;
  // Normal: rebias the exponent (127 -> 7), round the mantissa to 3 bits.
  const uint32_t normal = (mag + 0xC407FFFFu + ((mag >> 20) & 1u)) >> 20;
  // Subnormal (|x| < 2^-6): an fp32 add rounds to a multiple of 2^-9.
  const uint32_t subnormal =
      sycl::bit_cast<uint32_t>(sycl::bit_cast<float>(mag) + 16384.0f) -
      0x46800000u;
  return sign | (mag < 0x3C800000u ? subnormal : normal);
}

// Two values -> two packed FP8 E4M3FN bytes, saturating to +-448.
inline uint16_t quant_pair(float lo, float hi, float inv_scale) {
  const float a = sycl::fmax(-FP8_MAX, sycl::fmin(lo * inv_scale, FP8_MAX));
  const float b = sycl::fmax(-FP8_MAX, sycl::fmin(hi * inv_scale, FP8_MAX));
  return static_cast<uint16_t>(fp8_e4m3_rne(a) | (fp8_e4m3_rne(b) << 8));
}

// GPT-J rotation of the pair (x, y): fp32 math, one bf16 rounding, matching
// rotary_embedding on bf16 inputs. Contraction is off so fp32 cos/sin tables
// round each product like the reference (bf16 products are exact anyway).
inline void rope_pair_bf16(float& x, float& y, float c, float s) {
#pragma clang fp contract(off)
  const float rx = x * c - y * s;
  const float ry = y * c + x * s;
  x = bf16_round(rx);
  y = bf16_round(ry);
}

template <typename cache_t, bool ROPE_FIRST>
class deepseek_fused_indexer_qk_rope_fp8_cache_kernel {
  // First rope element among a lane's 8 (x[2j], x[2j + 1] of quarter j).
  static constexpr int PE = ROPE_FIRST ? 0 : 4;

 public:
  deepseek_fused_indexer_qk_rope_fp8_cache_kernel(
      const bf16_t* __restrict__ q,
      int64_t q_stride,
      const int64_t* __restrict__ positions,
      const cache_t* __restrict__ cos_sin_cache,
      int64_t cos_sin_stride,
      const bf16_t* __restrict__ weights,
      int64_t weights_stride,
      float weight_scale,
      uint8_t* __restrict__ q_fp8,
      float* __restrict__ weights_out,
      const bf16_t* __restrict__ k,
      int64_t k_stride,
      const float* __restrict__ k_norm_weight,
      const float* __restrict__ k_norm_bias,
      float k_norm_eps,
      uint8_t* __restrict__ kv_cache,
      int64_t cache_block_size,
      int64_t cache_block_stride,
      const int64_t* __restrict__ slot_mapping,
      int64_t num_slots,
      bf16_t* __restrict__ k_out,
      int64_t num_tokens,
      int64_t num_heads)
      : q_(q),
        q_stride_(q_stride),
        positions_(positions),
        cos_sin_cache_(cos_sin_cache),
        cos_sin_stride_(cos_sin_stride),
        weights_(weights),
        weights_stride_(weights_stride),
        weight_scale_(weight_scale),
        q_fp8_(q_fp8),
        weights_out_(weights_out),
        k_(k),
        k_stride_(k_stride),
        k_norm_weight_(k_norm_weight),
        k_norm_bias_(k_norm_bias),
        k_norm_eps_(k_norm_eps),
        kv_cache_(kv_cache),
        cache_block_size_(cache_block_size),
        cache_block_stride_(cache_block_stride),
        slot_mapping_(slot_mapping),
        num_slots_(num_slots),
        k_out_(k_out),
        num_tokens_(num_tokens),
        num_heads_(num_heads) {}

  [[sycl::reqd_sub_group_size(SG_SIZE)]]
  void operator()(sycl::nd_item<2> item) const {
    const int64_t tok = item.get_global_id(0);
    const int64_t sg_idx = item.get_global_id(1) / SG_SIZE;
    const int lane = item.get_local_id(1) % SG_SIZE;
    if (tok >= num_tokens_) return;
    const auto sg = item.get_sub_group();

    const cache_t* cs = cos_sin_cache_ + positions_[tok] * cos_sin_stride_;
    const float c0 = static_cast<float>(cs[lane]);
    const float s0 = static_cast<float>(cs[HALF_ROPE + lane]);
    const float c1 = static_cast<float>(cs[SG_SIZE + lane]);
    const float s1 = static_cast<float>(cs[HALF_ROPE + SG_SIZE + lane]);

    if (sg_idx == num_heads_ / HEADS_PER_SG) {
      process_k(sg, tok, lane, c0, s0, c1, s1);
    } else {
      process_q(sg, tok, sg_idx * HEADS_PER_SG, lane, c0, s0, c1, s1);
    }
  }

 private:
  void process_q(
      const sycl::sub_group& sg,
      int64_t tok,
      int64_t head0,
      int lane,
      float c0,
      float s0,
      float c1,
      float s1) const {
    uint32_t packed[HEADS_PER_SG][4];
#pragma unroll
    for (int hc = 0; hc < HEADS_PER_SG; ++hc) {
      const uint32_t* q32 = reinterpret_cast<const uint32_t*>(
          q_ + tok * q_stride_ + (head0 + hc) * HEAD_DIM);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        packed[hc][j] = q32[j * SG_SIZE + lane];
    }

#pragma unroll
    for (int hc = 0; hc < HEADS_PER_SG; ++hc) {
      const int64_t head = head0 + hc;
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x[2 * j] = bf16_lo(packed[hc][j]);
        x[2 * j + 1] = bf16_hi(packed[hc][j]);
      }
      rope_pair_bf16(x[PE], x[PE + 1], c0, s0);
      rope_pair_bf16(x[PE + 2], x[PE + 3], c1, s1);

      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        amax = sycl::fmax(amax, sycl::fabs(x[i]));
      amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
      const float scale = ceil_pow2(sycl::fmax(amax / FP8_MAX, Q_MIN_SCALE));
      const float inv_scale = pow2_reciprocal(scale);

      uint16_t* out = reinterpret_cast<uint16_t*>(
          q_fp8_ + (tok * num_heads_ + head) * HEAD_DIM);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        out[j * SG_SIZE + lane] = quant_pair(x[2 * j], x[2 * j + 1], inv_scale);
      }

      // weights_out = weights * q_scale * softmax_scale * head_scale
      if (lane == 0) {
        weights_out_[tok * num_heads_ + head] =
            static_cast<float>(weights_[tok * weights_stride_ + head]) * scale *
            weight_scale_;
      }
    }
  }

  void process_k(
      const sycl::sub_group& sg,
      int64_t tok,
      int lane,
      float c0,
      float s0,
      float c1,
      float s1) const {
    const uint32_t* k32 =
        reinterpret_cast<const uint32_t*>(k_ + tok * k_stride_);
    float x[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t v = k32[j * SG_SIZE + lane];
      x[2 * j] = bf16_lo(v);
      x[2 * j + 1] = bf16_hi(v);
    }

    // LayerNorm in fp32 (two-pass variance), output rounded to bf16.
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      sum += x[i];
    const float mean = sycl::reduce_over_group(sg, sum, sycl::plus<float>()) *
                       (1.0f / HEAD_DIM);
    float sq_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[i] -= mean;
      sq_sum += x[i] * x[i];
    }
    const float var = sycl::reduce_over_group(sg, sq_sum, sycl::plus<float>()) *
                      (1.0f / HEAD_DIM);
    const float rstd = sycl::rsqrt(var + k_norm_eps_);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int idx = j * QUARTER + 2 * lane + e;
        x[2 * j + e] = bf16_round(
            x[2 * j + e] * rstd * k_norm_weight_[idx] + k_norm_bias_[idx]);
      }
    }

    rope_pair_bf16(x[PE], x[PE + 1], c0, s0);
    rope_pair_bf16(x[PE + 2], x[PE + 3], c1, s1);

    if (k_out_ != nullptr) {
      uint32_t* ko = reinterpret_cast<uint32_t*>(k_out_ + tok * HEAD_DIM);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ko[j * SG_SIZE + lane] = pack_bf16x2(x[2 * j], x[2 * j + 1]);
      }
    }

    // slot_mapping may cover fewer tokens than the (padded) batch; padded and
    // unscheduled (-1) tokens are not written to the cache.
    if (tok >= num_slots_) return;
    const int64_t slot = slot_mapping_[tok];
    if (slot < 0) return;

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      amax = sycl::fmax(amax, sycl::fabs(x[i]));
    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
    const float scale = ceil_pow2(sycl::fmax(amax, K_MIN_AMAX) / FP8_MAX);
    const float inv_scale = pow2_reciprocal(scale);

    // Block layout (as written by indexer_k_quant_and_cache):
    //   [block_size x HEAD_DIM fp8 values][block_size x fp32 scale]
    const int64_t block_idx = slot / cache_block_size_;
    const int64_t block_offset = slot % cache_block_size_;
    uint8_t* block = kv_cache_ + block_idx * cache_block_stride_;
    uint16_t* dst =
        reinterpret_cast<uint16_t*>(block + block_offset * HEAD_DIM);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dst[j * SG_SIZE + lane] = quant_pair(x[2 * j], x[2 * j + 1], inv_scale);
    }
    if (lane == 0) {
      reinterpret_cast<float*>(
          block + cache_block_size_ * HEAD_DIM)[block_offset] = scale;
    }
  }

  const bf16_t* __restrict__ q_;
  int64_t q_stride_;
  const int64_t* __restrict__ positions_;
  const cache_t* __restrict__ cos_sin_cache_;
  int64_t cos_sin_stride_;
  const bf16_t* __restrict__ weights_;
  int64_t weights_stride_;
  float weight_scale_;
  uint8_t* __restrict__ q_fp8_;
  float* __restrict__ weights_out_;
  const bf16_t* __restrict__ k_;
  int64_t k_stride_;
  const float* __restrict__ k_norm_weight_;
  const float* __restrict__ k_norm_bias_;
  float k_norm_eps_;
  uint8_t* __restrict__ kv_cache_;
  int64_t cache_block_size_;
  int64_t cache_block_stride_;
  const int64_t* __restrict__ slot_mapping_;
  int64_t num_slots_;
  bf16_t* __restrict__ k_out_;
  int64_t num_tokens_;
  int64_t num_heads_;
};

inline bool is_aligned(const void* ptr, size_t alignment) {
  return reinterpret_cast<uintptr_t>(ptr) % alignment == 0;
}

}  // namespace fused_indexer_qk
}  // namespace vllm

void deepseek_fused_indexer_qk_rope_fp8_cache(
    const torch::Tensor& q,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& index_weights,
    double softmax_scale,
    double head_scale,
    torch::Tensor& q_fp8,
    torch::Tensor& weights_out,
    const torch::Tensor& k,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& k_norm_bias,
    double k_norm_eps,
    torch::Tensor& kv_cache,
    const torch::Tensor& slot_mapping,
    const std::optional<torch::Tensor>& k_out,
    bool rope_first) {
  using namespace vllm::fused_indexer_qk;
  constexpr const char* kName = "deepseek_fused_indexer_qk_rope_fp8_cache";

  TORCH_CHECK(
      q.dim() == 3 && q.size(2) == HEAD_DIM,
      kName,
      ": q must be [T, H, 128], got ",
      q.sizes());
  const int64_t num_tokens = q.size(0);
  const int64_t num_heads = q.size(1);
  TORCH_CHECK(
      num_heads > 0 && num_heads % HEADS_PER_SG == 0,
      kName,
      ": num_heads must be a positive multiple of 2, got ",
      num_heads);
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, kName, ": q must be bf16");
  TORCH_CHECK(
      q.stride(2) == 1 && q.stride(1) == HEAD_DIM && q.stride(0) % 2 == 0 &&
          is_aligned(q.data_ptr(), 4),
      kName,
      ": q heads must be contiguous rows of 128 elements");

  TORCH_CHECK(
      positions.dim() == 1 && positions.size(0) == num_tokens &&
          positions.scalar_type() == at::kLong && positions.is_contiguous(),
      kName,
      ": positions must be a contiguous [T] int64 tensor");
  TORCH_CHECK(
      cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == ROPE_DIM &&
          cos_sin_cache.stride(1) == 1,
      kName,
      ": cos_sin_cache must be [max_position, 64] (cos | sin) with "
      "contiguous rows, got ",
      cos_sin_cache.sizes());

  TORCH_CHECK(
      index_weights.dim() == 2 && index_weights.size(0) == num_tokens &&
          index_weights.size(1) == num_heads &&
          index_weights.scalar_type() == at::kBFloat16 &&
          index_weights.stride(1) == 1,
      kName,
      ": index_weights must be a [T, H] bf16 tensor with contiguous rows");
  TORCH_CHECK(
      q_fp8.sizes() == q.sizes() && q_fp8.is_contiguous() &&
          (q_fp8.scalar_type() == at::kFloat8_e4m3fn ||
           q_fp8.scalar_type() == at::kByte) &&
          is_aligned(q_fp8.data_ptr(), 2),
      kName,
      ": q_fp8 must be a contiguous, 2-byte aligned [T, H, 128] "
      "float8_e4m3fn/uint8 tensor");
  TORCH_CHECK(
      weights_out.dim() == 2 && weights_out.size(0) == num_tokens &&
          weights_out.size(1) == num_heads &&
          weights_out.scalar_type() == at::kFloat &&
          weights_out.is_contiguous(),
      kName,
      ": weights_out must be a contiguous [T, H] float32 tensor");

  TORCH_CHECK(
      k.dim() == 2 && k.size(0) == num_tokens && k.size(1) == HEAD_DIM &&
          k.scalar_type() == at::kBFloat16 && k.stride(1) == 1 &&
          k.stride(0) % 2 == 0 && is_aligned(k.data_ptr(), 4),
      kName,
      ": k must be a [T, 128] bf16 tensor with contiguous, 4-byte aligned "
      "rows");
  TORCH_CHECK(
      k_norm_weight.dim() == 1 && k_norm_weight.size(0) == HEAD_DIM &&
          k_norm_weight.scalar_type() == at::kFloat &&
          k_norm_weight.is_contiguous() && k_norm_bias.dim() == 1 &&
          k_norm_bias.size(0) == HEAD_DIM &&
          k_norm_bias.scalar_type() == at::kFloat &&
          k_norm_bias.is_contiguous(),
      kName,
      ": k_norm_weight and k_norm_bias must be contiguous [128] float32");

  TORCH_CHECK(
      kv_cache.dim() == 3 && kv_cache.scalar_type() == at::kByte &&
          kv_cache.size(2) == HEAD_DIM + CACHE_SCALE_BYTES &&
          kv_cache.stride(2) == 1 && kv_cache.stride(1) == kv_cache.size(2) &&
          kv_cache.stride(0) % CACHE_SCALE_BYTES == 0 &&
          is_aligned(kv_cache.data_ptr(), CACHE_SCALE_BYTES),
      kName,
      ": kv_cache must be [num_blocks, block_size, 132] uint8 with "
      "contiguous blocks, got ",
      kv_cache.sizes());
  TORCH_CHECK(
      slot_mapping.dim() == 1 && slot_mapping.size(0) <= num_tokens &&
          slot_mapping.scalar_type() == at::kLong &&
          slot_mapping.is_contiguous(),
      kName,
      ": slot_mapping must be a contiguous int64 tensor with at most T "
      "entries");
  if (k_out.has_value()) {
    TORCH_CHECK(
        k_out->dim() == 2 && k_out->size(0) == num_tokens &&
            k_out->size(1) == HEAD_DIM &&
            k_out->scalar_type() == at::kBFloat16 && k_out->is_contiguous() &&
            is_aligned(k_out->data_ptr(), 4),
        kName,
        ": k_out must be a contiguous, 4-byte aligned [T, 128] bf16 tensor");
  }

  const auto device = q.device();
  TORCH_CHECK(device.is_xpu(), kName, ": tensors must be on XPU");
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{
           &positions,
           &cos_sin_cache,
           &index_weights,
           &q_fp8,
           &weights_out,
           &k,
           &k_norm_weight,
           &k_norm_bias,
           &kv_cache,
           &slot_mapping}) {
    TORCH_CHECK(
        t->device() == device, kName, ": all tensors must be on ", device);
  }
  if (k_out.has_value()) {
    TORCH_CHECK(
        k_out->device() == device, kName, ": all tensors must be on ", device);
  }

  if (num_tokens == 0) return;

  // Fold the two scalar scales in double so the product rounds once.
  const float weight_scale = static_cast<float>(softmax_scale * head_scale);
  const int64_t num_sub_groups = num_heads / HEADS_PER_SG + 1;

  const at::DeviceGuard device_guard(device);
  auto& queue = vllm::xpu::vllmGetQueue();

  auto launch = [&](const auto* cos_sin_ptr, auto rope_first_tag) {
    using cache_t =
        std::remove_cv_t<std::remove_pointer_t<decltype(cos_sin_ptr)>>;
    vllm::xpu::sycl_kernel_submit(
        queue,
        sycl::nd_range<2>(
            {static_cast<size_t>(num_tokens),
             static_cast<size_t>(num_sub_groups * SG_SIZE)},
            {1, static_cast<size_t>(SG_SIZE)}),
        deepseek_fused_indexer_qk_rope_fp8_cache_kernel<
            cache_t,
            decltype(rope_first_tag)::value>(
            reinterpret_cast<const bf16_t*>(q.data_ptr()),
            q.stride(0),
            positions.data_ptr<int64_t>(),
            cos_sin_ptr,
            cos_sin_cache.stride(0),
            reinterpret_cast<const bf16_t*>(index_weights.data_ptr()),
            index_weights.stride(0),
            weight_scale,
            reinterpret_cast<uint8_t*>(q_fp8.data_ptr()),
            weights_out.data_ptr<float>(),
            reinterpret_cast<const bf16_t*>(k.data_ptr()),
            k.stride(0),
            k_norm_weight.data_ptr<float>(),
            k_norm_bias.data_ptr<float>(),
            static_cast<float>(k_norm_eps),
            kv_cache.data_ptr<uint8_t>(),
            kv_cache.size(1),
            kv_cache.stride(0),
            slot_mapping.data_ptr<int64_t>(),
            slot_mapping.size(0),
            k_out.has_value() ? reinterpret_cast<bf16_t*>(k_out->data_ptr())
                              : nullptr,
            num_tokens,
            num_heads));
  };
  auto dispatch = [&](const auto* cos_sin_ptr) {
    if (rope_first) {
      launch(cos_sin_ptr, std::true_type{});
    } else {
      launch(cos_sin_ptr, std::false_type{});
    }
  };

  switch (cos_sin_cache.scalar_type()) {
    case at::kFloat:
      dispatch(cos_sin_cache.data_ptr<float>());
      break;
    case at::kBFloat16:
      dispatch(reinterpret_cast<const bf16_t*>(cos_sin_cache.data_ptr()));
      break;
    case at::kHalf:
      dispatch(reinterpret_cast<const sycl::half*>(cos_sin_cache.data_ptr()));
      break;
    default:
      TORCH_CHECK(
          false,
          kName,
          ": cos_sin_cache must be float32, bfloat16 or float16, got ",
          cos_sin_cache.scalar_type());
  }
}
