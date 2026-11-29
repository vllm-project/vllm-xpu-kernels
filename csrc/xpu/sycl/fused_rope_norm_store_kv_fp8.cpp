/*
 * Fused QK-Norm + RoPE + KV-Cache Write + FP8 Q Quantization kernel.
 *
 * Single kernel dispatch fuses 5 operations:
 * 1) RMSNorm on Q and K heads (optional, policy-controlled)
 * 2) NeoX-style RoPE on Q and K
 * 3) Write K, V into paged KV cache (FP8 E4M3, per-tensor static scale)
 * 4) Quantize Q to FP8 E4M3 per-token-per-head (dynamic scale)
 *
 * Design: 1 sub-group = 1 (token, KV-group).
 * Each sub-group loops over Q_PER_KV Q heads + 1 K head + 1 V head.
 * Each lane owns interleaved NeoX pairs (2*lane..2*lane+1 and
 * HEAD_DIM/2 + 2*lane..2*lane+1), so cos/sin and norm weights stay in
 * registers without SLM staging, work-group barriers, or cross-half NeoX
 * sub-group shuffles. FP8 pairs are coalesced into 32-bit stores via
 * adjacent-lane shift_group_left(..., 1).
 *
 * KV cache layout:
 *   key_cache / value_cache: [num_blocks, block_size, num_kv_heads, head_dim]
 *   Separate K and V tensors with BSHD layout (stride-based access).
 */

#include <sycl/sycl.hpp>

#include <ATen/DeviceGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cmath>

#include "dispatch_utils.h"
#include "utils.h"

namespace vllm {

constexpr float kFp8E4m3Max = 448.0f;

enum class QkNormPolicy : int {
  NONE = 0,
  ROPE_THEN_NORM = 1,
  NORM_THEN_ROPE = 2,
};

template <typename scalar_t, int HEAD_DIM, bool USE_FP8, int Q_PER_KV>
class fused_rope_norm_store_kv_fp8_kernel {
 public:
  static constexpr int SG_SIZE = 32;
  static constexpr int ELEMS = HEAD_DIM / SG_SIZE;  // 4 for HEAD_DIM=128
  static constexpr int HALF_DIM = HEAD_DIM / 2;     // 64
  static constexpr int HALF_ELEMS = ELEMS / 2;      // 2

  static_assert(
      HEAD_DIM % (SG_SIZE * 2) == 0, "HEAD_DIM must be divisible by 64");
  static_assert(
      HALF_ELEMS == 2,
      "Interleaved NeoX 32-bit FP8 store packing assumes HEAD_DIM == 128");

  fused_rope_norm_store_kv_fp8_kernel(
      const scalar_t* __restrict__ qkv,
      uint8_t* __restrict__ out_q,
      float* __restrict__ q_scale_out,
      const float* __restrict__ cos_sin_cache,
      const int64_t* __restrict__ positions,
      uint8_t* __restrict__ k_cache,
      uint8_t* __restrict__ v_cache,
      const int64_t* __restrict__ slot_mapping,
      const int num_q_heads,
      const int num_kv_heads,
      const int num_tokens,
      const float* __restrict__ q_norm_weight,
      const float* __restrict__ k_norm_weight,
      const int qk_norm_policy,
      const float* __restrict__ k_scale,
      const float* __restrict__ v_scale,
      const int block_size,
      const int64_t kv_page_stride,
      const int64_t kv_seq_stride,
      const int64_t kv_head_stride)
      : qkv_(qkv),
        out_q_(out_q),
        q_scale_out_(q_scale_out),
        cos_sin_cache_(cos_sin_cache),
        positions_(positions),
        k_cache_(k_cache),
        v_cache_(v_cache),
        slot_mapping_(slot_mapping),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        num_tokens_(num_tokens),
        q_norm_weight_(q_norm_weight),
        k_norm_weight_(k_norm_weight),
        qk_norm_policy_(qk_norm_policy),
        k_scale_(k_scale),
        v_scale_(v_scale),
        block_size_(block_size),
        kv_page_stride_(kv_page_stride),
        kv_seq_stride_(kv_seq_stride),
        kv_head_stride_(kv_head_stride) {}

  void operator() [[sycl::reqd_sub_group_size(SG_SIZE)]] (
      const sycl::nd_item<1>& item) const {
    auto sg = item.get_sub_group();
    const int lane = sg.get_local_linear_id();
    const int global_sg = item.get_group(0) * sg.get_group_linear_range() +
                          sg.get_group_linear_id();

    const int token_idx = global_sg / num_kv_heads_;
    if (token_idx >= num_tokens_) return;
    const int kv_head = global_sg % num_kv_heads_;

    const int half_off = lane * HALF_ELEMS;

    using fvec_t = vllm::xpu::aligned_vec<float, HALF_ELEMS>;
    const int64_t pos_id = positions_[token_idx];
    const float* cs_global = cos_sin_cache_ + pos_id * HEAD_DIM;
    const fvec_t cos_v = *reinterpret_cast<const fvec_t*>(cs_global + half_off);
    const fvec_t sin_v =
        *reinterpret_cast<const fvec_t*>(cs_global + HALF_DIM + half_off);
    float cos_r[HALF_ELEMS] = {cos_v[0], cos_v[1]};
    float sin_r[HALF_ELEMS] = {sin_v[0], sin_v[1]};

    const bool norm_before =
        qk_norm_policy_ == static_cast<int>(QkNormPolicy::NORM_THEN_ROPE);
    const bool norm_after =
        qk_norm_policy_ == static_cast<int>(QkNormPolicy::ROPE_THEN_NORM);
    const bool apply_q_norm =
        (q_norm_weight_ != nullptr) && (norm_before || norm_after);
    const bool apply_k_norm =
        (k_norm_weight_ != nullptr) && (norm_before || norm_after);

    float q_nw_f[HALF_ELEMS], q_nw_p[HALF_ELEMS];
    if (apply_q_norm) {
      const fvec_t qf =
          *reinterpret_cast<const fvec_t*>(q_norm_weight_ + half_off);
      const fvec_t qp = *reinterpret_cast<const fvec_t*>(
          q_norm_weight_ + HALF_DIM + half_off);
      q_nw_f[0] = qf[0];
      q_nw_f[1] = qf[1];
      q_nw_p[0] = qp[0];
      q_nw_p[1] = qp[1];
    }

    const int64_t slot_idx = slot_mapping_[token_idx];
    const bool valid_slot = slot_idx >= 0;
    int64_t cache_offset = 0;
    if (valid_slot) {
      const int block_idx = slot_idx / block_size_;
      const int block_offset = slot_idx % block_size_;
      cache_offset = static_cast<int64_t>(block_idx) * kv_page_stride_ +
                     static_cast<int64_t>(block_offset) * kv_seq_stride_ +
                     static_cast<int64_t>(kv_head) * kv_head_stride_;
    }

    const int q_size = num_q_heads_ * HEAD_DIM;
    const int kv_size = num_kv_heads_ * HEAD_DIM;
    const int qkv_stride = q_size + 2 * kv_size;
    const int64_t qkv_token_base = static_cast<int64_t>(token_idx) * qkv_stride;
    const int q_head_start = kv_head * Q_PER_KV;

    using load_vec_t = vllm::xpu::aligned_vec<scalar_t, HALF_ELEMS>;
#pragma clang loop unroll(disable)
    for (int qh = 0; qh < Q_PER_KV; qh++) {
      const int head = q_head_start + qh;
      const int64_t q_base = qkv_token_base + head * HEAD_DIM + half_off;
      const load_vec_t vf = *reinterpret_cast<const load_vec_t*>(qkv_ + q_base);
      const load_vec_t vp =
          *reinterpret_cast<const load_vec_t*>(qkv_ + q_base + HALF_DIM);
      float ef[HALF_ELEMS] = {
          static_cast<float>(vf[0]), static_cast<float>(vf[1])};
      float ep[HALF_ELEMS] = {
          static_cast<float>(vp[0]), static_cast<float>(vp[1])};
      if (apply_q_norm && norm_before)
        apply_rms_norm(sg, ef, ep, q_nw_f, q_nw_p);
      apply_rope_neox(ef, ep, cos_r, sin_r);
      if (apply_q_norm && norm_after)
        apply_rms_norm(sg, ef, ep, q_nw_f, q_nw_p);
      store_q(sg, lane, half_off, ef, ep, token_idx, head);
    }

    if (valid_slot) {
      const int64_t k_base =
          qkv_token_base + q_size + kv_head * HEAD_DIM + half_off;
      const load_vec_t kf_v =
          *reinterpret_cast<const load_vec_t*>(qkv_ + k_base);
      const load_vec_t kp_v =
          *reinterpret_cast<const load_vec_t*>(qkv_ + k_base + HALF_DIM);
      using v_load_t = vllm::xpu::aligned_vec<scalar_t, ELEMS>;
      const int lane_offset = lane * ELEMS;
      const v_load_t vv = *reinterpret_cast<const v_load_t*>(
          qkv_ + qkv_token_base + q_size + kv_size + kv_head * HEAD_DIM +
          lane_offset);

      float ef[HALF_ELEMS] = {
          static_cast<float>(kf_v[0]), static_cast<float>(kf_v[1])};
      float ep[HALF_ELEMS] = {
          static_cast<float>(kp_v[0]), static_cast<float>(kp_v[1])};

      float k_nw_f[HALF_ELEMS], k_nw_p[HALF_ELEMS];
      if (apply_k_norm) {
        const fvec_t kf =
            *reinterpret_cast<const fvec_t*>(k_norm_weight_ + half_off);
        const fvec_t kp = *reinterpret_cast<const fvec_t*>(
            k_norm_weight_ + HALF_DIM + half_off);
        k_nw_f[0] = kf[0];
        k_nw_f[1] = kf[1];
        k_nw_p[0] = kp[0];
        k_nw_p[1] = kp[1];
      }
      if (apply_k_norm && norm_before)
        apply_rms_norm(sg, ef, ep, k_nw_f, k_nw_p);
      apply_rope_neox(ef, ep, cos_r, sin_r);
      if (apply_k_norm && norm_after)
        apply_rms_norm(sg, ef, ep, k_nw_f, k_nw_p);
      store_k_to_cache(
          sg, lane, half_off, ef, ep, k_cache_, cache_offset, *k_scale_);

      float elems[ELEMS] = {
          static_cast<float>(vv[0]),
          static_cast<float>(vv[1]),
          static_cast<float>(vv[2]),
          static_cast<float>(vv[3])};
      store_v_to_cache(lane_offset, elems, v_cache_, cache_offset, *v_scale_);
    }
  }

 private:
  static inline void apply_rms_norm(
      const sycl::sub_group& sg,
      float (&ef)[HALF_ELEMS],
      float (&ep)[HALF_ELEMS],
      const float (&nw_f)[HALF_ELEMS],
      const float (&nw_p)[HALF_ELEMS]) {
    float sum_sq =
        ef[0] * ef[0] + ep[0] * ep[0] + ef[1] * ef[1] + ep[1] * ep[1];
    sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
    const float rms_rcp =
        sycl::rsqrt(sum_sq / static_cast<float>(HEAD_DIM) + 1e-6f);
    ef[0] *= rms_rcp * nw_f[0];
    ef[1] *= rms_rcp * nw_f[1];
    ep[0] *= rms_rcp * nw_p[0];
    ep[1] *= rms_rcp * nw_p[1];
  }

  static inline void apply_rope_neox(
      float (&ef)[HALF_ELEMS],
      float (&ep)[HALF_ELEMS],
      const float (&cos_r)[HALF_ELEMS],
      const float (&sin_r)[HALF_ELEMS]) {
#pragma unroll
    for (int i = 0; i < HALF_ELEMS; i++) {
      const float x1 = ef[i], x2 = ep[i];
      ef[i] = x1 * cos_r[i] - x2 * sin_r[i];
      ep[i] = x2 * cos_r[i] + x1 * sin_r[i];
    }
  }

  static inline uint16_t
  pack_fp8_pair(const float (&vals)[HALF_ELEMS], float inv_scale) {
    uint16_t packed = 0;
#pragma unroll
    for (int i = 0; i < HALF_ELEMS; i++) {
      float v = sycl::fmin(
          sycl::fmax(vals[i] * inv_scale, -kFp8E4m3Max), kFp8E4m3Max);
      uint8_t byte = sycl::bit_cast<uint8_t>(static_cast<at::Float8_e4m3fn>(v));
      packed |= static_cast<uint16_t>(byte) << (i * 8);
    }
    return packed;
  }

  static inline void store_fp8_halves(
      const sycl::sub_group& sg,
      int lane,
      int half_off,
      const float (&ef)[HALF_ELEMS],
      const float (&ep)[HALF_ELEMS],
      uint8_t* dst_head,
      float inv_scale) {
    const uint16_t pf = pack_fp8_pair(ef, inv_scale);
    const uint16_t pp = pack_fp8_pair(ep, inv_scale);
    const uint16_t pf_next = sycl::shift_group_left(sg, pf, 1);
    const uint16_t pp_next = sycl::shift_group_left(sg, pp, 1);
    if ((lane & 1) == 0) {
      uint8_t* dst = dst_head + half_off;
      *reinterpret_cast<uint32_t*>(dst) =
          static_cast<uint32_t>(pf) | (static_cast<uint32_t>(pf_next) << 16);
      *reinterpret_cast<uint32_t*>(dst + HALF_DIM) =
          static_cast<uint32_t>(pp) | (static_cast<uint32_t>(pp_next) << 16);
    }
  }

  inline void store_q(
      const sycl::sub_group& sg,
      int lane,
      int half_off,
      const float (&ef)[HALF_ELEMS],
      const float (&ep)[HALF_ELEMS],
      int token_idx,
      int head_idx) const {
    const int64_t head_base =
        (static_cast<int64_t>(token_idx) * num_q_heads_ + head_idx) * HEAD_DIM;
    if constexpr (USE_FP8) {
      float local_max = sycl::fmax(
          sycl::fmax(sycl::fabs(ef[0]), sycl::fabs(ep[0])),
          sycl::fmax(sycl::fabs(ef[1]), sycl::fabs(ep[1])));
      const float absmax =
          sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
      const float scale = sycl::fmax(absmax / kFp8E4m3Max, 1e-12f);
      const float inv_scale = 1.0f / scale;
      if (lane == 0) q_scale_out_[token_idx * num_q_heads_ + head_idx] = scale;
      store_fp8_halves(
          sg, lane, half_off, ef, ep, out_q_ + head_base, inv_scale);
    } else {
      using store_vec_t = vllm::xpu::aligned_vec<scalar_t, HALF_ELEMS>;
      store_vec_t sf{
          static_cast<scalar_t>(ef[0]), static_cast<scalar_t>(ef[1])};
      store_vec_t sp{
          static_cast<scalar_t>(ep[0]), static_cast<scalar_t>(ep[1])};
      auto* dst = reinterpret_cast<scalar_t*>(out_q_) + head_base + half_off;
      *reinterpret_cast<store_vec_t*>(dst) = sf;
      *reinterpret_cast<store_vec_t*>(dst + HALF_DIM) = sp;
    }
  }

  inline void store_k_to_cache(
      const sycl::sub_group& sg,
      int lane,
      int half_off,
      const float (&ef)[HALF_ELEMS],
      const float (&ep)[HALF_ELEMS],
      uint8_t* cache_ptr,
      int64_t base_offset,
      float scale) const {
    if constexpr (USE_FP8) {
      store_fp8_halves(
          sg, lane, half_off, ef, ep, cache_ptr + base_offset, 1.0f / scale);
    } else {
      auto* bf_dst =
          reinterpret_cast<scalar_t*>(cache_ptr + base_offset) + half_off;
      bf_dst[0] = static_cast<scalar_t>(ef[0]);
      bf_dst[1] = static_cast<scalar_t>(ef[1]);
      bf_dst[HALF_DIM + 0] = static_cast<scalar_t>(ep[0]);
      bf_dst[HALF_DIM + 1] = static_cast<scalar_t>(ep[1]);
    }
  }

  inline void store_v_to_cache(
      int lane_offset,
      const float (&elems)[ELEMS],
      uint8_t* cache_ptr,
      int64_t base_offset,
      float scale) const {
    if constexpr (USE_FP8) {
      const float inv_scale = 1.0f / scale;
      uint32_t packed = 0;
#pragma unroll
      for (int i = 0; i < ELEMS; i++) {
        float v = sycl::fmin(
            sycl::fmax(elems[i] * inv_scale, -kFp8E4m3Max), kFp8E4m3Max);
        uint8_t byte =
            sycl::bit_cast<uint8_t>(static_cast<at::Float8_e4m3fn>(v));
        packed |= (static_cast<uint32_t>(byte) << (i * 8));
      }
      *reinterpret_cast<uint32_t*>(cache_ptr + base_offset + lane_offset) =
          packed;
    } else {
      auto* bf_dst =
          reinterpret_cast<scalar_t*>(cache_ptr + base_offset) + lane_offset;
#pragma unroll
      for (int i = 0; i < ELEMS; i++)
        bf_dst[i] = static_cast<scalar_t>(elems[i]);
    }
  }

  const scalar_t* __restrict__ qkv_;
  uint8_t* __restrict__ out_q_;
  float* __restrict__ q_scale_out_;
  const float* __restrict__ cos_sin_cache_;
  const int64_t* __restrict__ positions_;
  uint8_t* __restrict__ k_cache_;
  uint8_t* __restrict__ v_cache_;
  const int64_t* __restrict__ slot_mapping_;
  const int num_q_heads_;
  const int num_kv_heads_;
  const int num_tokens_;
  const float* __restrict__ q_norm_weight_;
  const float* __restrict__ k_norm_weight_;
  const int qk_norm_policy_;
  const float* __restrict__ k_scale_;
  const float* __restrict__ v_scale_;
  const int block_size_;
  const int64_t kv_page_stride_;
  const int64_t kv_seq_stride_;
  const int64_t kv_head_stride_;
};

template <typename scalar_t>
void launch_fused_rope_norm_store_kv_fp8(
    const torch::Tensor& qkv,
    torch::Tensor& out_q,
    torch::Tensor& q_scale_out,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    const torch::Tensor& slot_mapping,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    const float* k_scale,
    const float* v_scale,
    const float* q_norm_weight_ptr,
    const float* k_norm_weight_ptr,
    int qk_norm_policy,
    bool use_fp8) {
  using sycl_t = typename vllm::xpu::SyclTypeTrait<scalar_t>::Type;

  const int num_tokens = qkv.size(0);
  const int block_size = key_cache.size(1);
  // Byte strides for BSHD layout [num_blocks, block_size, num_kv_heads,
  // head_dim]
  const int64_t elem_size = key_cache.element_size();
  const int64_t kv_page_stride = key_cache.stride(0) * elem_size;
  const int64_t kv_seq_stride = key_cache.stride(1) * elem_size;
  const int64_t kv_head_stride = key_cache.stride(2) * elem_size;

  auto qkv_ptr = reinterpret_cast<const sycl_t*>(qkv.data_ptr<scalar_t>());
  auto out_q_ptr = reinterpret_cast<uint8_t*>(out_q.data_ptr());
  auto q_scale_ptr = q_scale_out.data_ptr<float>();
  auto cos_sin_ptr = cos_sin_cache.data_ptr<float>();
  auto positions_ptr = positions.data_ptr<int64_t>();
  auto k_cache_ptr = reinterpret_cast<uint8_t*>(key_cache.data_ptr());
  auto v_cache_ptr = reinterpret_cast<uint8_t*>(value_cache.data_ptr());
  auto slot_mapping_ptr = slot_mapping.data_ptr<int64_t>();

  auto& queue = vllm::xpu::vllmGetQueue();

  const int q_per_kv = num_q_heads / num_kv_heads;
  constexpr int WG_SIZE = 256;
  constexpr int SGS_PER_WG = WG_SIZE / 32;
  const int total_sgs = num_tokens * num_kv_heads;
  const int grid_sz = (total_sgs + SGS_PER_WG - 1) / SGS_PER_WG;

#define LAUNCH(USE_FP8_V, Q_PER_KV_V)                  \
  queue.submit([&](sycl::handler& cgh) {               \
    cgh.parallel_for(                                  \
        sycl::nd_range<1>(grid_sz * WG_SIZE, WG_SIZE), \
        fused_rope_norm_store_kv_fp8_kernel<           \
            sycl_t,                                    \
            128,                                       \
            USE_FP8_V,                                 \
            Q_PER_KV_V>(                               \
            qkv_ptr,                                   \
            out_q_ptr,                                 \
            q_scale_ptr,                               \
            cos_sin_ptr,                               \
            positions_ptr,                             \
            k_cache_ptr,                               \
            v_cache_ptr,                               \
            slot_mapping_ptr,                          \
            num_q_heads,                               \
            num_kv_heads,                              \
            num_tokens,                                \
            q_norm_weight_ptr,                         \
            k_norm_weight_ptr,                         \
            qk_norm_policy,                            \
            k_scale,                                   \
            v_scale,                                   \
            block_size,                                \
            kv_page_stride,                            \
            kv_seq_stride,                             \
            kv_head_stride));                          \
  })

  if (use_fp8) {
    if (q_per_kv == 8) {
      LAUNCH(true, 8);
    } else if (q_per_kv == 4) {
      LAUNCH(true, 4);
    } else if (q_per_kv == 16) {
      LAUNCH(true, 16);
    } else {
      TORCH_CHECK(false, "Unsupported GQA ratio: ", q_per_kv);
    }
  } else {
    if (q_per_kv == 8) {
      LAUNCH(false, 8);
    } else if (q_per_kv == 4) {
      LAUNCH(false, 4);
    } else {
      TORCH_CHECK(false, "Unsupported GQA ratio: ", q_per_kv);
    }
  }
#undef LAUNCH
}

}  // namespace vllm

torch::Tensor fused_rope_norm_store_kv_fp8(
    const torch::Tensor& qkv,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    const torch::Tensor& slot_mapping,
    torch::Tensor& out_q,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    const torch::Tensor& k_scale,
    const torch::Tensor& v_scale,
    std::optional<torch::Tensor> q_norm_weight,
    std::optional<torch::Tensor> k_norm_weight,
    int64_t qk_norm_policy,
    bool use_fp8) {
  CHECK_DEVICE(qkv);
  const auto device = qkv.device();
  auto check_same_device = [&](const torch::Tensor& t, const char* name) {
    TORCH_CHECK(
        t.device() == device, name, " must be on the same device as qkv");
  };
  check_same_device(cos_sin_cache, "cos_sin_cache");
  check_same_device(positions, "positions");
  check_same_device(key_cache, "key_cache");
  check_same_device(value_cache, "value_cache");
  check_same_device(slot_mapping, "slot_mapping");
  check_same_device(out_q, "out_q");
  check_same_device(k_scale, "k_scale");
  check_same_device(v_scale, "v_scale");

  TORCH_CHECK(
      head_dim == 128, "Only head_dim=128 is supported, got ", head_dim);
  TORCH_CHECK(
      num_kv_heads > 0 && num_q_heads > 0 && num_q_heads % num_kv_heads == 0,
      "num_q_heads must be a positive multiple of num_kv_heads, got ",
      num_q_heads,
      " and ",
      num_kv_heads);
  TORCH_CHECK(
      qkv.dim() == 2 && qkv.is_contiguous(), "qkv must be 2D contiguous");
  const int64_t num_tokens = qkv.size(0);
  TORCH_CHECK(
      qkv.size(1) == (num_q_heads + 2 * num_kv_heads) * head_dim,
      "qkv must be [num_tokens, (num_q_heads + 2 * num_kv_heads) * head_dim]");
  TORCH_CHECK(
      positions.scalar_type() == torch::kInt64 && positions.is_contiguous() &&
          positions.numel() == num_tokens,
      "positions must be contiguous int64 [num_tokens]");
  TORCH_CHECK(
      slot_mapping.scalar_type() == torch::kInt64 &&
          slot_mapping.is_contiguous() && slot_mapping.numel() == num_tokens,
      "slot_mapping must be contiguous int64 [num_tokens]");
  TORCH_CHECK(
      cos_sin_cache.scalar_type() == torch::kFloat32 &&
          cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == head_dim &&
          cos_sin_cache.is_contiguous(),
      "cos_sin_cache must be contiguous float32 [max_position, head_dim]");
  TORCH_CHECK(
      k_scale.scalar_type() == torch::kFloat32 && k_scale.numel() >= 1 &&
          v_scale.scalar_type() == torch::kFloat32 && v_scale.numel() >= 1,
      "k_scale and v_scale must be float32 with at least one element");

  // FP8 outputs are one byte per element, otherwise they match qkv.
  const int64_t out_elem_size = use_fp8 ? 1 : qkv.element_size();
  TORCH_CHECK(
      out_q.is_contiguous() &&
          out_q.numel() == num_tokens * num_q_heads * head_dim &&
          (use_fp8 ? out_q.element_size() == 1
                   : out_q.scalar_type() == qkv.scalar_type()),
      "out_q must be contiguous [num_tokens, num_q_heads, head_dim] of ",
      use_fp8 ? "a 1-byte FP8 type" : "qkv's dtype");
  TORCH_CHECK(
      key_cache.dim() == 4 && key_cache.size(1) > 0 &&
          key_cache.size(2) == num_kv_heads && key_cache.size(3) == head_dim &&
          key_cache.stride(3) == 1 && key_cache.element_size() == out_elem_size,
      "key_cache must be [num_blocks, block_size, num_kv_heads, head_dim] "
      "with a contiguous last dim and ",
      out_elem_size,
      "-byte elements");
  // The kernel addresses both caches with key_cache's layout.
  TORCH_CHECK(
      value_cache.sizes() == key_cache.sizes() &&
          value_cache.strides() == key_cache.strides() &&
          value_cache.element_size() == key_cache.element_size(),
      "key_cache and value_cache must have the same shape, strides and "
      "element size");

  auto check_norm_weight = [&](const std::optional<torch::Tensor>& w,
                               const char* name) -> const float* {
    if (!w.has_value() || !w->defined()) return nullptr;
    check_same_device(*w, name);
    TORCH_CHECK(
        w->scalar_type() == torch::kFloat32 && w->is_contiguous() &&
            w->numel() == head_dim,
        name,
        " must be contiguous float32 [head_dim]");
    return w->data_ptr<float>();
  };
  const float* q_norm_ptr = check_norm_weight(q_norm_weight, "q_norm_weight");
  const float* k_norm_ptr = check_norm_weight(k_norm_weight, "k_norm_weight");

  // Q is not quantized without FP8, so its scales are the identity.
  auto q_scale_out =
      use_fp8
          ? torch::empty(
                {num_tokens, num_q_heads},
                torch::TensorOptions().dtype(torch::kFloat32).device(device))
          : torch::ones(
                {num_tokens, num_q_heads},
                torch::TensorOptions().dtype(torch::kFloat32).device(device));
  if (num_tokens == 0) return q_scale_out;

  const at::DeviceGuard device_guard(device);
  const float* k_scale_ptr = k_scale.data_ptr<float>();
  const float* v_scale_ptr = v_scale.data_ptr<float>();

  VLLM_DISPATCH_HALF_TYPES(
      qkv.scalar_type(), "fused_rope_norm_store_kv_fp8", [&] {
        vllm::launch_fused_rope_norm_store_kv_fp8<scalar_t>(
            qkv,
            out_q,
            q_scale_out,
            cos_sin_cache,
            positions,
            key_cache,
            value_cache,
            slot_mapping,
            static_cast<int>(num_q_heads),
            static_cast<int>(num_kv_heads),
            static_cast<int>(head_dim),
            k_scale_ptr,
            v_scale_ptr,
            q_norm_ptr,
            k_norm_ptr,
            static_cast<int>(qk_norm_policy),
            use_fp8);
      });

  return q_scale_out;
}
