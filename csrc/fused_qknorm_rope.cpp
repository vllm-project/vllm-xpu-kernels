/*
 * Ported from the CUDA implementation in csrc/fused_qknorm_rope_kernel.cu.
 */

#include <sycl/sycl.hpp>

#include <ATen/DeviceGuard.h>
#include <cmath>
#include <type_traits>

#include "dispatch_utils.h"
#include "utils.h"
#include "sycl_launch.h"

namespace vllm {

template <typename T, int VEC>
inline vllm::xpu::aligned_vec<T, VEC> load_vec(const T* ptr) {
  return *reinterpret_cast<const vllm::xpu::aligned_vec<T, VEC>*>(ptr);
}

template <typename T, int VEC>
inline void store_vec(T* ptr, const vllm::xpu::aligned_vec<T, VEC>& v) {
  *reinterpret_cast<vllm::xpu::aligned_vec<T, VEC>*>(ptr) = v;
}

template <
    typename scalar_t,
    typename scalar_t_cache,
    int head_dim,
    bool IS_NEOX>
class fused_qk_norm_rope_kernel {
 public:
  static constexpr int SUB_GROUP_SIZE = 32;
  static constexpr int NUM_ELEMS_PER_THREAD = head_dim / SUB_GROUP_SIZE;
  static constexpr int VEC =
      std::is_same_v<scalar_t, sycl::ext::oneapi::bfloat16>
          ? (NUM_ELEMS_PER_THREAD >= 8 ? 8
                                       : (NUM_ELEMS_PER_THREAD >= 2 ? 2 : 1))
          : (NUM_ELEMS_PER_THREAD < 8 ? NUM_ELEMS_PER_THREAD : 8);
  static constexpr int NUM_CHUNKS = NUM_ELEMS_PER_THREAD / VEC;

  static_assert(
      head_dim % (SUB_GROUP_SIZE * 2) == 0, "head_dim must be divisible by 64");

  fused_qk_norm_rope_kernel(
      scalar_t* __restrict__ qkv_,
      const int num_heads_q_,
      const int num_heads_k_,
      const int num_heads_v_,
      const float eps_,
      const scalar_t* __restrict__ q_weight_,
      const scalar_t* __restrict__ k_weight_,
      const scalar_t_cache* __restrict__ cos_sin_cache_,
      const int64_t* __restrict__ position_ids_,
      const int num_tokens_,
      const int rotary_dim_)
      : qkv(qkv_),
        num_heads_q(num_heads_q_),
        num_heads_k(num_heads_k_),
        num_heads_v(num_heads_v_),
        eps(eps_),
        q_weight(q_weight_),
        k_weight(k_weight_),
        cos_sin_cache(cos_sin_cache_),
        position_ids(position_ids_),
        num_tokens(num_tokens_),
        rotary_dim(rotary_dim_) {}

  void operator() [[sycl::reqd_sub_group_size(SUB_GROUP_SIZE)]] (
      const sycl::nd_item<1>& item) const {
    auto sg = item.get_sub_group();
    const int lane_id = sg.get_local_linear_id();
    const int sg_id_in_wg = sg.get_group_linear_id();
    const int sgs_per_wg = sg.get_group_linear_range();
    const int global_sg_id = item.get_group(0) * sgs_per_wg + sg_id_in_wg;

    const int total_qk_heads = num_heads_q + num_heads_k;
    const int token_idx = global_sg_id / total_qk_heads;
    const int local_head_idx = global_sg_id % total_qk_heads;

    if (token_idx >= num_tokens) return;

    const bool is_q = local_head_idx < num_heads_q;
    const int num_heads = total_qk_heads + num_heads_v;
    const int offset_warp = (token_idx * num_heads + local_head_idx) * head_dim;
    const int lane_dim_base = lane_id * NUM_ELEMS_PER_THREAD;
    const int offset_thread = offset_warp + lane_dim_base;

    // Load elements (vectorized) and compute sum of squares for RMSNorm.
    float elements[NUM_ELEMS_PER_THREAD];
    float sum_of_squares = 0.0f;

#pragma unroll
    for (int c = 0; c < NUM_CHUNKS; c++) {
      const auto v_in = load_vec<scalar_t, VEC>(qkv + offset_thread + c * VEC);
#pragma unroll
      for (int v = 0; v < VEC; v++) {
        const float val = static_cast<float>(v_in[v]);
        elements[c * VEC + v] = val;
        sum_of_squares += val * val;
      }
    }

    // Reduce sum across sub-group.
    sum_of_squares =
        sycl::reduce_over_group(sg, sum_of_squares, sycl::plus<float>());

    // Compute RMS normalization factor.
    const float rms_rcp =
        sycl::rsqrt(sum_of_squares / static_cast<float>(head_dim) + eps);

    // Load weights after reduction and apply RMSNorm.
    const scalar_t* weight = is_q ? q_weight : k_weight;
#pragma unroll
    for (int c = 0; c < NUM_CHUNKS; c++) {
      const auto w_vec =
          load_vec<scalar_t, VEC>(weight + lane_dim_base + c * VEC);
#pragma unroll
      for (int v = 0; v < VEC; v++) {
        const int i = c * VEC + v;
        const float w = static_cast<float>(w_vec[v]);
        elements[i] *= rms_rcp * w;
      }
    }

    // Apply RoPE.
    const int64_t pos_id = position_ids[token_idx];
    const int embed_dim = rotary_dim / 2;
    const scalar_t_cache* cache_ptr = cos_sin_cache + pos_id * rotary_dim;
    const scalar_t_cache* cos_ptr = cache_ptr;
    const scalar_t_cache* sin_ptr = cache_ptr + embed_dim;

    const int rotary_lanes = rotary_dim / NUM_ELEMS_PER_THREAD;

    if constexpr (!IS_NEOX) {
      if (lane_id < rotary_lanes) {
        // Interleaved-style RoPE (GPT-J style).
#pragma unroll
        for (int i = 0; i < NUM_ELEMS_PER_THREAD / 2; ++i) {
          const int idx0 = 2 * i;
          const int idx1 = 2 * i + 1;
          const int half_dim = (lane_dim_base + idx0) >> 1;

          const float val0 = elements[idx0];
          const float val1 = elements[idx1];

          const float cos_val = static_cast<float>(cos_ptr[half_dim]);
          const float sin_val = static_cast<float>(sin_ptr[half_dim]);

          elements[idx0] = val0 * cos_val - val1 * sin_val;
          elements[idx1] = val0 * sin_val + val1 * cos_val;
        }
      }
    } else {
      // Neox-style RoPE: compile-time constant XOR-8 fast path for half rotary,
      // direct L1-cached partner load otherwise (zero indirect movs).
      const int pair_offset = embed_dim / NUM_ELEMS_PER_THREAD;
      const bool use_xor8 =
          (embed_dim % NUM_ELEMS_PER_THREAD == 0) && (pair_offset == 8);
      if (use_xor8) {
        if (lane_id < 16) {
#pragma unroll
          for (int i = 0; i < NUM_ELEMS_PER_THREAD; i++) {
            float partner_val = sycl::permute_group_by_xor(sg, elements[i], 8);
            if (lane_id < 8) {
              partner_val = -partner_val;
            }
            const int d = lane_dim_base + i;
            const int half_dim = (d >= embed_dim) ? (d - embed_dim) : d;
            const float cos_val = static_cast<float>(cos_ptr[half_dim]);
            const float sin_val = static_cast<float>(sin_ptr[half_dim]);
            elements[i] = elements[i] * cos_val + partner_val * sin_val;
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < NUM_ELEMS_PER_THREAD; i++) {
          const int d = lane_dim_base + i;
          if (d < rotary_dim) {
            const int partner_dim =
                (d < embed_dim) ? (d + embed_dim) : (d - embed_dim);
            float partner_val =
                static_cast<float>(qkv[offset_warp + partner_dim]) *
                (rms_rcp * static_cast<float>(weight[partner_dim]));
            if (d < embed_dim) {
              partner_val = -partner_val;
            }
            const int half_dim = (d >= embed_dim) ? (d - embed_dim) : d;
            const float cos_val = static_cast<float>(cos_ptr[half_dim]);
            const float sin_val = static_cast<float>(sin_ptr[half_dim]);
            elements[i] = elements[i] * cos_val + partner_val * sin_val;
          }
        }
      }
    }

    // Store results back in-place (vectorized).
#pragma unroll
    for (int c = 0; c < NUM_CHUNKS; c++) {
      vllm::xpu::aligned_vec<scalar_t, VEC> out_vec;
#pragma unroll
      for (int v = 0; v < VEC; v++) {
        out_vec[v] = static_cast<scalar_t>(elements[c * VEC + v]);
      }
      store_vec<scalar_t, VEC>(qkv + offset_thread + c * VEC, out_vec);
    }
  }

 private:
  scalar_t* __restrict__ qkv;
  const int num_heads_q;
  const int num_heads_k;
  const int num_heads_v;
  const float eps;
  const scalar_t* __restrict__ q_weight;
  const scalar_t* __restrict__ k_weight;
  const scalar_t_cache* __restrict__ cos_sin_cache;
  const int64_t* __restrict__ position_ids;
  const int num_tokens;
  const int rotary_dim;
};

template <
    typename scalar_t,
    typename scalar_t_cache,
    int head_dim,
    bool IS_NEOX,
    int HEADS_PER_SG,
    bool INTERLEAVED = false>
class fused_qk_norm_rope_n_heads_kernel {
 public:
  static constexpr int SUB_GROUP_SIZE = 32;
  static constexpr int NUM_ELEMS_PER_THREAD = head_dim / SUB_GROUP_SIZE;
  static constexpr int HALF_NEPT = NUM_ELEMS_PER_THREAD / 2;
  static constexpr int HALF_DIM = head_dim / 2;
  static constexpr int VEC =
      std::is_same_v<scalar_t, sycl::ext::oneapi::bfloat16>
          ? (NUM_ELEMS_PER_THREAD >= 8 ? 8
                                       : (NUM_ELEMS_PER_THREAD >= 2 ? 2 : 1))
          : (NUM_ELEMS_PER_THREAD < 8 ? NUM_ELEMS_PER_THREAD : 8);
  static constexpr int NUM_CHUNKS = NUM_ELEMS_PER_THREAD / VEC;
  static constexpr int CACHE_MAX_VEC =
      16 / static_cast<int>(sizeof(scalar_t_cache));
  static constexpr int CACHE_VEC =
      HALF_NEPT < CACHE_MAX_VEC ? HALF_NEPT : CACHE_MAX_VEC;
  static constexpr int CACHE_CHUNKS = HALF_NEPT / CACHE_VEC;

  static_assert(
      head_dim % (SUB_GROUP_SIZE * 2) == 0, "head_dim must be divisible by 64");

  fused_qk_norm_rope_n_heads_kernel(
      scalar_t* __restrict__ qkv_,
      const int num_heads_q_,
      const int num_heads_k_,
      const int num_heads_v_,
      const float eps_,
      const scalar_t* __restrict__ q_weight_,
      const scalar_t* __restrict__ k_weight_,
      const scalar_t_cache* __restrict__ cos_sin_cache_,
      const int64_t* __restrict__ position_ids_,
      const int num_tokens_,
      const int rotary_dim_,
      const int rotary_lanes_,
      const int pair_offset_,
      const int embed_dim_)
      : qkv(qkv_),
        num_heads_q(num_heads_q_),
        num_heads_k(num_heads_k_),
        num_heads_v(num_heads_v_),
        eps(eps_),
        q_weight(q_weight_),
        k_weight(k_weight_),
        cos_sin_cache(cos_sin_cache_),
        position_ids(position_ids_),
        num_tokens(num_tokens_),
        rotary_dim(rotary_dim_),
        rotary_lanes(rotary_lanes_),
        pair_offset(pair_offset_),
        embed_dim(embed_dim_) {}

  void operator() [[sycl::reqd_sub_group_size(SUB_GROUP_SIZE)]] (
      const sycl::nd_item<1>& item) const {
    auto sg = item.get_sub_group();
    const int lane_id = sg.get_local_linear_id();
    const int global_sg_id = item.get_group(0) * sg.get_group_linear_range() +
                             sg.get_group_linear_id();

    const int total_qk_heads = num_heads_q + num_heads_k;
    const int num_heads = total_qk_heads + num_heads_v;
    const int head_chunks_per_token =
        (total_qk_heads + HEADS_PER_SG - 1) / HEADS_PER_SG;

    const int token_idx = global_sg_id / head_chunks_per_token;
    if (token_idx >= num_tokens) return;
    const int first_head =
        (global_sg_id % head_chunks_per_token) * HEADS_PER_SG;
    const int last_qk_head = total_qk_heads - 1;
    const int token_base = token_idx * num_heads;

    const bool has_q = (first_head < num_heads_q);
    const bool has_k = (first_head + HEADS_PER_SG > num_heads_q);

    const scalar_t_cache* cos_ptr =
        cos_sin_cache + position_ids[token_idx] * rotary_dim;

    HeadBatch sos{};

    if constexpr (INTERLEAVED) {
      const int lane_half_off = lane_id * HALF_NEPT;
      float ef[HEADS_PER_SG][HALF_NEPT];
      float ep[HEADS_PER_SG][HALF_NEPT];

#pragma unroll
      for (int k = 0; k < HEADS_PER_SG; k++) {
        const int head = sycl::min(first_head + k, last_qk_head);
        const int off = (token_base + head) * head_dim + lane_half_off;
        const auto vf = load_vec<scalar_t, HALF_NEPT>(qkv + off);
        const auto vp = load_vec<scalar_t, HALF_NEPT>(qkv + off + HALF_DIM);
#pragma unroll
        for (int j = 0; j < HALF_NEPT; j++) {
          ef[k][j] = static_cast<float>(vf[j]);
          ep[k][j] = static_cast<float>(vp[j]);
          sos.v[k] += ef[k][j] * ef[k][j] + ep[k][j] * ep[k][j];
        }
      }

      sub_group_sum(sg, sos);

      const scalar_t_cache* sin_ptr = cos_ptr + HALF_DIM;
      float cos_j[HALF_NEPT], sin_j[HALF_NEPT];
#pragma unroll
      for (int c = 0; c < CACHE_CHUNKS; c++) {
        const auto cv = load_vec<scalar_t_cache, CACHE_VEC>(
            cos_ptr + lane_half_off + c * CACHE_VEC);
        const auto sv = load_vec<scalar_t_cache, CACHE_VEC>(
            sin_ptr + lane_half_off + c * CACHE_VEC);
#pragma unroll
        for (int v = 0; v < CACHE_VEC; v++) {
          cos_j[c * CACHE_VEC + v] = static_cast<float>(cv[v]);
          sin_j[c * CACHE_VEC + v] = static_cast<float>(sv[v]);
        }
      }

      float qw_f[HALF_NEPT], qw_p[HALF_NEPT];
      float kw_f[HALF_NEPT], kw_p[HALF_NEPT];
      if constexpr (HEADS_PER_SG >= 8) {
        if (has_q) {
          const auto qfv =
              load_vec<scalar_t, HALF_NEPT>(q_weight + lane_half_off);
          const auto qpv = load_vec<scalar_t, HALF_NEPT>(
              q_weight + lane_half_off + HALF_DIM);
#pragma unroll
          for (int j = 0; j < HALF_NEPT; j++) {
            qw_f[j] = static_cast<float>(qfv[j]);
            qw_p[j] = static_cast<float>(qpv[j]);
          }
        }
        if (has_k) {
          const auto kfv =
              load_vec<scalar_t, HALF_NEPT>(k_weight + lane_half_off);
          const auto kpv = load_vec<scalar_t, HALF_NEPT>(
              k_weight + lane_half_off + HALF_DIM);
#pragma unroll
          for (int j = 0; j < HALF_NEPT; j++) {
            kw_f[j] = static_cast<float>(kfv[j]);
            kw_p[j] = static_cast<float>(kpv[j]);
          }
        }
      } else {
        const auto qfv =
            load_vec<scalar_t, HALF_NEPT>(q_weight + lane_half_off);
        const auto qpv =
            load_vec<scalar_t, HALF_NEPT>(q_weight + lane_half_off + HALF_DIM);
        const auto kfv =
            load_vec<scalar_t, HALF_NEPT>(k_weight + lane_half_off);
        const auto kpv =
            load_vec<scalar_t, HALF_NEPT>(k_weight + lane_half_off + HALF_DIM);
#pragma unroll
        for (int j = 0; j < HALF_NEPT; j++) {
          qw_f[j] = static_cast<float>(qfv[j]);
          qw_p[j] = static_cast<float>(qpv[j]);
          kw_f[j] = static_cast<float>(kfv[j]);
          kw_p[j] = static_cast<float>(kpv[j]);
        }
      }

#pragma unroll
      for (int k = 0; k < HEADS_PER_SG; k++) {
        const int head = sycl::min(first_head + k, last_qk_head);
        const bool is_q = head < num_heads_q;
        const int off = (token_base + head) * head_dim + lane_half_off;
        const float rms_rcp =
            sycl::rsqrt(sos.v[k] / static_cast<float>(head_dim) + eps);
        vllm::xpu::aligned_vec<scalar_t, HALF_NEPT> out_f, out_p;
#pragma unroll
        for (int j = 0; j < HALF_NEPT; j++) {
          const float nf = ef[k][j] * rms_rcp * (is_q ? qw_f[j] : kw_f[j]);
          const float np = ep[k][j] * rms_rcp * (is_q ? qw_p[j] : kw_p[j]);
          out_f[j] = static_cast<scalar_t>(nf * cos_j[j] - np * sin_j[j]);
          out_p[j] = static_cast<scalar_t>(nf * sin_j[j] + np * cos_j[j]);
        }
        if (first_head + k < total_qk_heads) {
          store_vec<scalar_t, HALF_NEPT>(qkv + off, out_f);
          store_vec<scalar_t, HALF_NEPT>(qkv + off + HALF_DIM, out_p);
        }
      }
      return;
    }

    const int lane_dim_base = lane_id * NUM_ELEMS_PER_THREAD;
    const scalar_t_cache* sin_ptr = cos_ptr + embed_dim;

    // For head_dim < 256 (zero PVC spill pressure), issue weight and GPT-J
    // cos/sin loads before qkv loads so their latency is hidden behind the
    // RMS reduction. For head_dim >= 256, defer them until after reduction
    // to eliminate PVC register spills.
    float q_w[NUM_ELEMS_PER_THREAD];
    float k_w[NUM_ELEMS_PER_THREAD];
    float cos_r[HALF_NEPT], sin_r[HALF_NEPT];
    if constexpr (head_dim < 256) {
#pragma unroll
      for (int c = 0; c < NUM_CHUNKS; c++) {
        const auto qv =
            load_vec<scalar_t, VEC>(q_weight + lane_dim_base + c * VEC);
        const auto kv =
            load_vec<scalar_t, VEC>(k_weight + lane_dim_base + c * VEC);
#pragma unroll
        for (int v = 0; v < VEC; v++) {
          q_w[c * VEC + v] = static_cast<float>(qv[v]);
          k_w[c * VEC + v] = static_cast<float>(kv[v]);
        }
      }
      if constexpr (!IS_NEOX) {
        if (lane_id < rotary_lanes) {
#pragma unroll
          for (int i = 0; i < HALF_NEPT; ++i) {
            cos_r[i] = static_cast<float>(cos_ptr[lane_id * HALF_NEPT + i]);
            sin_r[i] = static_cast<float>(sin_ptr[lane_id * HALF_NEPT + i]);
          }
        }
      }
    }

    float elems[HEADS_PER_SG][NUM_ELEMS_PER_THREAD];

#pragma unroll
    for (int k = 0; k < HEADS_PER_SG; k++) {
      const int head = sycl::min(first_head + k, last_qk_head);
      const int off = (token_base + head) * head_dim + lane_dim_base;
#pragma unroll
      for (int c = 0; c < NUM_CHUNKS; c++) {
        const auto v_in = load_vec<scalar_t, VEC>(qkv + off + c * VEC);
#pragma unroll
        for (int v = 0; v < VEC; v++) {
          const float val = static_cast<float>(v_in[v]);
          elems[k][c * VEC + v] = val;
          sos.v[k] += val * val;
        }
      }
    }

    sub_group_sum(sg, sos);

#pragma unroll
    for (int k = 0; k < HEADS_PER_SG; k++) {
      sos.v[k] = sycl::rsqrt(sos.v[k] / static_cast<float>(head_dim) + eps);
    }

    if constexpr (head_dim >= 256) {
#pragma unroll
      for (int c = 0; c < NUM_CHUNKS; c++) {
        const auto qv =
            load_vec<scalar_t, VEC>(q_weight + lane_dim_base + c * VEC);
        const auto kv =
            load_vec<scalar_t, VEC>(k_weight + lane_dim_base + c * VEC);
#pragma unroll
        for (int v = 0; v < VEC; v++) {
          q_w[c * VEC + v] = static_cast<float>(qv[v]);
          k_w[c * VEC + v] = static_cast<float>(kv[v]);
        }
      }
    }

#pragma unroll
    for (int k = 0; k < HEADS_PER_SG; k++) {
      const int head = sycl::min(first_head + k, last_qk_head);
      const bool is_q = head < num_heads_q;
      const float rms_rcp = sos.v[k];
#pragma unroll
      for (int i = 0; i < NUM_ELEMS_PER_THREAD; i++) {
        elems[k][i] *= rms_rcp * (is_q ? q_w[i] : k_w[i]);
      }
    }

    if constexpr (!IS_NEOX) {
      if (lane_id < rotary_lanes) {
        if constexpr (head_dim >= 256) {
#pragma unroll
          for (int i = 0; i < HALF_NEPT; ++i) {
            cos_r[i] = static_cast<float>(cos_ptr[lane_id * HALF_NEPT + i]);
            sin_r[i] = static_cast<float>(sin_ptr[lane_id * HALF_NEPT + i]);
          }
        }
#pragma unroll
        for (int i = 0; i < HALF_NEPT; ++i) {
          const float cos_val = cos_r[i];
          const float sin_val = sin_r[i];
#pragma unroll
          for (int k = 0; k < HEADS_PER_SG; k++) {
            const float val0 = elems[k][2 * i];
            const float val1 = elems[k][2 * i + 1];
            elems[k][2 * i] = val0 * cos_val - val1 * sin_val;
            elems[k][2 * i + 1] = val0 * sin_val + val1 * cos_val;
          }
        }
      }
    } else {
      const bool use_xor8 =
          (embed_dim % NUM_ELEMS_PER_THREAD == 0) && (pair_offset == 8);
      if (use_xor8) {
        if (lane_id < 16) {
#pragma unroll
          for (int i = 0; i < NUM_ELEMS_PER_THREAD; i++) {
            HeadBatch payload;
#pragma unroll
            for (int k = 0; k < HEADS_PER_SG; k++)
              payload.v[k] = elems[k][i];
            const HeadBatch partner =
                sycl::permute_group_by_xor(sg, payload, 8);
            const bool neg_partner = (lane_id < 8);

            const int d = lane_dim_base + i;
            const int half_dim = (d >= embed_dim) ? (d - embed_dim) : d;
            const float cos_val = static_cast<float>(cos_ptr[half_dim]);
            const float sin_val = static_cast<float>(sin_ptr[half_dim]);
            const float signed_sin = neg_partner ? -sin_val : sin_val;
#pragma unroll
            for (int k = 0; k < HEADS_PER_SG; k++) {
              elems[k][i] = payload.v[k] * cos_val + partner.v[k] * signed_sin;
            }
          }
        }
      } else if (lane_id < rotary_lanes) {
#pragma unroll
        for (int i = 0; i < NUM_ELEMS_PER_THREAD; i++) {
          const int d = lane_dim_base + i;
          const int partner_dim =
              (d < embed_dim) ? (d + embed_dim) : (d - embed_dim);
          const int half_dim = (d >= embed_dim) ? (d - embed_dim) : d;
          const float cos_val = static_cast<float>(cos_ptr[half_dim]);
          const float sin_val = static_cast<float>(sin_ptr[half_dim]);
          const float signed_sin = (d < embed_dim) ? -sin_val : sin_val;
          const float qw_p = static_cast<float>(q_weight[partner_dim]);
          const float kw_p = static_cast<float>(k_weight[partner_dim]);
#pragma unroll
          for (int k = 0; k < HEADS_PER_SG; k++) {
            const int head = sycl::min(first_head + k, last_qk_head);
            const bool is_q = head < num_heads_q;
            const int head_base = (token_base + head) * head_dim;
            const float partner_val =
                static_cast<float>(qkv[head_base + partner_dim]) *
                (sos.v[k] * (is_q ? qw_p : kw_p));
            elems[k][i] = elems[k][i] * cos_val + partner_val * signed_sin;
          }
        }
      }
    }

#pragma unroll
    for (int k = 0; k < HEADS_PER_SG; k++) {
      if (first_head + k < total_qk_heads) {
        const int head = sycl::min(first_head + k, last_qk_head);
        const int off = (token_base + head) * head_dim + lane_dim_base;
#pragma unroll
        for (int c = 0; c < NUM_CHUNKS; c++) {
          vllm::xpu::aligned_vec<scalar_t, VEC> out_vec;
#pragma unroll
          for (int v = 0; v < VEC; v++) {
            out_vec[v] = static_cast<scalar_t>(elems[k][c * VEC + v]);
          }
          store_vec<scalar_t, VEC>(qkv + off + c * VEC, out_vec);
        }
      }
    }
  }

 private:
  struct HeadBatch {
    float v[HEADS_PER_SG];
  };

  static void sub_group_sum(const sycl::sub_group& sg, HeadBatch& s) {
#pragma unroll
    for (int k = 0; k < HEADS_PER_SG; k++)
      s.v[k] = sycl::reduce_over_group(sg, s.v[k], sycl::plus<float>());
  }

  scalar_t* __restrict__ qkv;
  const int num_heads_q;
  const int num_heads_k;
  const int num_heads_v;
  const float eps;
  const scalar_t* __restrict__ q_weight;
  const scalar_t* __restrict__ k_weight;
  const scalar_t_cache* __restrict__ cos_sin_cache;
  const int64_t* __restrict__ position_ids;
  const int num_tokens;
  const int rotary_dim;
  const int rotary_lanes;
  const int pair_offset;
  const int embed_dim;
};

// heads_per_sg only changes the launch configuration; every value gives
// identical output. Thresholds on num_tokens * total_qk_heads, tuned on B70.
static inline int select_heads_per_sg(
    int forced_token_heads_per_warp,
    int64_t num_tokens,
    int total_qk_heads,
    int head_dim) {
  int heads_per_sg = 1;

  if (forced_token_heads_per_warp > 0) {
    heads_per_sg = forced_token_heads_per_warp;
  } else if (total_qk_heads >= 8) {
    const int64_t total_qk_units = num_tokens * total_qk_heads;
    if (head_dim >= 256) {
      heads_per_sg = (total_qk_units >= 196608) ? 8 : 1;
    } else if (total_qk_units >= 8192) {
      heads_per_sg = 8;
    } else if (total_qk_units >= 4096) {
      heads_per_sg = 4;
    }
  }
  // The n_heads kernel keeps heads_per_sg * head_dim / 32 values per lane
  // in registers; beyond 16 it spills, so cap by head_dim. Larger values are
  // not instantiated, so the cap also applies to a forced value.
  heads_per_sg = std::min(heads_per_sg, std::max(1, 512 / head_dim));

  // Clamp to an instantiated value (1/2/4/8) that fits total_qk_heads.
  while (heads_per_sg > 1 && heads_per_sg > total_qk_heads) {
    heads_per_sg /= 2;
  }
  return heads_per_sg;
}

template <typename scalar_t, typename scalar_t_cache>
void launch_fused_qk_norm_rope(
    torch::Tensor& qkv,
    int num_tokens,
    int num_heads_q,
    int num_heads_k,
    int num_heads_v,
    int head_dim,
    int rotary_dim,
    float eps,
    torch::Tensor& q_weight,
    torch::Tensor& k_weight,
    torch::Tensor& cos_sin_cache,
    bool is_neox,
    torch::Tensor& position_ids,
    int forced_token_heads_per_warp) {
  using sycl_t = typename vllm::xpu::SyclTypeTrait<scalar_t>::Type;
  using sycl_cache_t = typename vllm::xpu::SyclTypeTrait<scalar_t_cache>::Type;

  constexpr int block_size = 128;
  constexpr int sgs_per_wg = block_size / 32;

  const int total_qk_heads = num_heads_q + num_heads_k;

  auto qkv_ptr = reinterpret_cast<sycl_t*>(qkv.data_ptr<scalar_t>());
  auto q_weight_ptr =
      reinterpret_cast<const sycl_t*>(q_weight.data_ptr<scalar_t>());
  auto k_weight_ptr =
      reinterpret_cast<const sycl_t*>(k_weight.data_ptr<scalar_t>());
  auto cos_sin_cache_ptr = reinterpret_cast<const sycl_cache_t*>(
      cos_sin_cache.data_ptr<scalar_t_cache>());
  auto position_ids_ptr = position_ids.data_ptr<int64_t>();

  auto& queue = vllm::xpu::vllmGetQueue();

  const int heads_per_sg = select_heads_per_sg(
      forced_token_heads_per_warp, num_tokens, total_qk_heads, head_dim);

// HEADS_PER_SG == 1 falls through to the original baseline kernel, except
// for the interleaved NeoX layout: its per-lane element split changes the
// rounding of the RMS sum, so every heads_per_sg value takes the n_heads
// kernel there to keep the output bit-identical.
#define DISPATCH_KERNEL(HEAD_DIM, IS_NEOX_V, HEADS_PER_SG_V)         \
  do {                                                               \
    const bool interleave = IS_NEOX_V && rotary_dim == (HEAD_DIM);   \
    if (HEADS_PER_SG_V == 1 && !interleave) {                        \
      const int total_sgs = num_tokens * total_qk_heads;             \
      const int grid_sz = (total_sgs + sgs_per_wg - 1) / sgs_per_wg; \
      vllm::xpu::sycl_kernel_submit(                                 \
          queue,                                                     \
          sycl::nd_range<1>(grid_sz * block_size, block_size),       \
          fused_qk_norm_rope_kernel<                                 \
              sycl_t,                                                \
              sycl_cache_t,                                          \
              HEAD_DIM,                                              \
              IS_NEOX_V>(                                            \
              qkv_ptr,                                               \
              num_heads_q,                                           \
              num_heads_k,                                           \
              num_heads_v,                                           \
              eps,                                                   \
              q_weight_ptr,                                          \
              k_weight_ptr,                                          \
              cos_sin_cache_ptr,                                     \
              position_ids_ptr,                                      \
              num_tokens,                                            \
              rotary_dim));                                          \
    } else {                                                         \
      const int head_chunks_per_token =                              \
          (total_qk_heads + HEADS_PER_SG_V - 1) / HEADS_PER_SG_V;    \
      const int total_sgs = num_tokens * head_chunks_per_token;      \
      const int grid_sz = (total_sgs + sgs_per_wg - 1) / sgs_per_wg; \
      const int nept = (HEAD_DIM) / 32;                              \
      const int embed_dim = rotary_dim / 2;                          \
      auto submit = [&](auto interleaved) {                          \
        vllm::xpu::sycl_kernel_submit(                               \
            queue,                                                   \
            sycl::nd_range<1>(grid_sz * block_size, block_size),     \
            fused_qk_norm_rope_n_heads_kernel<                       \
                sycl_t,                                              \
                sycl_cache_t,                                        \
                HEAD_DIM,                                            \
                IS_NEOX_V,                                           \
                HEADS_PER_SG_V,                                      \
                decltype(interleaved)::value>(                       \
                qkv_ptr,                                             \
                num_heads_q,                                         \
                num_heads_k,                                         \
                num_heads_v,                                         \
                eps,                                                 \
                q_weight_ptr,                                        \
                k_weight_ptr,                                        \
                cos_sin_cache_ptr,                                   \
                position_ids_ptr,                                    \
                num_tokens,                                          \
                rotary_dim,                                          \
                rotary_dim / nept,                                   \
                embed_dim / nept,                                    \
                embed_dim));                                         \
      };                                                             \
      if constexpr (IS_NEOX_V) {                                     \
        if (interleave) {                                            \
          submit(std::true_type{});                                  \
          break;                                                     \
        }                                                            \
      }                                                              \
      if constexpr (HEADS_PER_SG_V != 1) {                           \
        submit(std::false_type{});                                   \
      }                                                              \
    }                                                                \
  } while (0)

#define DISPATCH_HEADS_PER_SG(HEAD_DIM, IS_NEOX_V) \
  do {                                             \
    switch (heads_per_sg) {                        \
      case 1:                                      \
        DISPATCH_KERNEL(HEAD_DIM, IS_NEOX_V, 1);   \
        break;                                     \
      case 2:                                      \
        if constexpr (2 * (HEAD_DIM) <= 512)       \
          DISPATCH_KERNEL(HEAD_DIM, IS_NEOX_V, 2); \
        break;                                     \
      case 4:                                      \
        if constexpr (4 * (HEAD_DIM) <= 512)       \
          DISPATCH_KERNEL(HEAD_DIM, IS_NEOX_V, 4); \
        break;                                     \
      case 8:                                      \
        if constexpr (8 * (HEAD_DIM) <= 512)       \
          DISPATCH_KERNEL(HEAD_DIM, IS_NEOX_V, 8); \
        break;                                     \
      default:                                     \
        DISPATCH_KERNEL(HEAD_DIM, IS_NEOX_V, 1);   \
        break;                                     \
    }                                              \
  } while (0)

#define DISPATCH_HEAD_DIM(HEAD_DIM)           \
  do {                                        \
    if (is_neox) {                            \
      DISPATCH_HEADS_PER_SG(HEAD_DIM, true);  \
    } else {                                  \
      DISPATCH_HEADS_PER_SG(HEAD_DIM, false); \
    }                                         \
  } while (0)

  switch (head_dim) {
    case 64:
      DISPATCH_HEAD_DIM(64);
      break;
    case 128:
      DISPATCH_HEAD_DIM(128);
      break;
    case 256:
      DISPATCH_HEAD_DIM(256);
      break;
    case 512:
      DISPATCH_HEAD_DIM(512);
      break;
    default:
      TORCH_CHECK(
          false,
          "Unsupported head dimension for fused_qk_norm_rope: ",
          head_dim);
  }

#undef DISPATCH_HEAD_DIM
#undef DISPATCH_HEADS_PER_SG
#undef DISPATCH_KERNEL
}

}  // namespace vllm

void fused_qk_norm_rope(
    torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t num_heads_v,
    int64_t head_dim,
    double eps,
    torch::Tensor& q_weight,
    torch::Tensor& k_weight,
    torch::Tensor& cos_sin_cache,
    bool is_neox,
    torch::Tensor& position_ids,
    int64_t forced_token_heads_per_warp) {
  const at::DeviceGuard device_guard(qkv.device());

  CHECK_DEVICE(qkv);
  CHECK_CONTIGUOUS(qkv);
  CHECK_DEVICE(position_ids);
  CHECK_CONTIGUOUS(position_ids);
  CHECK_DEVICE(q_weight);
  CHECK_CONTIGUOUS(q_weight);
  CHECK_DEVICE(k_weight);
  CHECK_CONTIGUOUS(k_weight);
  CHECK_DEVICE(cos_sin_cache);
  CHECK_CONTIGUOUS(cos_sin_cache);

  TORCH_CHECK(
      position_ids.scalar_type() == torch::kInt64,
      "position_ids must be int64");
  TORCH_CHECK(
      qkv.dim() == 2,
      "QKV tensor must be 2D: [num_tokens, "
      "(num_heads_q+num_heads_k+num_heads_v)*head_dim]");
  TORCH_CHECK(position_ids.dim() == 1, "Position IDs must be 1D: [num_tokens]");
  TORCH_CHECK(q_weight.dim() == 1, "Query weights must be 1D: [head_dim]");
  TORCH_CHECK(k_weight.dim() == 1, "Key weights must be 1D: [head_dim]");
  TORCH_CHECK(
      cos_sin_cache.dim() == 2,
      "Cos/sin cache must be 2D: [max_position, rotary_dim]");
  TORCH_CHECK(
      q_weight.size(0) == head_dim,
      "Query weights size must match head dimension");
  TORCH_CHECK(
      k_weight.size(0) == head_dim,
      "Key weights size must match head dimension");
  TORCH_CHECK(cos_sin_cache.size(1) % 2 == 0, "rotary_dim must be even");
  TORCH_CHECK(
      forced_token_heads_per_warp <= 0 || forced_token_heads_per_warp == 1 ||
          forced_token_heads_per_warp == 2 ||
          forced_token_heads_per_warp == 4 || forced_token_heads_per_warp == 8,
      "forced_token_heads_per_warp must be <= 0 (auto) or one of 1, 2, 4, 8, "
      "got ",
      forced_token_heads_per_warp);
  TORCH_CHECK(
      cos_sin_cache.size(1) <= head_dim,
      "rotary_dim must be less than or equal to head_dim");
  TORCH_CHECK(
      qkv.scalar_type() == q_weight.scalar_type() &&
          qkv.scalar_type() == k_weight.scalar_type(),
      "qkv, q_weight and k_weight must have the same dtype");

  int64_t num_tokens = qkv.size(0);
  TORCH_CHECK(
      position_ids.size(0) == num_tokens,
      "Number of tokens in position_ids must match QKV");

  int64_t total_heads = num_heads_q + num_heads_k + num_heads_v;
  TORCH_CHECK(
      qkv.size(1) == total_heads * head_dim,
      "QKV tensor size must match total number of heads and head dimension");

  VLLM_DISPATCH_HALF_TYPES(qkv.scalar_type(), "fused_qk_norm_rope", [&] {
    using qkv_scalar_t = scalar_t;
    VLLM_DISPATCH_FLOATING_TYPES(
        cos_sin_cache.scalar_type(), "fused_qk_norm_rope_cache", [&] {
          using cache_scalar_t = scalar_t;
          vllm::launch_fused_qk_norm_rope<qkv_scalar_t, cache_scalar_t>(
              qkv,
              static_cast<int>(num_tokens),
              static_cast<int>(num_heads_q),
              static_cast<int>(num_heads_k),
              static_cast<int>(num_heads_v),
              static_cast<int>(head_dim),
              static_cast<int>(cos_sin_cache.size(1)),
              static_cast<float>(eps),
              q_weight,
              k_weight,
              cos_sin_cache,
              is_neox,
              position_ids,
              static_cast<int>(forced_token_heads_per_warp));
        });
  });
}
