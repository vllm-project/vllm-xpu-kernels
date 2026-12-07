#include <sycl/sycl.hpp>
#include "utils.h"
#include "dispatch_utils.h"
#include "rotary_embedding.hpp"
#include "sycl_launch.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <c10/macros/Macros.h>

namespace vllm {

// Maximum number of M-RoPE sections supported (e.g. 3 for Qwen2-VL:
// temporal / height / width).
constexpr int MROPE_MAX_SECTIONS = 4;

struct FastDivMod {
  uint32_t d;
  uint32_t mask;
  uint32_t mul;
  uint32_t shift;

  static FastDivMod create(uint32_t divisor) {
    if (divisor <= 1u) return {1u, 0u, 0u, 0u};
    if ((divisor & (divisor - 1u)) == 0u) {
      uint32_t s = 0u;
      while ((1u << s) < divisor)
        ++s;
      return {divisor, divisor - 1u, 0u, s};
    }
    uint32_t s = 0u;
    while ((1u << (s + 1u)) <= divisor)
      ++s;
    uint64_t m = ((1ULL << (32u + s)) + divisor - 1u) / divisor;
    return {divisor, 0u, static_cast<uint32_t>(m), s};
  }

  inline void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    if (mul == 0u) {
      q = n >> shift;
      r = n & mask;
    } else {
      q = static_cast<uint32_t>(
          (static_cast<uint64_t>(n) * mul) >> (32u + shift));
      r = n - q * d;
    }
  }
};

template <
    typename scalar_t,
    bool IS_NEOX,
    bool IS_MROPE_INTERLEAVED,
    bool IS_2D_GRID>
class multimodal_rotary_embedding_kernel {
 public:
  multimodal_rotary_embedding_kernel(
      const int64_t* __restrict__ positions_,
      scalar_t* __restrict__ query_,
      scalar_t* __restrict__ key_,
      const scalar_t* __restrict__ cos_sin_cache_,
      int sec_p0_,
      int sec_p1_,
      int sec_p2_,
      int num_mrope_sections_,
      int64_t positions_row_stride_,
      int64_t positions_column_stride_,
      int rot_dim_,
      int64_t query_stride_,
      int64_t key_stride_,
      int64_t head_stride_,
      int num_heads_,
      int num_kv_heads_,
      FastDivMod vph_divmod_,
      bool can_vec_)
      : positions(positions_),
        query(query_),
        key(key_),
        cos_sin_cache(cos_sin_cache_),
        sec_p0(sec_p0_),
        sec_p1(sec_p1_),
        sec_p2(sec_p2_),
        num_mrope_sections(num_mrope_sections_),
        positions_row_stride(positions_row_stride_),
        positions_column_stride(positions_column_stride_),
        rot_dim(rot_dim_),
        query_stride(query_stride_),
        key_stride(key_stride_),
        head_stride(head_stride_),
        num_heads(num_heads_),
        num_kv_heads(num_kv_heads_),
        vph_divmod(vph_divmod_),
        can_vec(can_vec_) {}

  static constexpr int VEC_SIZE = 4;
  // GPT-J vec4 processes 2 rotation offsets per call.
  static constexpr int GPTJ_PAIRS_PER_VEC = 2;
  static constexpr int SG_SIZE = IS_2D_GRID ? 16 : 32;

  void operator() [[sycl::reqd_sub_group_size(SG_SIZE)]] (
      const sycl::nd_item<3>& item_ct1) const {
    const int token_idx = item_ct1.get_group(2);
    const int embed_dim = rot_dim / 2;
    const int local_id = item_ct1.get_local_id(2);
    const int local_range = item_ct1.get_local_range(2);

    // Pre-fetch per-section source pointers as scalar registers (zero
    // private-memory array traffic). All threads in the WG share the same
    // token -> L1-cached across threads.
    const int64_t tok_pos_off =
        static_cast<int64_t>(token_idx) * positions_column_stride;
    const scalar_t* src0 = cos_sin_cache + positions[tok_pos_off] * rot_dim;
    const scalar_t* src1 =
        (IS_MROPE_INTERLEAVED || num_mrope_sections > 1)
            ? (cos_sin_cache +
               positions[positions_row_stride + tok_pos_off] * rot_dim)
            : src0;
    const scalar_t* src2 =
        (IS_MROPE_INTERLEAVED || num_mrope_sections > 2)
            ? (cos_sin_cache +
               positions[2 * positions_row_stride + tok_pos_off] * rot_dim)
            : src0;
    const scalar_t* src3 =
        (!IS_MROPE_INTERLEAVED && num_mrope_sections > 3)
            ? (cos_sin_cache +
               positions[3 * positions_row_stride + tok_pos_off] * rot_dim)
            : src0;

    if constexpr (IS_2D_GRID) {
      // ── 2D grid mode: each WG handles one (token, head) pair ──
      const int head_group = item_ct1.get_group(1);
      const bool is_query_head = (head_group < num_heads);
      const int head_idx =
          is_query_head ? head_group : (head_group - num_heads);

      scalar_t* data = is_query_head ? query : key;
      const int64_t stride = is_query_head ? query_stride : key_stride;
      const int64_t token_head =
          static_cast<int64_t>(token_idx) * stride + head_idx * head_stride;
      rotate_single_head(
          data + token_head,
          embed_dim,
          local_id,
          local_range,
          src0,
          src1,
          src2,
          src3);
    } else {
      // ── 1D grid mode: each WG handles all Q+K heads for one token ──
      rotate_all_heads(
          embed_dim, local_id, local_range, token_idx, src0, src1, src2, src3);
    }
  }

 private:
  // Branchless section selection for non-interleaved M-RoPE.
  inline int find_section_std(int rot_offset) const {
    return static_cast<int>(rot_offset >= sec_p0) +
           static_cast<int>(rot_offset >= sec_p1) +
           static_cast<int>(rot_offset >= sec_p2);
  }

  // Branchless section selection for interleaved T/H/W M-RoPE given pre-reduced
  // axis = off % 3.
  inline int find_section_axis(int off, int axis) const {
    int s = (axis == 1 && off <= sec_p0) ? 1 : 0;
    s = (axis == 2 && off <= sec_p1) ? 2 : s;
    return s;
  }

  inline int find_section_scalar(int rot_offset) const {
    if constexpr (IS_MROPE_INTERLEAVED) {
      return find_section_axis(rot_offset, rot_offset % 3);
    } else {
      return find_section_std(rot_offset);
    }
  }

  inline const scalar_t* select_src(
      int s,
      const scalar_t* src0,
      const scalar_t* src1,
      const scalar_t* src2,
      const scalar_t* src3) const {
    if constexpr (IS_MROPE_INTERLEAVED) {
      return (s == 0) ? src0 : ((s == 1) ? src1 : src2);
    } else {
      return (s < 2) ? ((s == 0) ? src0 : src1) : ((s == 2) ? src2 : src3);
    }
  }

  inline void rotate_neox_vec4_same_sec(
      scalar_t* data,
      int rot_offset,
      int embed_dim,
      const scalar_t* sec_ptr) const {
    using vec4_t = vllm::xpu::aligned_vec<scalar_t, VEC_SIZE>;
    const vec4_t x = *reinterpret_cast<const vec4_t*>(data + rot_offset);
    const vec4_t y =
        *reinterpret_cast<const vec4_t*>(data + embed_dim + rot_offset);
    const vec4_t cos_v = *reinterpret_cast<const vec4_t*>(sec_ptr + rot_offset);
    const vec4_t sin_v =
        *reinterpret_cast<const vec4_t*>(sec_ptr + embed_dim + rot_offset);

    vec4_t rx;
    vec4_t ry;
    using acc_t = rotary_acc_t<scalar_t>;
#pragma unroll
    for (int j = 0; j < VEC_SIZE; ++j) {
      const acc_t xv = static_cast<acc_t>(x[j]);
      const acc_t yv = static_cast<acc_t>(y[j]);
      const acc_t cv = static_cast<acc_t>(cos_v[j]);
      const acc_t sv = static_cast<acc_t>(sin_v[j]);
      rx[j] = static_cast<scalar_t>(xv * cv - yv * sv);
      ry[j] = static_cast<scalar_t>(yv * cv + xv * sv);
    }
    *reinterpret_cast<vec4_t*>(data + rot_offset) = rx;
    *reinterpret_cast<vec4_t*>(data + embed_dim + rot_offset) = ry;
  }

  inline void rotate_neox_interleaved_vec4(
      scalar_t* data,
      int v,
      int embed_dim,
      const scalar_t* src0,
      const scalar_t* src1,
      const scalar_t* src2,
      const scalar_t* src3) const {
    using vec4_t = vllm::xpu::aligned_vec<scalar_t, VEC_SIZE>;
    const int rot_offset = v * VEC_SIZE;
    // Since 4 % 3 == 1, compute v % 3 once and derive all 4 axes cheaply.
    const int axis0 = v % 3;
    const int axis1 = (axis0 == 2) ? 0 : (axis0 + 1);
    const int axis2 = (axis0 == 0) ? 2 : (axis0 - 1);
    const int axis3 = axis0;

    const scalar_t* p0 = select_src(
        find_section_axis(rot_offset, axis0), src0, src1, src2, src3);
    const scalar_t* p1 = select_src(
        find_section_axis(rot_offset + 1, axis1), src0, src1, src2, src3);
    const scalar_t* p2 = select_src(
        find_section_axis(rot_offset + 2, axis2), src0, src1, src2, src3);
    const scalar_t* p3 = select_src(
        find_section_axis(rot_offset + 3, axis3), src0, src1, src2, src3);

    const vec4_t x = *reinterpret_cast<const vec4_t*>(data + rot_offset);
    const vec4_t y =
        *reinterpret_cast<const vec4_t*>(data + embed_dim + rot_offset);

    const scalar_t cos_arr[4] = {
        p0[rot_offset],
        p1[rot_offset + 1],
        p2[rot_offset + 2],
        p3[rot_offset + 3]};
    const scalar_t sin_arr[4] = {
        p0[embed_dim + rot_offset],
        p1[embed_dim + rot_offset + 1],
        p2[embed_dim + rot_offset + 2],
        p3[embed_dim + rot_offset + 3]};

    vec4_t rx;
    vec4_t ry;
#pragma unroll
    for (int j = 0; j < VEC_SIZE; ++j) {
      const float xv = static_cast<float>(x[j]);
      const float yv = static_cast<float>(y[j]);
      const float cv = static_cast<float>(cos_arr[j]);
      const float sv = static_cast<float>(sin_arr[j]);
      rx[j] = static_cast<scalar_t>(xv * cv - yv * sv);
      ry[j] = static_cast<scalar_t>(yv * cv + xv * sv);
    }
    *reinterpret_cast<vec4_t*>(data + rot_offset) = rx;
    *reinterpret_cast<vec4_t*>(data + embed_dim + rot_offset) = ry;
  }

  inline void rotate_gptj_vec4_same_sec(
      scalar_t* data,
      int rot_offset,
      int embed_dim,
      const scalar_t* sec_ptr) const {
    using vec4_t = vllm::xpu::aligned_vec<scalar_t, 4>;
    using vec2_t = vllm::xpu::aligned_vec<scalar_t, 2>;
    const vec4_t values =
        *reinterpret_cast<const vec4_t*>(data + rot_offset * 2);
    const vec2_t cs = *reinterpret_cast<const vec2_t*>(sec_ptr + rot_offset);
    const vec2_t ss =
        *reinterpret_cast<const vec2_t*>(sec_ptr + embed_dim + rot_offset);

    vec4_t rotated;
    using acc_t = rotary_acc_t<scalar_t>;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const acc_t x = static_cast<acc_t>(values[2 * i]);
      const acc_t y = static_cast<acc_t>(values[2 * i + 1]);
      const acc_t c = static_cast<acc_t>(cs[i]);
      const acc_t s = static_cast<acc_t>(ss[i]);
      rotated[2 * i] = static_cast<scalar_t>(x * c - y * s);
      rotated[2 * i + 1] = static_cast<scalar_t>(y * c + x * s);
    }
    *reinterpret_cast<vec4_t*>(data + rot_offset * 2) = rotated;
  }

  inline void rotate_gptj_interleaved_vec4(
      scalar_t* data,
      int rot_offset,
      int embed_dim,
      const scalar_t* src0,
      const scalar_t* src1,
      const scalar_t* src2,
      const scalar_t* src3) const {
    using vec4_t = vllm::xpu::aligned_vec<scalar_t, 4>;
    const int axis0 = rot_offset % 3;
    const int axis1 = (axis0 == 2) ? 0 : (axis0 + 1);
    const scalar_t* p0 = select_src(
        find_section_axis(rot_offset, axis0), src0, src1, src2, src3);
    const scalar_t* p1 = select_src(
        find_section_axis(rot_offset + 1, axis1), src0, src1, src2, src3);

    const scalar_t c0 = p0[rot_offset];
    const scalar_t s0 = p0[embed_dim + rot_offset];
    const scalar_t c1 = p1[rot_offset + 1];
    const scalar_t s1 = p1[embed_dim + rot_offset + 1];
    const vec4_t values =
        *reinterpret_cast<const vec4_t*>(data + rot_offset * 2);

    vec4_t rotated;
    using acc_t = rotary_acc_t<scalar_t>;
    const acc_t c0_acc = static_cast<acc_t>(c0);
    const acc_t s0_acc = static_cast<acc_t>(s0);
    const acc_t c1_acc = static_cast<acc_t>(c1);
    const acc_t s1_acc = static_cast<acc_t>(s1);
    const acc_t x0 = static_cast<acc_t>(values[0]);
    const acc_t y0 = static_cast<acc_t>(values[1]);
    const acc_t x1 = static_cast<acc_t>(values[2]);
    const acc_t y1 = static_cast<acc_t>(values[3]);
    rotated[0] = static_cast<scalar_t>(x0 * c0_acc - y0 * s0_acc);
    rotated[1] = static_cast<scalar_t>(y0 * c0_acc + x0 * s0_acc);
    rotated[2] = static_cast<scalar_t>(x1 * c1_acc - y1 * s1_acc);
    rotated[3] = static_cast<scalar_t>(y1 * c1_acc + x1 * s1_acc);
    *reinterpret_cast<vec4_t*>(data + rot_offset * 2) = rotated;
  }

  inline void apply_vec_step(
      scalar_t* data,
      int v,
      int embed_dim,
      const scalar_t* src0,
      const scalar_t* src1,
      const scalar_t* src2,
      const scalar_t* src3) const {
    if constexpr (IS_NEOX) {
      if constexpr (IS_MROPE_INTERLEAVED) {
        rotate_neox_interleaved_vec4(
            data, v, embed_dim, src0, src1, src2, src3);
      } else {
        const int rot_offset = v * VEC_SIZE;
        const int s = find_section_std(rot_offset);
        if (find_section_std(rot_offset + VEC_SIZE - 1) != s) {
          for (int j = 0; j < VEC_SIZE; ++j) {
            const int sj = find_section_std(rot_offset + j);
            const scalar_t* pj = select_src(sj, src0, src1, src2, src3);
            apply_token_rotary_embedding<scalar_t, true>(
                data, data, pj, pj + embed_dim, rot_offset + j, embed_dim);
          }
        } else {
          const scalar_t* p = select_src(s, src0, src1, src2, src3);
          rotate_neox_vec4_same_sec(data, rot_offset, embed_dim, p);
        }
      }
    } else {
      const int rot_offset = v * GPTJ_PAIRS_PER_VEC;
      if constexpr (IS_MROPE_INTERLEAVED) {
        rotate_gptj_interleaved_vec4(
            data, rot_offset, embed_dim, src0, src1, src2, src3);
      } else {
        const int s = find_section_std(rot_offset);
        const int s2 = find_section_std(rot_offset + 1);
        if (s2 != s) {
          const scalar_t* p1 = select_src(s, src0, src1, src2, src3);
          const scalar_t* p2 = select_src(s2, src0, src1, src2, src3);
          apply_token_rotary_embedding<scalar_t, false>(
              data, data, p1, p1 + embed_dim, rot_offset, embed_dim);
          apply_token_rotary_embedding<scalar_t, false>(
              data, data, p2, p2 + embed_dim, rot_offset + 1, embed_dim);
        } else {
          const scalar_t* p = select_src(s, src0, src1, src2, src3);
          rotate_gptj_vec4_same_sec(data, rot_offset, embed_dim, p);
        }
      }
    }
  }

  // ── Rotate one head (used by 2D grid mode) ──
  inline void rotate_single_head(
      scalar_t* data,
      int embed_dim,
      int local_id,
      int local_range,
      const scalar_t* src0,
      const scalar_t* src1,
      const scalar_t* src2,
      const scalar_t* src3) const {
    if (!can_vec) {
      for (int r = local_id; r < embed_dim; r += local_range) {
        const int s = find_section_scalar(r);
        const scalar_t* p = select_src(s, src0, src1, src2, src3);
        apply_token_rotary_embedding<scalar_t, IS_NEOX>(
            data, data, p, p + embed_dim, r, embed_dim);
      }
      return;
    }

    constexpr int STEP_PAIRS = IS_NEOX ? VEC_SIZE : GPTJ_PAIRS_PER_VEC;
    const int vph = embed_dim / STEP_PAIRS;
    for (int v = local_id; v < vph; v += local_range) {
      apply_vec_step(data, v, embed_dim, src0, src1, src2, src3);
    }
  }

  // ── Rotate all Q+K heads for one token (used by 1D grid mode) ──
  inline void rotate_all_heads(
      int embed_dim,
      int local_id,
      int local_range,
      int token_idx,
      const scalar_t* src0,
      const scalar_t* src1,
      const scalar_t* src2,
      const scalar_t* src3) const {
    const uint32_t vph = vph_divmod.d;
    const int total_head_groups =
        num_heads + (key != nullptr ? num_kv_heads : 0);
    const uint32_t total_items = static_cast<uint32_t>(total_head_groups) * vph;
    scalar_t* tok_q = query + static_cast<int64_t>(token_idx) * query_stride;
    scalar_t* tok_k = (key != nullptr)
                          ? (key + static_cast<int64_t>(token_idx) * key_stride)
                          : nullptr;

    if (!can_vec) {
      for (uint32_t i = static_cast<uint32_t>(local_id); i < total_items;
           i += static_cast<uint32_t>(local_range)) {
        uint32_t head_group = 0u;
        uint32_t r = 0u;
        vph_divmod.divmod(i, head_group, r);
        const bool is_q = (static_cast<int>(head_group) < num_heads);
        const int head_idx = is_q ? static_cast<int>(head_group)
                                  : (static_cast<int>(head_group) - num_heads);
        scalar_t* head_ptr = (is_q ? tok_q : tok_k) +
                             static_cast<int64_t>(head_idx) * head_stride;
        const int s = find_section_scalar(static_cast<int>(r));
        const scalar_t* p = select_src(s, src0, src1, src2, src3);
        apply_token_rotary_embedding<scalar_t, IS_NEOX>(
            head_ptr,
            head_ptr,
            p,
            p + embed_dim,
            static_cast<int>(r),
            embed_dim);
      }
      return;
    }

    for (uint32_t i = static_cast<uint32_t>(local_id); i < total_items;
         i += static_cast<uint32_t>(local_range)) {
      uint32_t head_group = 0u;
      uint32_t v = 0u;
      vph_divmod.divmod(i, head_group, v);
      const bool is_q = (static_cast<int>(head_group) < num_heads);
      const int head_idx = is_q ? static_cast<int>(head_group)
                                : (static_cast<int>(head_group) - num_heads);
      scalar_t* head_ptr =
          (is_q ? tok_q : tok_k) + static_cast<int64_t>(head_idx) * head_stride;
      apply_vec_step(
          head_ptr, static_cast<int>(v), embed_dim, src0, src1, src2, src3);
    }
  }

  const int64_t* __restrict__ positions;
  scalar_t* __restrict__ query;
  scalar_t* __restrict__ key;
  const scalar_t* __restrict__ cos_sin_cache;
  const int sec_p0;
  const int sec_p1;
  const int sec_p2;
  const int num_mrope_sections;
  const int64_t positions_row_stride;
  const int64_t positions_column_stride;
  const int rot_dim;
  const int64_t query_stride;
  const int64_t key_stride;
  const int64_t head_stride;
  const int num_heads;
  const int num_kv_heads;
  const FastDivMod vph_divmod;
  const bool can_vec;
};

}  // namespace vllm

// ── Multi-Modal Rotary Embedding (M-RoPE) ──────────────────────────────────
// Used by models such as Qwen2-VL / Qwen3-VL that need per-section position
// encoding (temporal / height / width).
//
// positions      : [num_mrope_sections, num_tokens]  int64, on device
// query          : [num_tokens, num_heads * head_size]  or
//                  [num_tokens, num_heads, head_size]
// key            : same shapes as query but kv_heads, or nullopt
// cos_sin_cache  : [max_position, rot_dim]
// mrope_section  : host int list [num_mrope_sections], values in embed_dim
//                  units summing to rot_dim / 2
// mrope_interleaved: select T/H/W sections cyclically, matching Triton M-RoPE

namespace {

// Align `v` up to the next multiple of `alignment`.
inline int64_t align_up(int64_t v, int64_t alignment) {
  return ((v + alignment - 1) / alignment) * alignment;
}

template <
    typename sycl_t,
    bool IS_NEOX,
    bool IS_MROPE_INTERLEAVED,
    typename... Args>
inline void launch_mrope_grid(
    sycl::queue& queue,
    bool use_2d_grid,
    sycl::range<3> grid,
    sycl::range<3> block,
    Args&&... args) {
  if (use_2d_grid) {
    vllm::xpu::sycl_kernel_submit(
        queue,
        grid * block,
        block,
        vllm::multimodal_rotary_embedding_kernel<
            sycl_t,
            IS_NEOX,
            IS_MROPE_INTERLEAVED,
            true>(std::forward<Args>(args)...));
  } else {
    vllm::xpu::sycl_kernel_submit(
        queue,
        grid * block,
        block,
        vllm::multimodal_rotary_embedding_kernel<
            sycl_t,
            IS_NEOX,
            IS_MROPE_INTERLEAVED,
            false>(std::forward<Args>(args)...));
  }
}

}  // namespace

template <typename scalar_t>
void call_multimodal_rotary_embedding_kernel(
    torch::Tensor& positions,
    torch::Tensor& query,
    std::optional<torch::Tensor> key,
    int64_t head_size,
    torch::Tensor& cos_sin_cache,
    bool is_neox,
    bool mrope_interleaved,
    const std::vector<int64_t>& mrope_section) {
  using sycl_t = typename vllm::xpu::SyclTypeTrait<scalar_t>::Type;

  TORCH_CHECK(
      positions.dim() == 2,
      "positions must have shape [num_mrope_sections, num_tokens]");
  const int num_mrope_sections = positions.size(0);
  const int64_t num_tokens = positions.size(1);

  if (num_tokens == 0) return;

  TORCH_CHECK(
      static_cast<int>(mrope_section.size()) == num_mrope_sections,
      "mrope_section length must equal positions.size(0)");
  TORCH_CHECK(
      num_mrope_sections <= vllm::MROPE_MAX_SECTIONS,
      "num_mrope_sections exceeds MROPE_MAX_SECTIONS=",
      vllm::MROPE_MAX_SECTIONS);
  TORCH_CHECK(
      !mrope_interleaved || num_mrope_sections == 3,
      "interleaved M-RoPE requires exactly three T/H/W sections");

  const int query_hidden_size = query.numel() / num_tokens;
  const int key_hidden_size = key.has_value() ? key->numel() / num_tokens : 0;
  TORCH_CHECK(query_hidden_size % head_size == 0);
  TORCH_CHECK(key_hidden_size % head_size == 0);

  const int num_heads = query_hidden_size / head_size;
  const int num_kv_heads =
      key.has_value() ? key_hidden_size / head_size : num_heads;
  TORCH_CHECK(num_heads % num_kv_heads == 0);

  const int rot_dim = cos_sin_cache.size(1);
  TORCH_CHECK(rot_dim % 2 == 0, "rot_dim must be even, got ", rot_dim);
  TORCH_CHECK(rot_dim > 0, "rot_dim must be positive");

  // Strides.
  const int64_t query_stride = query.stride(0);
  const int64_t key_stride = key.has_value() ? key->stride(0) : 0;
  const int64_t head_stride = (query.dim() == 3) ? query.stride(-2) : head_size;

  const int64_t positions_row_stride = positions.stride(0);
  const int64_t positions_column_stride = positions.stride(1);

  // Verify sections sum to embed_dim (= rot_dim / 2).
  int mrope_section_arr[vllm::MROPE_MAX_SECTIONS] = {};
  int section_sum = 0;
  for (int s = 0; s < num_mrope_sections; ++s) {
    mrope_section_arr[s] = static_cast<int>(mrope_section[s]);
    section_sum += mrope_section_arr[s];
  }
  const int embed_dim = rot_dim / 2;
  TORCH_CHECK(
      section_sum == embed_dim,
      "mrope_section values must sum to rot_dim / 2 (embed_dim=",
      embed_dim,
      "), but got ",
      section_sum);

  // Scalarized section boundaries / interleaved limits.
  int sec_p0 = INT_MAX;
  int sec_p1 = INT_MAX;
  int sec_p2 = INT_MAX;
  if (mrope_interleaved) {
    sec_p0 = 3 * mrope_section_arr[1];
    sec_p1 = 3 * mrope_section_arr[2];
    sec_p2 = 0;
  } else {
    int cumsum = 0;
    if (num_mrope_sections > 1) {
      cumsum += mrope_section_arr[0];
      sec_p0 = cumsum;
    }
    if (num_mrope_sections > 2) {
      cumsum += mrope_section_arr[1];
      sec_p1 = cumsum;
    }
    if (num_mrope_sections > 3) {
      cumsum += mrope_section_arr[2];
      sec_p2 = cumsum;
    }
  }

  auto positions_ptr = positions.data_ptr<int64_t>();
  auto query_ptr = query.data_ptr<scalar_t>();
  auto key_ptr = key.has_value() ? key->data_ptr<scalar_t>() : nullptr;
  auto cos_sin_cache_ptr = cos_sin_cache.data_ptr<scalar_t>();

  // Alignment guard for aligned_vec<scalar_t, 4> / <scalar_t, 2>.
  constexpr size_t vec4_bytes = 4 * sizeof(scalar_t);
  bool can_vec = (reinterpret_cast<uintptr_t>(query_ptr) % vec4_bytes == 0) &&
                 (query_stride % 4 == 0) && (head_stride % 4 == 0) &&
                 (!key.has_value() ||
                  ((reinterpret_cast<uintptr_t>(key_ptr) % vec4_bytes == 0) &&
                   (key_stride % 4 == 0)));
  if (is_neox) {
    can_vec =
        can_vec &&
        (reinterpret_cast<uintptr_t>(cos_sin_cache_ptr) % vec4_bytes == 0) &&
        (embed_dim % 4 == 0);
  } else {
    constexpr size_t vec2_bytes = 2 * sizeof(scalar_t);
    can_vec =
        can_vec &&
        (reinterpret_cast<uintptr_t>(cos_sin_cache_ptr) % vec2_bytes == 0) &&
        (embed_dim % 2 == 0);
  }

  // ── Grid and block configuration ──
  // NeoX vec4 processes 4 rot_offsets/call; GPT-J vec4 processes 2.
  const int effective_vec_size = is_neox ? 4 : 2;
  const int work_items_per_head =
      can_vec ? (embed_dim / effective_vec_size) : embed_dim;
  const auto vph_divmod =
      vllm::FastDivMod::create(static_cast<uint32_t>(work_items_per_head));
  const int total_head_groups =
      num_heads + (key.has_value() ? num_kv_heads : 0);

  // For small num_tokens use 2D grid: one WG per (token, head) with SIMD16.
  // For larger num_tokens use 1D grid: one WG per token with SIMD32 and
  // capped WG size (128) for balanced EU occupancy.
  constexpr int64_t SMALL_TOKEN_THRESHOLD = 128;
  constexpr int64_t SG_2D = 16;
  constexpr int64_t SG_1D = 32;
  constexpr int64_t MAX_1D_WG_SIZE = 128;
  const bool use_2d_grid = (num_tokens <= SMALL_TOKEN_THRESHOLD);
  sycl::range<3> grid(1, 1, 1);
  sycl::range<3> block(1, 1, 1);

  if (use_2d_grid) {
    grid = sycl::range<3>(1, total_head_groups, num_tokens);
    block = sycl::range<3>(
        1,
        1,
        std::min<int64_t>(
            align_up(std::max<int64_t>(work_items_per_head, SG_2D), SG_2D),
            512));
  } else {
    grid = sycl::range<3>(1, 1, num_tokens);
    const int64_t total_vecs =
        static_cast<int64_t>(total_head_groups) * work_items_per_head;
    block = sycl::range<3>(
        1,
        1,
        std::min<int64_t>(
            align_up(std::max<int64_t>(total_vecs, SG_1D), SG_1D),
            MAX_1D_WG_SIZE));
  }

  // ── Launch kernel ──
  at::DeviceGuard device_guard(query.device());
  auto& queue = vllm::xpu::vllmGetQueue();
  if (is_neox) {
    if (mrope_interleaved) {
      launch_mrope_grid<sycl_t, true, true>(
          queue,
          use_2d_grid,
          grid,
          block,
          positions_ptr,
          (sycl_t*)query_ptr,
          (sycl_t*)key_ptr,
          (sycl_t*)cos_sin_cache_ptr,
          sec_p0,
          sec_p1,
          sec_p2,
          num_mrope_sections,
          positions_row_stride,
          positions_column_stride,
          rot_dim,
          query_stride,
          key_stride,
          head_stride,
          num_heads,
          num_kv_heads,
          vph_divmod,
          can_vec);
    } else {
      launch_mrope_grid<sycl_t, true, false>(
          queue,
          use_2d_grid,
          grid,
          block,
          positions_ptr,
          (sycl_t*)query_ptr,
          (sycl_t*)key_ptr,
          (sycl_t*)cos_sin_cache_ptr,
          sec_p0,
          sec_p1,
          sec_p2,
          num_mrope_sections,
          positions_row_stride,
          positions_column_stride,
          rot_dim,
          query_stride,
          key_stride,
          head_stride,
          num_heads,
          num_kv_heads,
          vph_divmod,
          can_vec);
    }
  } else {
    if (mrope_interleaved) {
      launch_mrope_grid<sycl_t, false, true>(
          queue,
          use_2d_grid,
          grid,
          block,
          positions_ptr,
          (sycl_t*)query_ptr,
          (sycl_t*)key_ptr,
          (sycl_t*)cos_sin_cache_ptr,
          sec_p0,
          sec_p1,
          sec_p2,
          num_mrope_sections,
          positions_row_stride,
          positions_column_stride,
          rot_dim,
          query_stride,
          key_stride,
          head_stride,
          num_heads,
          num_kv_heads,
          vph_divmod,
          can_vec);
    } else {
      launch_mrope_grid<sycl_t, false, false>(
          queue,
          use_2d_grid,
          grid,
          block,
          positions_ptr,
          (sycl_t*)query_ptr,
          (sycl_t*)key_ptr,
          (sycl_t*)cos_sin_cache_ptr,
          sec_p0,
          sec_p1,
          sec_p2,
          num_mrope_sections,
          positions_row_stride,
          positions_column_stride,
          rot_dim,
          query_stride,
          key_stride,
          head_stride,
          num_heads,
          num_kv_heads,
          vph_divmod,
          can_vec);
    }
  }
}

void multimodal_rotary_embedding(
    torch::Tensor& positions,
    torch::Tensor& query,
    std::optional<torch::Tensor> key,
    int64_t head_size,
    torch::Tensor& cos_sin_cache,
    bool is_neox,
    std::vector<int64_t> mrope_section,
    bool mrope_interleaved) {
  VLLM_DISPATCH_FLOATING_TYPES(
      query.scalar_type(), "multimodal_rotary_embedding", [&] {
        call_multimodal_rotary_embedding_kernel<scalar_t>(
            positions,
            query,
            key,
            head_size,
            cos_sin_cache,
            is_neox,
            mrope_interleaved,
            mrope_section);
      });
}
