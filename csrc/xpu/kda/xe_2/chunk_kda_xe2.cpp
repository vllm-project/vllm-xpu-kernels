#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "chunk_kda_launcher_xe2.hpp"
#include "chunk_kda_xe2.h"

namespace {

// Upper bound on the chunk-aligned "virtual" token space: every sequence
// contributes at most ceil(len / chunk) chunks, so padding one extra chunk per
// sequence is always enough.
int64_t virtual_seqlen(int64_t batch_size, int64_t num_actual_tokens) {
  const int64_t cs = kda_xe2::chunk_size;
  const int64_t chunks = (num_actual_tokens + cs - 1) / cs + batch_size;
  return chunks * cs;
}

// `fwd_o` may run several work-groups per (sequence, head), one per value
// slice, and each of them needs its own scratch plane for the intra-chunk
// attention tile.
int64_t o2_planes(int64_t batch_size, int64_t num_heads, int64_t head_dim) {
  return kda_xe2::chunk_kda_fwd_o_dv_groups(
      static_cast<int>(batch_size),
      static_cast<int>(num_heads),
      static_cast<int>(head_dim));
}

}  // namespace

bool chunk_kda_xe2_supported(int64_t head_dim) {
  // The DPAS tiles are chunk_size x chunk_size, so the head dimension must be
  // a whole number of tiles.
  return head_dim >= kda_xe2::chunk_size && head_dim % kda_xe2::chunk_size == 0;
}

bool chunk_kda_xe2_decay_range_reachable(float lower_bound) {
  if (!kda_gate::use_lower_bound(lower_bound)) {
    // Softplus has no lower bound: valid logits or A_log can saturate a chunk.
    return true;
  }
  // `prepare` resets the cumulative log-decay at every chunk boundary and the
  // sigmoid gate contributes more than `lower_bound` per token, so the cumsum
  // is bounded below by `chunk_size * lower_bound`. Kimi-K3's `-5.0` crosses
  // the floor and still needs the guard; a shallower bound never can.
  return static_cast<float>(kda_xe2::chunk_size) * lower_bound <
         kda_xe2::g_floor;
}

int64_t chunk_kda_xe2_workspace_bytes(
    int64_t batch_size,
    int64_t num_actual_tokens,
    int64_t num_heads,
    int64_t head_dim,
    int64_t element_size) {
  const int64_t vt = virtual_seqlen(batch_size, num_actual_tokens);
  // Ka, Kb, Kd, Qt, W, U are [heads, vt, dim]; Vp is [heads, batch * chunk,
  // dim]; A is [o2_planes, heads, vt, chunk]; Tl is [heads, vt / chunk, dim] in
  // fp32.
  const int64_t wide = (6 * vt + batch_size * kda_xe2::chunk_size) * num_heads *
                       head_dim * element_size;
  const int64_t a_bytes = o2_planes(batch_size, num_heads, head_dim) *
                          num_heads * vt * kda_xe2::chunk_size * element_size;
  const int64_t tl_bytes =
      num_heads * (vt / kda_xe2::chunk_size) * head_dim * 4;
  return wide + a_bytes + tl_bytes;
}

void chunk_kda_xe2(
    sycl::queue& queue,
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_gate,
    const kda::RawBeta& raw_beta,
    const torch::Tensor& a_log,
    const float* dt_bias,
    const float lower_bound,
    const float scale,
    const bool use_qk_l2norm,
    const torch::Tensor& cu_seqlens,
    torch::Tensor& state,
    const bool has_initial_state,
    const kda::PrefillCheckpoints& checkpoints,
    int* fallback_flags) {
  const int64_t num_tokens = q.size(1);
  const int64_t num_heads = q.size(2);
  const int64_t head_dim = q.size(3);
  const int64_t batch_size = cu_seqlens.size(0) - 1;
  TORCH_CHECK(
      chunk_kda_xe2_supported(head_dim),
      "chunk_kda_xe2 requires head_dim to be a positive multiple of ",
      kda_xe2::chunk_size,
      ", got ",
      head_dim);
  TORCH_CHECK(
      q.scalar_type() == at::kBFloat16,
      "chunk_kda_xe2 activations must be bfloat16, got ",
      q.scalar_type());
  TORCH_CHECK(
      state.scalar_type() == at::kFloat, "chunk_kda_xe2 state must be fp32");

  const int64_t vt = virtual_seqlen(batch_size, num_tokens);
  const auto device = q.device();
  const auto opts =
      torch::dtype(q.scalar_type()).device(device).requires_grad(false);

  // One allocation for the six [heads, vt, dim] operands and the tail-chunk
  // `Vp` keeps the number of caching-allocator round trips down.
  const int64_t plane = num_heads * vt * head_dim;
  torch::Tensor wide = torch::empty(
      {6 * plane + num_heads * batch_size * kda_xe2::chunk_size * head_dim},
      opts);
  torch::Tensor A = torch::empty(
      {o2_planes(batch_size, num_heads, head_dim),
       num_heads,
       vt,
       kda_xe2::chunk_size},
      opts);
  torch::Tensor Tl = torch::empty(
      {num_heads, vt / kda_xe2::chunk_size, head_dim},
      torch::dtype(torch::kFloat32).device(device).requires_grad(false));

  using T = cutlass::bfloat16_t;
  auto* base = reinterpret_cast<T*>(wide.data_ptr());
  kda_xe2::chunk_kda_launcher<T, float>(
      queue,
      reinterpret_cast<T*>(out.data_ptr()),
      reinterpret_cast<const T*>(q.data_ptr()),
      reinterpret_cast<const T*>(k.data_ptr()),
      reinterpret_cast<const T*>(v.data_ptr()),
      reinterpret_cast<const T*>(raw_gate.data_ptr()),
      raw_beta,
      reinterpret_cast<const float*>(a_log.data_ptr()),
      dt_bias,
      lower_bound,
      scale,
      use_qk_l2norm,
      fallback_flags,
      base,              // Ka
      base + plane,      // Kb
      base + 2 * plane,  // Kd
      base + 3 * plane,  // Qt
      base + 6 * plane,  // Vp
      reinterpret_cast<T*>(A.data_ptr()),
      base + 4 * plane,  // W
      base + 5 * plane,  // U
      reinterpret_cast<float*>(Tl.data_ptr()),
      reinterpret_cast<float*>(state.data_ptr()),
      reinterpret_cast<const int*>(cu_seqlens.data_ptr()),
      has_initial_state,
      checkpoints,
      static_cast<int>(batch_size),
      static_cast<int>(vt),
      static_cast<int>(num_heads),
      static_cast<int>(head_dim),
      static_cast<int>(device.index()));
}
