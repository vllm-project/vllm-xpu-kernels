#pragma once

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <type_traits>

#include "kda_recurrent.hpp"
#include "kda_validation.hpp"

// Host-side launch of the token-serial kernel (kda_recurrent.hpp), shared by
// `kda_recurrent` and the serial path of `kda_prefill`.

namespace kda::host {

// The activations and gate parameters common to both ops, already validated.
struct Activations {
  const torch::Tensor& q;
  const torch::Tensor& k;
  const torch::Tensor& v;
  const torch::Tensor& raw_g;
  const torch::Tensor& raw_beta;
  const torch::Tensor& a_log;
  const std::optional<torch::Tensor>& dt_bias;
  float lower_bound;
  double scale;
  bool use_qk_l2norm;
  Shape shape;
};

inline kda::RawBeta make_raw_beta(const torch::Tensor& raw_beta) {
  return {
      raw_beta.data_ptr(),
      raw_beta.stride(1),
      dtype_code(raw_beta.scalar_type(), "raw_beta")};
}

template <typename T>
bool aligned(const T* ptr, int64_t stride, int elems) {
  return reinterpret_cast<std::uintptr_t>(ptr) % (elems * sizeof(T)) == 0 &&
         stride % elems == 0;
}

template <typename T>
kda::RecurrentArgs<T> make_args(
    torch::Tensor& out, const Activations& a, const torch::Tensor& cu_seqlens) {
  kda::RecurrentArgs<T> args{};
  args.out = reinterpret_cast<T*>(out.data_ptr());
  args.out_stride = out.stride(1);
  args.q = reinterpret_cast<const T*>(a.q.data_ptr());
  args.q_stride = a.q.stride(1);
  args.k = reinterpret_cast<const T*>(a.k.data_ptr());
  args.k_stride = a.k.stride(1);
  args.v = reinterpret_cast<const T*>(a.v.data_ptr());
  args.v_stride = a.v.stride(1);
  args.raw_gate = reinterpret_cast<const T*>(a.raw_g.data_ptr());
  args.gate_stride = a.raw_g.stride(1);
  args.raw_beta = make_raw_beta(a.raw_beta);
  args.a_log = reinterpret_cast<const float*>(a.a_log.data_ptr());
  args.dt_bias = a.dt_bias.has_value()
                     ? reinterpret_cast<const float*>(a.dt_bias->data_ptr())
                     : nullptr;
  args.lower_bound = a.lower_bound;
  args.scale = static_cast<float>(a.scale);
  args.use_qk_l2norm = a.use_qk_l2norm;
  // Lanes move `head_dim / 32` keys and 4 values per message.
  const int elems = std::max<int>(
      a.shape.dim / kda::sub_group_size, kda::values_per_sub_group);
  args.vectorized_io = aligned(args.out, args.out_stride, elems) &&
                       aligned(args.q, args.q_stride, elems) &&
                       aligned(args.k, args.k_stride, elems) &&
                       aligned(args.v, args.v_stride, elems) &&
                       aligned(args.raw_gate, args.gate_stride, elems);
  args.cu_seqlens = reinterpret_cast<const int*>(cu_seqlens.data_ptr());
  args.num_seqs = static_cast<int>(cu_seqlens.size(0) - 1);
  args.num_heads = static_cast<int>(a.shape.heads);
  args.num_tokens = static_cast<int>(a.shape.tokens);
  return args;
}

template <typename T, typename StateT, int Mode>
void launch_recurrent(
    sycl::queue& queue,
    const kda::RecurrentArgs<T>& args,
    StateT* state,
    int64_t state_stride,
    int64_t head_dim) {
  const int key_bucket = static_cast<int>(head_dim / kda::sub_group_size);
  const bool state_vectorized = aligned(state, state_stride, key_bucket);
  switch (key_bucket) {
    case 1:
      kda::launch_recurrent_kda<T, StateT, 1, Mode>(
          queue, args, state, state_stride, state_vectorized);
      break;
    case 2:
      kda::launch_recurrent_kda<T, StateT, 2, Mode>(
          queue, args, state, state_stride, state_vectorized);
      break;
    case 4:
      kda::launch_recurrent_kda<T, StateT, 4, Mode>(
          queue, args, state, state_stride, state_vectorized);
      break;
    case 8:
      kda::launch_recurrent_kda<T, StateT, 8, Mode>(
          queue, args, state, state_stride, state_vectorized);
      break;
    default:
      TORCH_CHECK(false, "unsupported KDA head_dim ", head_dim);
  }
}

template <typename Fn>
void dispatch_activation(at::ScalarType dtype, Fn&& fn) {
  if (dtype == at::kBFloat16) {
    fn(sycl::ext::oneapi::bfloat16{});
  } else if (dtype == at::kHalf) {
    fn(sycl::half{});
  } else {
    fn(float{});
  }
}

// `kda_recurrent`: updates the state pool in place, addressed through 1D
// (decode) or 2D (spec decode) slot indices.
inline void run_recurrent(
    sycl::queue& queue,
    torch::Tensor& out,
    const Activations& a,
    torch::Tensor& state,
    const torch::Tensor& cu_seqlens,
    const torch::Tensor& ssm_state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    bool spec) {
  dispatch_activation(a.q.scalar_type(), [&](auto tag) {
    using T = decltype(tag);
    auto args = make_args<T>(out, a, cu_seqlens);
    args.state_indices =
        reinterpret_cast<const int*>(ssm_state_indices.data_ptr());
    args.state_indices_stride = ssm_state_indices.stride(0);
    args.state_indices_cols =
        spec ? static_cast<int>(ssm_state_indices.size(1)) : 1;
    args.num_state_slots = state.size(0);
    args.num_accepted_tokens =
        num_accepted_tokens.has_value()
            ? reinterpret_cast<const int*>(num_accepted_tokens->data_ptr())
            : nullptr;
    auto launch = [&](auto* state_ptr) {
      using StateT = std::remove_pointer_t<decltype(state_ptr)>;
      if (spec) {
        launch_recurrent<T, StateT, kda::state_mode_spec>(
            queue, args, state_ptr, state.stride(0), a.shape.dim);
      } else {
        launch_recurrent<T, StateT, kda::state_mode_pool>(
            queue, args, state_ptr, state.stride(0), a.shape.dim);
      }
    };
    if (state.scalar_type() == at::kFloat) {
      launch(reinterpret_cast<float*>(state.data_ptr()));
    } else if constexpr (!std::is_same_v<T, float>) {
      launch(reinterpret_cast<T*>(state.data_ptr()));
    }
  });
}

}  // namespace kda::host
