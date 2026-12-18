#pragma once

#include <torch/all.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <utility>

#include "kda_common.hpp"

// Host-side checks shared by `kda_prefill` and `kda_recurrent`: tensor
// layouts, dtypes and devices, and the read/write aliasing rules. Index
// tensor contents are never read on the host (see kda_interface.cpp).
//
// Aliasing: every written tensor (`out`, the state pool, `final_state`,
// `checkpoint_state`) must be disjoint from every other tensor of the call,
// with two exceptions that mirror the Triton functions: `out` may be `v`
// itself, and `final_state` may be `initial_state` itself.

namespace kda::host {

struct Shape {
  int64_t tokens;
  int64_t heads;
  int64_t dim;
};

inline kda::Dtype dtype_code(at::ScalarType dtype, const char* name) {
  switch (dtype) {
    case at::kFloat:
      return kda::Dtype::f32;
    case at::kBFloat16:
      return kda::Dtype::bf16;
    case at::kHalf:
      return kda::Dtype::f16;
    default:
      TORCH_CHECK(false, name, " must be float16, bfloat16 or float32");
  }
}

inline void check_device(
    const torch::Tensor& t, const torch::Device& device, const char* name) {
  TORCH_CHECK(t.device() == device, name, " must be on ", device);
}

// `[1, tokens, heads, dim]` with dense heads and channels; the token stride is
// free so q/k/v can be views of one packed projection.
inline void check_activation(
    const torch::Tensor& t,
    const Shape& shape,
    at::ScalarType dtype,
    const torch::Device& device,
    const char* name) {
  TORCH_CHECK(
      t.dim() == 4 && t.size(0) == 1 && t.size(1) == shape.tokens &&
          t.size(2) == shape.heads && t.size(3) == shape.dim,
      name,
      " must have shape [1, tokens, heads, dim] = [1, ",
      shape.tokens,
      ", ",
      shape.heads,
      ", ",
      shape.dim,
      "], got ",
      t.sizes());
  TORCH_CHECK(
      t.stride(3) == 1 && t.stride(2) == shape.dim && t.stride(1) >= 0,
      name,
      " must be dense within each token");
  TORCH_CHECK(t.scalar_type() == dtype, name, " must have the dtype of q");
  check_device(t, device, name);
}

inline Shape check_activations(
    const torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_g,
    const torch::Tensor& raw_beta,
    const torch::Tensor& a_log,
    const std::optional<torch::Tensor>& dt_bias) {
  TORCH_CHECK(q.is_xpu(), "q must be on XPU");
  TORCH_CHECK(q.dim() == 4, "q must have shape [1, tokens, heads, dim]");
  const Shape shape{q.size(1), q.size(2), q.size(3)};
  const auto dtype = q.scalar_type();
  const auto device = q.device();
  TORCH_CHECK(
      dtype == at::kHalf || dtype == at::kBFloat16 || dtype == at::kFloat,
      "KDA activations must be float16, bfloat16 or float32");
  TORCH_CHECK(shape.heads > 0, "KDA needs at least one head");
  TORCH_CHECK(
      shape.dim == 32 || shape.dim == 64 || shape.dim == 128 ||
          shape.dim == 256,
      "KDA head_dim must be 32, 64, 128 or 256 (and equal for q/k/v)");
  check_activation(q, shape, dtype, device, "q");
  check_activation(k, shape, dtype, device, "k");
  check_activation(v, shape, dtype, device, "v");
  check_activation(raw_g, shape, dtype, device, "raw_g");
  check_activation(out, shape, dtype, device, "out");
  TORCH_CHECK(
      shape.tokens <= 1 || out.stride(1) >= shape.heads * shape.dim,
      "out rows must not overlap (token stride >= heads * dim)");
  TORCH_CHECK(
      raw_beta.dim() == 3 && raw_beta.size(0) == 1 &&
          raw_beta.size(1) == shape.tokens && raw_beta.size(2) == shape.heads,
      "raw_beta must have shape [1, tokens, heads]");
  TORCH_CHECK(
      raw_beta.stride(2) == 1 && raw_beta.stride(1) >= 0,
      "raw_beta must be dense along heads");
  dtype_code(raw_beta.scalar_type(), "raw_beta");
  check_device(raw_beta, device, "raw_beta");
  TORCH_CHECK(
      a_log.scalar_type() == at::kFloat && a_log.is_contiguous() &&
          a_log.numel() == shape.heads,
      "A_log must be contiguous float32 with one value per head");
  check_device(a_log, device, "A_log");
  if (dt_bias.has_value()) {
    TORCH_CHECK(
        dt_bias->scalar_type() == at::kFloat && dt_bias->is_contiguous() &&
            dt_bias->numel() == shape.heads * shape.dim,
        "dt_bias must be contiguous float32 with heads * dim values");
    check_device(*dt_bias, device, "dt_bias");
  }
  return shape;
}

inline void check_int32(
    const torch::Tensor& t, const torch::Device& device, const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32");
  check_device(t, device, name);
}

// Returns the number of sequences.
inline int64_t
check_cu_seqlens(const torch::Tensor& cu_seqlens, const torch::Device& device) {
  check_int32(cu_seqlens, device, "cu_seqlens");
  TORCH_CHECK(
      cu_seqlens.dim() == 1 && cu_seqlens.size(0) >= 1 &&
          cu_seqlens.is_contiguous(),
      "cu_seqlens must be a contiguous [num_seqs + 1] tensor");
  return cu_seqlens.size(0) - 1;
}

// `[*, heads, dim, dim]` with dense rows.
inline void check_state(
    const torch::Tensor& t,
    const Shape& shape,
    const torch::Device& device,
    const char* name) {
  TORCH_CHECK(
      t.dim() == 4 && t.size(1) == shape.heads && t.size(2) == shape.dim &&
          t.size(3) == shape.dim,
      name,
      " must have shape [*, heads, dim, dim]");
  TORCH_CHECK(
      t.stride(3) == 1 && t.stride(2) == shape.dim &&
          t.stride(1) == shape.dim * shape.dim,
      name,
      " must be dense within each row");
  dtype_code(t.scalar_type(), name);
  check_device(t, device, name);
}

// Rows of a state that is written must not overlap each other.
inline void check_writable_state(
    const torch::Tensor& t, const Shape& shape, const char* name) {
  TORCH_CHECK(
      t.size(0) <= 1 || t.stride(0) >= shape.heads * shape.dim * shape.dim,
      name,
      " rows must not overlap (row stride >= heads * dim * dim)");
}

// Half-open byte range that the elements of `t` may occupy, or with
// `skip_dim` those with index 0 along that dimension.
inline std::pair<std::uintptr_t, std::uintptr_t>
byte_span(const torch::Tensor& t, int64_t skip_dim = -1) {
  const auto sizes = t.sizes();
  const auto strides = t.strides();
  int64_t low = 0;
  int64_t high = 0;
  for (int64_t d = 0; d < static_cast<int64_t>(sizes.size()); ++d) {
    if (d == skip_dim) {
      continue;
    }
    const int64_t extent = (sizes[d] - 1) * strides[d];
    (extent < 0 ? low : high) += extent;
  }
  const auto base = reinterpret_cast<std::uintptr_t>(t.data_ptr());
  const int64_t element = t.element_size();
  return {base + low * element, base + (high + 1) * element};
}

inline bool overlaps(const torch::Tensor& a, const torch::Tensor& b) {
  if (a.numel() == 0 || b.numel() == 0) {
    return false;
  }
  const auto x = byte_span(a);
  const auto y = byte_span(b);
  return x.first < y.second && y.first < x.second;
}

// Like `overlaps`, but token-major `[1, T, ...]` tensors whose rows share one
// byte stride are compared row by row, so views interleaved in one buffer (q,
// k, v and raw_beta sliced out of a packed projection) are told apart.
inline bool rows_overlap(const torch::Tensor& a, const torch::Tensor& b) {
  if (!overlaps(a, b)) {
    return false;
  }
  if (a.dim() < 2 || b.dim() < 2 || a.size(0) != 1 || b.size(0) != 1 ||
      a.size(1) != b.size(1) || a.size(1) < 2) {
    return true;
  }
  const int64_t stride = a.stride(1) * a.element_size();
  if (stride <= 0 || stride != b.stride(1) * b.element_size()) {
    return true;
  }
  // Spans of the first rows, without materializing `select(1, 0)` views.
  const auto row_a = byte_span(a, 1);
  const auto row_b = byte_span(b, 1);
  const int64_t len_a = int64_t(row_a.second - row_a.first);
  const int64_t len_b = int64_t(row_b.second - row_b.first);
  if (len_a > stride || len_b > stride) {
    return true;
  }
  // Row t + m of b starts `shift + m * stride` bytes after row t of a; the
  // two overlap iff that lies in (-len_b, len_a), for |m| < T.
  const int64_t shift = int64_t(row_b.first) - int64_t(row_a.first);
  const int64_t last = a.size(1) - 1;
  auto floor_div = [](int64_t x, int64_t y) {
    return x / y - ((x % y != 0) && ((x < 0) != (y < 0)));
  };
  for (int64_t m = floor_div(-shift - len_b, stride);
       m <= floor_div(len_a - shift, stride);
       ++m) {
    const int64_t offset = shift + m * stride;
    if (m >= -last && m <= last && offset > -len_b && offset < len_a) {
      return true;
    }
  }
  return false;
}

inline bool same_view(const torch::Tensor& a, const torch::Tensor& b) {
  return a.data_ptr() == b.data_ptr() && a.scalar_type() == b.scalar_type() &&
         a.sizes() == b.sizes() && a.strides() == b.strides();
}

// A tensor that a written tensor is checked against; `t` is null for an absent
// optional argument.
struct Named {
  const torch::Tensor* t;
  const char* name;
};

inline const torch::Tensor* opt(const std::optional<torch::Tensor>& t) {
  return t.has_value() ? &*t : nullptr;
}

inline void check_disjoint(
    const torch::Tensor& written,
    const char* name,
    std::initializer_list<Named> others) {
  if (written.numel() == 0) {
    return;
  }
  const auto span = byte_span(written);
  for (const Named& other : others) {
    if (other.t == nullptr || other.t->numel() == 0) {
      continue;
    }
    const auto o = byte_span(*other.t);
    TORCH_CHECK(
        !(span.first < o.second && o.first < span.second),
        name,
        " must not overlap ",
        other.name);
  }
}

// `out` may alias `v` exactly (like the Triton prefill, which writes into `v`
// when no output is given: every element of `v` is read before the same token's
// output is written) but must not otherwise overlap the inputs.
inline void check_out_overlap(
    const torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_g,
    const torch::Tensor& raw_beta) {
  TORCH_CHECK(
      !rows_overlap(out, q) && !rows_overlap(out, k) &&
          !rows_overlap(out, raw_g) && !rows_overlap(out, raw_beta) &&
          (same_view(out, v) || !rows_overlap(out, v)),
      "out must not overlap q, k, raw_g or raw_beta, and may only alias v "
      "exactly");
}

inline void check_no_input_overlap(
    const torch::Tensor& t,
    const char* name,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_g,
    const torch::Tensor& raw_beta) {
  TORCH_CHECK(
      !overlaps(t, q) && !overlaps(t, k) && !overlaps(t, v) &&
          !overlaps(t, raw_g) && !overlaps(t, raw_beta),
      name,
      " must not overlap the activations");
}

// Gate mode, mirroring `linear_attn_config.gate_lower_bound`: unset selects
// the softplus gate, a negative value the bounded sigmoid gate.
inline float resolve_lower_bound(const std::optional<double>& lower_bound) {
  if (!lower_bound.has_value()) {
    return kda_gate::no_lower_bound;
  }
  const float lb = static_cast<float>(*lower_bound);
  TORCH_CHECK(
      std::isfinite(lb) && lb < 0.0f,
      "lower_bound must be a finite negative float32 value (or None for the "
      "softplus gate), got ",
      *lower_bound);
  return lb;
}

struct PrefillLayout {
  Shape shape;
  int64_t num_seqs;
};

inline PrefillLayout check_prefill(
    const torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_g,
    const torch::Tensor& raw_beta,
    const torch::Tensor& a_log,
    const std::optional<torch::Tensor>& dt_bias,
    const torch::Tensor& cu_seqlens,
    const std::optional<torch::Tensor>& initial_state,
    const std::optional<torch::Tensor>& final_state,
    const std::optional<torch::Tensor>& checkpoint_state,
    const std::optional<torch::Tensor>& checkpoint_offsets) {
  const Shape shape =
      check_activations(out, q, k, v, raw_g, raw_beta, a_log, dt_bias);
  const auto device = q.device();
  const int64_t num_seqs = check_cu_seqlens(cu_seqlens, device);
  for (const auto* t : {&initial_state, &final_state}) {
    if (t->has_value()) {
      const char* name = t == &initial_state ? "initial_state" : "final_state";
      check_state(**t, shape, device, name);
      TORCH_CHECK(
          (*t)->size(0) == num_seqs, name, " needs one row per sequence");
    }
  }
  check_out_overlap(out, q, k, v, raw_g, raw_beta);
  if (final_state.has_value()) {
    check_writable_state(*final_state, shape, "final_state");
    check_no_input_overlap(
        *final_state, "final_state", q, k, v, raw_g, raw_beta);
    TORCH_CHECK(
        !overlaps(*final_state, out), "final_state must not overlap out");
    TORCH_CHECK(
        !initial_state.has_value() || same_view(*final_state, *initial_state) ||
            !overlaps(*final_state, *initial_state),
        "final_state may only alias initial_state exactly");
  }
  TORCH_CHECK(
      checkpoint_state.has_value() == checkpoint_offsets.has_value(),
      "checkpoint_state and checkpoint_offsets must be given together");
  if (checkpoint_state.has_value()) {
    check_state(*checkpoint_state, shape, device, "checkpoint_state");
    check_writable_state(*checkpoint_state, shape, "checkpoint_state");
    check_no_input_overlap(
        *checkpoint_state, "checkpoint_state", q, k, v, raw_g, raw_beta);
    TORCH_CHECK(
        !overlaps(*checkpoint_state, out) &&
            !(final_state.has_value() &&
              overlaps(*checkpoint_state, *final_state)) &&
            !(initial_state.has_value() &&
              overlaps(*checkpoint_state, *initial_state)),
        "checkpoint_state must not overlap out, initial_state or final_state");
    TORCH_CHECK(
        checkpoint_state->size(0) >= num_seqs,
        "checkpoint_state needs one row per sequence");
    check_int32(*checkpoint_offsets, device, "checkpoint_offsets");
    TORCH_CHECK(
        checkpoint_offsets->dim() == 1 && checkpoint_offsets->is_contiguous() &&
            checkpoint_offsets->size(0) >= num_seqs,
        "checkpoint_offsets must be contiguous with one value per sequence");
  }
  check_disjoint(out, "out", {{opt(initial_state), "initial_state"}});
  const std::initializer_list<Named> params = {
      {&a_log, "A_log"},
      {opt(dt_bias), "dt_bias"},
      {&cu_seqlens, "cu_seqlens"},
      {opt(checkpoint_offsets), "checkpoint_offsets"}};
  check_disjoint(out, "out", params);
  if (final_state.has_value()) {
    check_disjoint(*final_state, "final_state", params);
  }
  if (checkpoint_state.has_value()) {
    check_disjoint(*checkpoint_state, "checkpoint_state", params);
  }
  return {shape, num_seqs};
}

struct RecurrentLayout {
  Shape shape;
  int64_t num_seqs;
  bool spec;
};

inline RecurrentLayout check_recurrent(
    const torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_g,
    const torch::Tensor& raw_beta,
    const torch::Tensor& a_log,
    const std::optional<torch::Tensor>& dt_bias,
    const torch::Tensor& state,
    const torch::Tensor& cu_seqlens,
    const torch::Tensor& ssm_state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens) {
  const Shape shape =
      check_activations(out, q, k, v, raw_g, raw_beta, a_log, dt_bias);
  const auto device = q.device();
  check_state(state, shape, device, "state");
  check_writable_state(state, shape, "state");
  TORCH_CHECK(
      state.scalar_type() == at::kFloat ||
          state.scalar_type() == q.scalar_type(),
      "state must be float32 or have the activation dtype");
  check_out_overlap(out, q, k, v, raw_g, raw_beta);
  check_no_input_overlap(state, "state", q, k, v, raw_g, raw_beta);
  TORCH_CHECK(!overlaps(out, state), "out must not overlap state");
  const int64_t num_seqs = check_cu_seqlens(cu_seqlens, device);
  check_int32(ssm_state_indices, device, "ssm_state_indices");
  const bool spec = ssm_state_indices.dim() == 2;
  TORCH_CHECK(
      ssm_state_indices.dim() == 1 || spec,
      "ssm_state_indices must be 1D [num_seqs] or 2D [num_seqs, num_spec + 1]");
  TORCH_CHECK(
      ssm_state_indices.size(0) >= num_seqs,
      "ssm_state_indices needs one row per sequence");
  TORCH_CHECK(
      !spec ||
          (ssm_state_indices.stride(1) == 1 && ssm_state_indices.size(1) > 0),
      "2D ssm_state_indices must be dense along its columns");
  if (num_accepted_tokens.has_value()) {
    TORCH_CHECK(spec, "num_accepted_tokens requires 2D ssm_state_indices");
    check_int32(*num_accepted_tokens, device, "num_accepted_tokens");
    TORCH_CHECK(
        num_accepted_tokens->dim() == 1 &&
            num_accepted_tokens->is_contiguous() &&
            num_accepted_tokens->size(0) >= num_seqs,
        "num_accepted_tokens must be contiguous with one value per sequence");
  }
  const std::initializer_list<Named> params = {
      {&a_log, "A_log"},
      {opt(dt_bias), "dt_bias"},
      {&cu_seqlens, "cu_seqlens"},
      {&ssm_state_indices, "ssm_state_indices"},
      {opt(num_accepted_tokens), "num_accepted_tokens"}};
  check_disjoint(out, "out", params);
  check_disjoint(state, "state", params);
  return {shape, num_seqs, spec};
}

}  // namespace kda::host
