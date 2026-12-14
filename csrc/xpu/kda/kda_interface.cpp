#include <sycl/sycl.hpp>
#include <torch/all.h>
#include <ATen/DeviceGuard.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "kda_recurrent.hpp"
#include "utils.h"

#ifdef VLLM_XPU_ENABLE_XE2
  #include "xe_2/chunk_kda_xe2.h"
#endif

// Kimi Delta Attention (KDA) ops for XPU, registered on `_xpu_C`.
//
// They mirror the Triton KDA functions vLLM's Kimi-Linear layer calls, so a
// same-signature Python wrapper can swap them in:
//
//   kda_prefill    `chunk_kda_with_fused_gate`: varlen prefill with dense
//                  per-sequence initial/final states and optional prefill
//                  checkpoints.
//   kda_recurrent  `fused_recurrent_kda` (and, through row-strided q/k/v
//                  views, `fused_recurrent_kda_packed_decode`): decode and
//                  spec decode in place on vLLM's state pool.
//
// Both take the raw gate and beta projections: the gate activation (softplus,
// or the bounded sigmoid when `lower_bound` is set, after adding `dt_bias`) and
// `sigmoid(raw_beta)` are applied in-kernel in fp32 (kda_gate.hpp).
//
// `kda_prefill` runs either the Xe2 chunked XMX pipeline (bf16, head_dim a
// multiple of 64, long enough sequences) or the token-serial kernel. The
// chunked pipeline cannot represent a per-chunk log-decay below its clamp; the
// affected sequences are flagged on the device and recomputed by the
// token-serial kernel, which is always enqueued behind it with the flags as a
// filter, so no call synchronizes with the host.
// `VLLM_XPU_KDA_PREFILL_BACKEND=auto|chunk|serial` overrides the choice for
// debugging and tests; forcing `chunk` where it cannot run is an error.
//
// Index tensors (`cu_seqlens`, `ssm_state_indices`, `num_accepted_tokens`,
// `checkpoint_offsets`) are int32, as vLLM builds them. Their contents are
// checked on the device, never on the host: sequence bounds are clamped to the
// activations (and, for the prefill, made non-decreasing), and slots outside
// the state pool or spec columns outside `ssm_state_indices` act as padding.
// Writable outputs must not overlap each other or the inputs, except that
// `out` may be `v` itself.

namespace {

enum class PrefillBackend { Auto, Serial, Chunk };

PrefillBackend prefill_backend() {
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
bool chunk_device_supported(at::DeviceIndex index) {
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

// The chunked kernels use 2D block messages and wide loads on these tensors,
// which need a 64-byte aligned, dense base; other layouts are copied.
torch::Tensor dense_aligned(const torch::Tensor& t) {
  if (t.is_contiguous() &&
      reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 64 == 0) {
    return t;
  }
  return t.clone(at::MemoryFormat::Contiguous);
}
#endif

kda::Dtype dtype_code(at::ScalarType dtype, const char* name) {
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

void check_device(
    const torch::Tensor& t, const torch::Device& device, const char* name) {
  TORCH_CHECK(t.device() == device, name, " must be on ", device);
}

struct Shape {
  int64_t tokens;
  int64_t heads;
  int64_t dim;
};

// `[1, tokens, heads, dim]` with dense heads and channels; the token stride is
// free so q/k/v can be views of one packed projection.
void check_activation(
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

Shape check_activations(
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

kda::RawBeta make_raw_beta(const torch::Tensor& raw_beta) {
  return {
      raw_beta.data_ptr(),
      raw_beta.stride(1),
      dtype_code(raw_beta.scalar_type(), "raw_beta")};
}

void check_int32(
    const torch::Tensor& t, const torch::Device& device, const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32");
  check_device(t, device, name);
}

// `[*, heads, dim, dim]` with dense rows.
void check_state(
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
void check_writable_state(
    const torch::Tensor& t, const Shape& shape, const char* name) {
  TORCH_CHECK(
      t.size(0) <= 1 || t.stride(0) >= shape.heads * shape.dim * shape.dim,
      name,
      " rows must not overlap (row stride >= heads * dim * dim)");
}

// Half-open byte range that the elements of `t` may occupy.
std::pair<std::uintptr_t, std::uintptr_t> byte_span(const torch::Tensor& t) {
  int64_t low = 0;
  int64_t high = 0;
  for (int64_t d = 0; d < t.dim(); ++d) {
    const int64_t extent = (t.size(d) - 1) * t.stride(d);
    (extent < 0 ? low : high) += extent;
  }
  const auto base = reinterpret_cast<std::uintptr_t>(t.data_ptr());
  const int64_t element = t.element_size();
  return {base + low * element, base + (high + 1) * element};
}

bool overlaps(const torch::Tensor& a, const torch::Tensor& b) {
  if (a.numel() == 0 || b.numel() == 0) {
    return false;
  }
  const auto x = byte_span(a);
  const auto y = byte_span(b);
  return x.first < y.second && y.first < x.second;
}

bool same_view(const torch::Tensor& a, const torch::Tensor& b) {
  return a.data_ptr() == b.data_ptr() && a.sizes() == b.sizes() &&
         a.strides() == b.strides();
}

// `out` may alias `v` exactly (like the Triton prefill, which writes into `v`
// when no output is given: every element of `v` is read before the same token's
// output is written) but must not otherwise overlap the inputs.
void check_out_overlap(
    const torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_g,
    const torch::Tensor& raw_beta) {
  TORCH_CHECK(
      !overlaps(out, q) && !overlaps(out, k) && !overlaps(out, raw_g) &&
          !overlaps(out, raw_beta) && (same_view(out, v) || !overlaps(out, v)),
      "out must not overlap q, k, raw_g or raw_beta, and may only alias v "
      "exactly");
}

void check_no_input_overlap(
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

// Copies `cu_seqlens` into a sanitized form both prefill backends can trust:
// clamped to [0, num_tokens] and made non-decreasing (a running maximum). It
// is a no-op for valid metadata and keeps malformed metadata from walking
// outside the activations or the chunked pipeline's workspace, without a host
// round trip.
torch::Tensor sanitize_cu_seqlens(
    sycl::queue& queue, const torch::Tensor& cu_seqlens, int64_t num_tokens) {
  torch::Tensor clean = torch::empty_like(cu_seqlens);
  const int* src = reinterpret_cast<const int*>(cu_seqlens.data_ptr());
  int* dst = reinterpret_cast<int*>(clean.data_ptr());
  const int count = static_cast<int>(cu_seqlens.size(0));
  const int limit = static_cast<int>(num_tokens);
  queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
    const int i = static_cast<int>(id[0]);
    int value = 0;
    for (int j = 0; j <= i; ++j) {
      value = sycl::max(value, src[j]);
    }
    dst[i] = sycl::min(value, limit);
  });
  return clean;
}

// Gate mode, mirroring `linear_attn_config.gate_lower_bound`: unset selects
// the softplus gate, a negative value the bounded sigmoid gate.
float resolve_lower_bound(const std::optional<double>& lower_bound) {
  if (!lower_bound.has_value()) {
    return kda_gate::no_lower_bound;
  }
  TORCH_CHECK(
      *lower_bound < 0.0,
      "lower_bound must be negative (or None for the softplus gate), got ",
      *lower_bound);
  return static_cast<float>(*lower_bound);
}

template <typename T>
bool aligned(const T* ptr, int64_t stride, int elems) {
  return reinterpret_cast<std::uintptr_t>(ptr) % (elems * sizeof(T)) == 0 &&
         stride % elems == 0;
}

template <typename T>
kda::RecurrentArgs<T> make_args(
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_g,
    const torch::Tensor& raw_beta,
    const torch::Tensor& a_log,
    const std::optional<torch::Tensor>& dt_bias,
    float lower_bound,
    double scale,
    bool use_qk_l2norm,
    const torch::Tensor& cu_seqlens,
    const Shape& shape) {
  kda::RecurrentArgs<T> args{};
  args.out = reinterpret_cast<T*>(out.data_ptr());
  args.out_stride = out.stride(1);
  args.q = reinterpret_cast<const T*>(q.data_ptr());
  args.q_stride = q.stride(1);
  args.k = reinterpret_cast<const T*>(k.data_ptr());
  args.k_stride = k.stride(1);
  args.v = reinterpret_cast<const T*>(v.data_ptr());
  args.v_stride = v.stride(1);
  args.raw_gate = reinterpret_cast<const T*>(raw_g.data_ptr());
  args.gate_stride = raw_g.stride(1);
  args.raw_beta = make_raw_beta(raw_beta);
  args.a_log = reinterpret_cast<const float*>(a_log.data_ptr());
  args.dt_bias = dt_bias.has_value()
                     ? reinterpret_cast<const float*>(dt_bias->data_ptr())
                     : nullptr;
  args.lower_bound = lower_bound;
  args.scale = static_cast<float>(scale);
  args.use_qk_l2norm = use_qk_l2norm;
  // Lanes move `head_dim / 32` keys and 4 values per message.
  const int elems =
      std::max<int>(shape.dim / kda::sub_group_size, kda::values_per_sub_group);
  args.vectorized_io = aligned(args.out, args.out_stride, elems) &&
                       aligned(args.q, args.q_stride, elems) &&
                       aligned(args.k, args.k_stride, elems) &&
                       aligned(args.v, args.v_stride, elems) &&
                       aligned(args.raw_gate, args.gate_stride, elems);
  args.cu_seqlens = reinterpret_cast<const int*>(cu_seqlens.data_ptr());
  args.num_seqs = static_cast<int>(cu_seqlens.size(0) - 1);
  args.num_heads = static_cast<int>(shape.heads);
  args.num_tokens = static_cast<int>(shape.tokens);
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

}  // namespace

void kda_recurrent(
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_g,
    const torch::Tensor& raw_beta,
    const torch::Tensor& A_log,
    const std::optional<torch::Tensor>& dt_bias,
    double scale,
    const std::optional<double>& lower_bound,
    bool use_qk_l2norm,
    torch::Tensor& state,
    const torch::Tensor& cu_seqlens,
    const torch::Tensor& ssm_state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens) {
  const at::DeviceGuard device_guard(q.device());
  const Shape shape =
      check_activations(out, q, k, v, raw_g, raw_beta, A_log, dt_bias);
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
  check_int32(cu_seqlens, device, "cu_seqlens");
  TORCH_CHECK(
      cu_seqlens.dim() == 1 && cu_seqlens.size(0) >= 1 &&
          cu_seqlens.is_contiguous(),
      "cu_seqlens must be a contiguous [num_seqs + 1] tensor");
  const int64_t num_seqs = cu_seqlens.size(0) - 1;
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
  if (num_seqs == 0 || shape.tokens == 0) {
    return;
  }

  const float bound = resolve_lower_bound(lower_bound);
  auto& queue = vllm::xpu::vllmGetQueue();
  dispatch_activation(q.scalar_type(), [&](auto tag) {
    using T = decltype(tag);
    auto args = make_args<T>(
        out,
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        bound,
        scale,
        use_qk_l2norm,
        cu_seqlens,
        shape);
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
      if (spec) {
        launch_recurrent<
            T,
            std::remove_pointer_t<decltype(state_ptr)>,
            kda::state_mode_spec>(
            queue, args, state_ptr, state.stride(0), shape.dim);
      } else {
        launch_recurrent<
            T,
            std::remove_pointer_t<decltype(state_ptr)>,
            kda::state_mode_pool>(
            queue, args, state_ptr, state.stride(0), shape.dim);
      }
    };
    if (state.scalar_type() == at::kFloat) {
      launch(reinterpret_cast<float*>(state.data_ptr()));
    } else if constexpr (!std::is_same_v<T, float>) {
      launch(reinterpret_cast<T*>(state.data_ptr()));
    }
  });
}

void kda_prefill(
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_g,
    const torch::Tensor& raw_beta,
    const torch::Tensor& A_log,
    const std::optional<torch::Tensor>& dt_bias,
    double scale,
    const std::optional<double>& lower_bound,
    bool use_qk_l2norm,
    const torch::Tensor& cu_seqlens,
    const std::optional<torch::Tensor>& initial_state,
    const std::optional<torch::Tensor>& final_state,
    const std::optional<torch::Tensor>& checkpoint_state,
    const std::optional<torch::Tensor>& checkpoint_offsets) {
  const at::DeviceGuard device_guard(q.device());
  const Shape shape =
      check_activations(out, q, k, v, raw_g, raw_beta, A_log, dt_bias);
  const auto device = q.device();
  check_int32(cu_seqlens, device, "cu_seqlens");
  TORCH_CHECK(
      cu_seqlens.dim() == 1 && cu_seqlens.size(0) >= 1 &&
          cu_seqlens.is_contiguous(),
      "cu_seqlens must be a contiguous [num_seqs + 1] tensor");
  const int64_t num_seqs = cu_seqlens.size(0) - 1;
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
  kda::PrefillCheckpoints checkpoints;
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
    checkpoints.offsets =
        reinterpret_cast<const int*>(checkpoint_offsets->data_ptr());
    checkpoints.state = {
        checkpoint_state->data_ptr(),
        checkpoint_state->stride(0),
        dtype_code(checkpoint_state->scalar_type(), "checkpoint_state")};
  }
  if (num_seqs == 0) {
    return;
  }

  // Both backends carry the state in a dense fp32 row per sequence: the
  // caller's `final_state` when it already is one, a scratch buffer otherwise.
  const bool final_is_work = final_state.has_value() &&
                             final_state->scalar_type() == at::kFloat &&
                             final_state->is_contiguous();
  torch::Tensor work = final_is_work
                           ? *final_state
                           : torch::empty(
                                 {num_seqs, shape.heads, shape.dim, shape.dim},
                                 torch::dtype(torch::kFloat32).device(device));
  const bool has_initial_state = initial_state.has_value();
  if (has_initial_state) {
    if (!work.is_same(*initial_state)) {
      work.copy_(*initial_state);
    }
  } else if (final_state.has_value()) {
    // Empty sequences report the (zero) initial state as their final state.
    work.zero_();
  }

  const float bound = resolve_lower_bound(lower_bound);
  auto& queue = vllm::xpu::vllmGetQueue();
  if (shape.tokens > 0) {
    const torch::Tensor cu =
        sanitize_cu_seqlens(queue, cu_seqlens, shape.tokens);
    const PrefillBackend backend = prefill_backend();
    bool use_chunk = false;
#ifndef VLLM_XPU_ENABLE_XE2
    // Only `serial` and `auto` parse in this build, and both run serially.
    (void)backend;
#else
    const bool chunk_supported = q.scalar_type() == at::kBFloat16 &&
                                 chunk_kda_xe2_supported(shape.dim) &&
                                 chunk_device_supported(device.index());
    TORCH_CHECK(
        backend != PrefillBackend::Chunk || chunk_supported,
        "VLLM_XPU_KDA_PREFILL_BACKEND=chunk needs bfloat16 activations, a "
        "head_dim that is a multiple of 64 and an Xe2 device");
    if (backend != PrefillBackend::Serial && chunk_supported) {
      const int64_t avg_seqlen = shape.tokens / num_seqs;
      use_chunk = backend == PrefillBackend::Chunk ||
                  (avg_seqlen >= chunk_min_avg_seqlen &&
                   chunk_kda_xe2_workspace_bytes(
                       num_seqs,
                       shape.tokens,
                       shape.heads,
                       shape.dim,
                       q.element_size()) <= chunk_max_workspace_bytes);
    }
#endif
    torch::Tensor out_dense = out;
    torch::Tensor fallback_flags;
#ifdef VLLM_XPU_ENABLE_XE2
    if (use_chunk) {
      // Like the Triton chunk kernels, the pipeline works on dense copies
      // of anything that is not already a dense, aligned tensor.
      out_dense = dense_aligned(out);
      if (chunk_kda_xe2_decay_range_reachable(bound)) {
        fallback_flags = torch::zeros(
            {num_seqs}, torch::dtype(torch::kInt32).device(device));
      }
      std::optional<torch::Tensor> bias;
      if (dt_bias.has_value()) {
        bias = dense_aligned(*dt_bias);
      }
      chunk_kda_xe2(
          queue,
          out_dense,
          dense_aligned(q),
          dense_aligned(k),
          dense_aligned(v),
          dense_aligned(raw_g),
          make_raw_beta(raw_beta),
          A_log,
          bias.has_value() ? reinterpret_cast<const float*>(bias->data_ptr())
                           : nullptr,
          bound,
          static_cast<float>(scale),
          use_qk_l2norm,
          cu,
          work,
          has_initial_state,
          checkpoints,
          fallback_flags.defined()
              ? reinterpret_cast<int*>(fallback_flags.data_ptr())
              : nullptr);
    }
#endif
    if (!use_chunk || fallback_flags.defined()) {
      dispatch_activation(q.scalar_type(), [&](auto tag) {
        using T = decltype(tag);
        auto args = make_args<T>(
            out_dense,
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            bound,
            scale,
            use_qk_l2norm,
            cu,
            shape);
        args.has_initial_state = has_initial_state;
        args.checkpoints = checkpoints;
        args.fallback_flags =
            fallback_flags.defined()
                ? reinterpret_cast<const int*>(fallback_flags.data_ptr())
                : nullptr;
        launch_recurrent<T, float, kda::state_mode_prefill>(
            queue,
            args,
            reinterpret_cast<float*>(work.data_ptr()),
            work.stride(0),
            shape.dim);
      });
    }
    if (!out_dense.is_same(out)) {
      out.copy_(out_dense);
    }
  }

  if (final_state.has_value() && !final_is_work) {
    final_state->copy_(work);
  }
}
