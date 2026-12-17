#include <sycl/sycl.hpp>

#include <algorithm>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <ATen/DeviceGuard.h>
#include "utils.h"
#include "dispatch_utils.h"
#include "quantization/utils.h"

// Fused gated RMSNorm.
//
//   out = rms_norm(input) * weight * act(gate)
//
// with `act` being either `sigmoid(g)` or `swish(g) = g * sigmoid(g)`.
//
// This is the output normalization used by linear-attention layers: KDA
// (Kimi-Linear / Kimi-K3) uses the `sigmoid` variant while the Gated DeltaNet
// family (Qwen3-Next, Olmo3) uses `swish`. It matches
// `fla.modules.FusedRMSNormGated` / vLLM's `RMSNormGated`, including their
// numerics: the normalization, the weight scaling and the gate are all applied
// in fp32 and the result is rounded to the input dtype exactly once.
//
// Normalization is always over the last dimension, so a `[num_tokens,
// num_heads, head_dim]` activation normalizes per (token, head) with a
// `[head_dim]` weight shared across heads.

namespace vllm {

enum class GateActivation { Sigmoid, Swish };

// Element offset of each normalized row of a tensor whose last dimension is
// dense. The leading dimensions collapse into at most two levels, which covers
// contiguous tensors as well as head-split views of a row-strided projection
// slice, e.g. `[tokens, heads, head_dim]` with strides `(pitch, head_dim, 1)`.
struct RowLayout {
  int64_t inner_rows;    // rows per outer step
  int64_t outer_stride;  // elements between outer steps
  int64_t inner_stride;  // elements between rows within one outer step

  inline int64_t offset(int64_t row) const {
    return (row / inner_rows) * outer_stride +
           (row % inner_rows) * inner_stride;
  }

  bool multiple_of(int64_t n) const {
    return outer_stride % n == 0 && inner_stride % n == 0;
  }
};

template <GateActivation ACT>
inline float apply_gate_activation(float g) {
  const float s = sycl::native::recip(1.0f + sycl::native::exp(-g));
  if constexpr (ACT == GateActivation::Swish) {
    return g * s;
  } else {
    return s;
  }
}

// One work-group per row, vectorized loads/stores.
template <typename scalar_t, int VEC_SIZE, bool HasWeight, GateActivation ACT>
class rms_norm_gated_kernel {
 public:
  rms_norm_gated_kernel(
      scalar_t* out_,
      const scalar_t* input_,
      const scalar_t* gate_,
      const scalar_t* weight_,
      const float epsilon_,
      const int64_t hidden_size_,
      const RowLayout input_rows_,
      const RowLayout gate_rows_,
      sycl::local_accessor<float, 1> s_variance_)
      : out(out_),
        input(input_),
        gate(gate_),
        weight(weight_),
        epsilon(epsilon_),
        hidden_size(hidden_size_),
        input_rows(input_rows_),
        gate_rows(gate_rows_),
        s_variance(s_variance_) {}

  void operator()(const sycl::nd_item<3>& item_ct1) const {
    using vec_t = vec_n_t<scalar_t, VEC_SIZE>;

    const int64_t row = item_ct1.get_group(2);
    const int64_t row_offset = row * hidden_size;
    const int tid = item_ct1.get_local_id(2);
    const int num_threads = item_ct1.get_local_range(2);
    const int64_t num_vec_elems = hidden_size / VEC_SIZE;

    float* s_variance_ptr =
        s_variance.template get_multi_ptr<sycl::access::decorated::no>().get();

    auto const* v_in =
        reinterpret_cast<const vec_t*>(input + input_rows.offset(row));
    auto const* v_g =
        reinterpret_cast<const vec_t*>(gate + gate_rows.offset(row));
    auto const* v_w = reinterpret_cast<const vec_t*>(weight);
    auto* v_out = reinterpret_cast<vec_t*>(out + row_offset);

    float variance = 0.0f;
    for (int64_t i = tid; i < num_vec_elems; i += num_threads) {
      vec_t tmp = v_in[i];
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        float x = static_cast<float>(tmp.val[j]);
        variance += x * x;
      }
    }

    variance = sycl::reduce_over_group(
        sycl::ext::oneapi::this_work_item::get_work_group<3>(),
        variance,
        sycl::plus<>());
    if (tid == 0) {
      *s_variance_ptr = sycl::rsqrt(variance / hidden_size + epsilon);
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const float rstd = *s_variance_ptr;

    for (int64_t idx = tid; idx < num_vec_elems; idx += num_threads) {
      vec_t dst;
      vec_t src_x = v_in[idx];
      vec_t src_g = v_g[idx];
      vec_t src_w;
      if constexpr (HasWeight) {
        src_w = v_w[idx];
      }
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        float y = static_cast<float>(src_x.val[j]) * rstd;
        if constexpr (HasWeight) {
          y *= static_cast<float>(src_w.val[j]);
        }
        y *= apply_gate_activation<ACT>(static_cast<float>(src_g.val[j]));
        dst.val[j] = static_cast<scalar_t>(y);
      }
      v_out[idx] = dst;
    }
  }

 private:
  // `out` may be `input` or `gate` exactly (in-place normalization): every
  // element is read by the work-item that later writes it, so no `restrict`.
  scalar_t* out;                        // [num_tokens, hidden_size]
  const scalar_t* input;                // rows addressed by `input_rows`
  const scalar_t* gate;                 // rows addressed by `gate_rows`
  const scalar_t* __restrict__ weight;  // [hidden_size]
  const float epsilon;
  const int64_t hidden_size;
  const RowLayout input_rows;
  const RowLayout gate_rows;
  sycl::local_accessor<float, 1> s_variance;
};

// Scalar fallback for hidden sizes / pointers that cannot be vectorized.
template <typename scalar_t, bool HasWeight, GateActivation ACT>
class rms_norm_gated_scalar_kernel {
 public:
  rms_norm_gated_scalar_kernel(
      scalar_t* out_,
      const scalar_t* input_,
      const scalar_t* gate_,
      const scalar_t* weight_,
      const float epsilon_,
      const int64_t hidden_size_,
      const RowLayout input_rows_,
      const RowLayout gate_rows_,
      sycl::local_accessor<float, 1> s_variance_)
      : out(out_),
        input(input_),
        gate(gate_),
        weight(weight_),
        epsilon(epsilon_),
        hidden_size(hidden_size_),
        input_rows(input_rows_),
        gate_rows(gate_rows_),
        s_variance(s_variance_) {}

  void operator()(const sycl::nd_item<3>& item_ct1) const {
    const int64_t row = item_ct1.get_group(2);
    const int64_t row_offset = row * hidden_size;
    const scalar_t* row_input = input + input_rows.offset(row);
    const scalar_t* row_gate = gate + gate_rows.offset(row);
    const int tid = item_ct1.get_local_id(2);
    const int num_threads = item_ct1.get_local_range(2);

    float* s_variance_ptr =
        s_variance.template get_multi_ptr<sycl::access::decorated::no>().get();

    float variance = 0.0f;
    for (int64_t i = tid; i < hidden_size; i += num_threads) {
      float x = static_cast<float>(row_input[i]);
      variance += x * x;
    }

    variance = sycl::reduce_over_group(
        sycl::ext::oneapi::this_work_item::get_work_group<3>(),
        variance,
        sycl::plus<>());
    if (tid == 0) {
      *s_variance_ptr = sycl::rsqrt(variance / hidden_size + epsilon);
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const float rstd = *s_variance_ptr;

    for (int64_t i = tid; i < hidden_size; i += num_threads) {
      float y = static_cast<float>(row_input[i]) * rstd;
      if constexpr (HasWeight) {
        y *= static_cast<float>(weight[i]);
      }
      y *= apply_gate_activation<ACT>(static_cast<float>(row_gate[i]));
      out[row_offset + i] = static_cast<scalar_t>(y);
    }
  }

 private:
  scalar_t* out;
  const scalar_t* input;
  const scalar_t* gate;
  const scalar_t* __restrict__ weight;
  const float epsilon;
  const int64_t hidden_size;
  const RowLayout input_rows;
  const RowLayout gate_rows;
  sycl::local_accessor<float, 1> s_variance;
};

// Sub-group size the multi-row kernel's row reduction is written for; the host
// dispatch packs whole rows into sub-groups of exactly this size.
static constexpr int multi_row_sub_group_size = 32;

// Multi-row kernel: a single row of `head_dim` elements is far too small to
// fill a work-group, so pack ROWS_PER_WG rows into one work-group. Organized
// as (ROWS_PER_WG, 1, items_per_row); dim 0 selects the row, dim 2 the column.
template <
    typename scalar_t,
    int VEC_SIZE,
    int ROWS_PER_WG,
    bool HasWeight,
    GateActivation ACT>
class rms_norm_gated_multi_row_kernel {
 public:
  rms_norm_gated_multi_row_kernel(
      scalar_t* out_,
      const scalar_t* input_,
      const scalar_t* gate_,
      const scalar_t* weight_,
      const float epsilon_,
      const int64_t hidden_size_,
      const RowLayout input_rows_,
      const RowLayout gate_rows_,
      sycl::local_accessor<float, 1> s_variance_)
      : out(out_),
        input(input_),
        gate(gate_),
        weight(weight_),
        epsilon(epsilon_),
        hidden_size(hidden_size_),
        input_rows(input_rows_),
        gate_rows(gate_rows_),
        s_variance(s_variance_) {}

  [[sycl::reqd_sub_group_size(multi_row_sub_group_size)]] void
  operator()(const sycl::nd_item<3>& item_ct1) const {
    using vec_t = vec_n_t<scalar_t, VEC_SIZE>;

    const int row_in_wg = item_ct1.get_local_id(0);
    const int col_id = item_ct1.get_local_id(2);
    const int col_range = item_ct1.get_local_range(2);
    // Valid by construction: dispatch requires num_tokens % ROWS_PER_WG == 0.
    const int64_t global_row =
        static_cast<int64_t>(item_ct1.get_group(2)) * ROWS_PER_WG + row_in_wg;
    const int64_t row_offset = global_row * hidden_size;
    const int64_t num_vec_elems = hidden_size / VEC_SIZE;

    float* s_variance_ptr =
        s_variance.template get_multi_ptr<sycl::access::decorated::no>().get();

    auto const* v_in =
        reinterpret_cast<const vec_t*>(input + input_rows.offset(global_row));
    auto const* v_g =
        reinterpret_cast<const vec_t*>(gate + gate_rows.offset(global_row));
    auto const* v_w = reinterpret_cast<const vec_t*>(weight);
    auto* v_out = reinterpret_cast<vec_t*>(out + row_offset);

    float variance = 0.0f;
    for (int64_t i = col_id; i < num_vec_elems; i += col_range) {
      vec_t tmp = v_in[i];
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        float x = static_cast<float>(tmp.val[j]);
        variance += x * x;
      }
    }

    // Lanes of one row are contiguous within a sub-group, so reduce over the
    // `col_range` lanes that belong to this row.
    auto sg = item_ct1.get_sub_group();
    const int lane = sg.get_local_linear_id();
    const int row_lane_offset = lane % col_range;
    for (int offset = col_range / 2; offset > 0; offset >>= 1) {
      float other = sycl::shift_group_left(sg, variance, offset);
      if (row_lane_offset < offset) variance += other;
    }
    if (row_lane_offset == 0) {
      s_variance_ptr[row_in_wg] = sycl::rsqrt(variance / hidden_size + epsilon);
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const float rstd = s_variance_ptr[row_in_wg];

    for (int64_t idx = col_id; idx < num_vec_elems; idx += col_range) {
      vec_t dst;
      vec_t src_x = v_in[idx];
      vec_t src_g = v_g[idx];
      vec_t src_w;
      if constexpr (HasWeight) {
        src_w = v_w[idx];
      }
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        float y = static_cast<float>(src_x.val[j]) * rstd;
        if constexpr (HasWeight) {
          y *= static_cast<float>(src_w.val[j]);
        }
        y *= apply_gate_activation<ACT>(static_cast<float>(src_g.val[j]));
        dst.val[j] = static_cast<scalar_t>(y);
      }
      v_out[idx] = dst;
    }
  }

 private:
  scalar_t* out;
  const scalar_t* input;
  const scalar_t* gate;
  const scalar_t* __restrict__ weight;
  const float epsilon;
  const int64_t hidden_size;
  const RowLayout input_rows;
  const RowLayout gate_rows;
  sycl::local_accessor<float, 1> s_variance;
};

template <typename scalar_t, bool HasWeight, GateActivation ACT>
void call_rms_norm_gated_kernel(
    torch::Tensor& out,
    const torch::Tensor& input,
    const RowLayout& input_rows,
    const torch::Tensor& gate,
    const RowLayout& gate_rows,
    const scalar_t* weight_ptr,
    float epsilon) {
  using sycl_t = typename vllm::xpu::SyclTypeTrait<scalar_t>::Type;
  const int64_t hidden_size = input.size(-1);
  const int64_t num_tokens = input.numel() / hidden_size;

  auto* out_ptr = out.data_ptr<scalar_t>();
  const auto* input_ptr = input.data_ptr<scalar_t>();
  const auto* gate_ptr = gate.data_ptr<scalar_t>();

  auto& queue = vllm::xpu::vllmGetQueue();
  const int64_t device_max_wg = static_cast<int64_t>(
      queue.get_device().get_info<sycl::info::device::max_work_group_size>());
  const int64_t max_block_size =
      std::min<int64_t>((num_tokens < 256) ? 1024 : 256, device_max_wg);

  constexpr int vec_size = (sizeof(scalar_t) == 2) ? 8 : 4;
  constexpr int req_alignment_bytes = vec_size * sizeof(scalar_t);
  auto aligned = [](const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % req_alignment_bytes == 0;
  };
  const bool can_vec = (hidden_size % vec_size == 0) && aligned(input_ptr) &&
                       aligned(gate_ptr) && aligned(out_ptr) &&
                       (weight_ptr == nullptr || aligned(weight_ptr)) &&
                       input_rows.multiple_of(vec_size) &&
                       gate_rows.multiple_of(vec_size);

  if (can_vec) {
    const int64_t items_per_row = hidden_size / vec_size;
    constexpr int subgroup_size = multi_row_sub_group_size;
    constexpr int ROWS_PER_WG = 16;
    if (items_per_row <= subgroup_size && num_tokens % ROWS_PER_WG == 0 &&
        subgroup_size % items_per_row == 0) {
      const int64_t num_groups = num_tokens / ROWS_PER_WG;
      sycl::range<3> block(ROWS_PER_WG, 1, items_per_row);
      sycl::range<3> grid(1, 1, num_groups);
      queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> s_variance(
            sycl::range<1>(ROWS_PER_WG), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(grid * block, block),
            rms_norm_gated_multi_row_kernel<
                sycl_t,
                vec_size,
                ROWS_PER_WG,
                HasWeight,
                ACT>(
                (sycl_t*)out_ptr,
                (const sycl_t*)input_ptr,
                (const sycl_t*)gate_ptr,
                (const sycl_t*)weight_ptr,
                epsilon,
                hidden_size,
                input_rows,
                gate_rows,
                s_variance));
      });
      return;
    }

    sycl::range<3> grid(1, 1, num_tokens);
    sycl::range<3> block(1, 1, std::min(items_per_row, max_block_size));
    queue.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<float, 1> s_variance(sycl::range<1>(1), cgh);
      cgh.parallel_for(
          sycl::nd_range<3>(grid * block, block),
          rms_norm_gated_kernel<sycl_t, vec_size, HasWeight, ACT>(
              (sycl_t*)out_ptr,
              (const sycl_t*)input_ptr,
              (const sycl_t*)gate_ptr,
              (const sycl_t*)weight_ptr,
              epsilon,
              hidden_size,
              input_rows,
              gate_rows,
              s_variance));
    });
    return;
  }

  sycl::range<3> grid(1, 1, num_tokens);
  sycl::range<3> block(1, 1, std::min(hidden_size, max_block_size));
  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> s_variance(sycl::range<1>(1), cgh);
    cgh.parallel_for(
        sycl::nd_range<3>(grid * block, block),
        rms_norm_gated_scalar_kernel<sycl_t, HasWeight, ACT>(
            (sycl_t*)out_ptr,
            (const sycl_t*)input_ptr,
            (const sycl_t*)gate_ptr,
            (const sycl_t*)weight_ptr,
            epsilon,
            hidden_size,
            input_rows,
            gate_rows,
            s_variance));
  });
}

// Collapses the leading dimensions of `t` into a `RowLayout`, or returns
// nullopt when they need more than two levels.
std::optional<RowLayout> row_layout(const torch::Tensor& t) {
  // (size, stride) of the leading dimensions, merged where they are dense.
  std::vector<std::pair<int64_t, int64_t>> dims;
  for (int64_t d = 0; d + 1 < t.dim(); ++d) {
    if (t.size(d) == 1) {
      continue;
    }
    if (!dims.empty() && dims.back().second == t.stride(d) * t.size(d)) {
      dims.back() = {dims.back().first * t.size(d), t.stride(d)};
    } else {
      dims.emplace_back(t.size(d), t.stride(d));
    }
  }
  if (dims.empty()) {
    return RowLayout{1, 0, 0};
  }
  if (dims.size() == 1) {
    return RowLayout{dims[0].first, 0, dims[0].second};
  }
  if (dims.size() == 2) {
    return RowLayout{dims[1].first, dims[0].second, dims[1].second};
  }
  return std::nullopt;
}

}  // namespace vllm

void fused_rms_norm_gated(
    torch::Tensor& out,
    const torch::Tensor& input,
    const torch::Tensor& gate,
    std::optional<torch::Tensor> weight,
    double epsilon,
    const std::string& activation) {
  TORCH_CHECK(input.is_xpu(), "fused_rms_norm_gated: input must be on XPU");
  TORCH_CHECK(
      input.dim() > 0,
      "fused_rms_norm_gated: input must have at least one dimension");
  TORCH_CHECK(
      input.size(-1) > 0, "fused_rms_norm_gated: hidden_size must be positive");
  TORCH_CHECK(
      input.size(-1) <= std::numeric_limits<int>::max(),
      "fused_rms_norm_gated: hidden_size exceeds int32 max");
  TORCH_CHECK(
      gate.device() == input.device() && out.device() == input.device(),
      "fused_rms_norm_gated: gate and out must be on the same device as input");
  const at::DeviceGuard device_guard(input.device());

  TORCH_CHECK(
      input.sizes() == gate.sizes(),
      "fused_rms_norm_gated: gate must have the same shape as input, got ",
      gate.sizes(),
      " vs ",
      input.sizes());
  TORCH_CHECK(
      out.sizes() == input.sizes(),
      "fused_rms_norm_gated: out must have the same shape as input");
  TORCH_CHECK(
      gate.scalar_type() == input.scalar_type() &&
          out.scalar_type() == input.scalar_type(),
      "fused_rms_norm_gated: input, gate and out must share a dtype");
  TORCH_CHECK(
      out.is_contiguous(), "fused_rms_norm_gated: out must be contiguous");

  vllm::GateActivation act;
  if (activation == "sigmoid") {
    act = vllm::GateActivation::Sigmoid;
  } else if (activation == "swish" || activation == "silu") {
    act = vllm::GateActivation::Swish;
  } else {
    TORCH_CHECK(
        false,
        "fused_rms_norm_gated: unsupported activation '",
        activation,
        "', expected one of 'sigmoid', 'swish', 'silu'");
  }

  const bool has_weight = weight.has_value();
  if (has_weight) {
    TORCH_CHECK(
        weight->device() == input.device(),
        "fused_rms_norm_gated: weight must be on the same device as input");
    TORCH_CHECK(
        weight->is_contiguous(),
        "fused_rms_norm_gated: weight must be contiguous");
    TORCH_CHECK(
        weight->numel() == input.size(-1),
        "fused_rms_norm_gated: weight must have hidden_size elements");
    TORCH_CHECK(
        weight->scalar_type() == input.scalar_type(),
        "fused_rms_norm_gated: weight must share the input dtype");
  }

  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "call_rms_norm_gated_kernel", [&] {
        // Preserve validation for empty inputs, but never launch a zero grid.
        if (input.numel() == 0) {
          return;
        }
        // `input` and `gate` are read in place as long as their last
        // dimension is dense and their rows fit a two-level `RowLayout`, which
        // covers the row-strided views vLLM slices out of its projections.
        // Anything else is materialized first. An operand that shares `out`'s
        // storage is only read in place when it is exactly `out` (each element
        // is read before the same work-item overwrites it, so `out` may be
        // normalized in place); any other overlap would race between rows and
        // is copied first.
        auto as_rows = [&out](const torch::Tensor& t) {
          if (t.numel() == 0) {
            return std::make_pair(
                t, vllm::RowLayout{1, static_cast<int64_t>(t.size(-1)), 0});
          }
          const bool exact_alias =
              t.data_ptr() == out.data_ptr() && t.strides() == out.strides();
          if (!exact_alias && t.storage().is_alias_of(out.storage())) {
            return std::make_pair(
                t.clone(at::MemoryFormat::Contiguous),
                vllm::RowLayout{1, static_cast<int64_t>(t.size(-1)), 0});
          }
          if (t.stride(-1) == 1) {
            if (auto layout = vllm::row_layout(t)) {
              return std::make_pair(t, *layout);
            }
          }
          const torch::Tensor dense = t.contiguous();
          return std::make_pair(
              dense, vllm::RowLayout{1, static_cast<int64_t>(t.size(-1)), 0});
        };
        const auto input_view = as_rows(input);
        const auto gate_view = as_rows(gate);
        const torch::Tensor& input_c = input_view.first;
        const vllm::RowLayout input_rows = input_view.second;
        const torch::Tensor& gate_c = gate_view.first;
        const vllm::RowLayout gate_rows = gate_view.second;
        // Every row reads the whole weight, so a weight sharing `out`'s
        // storage could be overwritten by another row first; read it from a
        // copy.
        if (has_weight && weight->numel() > 0 &&
            weight->storage().is_alias_of(out.storage())) {
          weight = weight->clone();
        }
        const scalar_t* weight_ptr =
            has_weight ? weight->data_ptr<scalar_t>() : nullptr;
        using Act = vllm::GateActivation;
        if (act == Act::Sigmoid) {
          if (has_weight) {
            vllm::call_rms_norm_gated_kernel<scalar_t, true, Act::Sigmoid>(
                out,
                input_c,
                input_rows,
                gate_c,
                gate_rows,
                weight_ptr,
                epsilon);
          } else {
            vllm::call_rms_norm_gated_kernel<scalar_t, false, Act::Sigmoid>(
                out,
                input_c,
                input_rows,
                gate_c,
                gate_rows,
                weight_ptr,
                epsilon);
          }
        } else {
          if (has_weight) {
            vllm::call_rms_norm_gated_kernel<scalar_t, true, Act::Swish>(
                out,
                input_c,
                input_rows,
                gate_c,
                gate_rows,
                weight_ptr,
                epsilon);
          } else {
            vllm::call_rms_norm_gated_kernel<scalar_t, false, Act::Swish>(
                out,
                input_c,
                input_rows,
                gate_c,
                gate_rows,
                weight_ptr,
                epsilon);
          }
        }
      });
}
