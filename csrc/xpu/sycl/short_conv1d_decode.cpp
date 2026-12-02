// SPDX-License-Identifier: Apache-2.0
//
// Fused SYCL depthwise causal short_conv1d decode kernel with in-place state
// shift, optional residual connection, and output scaling:
//   ctx = [state[slot, c, 0..K-2], x[b, c]]
//   y   = sum_{k=0}^{K-1} ctx[k] * weight[c, k]
//   out[b, c] = (add_residual ? (y + x[b, c]) : y) * out_scale
//   state[slot, c, 0..K-2] = ctx[1..K-1]   (in-place)
//
// Contract & semantics:
// - State layouts: [num_slots, C, K-1] (state_channel_last=false) and
//   [num_slots, K-1, C] (state_channel_last=true), with K in [2, 8].
// - Supported dtypes: x/out in {fp32, bf16, fp16}; (state, weight) pairs in
//   {(f32, f32), (f32, bf16), (f32, fp16), (bf16, bf16), (fp16, fp16)}.
//   All convolution arithmetic runs in FP32.
// - cache_indices (optional 1D int32/int64 [B]):
//   * Non-negative in-range slots MUST be unique across batch rows; duplicate
//     non-negative indices race on conv_state and produce undefined results
//     (do not flatten multiple tokens of one sequence onto the same slot).
//   * Rows with slot < 0 or slot >= num_slots are skipped, leaving out[b] and
//     conv_state untouched (repeated negative padding slots are safe).
//   * Decode-only: callers must zero or prefill conv_state[slot] when reusing
//     a slot for a new sequence.
// - Aliasing: exact in-place aliasing (`out` sharing storage identically with
//   `x`) is safe. Partial overlap between `out` and `x`, or any overlap with
//   `conv_state` / `weight`, is rejected.

#include <ATen/DeviceGuard.h>
#include <ATen/MemoryOverlap.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <sycl/sycl.hpp>

#include "utils.h"
#include "xpu/ops.h"

namespace {

constexpr int kWgSize = 256;
constexpr int kMaxKernelSize = 8;

inline bool is_finite_double_bits(double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return ((bits >> 52) & 0x7FFu) != 0x7FFu;
}

template <typename T>
inline float to_f32(T v) {
  return static_cast<float>(v);
}

template <typename T>
inline T from_f32(float v) {
  return static_cast<T>(v);
}

template <
    typename XT,
    typename StateT,
    typename WeightT,
    typename IdxT,
    bool STATE_CH_LAST>
struct ShortConv1dDecodeKernel {
  const XT* X;
  StateT* State;
  const WeightT* Weight;
  const IdxT* CacheIdx;
  XT* Out;
  int B, C, K, num_slots;
  bool add_residual;
  float out_scale;

  void operator()(sycl::nd_item<1> it) const {
    const int64_t tid = static_cast<int64_t>(it.get_global_linear_id());
    const int64_t total = static_cast<int64_t>(B) * C;
    if (tid >= total) {
      return;
    }

    const int b = static_cast<int>(tid / C);
    const int c = static_cast<int>(tid % C);
    const int64_t slot =
        CacheIdx ? static_cast<int64_t>(CacheIdx[b]) : static_cast<int64_t>(b);
    if (slot < 0 || slot >= num_slots) {
      return;
    }

    const int km1 = K - 1;
    const float xv = to_f32(X[tid]);
    const WeightT* wc = Weight + static_cast<int64_t>(c) * K;

    float prev[kMaxKernelSize - 1];
    if constexpr (STATE_CH_LAST) {
      // State layout: [num_slots, K - 1, C] (coalesced along C)
      StateT* sb = State + slot * km1 * C + c;
      for (int k = 0; k < km1; ++k) {
        prev[k] = to_f32(sb[static_cast<int64_t>(k) * C]);
      }
      for (int k = 0; k < km1 - 1; ++k) {
        sb[static_cast<int64_t>(k) * C] = from_f32<StateT>(prev[k + 1]);
      }
      sb[static_cast<int64_t>(km1 - 1) * C] = from_f32<StateT>(xv);
    } else {
      // State layout: [num_slots, C, K - 1]
      StateT* sc = State + (slot * C + c) * km1;
      for (int k = 0; k < km1; ++k) {
        prev[k] = to_f32(sc[k]);
      }
      for (int k = 0; k < km1 - 1; ++k) {
        sc[k] = from_f32<StateT>(prev[k + 1]);
      }
      sc[km1 - 1] = from_f32<StateT>(xv);
    }

    float acc = 0.0f;
    for (int k = 0; k < km1; ++k) {
      acc += prev[k] * to_f32(wc[k]);
    }
    acc += xv * to_f32(wc[km1]);
    if (add_residual) {
      acc += xv;
    }
    Out[tid] = from_f32<XT>(acc * out_scale);
  }
};

template <
    typename XT,
    typename StateT,
    typename WeightT,
    typename IdxT,
    bool STATE_CH_LAST>
void launch_conv(
    sycl::queue& q,
    const torch::Tensor& x,
    torch::Tensor& state,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& cache_indices,
    torch::Tensor& out,
    int64_t B,
    int64_t C,
    int64_t K,
    int64_t num_slots,
    bool add_residual,
    double out_scale) {
  const int64_t total = B * C;
  const int64_t nblocks = (total + kWgSize - 1) / kWgSize;
  const sycl::range<1> local(kWgSize);
  const sycl::range<1> global(static_cast<size_t>(nblocks) * kWgSize);

  const XT* x_ptr = reinterpret_cast<const XT*>(x.data_ptr());
  StateT* st_ptr = reinterpret_cast<StateT*>(state.data_ptr());
  const WeightT* w_ptr = reinterpret_cast<const WeightT*>(weight.data_ptr());
  const IdxT* idx_ptr =
      cache_indices.has_value()
          ? reinterpret_cast<const IdxT*>(cache_indices->data_ptr())
          : nullptr;
  XT* o_ptr = reinterpret_cast<XT*>(out.data_ptr());

  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(global, local),
        ShortConv1dDecodeKernel<XT, StateT, WeightT, IdxT, STATE_CH_LAST>{
            x_ptr,
            st_ptr,
            w_ptr,
            idx_ptr,
            o_ptr,
            static_cast<int>(B),
            static_cast<int>(C),
            static_cast<int>(K),
            static_cast<int>(num_slots),
            add_residual,
            static_cast<float>(out_scale)});
  });
}

template <typename XT, typename StateT, typename WeightT>
void dispatch_idx_layout(
    sycl::queue& q,
    const torch::Tensor& x,
    torch::Tensor& state,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& cache_indices,
    torch::Tensor& out,
    int64_t B,
    int64_t C,
    int64_t K,
    int64_t num_slots,
    bool state_ch_last,
    bool add_residual,
    double out_scale) {
  const bool idx_i64 =
      cache_indices.has_value() && cache_indices->scalar_type() == at::kLong;
  if (state_ch_last) {
    if (idx_i64) {
      launch_conv<XT, StateT, WeightT, int64_t, true>(
          q,
          x,
          state,
          weight,
          cache_indices,
          out,
          B,
          C,
          K,
          num_slots,
          add_residual,
          out_scale);
    } else {
      launch_conv<XT, StateT, WeightT, int32_t, true>(
          q,
          x,
          state,
          weight,
          cache_indices,
          out,
          B,
          C,
          K,
          num_slots,
          add_residual,
          out_scale);
    }
  } else {
    if (idx_i64) {
      launch_conv<XT, StateT, WeightT, int64_t, false>(
          q,
          x,
          state,
          weight,
          cache_indices,
          out,
          B,
          C,
          K,
          num_slots,
          add_residual,
          out_scale);
    } else {
      launch_conv<XT, StateT, WeightT, int32_t, false>(
          q,
          x,
          state,
          weight,
          cache_indices,
          out,
          B,
          C,
          K,
          num_slots,
          add_residual,
          out_scale);
    }
  }
}

template <typename XT>
void dispatch_state_weight(
    sycl::queue& q,
    const torch::Tensor& x,
    torch::Tensor& state,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& cache_indices,
    torch::Tensor& out,
    int64_t B,
    int64_t C,
    int64_t K,
    int64_t num_slots,
    bool state_ch_last,
    bool add_residual,
    double out_scale) {
  const auto sdt = state.scalar_type();
  const auto wdt = weight.scalar_type();
  if (sdt == at::kFloat && wdt == at::kFloat) {
    dispatch_idx_layout<XT, float, float>(
        q,
        x,
        state,
        weight,
        cache_indices,
        out,
        B,
        C,
        K,
        num_slots,
        state_ch_last,
        add_residual,
        out_scale);
  } else if (sdt == at::kFloat && wdt == at::kBFloat16) {
    dispatch_idx_layout<XT, float, sycl::ext::oneapi::bfloat16>(
        q,
        x,
        state,
        weight,
        cache_indices,
        out,
        B,
        C,
        K,
        num_slots,
        state_ch_last,
        add_residual,
        out_scale);
  } else if (sdt == at::kFloat && wdt == at::kHalf) {
    dispatch_idx_layout<XT, float, sycl::half>(
        q,
        x,
        state,
        weight,
        cache_indices,
        out,
        B,
        C,
        K,
        num_slots,
        state_ch_last,
        add_residual,
        out_scale);
  } else if (sdt == at::kBFloat16 && wdt == at::kBFloat16) {
    dispatch_idx_layout<
        XT,
        sycl::ext::oneapi::bfloat16,
        sycl::ext::oneapi::bfloat16>(
        q,
        x,
        state,
        weight,
        cache_indices,
        out,
        B,
        C,
        K,
        num_slots,
        state_ch_last,
        add_residual,
        out_scale);
  } else {
    dispatch_idx_layout<XT, sycl::half, sycl::half>(
        q,
        x,
        state,
        weight,
        cache_indices,
        out,
        B,
        C,
        K,
        num_slots,
        state_ch_last,
        add_residual,
        out_scale);
  }
}

}  // namespace

void short_conv1d_decode(
    torch::Tensor& out,
    const torch::Tensor& x,
    torch::Tensor& conv_state,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& cache_indices,
    bool state_channel_last,
    bool add_residual,
    double out_scale) {
  TORCH_CHECK(
      x.is_xpu() && conv_state.is_xpu() && weight.is_xpu() && out.is_xpu(),
      "short_conv1d_decode: all tensors must be on XPU");
  TORCH_CHECK(
      conv_state.get_device() == x.get_device() &&
          weight.get_device() == x.get_device() &&
          out.get_device() == x.get_device(),
      "short_conv1d_decode: all tensors must be on the same XPU device");
  TORCH_CHECK(
      x.is_contiguous() && conv_state.is_contiguous() &&
          weight.is_contiguous() && out.is_contiguous(),
      "short_conv1d_decode: all tensors must be contiguous");
  TORCH_CHECK(
      x.dim() == 2 && out.dim() == 2 && conv_state.dim() == 3,
      "short_conv1d_decode: expected x [B, C], out [B, C], state 3D");
  TORCH_CHECK(
      x.scalar_type() == out.scalar_type(),
      "short_conv1d_decode: x and out must share dtype");

  const auto xdt = x.scalar_type();
  TORCH_CHECK(
      xdt == at::kBFloat16 || xdt == at::kHalf || xdt == at::kFloat,
      "short_conv1d_decode: x dtype must be bf16, fp16, or fp32");
  const auto sdt = conv_state.scalar_type();
  const auto wdt = weight.scalar_type();
  const bool valid_sw =
      (sdt == at::kFloat &&
       (wdt == at::kFloat || wdt == at::kBFloat16 || wdt == at::kHalf)) ||
      (sdt == at::kBFloat16 && wdt == at::kBFloat16) ||
      (sdt == at::kHalf && wdt == at::kHalf);
  TORCH_CHECK(
      valid_sw,
      "short_conv1d_decode: unsupported (state, weight) dtype pair; "
      "supported: (f32, f32/bf16/fp16), (bf16, bf16), (fp16, fp16)");
  TORCH_CHECK(
      is_finite_double_bits(out_scale) &&
          std::abs(out_scale) <= static_cast<double>(FLT_MAX),
      "short_conv1d_decode: out_scale must be finite and <= FLT_MAX");

  const int64_t B = x.size(0);
  const int64_t C = x.size(1);
  TORCH_CHECK(
      out.size(0) == B && out.size(1) == C,
      "short_conv1d_decode: out shape must match x [B, C]");

  // Accept weight [C, K] or [C, 1, K]
  TORCH_CHECK(
      (weight.dim() == 2 && weight.size(0) == C) ||
          (weight.dim() == 3 && weight.size(0) == C && weight.size(1) == 1),
      "short_conv1d_decode: weight must be [C, K] or [C, 1, K]");
  const int64_t K = weight.size(-1);
  TORCH_CHECK(
      K >= 2 && K <= kMaxKernelSize,
      "short_conv1d_decode: K must be in [2, ",
      kMaxKernelSize,
      "]");

  const int64_t num_slots = conv_state.size(0);
  TORCH_CHECK(
      B <= INT_MAX && C <= INT_MAX && num_slots <= INT_MAX &&
          (C == 0 || B <= INT_MAX / C),
      "short_conv1d_decode: B*C and num_slots must fit in 32-bit int");
  if (state_channel_last) {
    TORCH_CHECK(
        conv_state.size(1) == K - 1 && conv_state.size(2) == C,
        "short_conv1d_decode: state must be [num_slots, K-1, C]");
  } else {
    TORCH_CHECK(
        conv_state.size(1) == C && conv_state.size(2) == K - 1,
        "short_conv1d_decode: state must be [num_slots, C, K-1]");
  }

  if (cache_indices.has_value()) {
    TORCH_CHECK(
        cache_indices->is_xpu() &&
            cache_indices->get_device() == x.get_device() &&
            cache_indices->is_contiguous() && cache_indices->dim() == 1 &&
            cache_indices->size(0) == B &&
            (cache_indices->scalar_type() == at::kInt ||
             cache_indices->scalar_type() == at::kLong),
        "short_conv1d_decode: cache_indices must be contiguous 1D int32/int64 "
        "[B] on the same XPU device");
  } else {
    TORCH_CHECK(
        num_slots >= B,
        "short_conv1d_decode: conv_state slots must be >= B when "
        "cache_indices is None");
  }

  at::assert_no_partial_overlap(out, x);
  at::assert_no_overlap(out, conv_state);
  at::assert_no_overlap(x, conv_state);
  at::assert_no_overlap(out, weight);
  at::assert_no_overlap(conv_state, weight);

  if (B == 0 || C == 0) {
    return;
  }

  const at::DeviceGuard device_guard(x.device());
  auto& q = vllm::xpu::vllmGetQueue(x.get_device());
  if (xdt == at::kBFloat16) {
    dispatch_state_weight<sycl::ext::oneapi::bfloat16>(
        q,
        x,
        conv_state,
        weight,
        cache_indices,
        out,
        B,
        C,
        K,
        num_slots,
        state_channel_last,
        add_residual,
        out_scale);
  } else if (xdt == at::kHalf) {
    dispatch_state_weight<sycl::half>(
        q,
        x,
        conv_state,
        weight,
        cache_indices,
        out,
        B,
        C,
        K,
        num_slots,
        state_channel_last,
        add_residual,
        out_scale);
  } else {
    dispatch_state_weight<float>(
        q,
        x,
        conv_state,
        weight,
        cache_indices,
        out,
        B,
        C,
        K,
        num_slots,
        state_channel_last,
        add_residual,
        out_scale);
  }
}
