#pragma once

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include <cstdint>
#include <optional>

#include "kda_dispatch.hpp"
#include "kda_launch.hpp"

#ifdef VLLM_XPU_ENABLE_XE2
  #include "xe_2/chunk_kda_xe2.h"
  #include "xe_2/flash_kda_xe2.h"
#endif

// Host-side execution of `kda_prefill` once its arguments are validated and
// its backend is chosen. Everything is enqueued on one queue without host
// synchronization, so temporaries only need to outlive their enqueueing (the
// caching allocator orders reuse on the stream).
//
// Both backends carry the state in a dense fp32 `work` row per sequence,
// seeded with the initial state. The chunked pipeline leaves the rows of the
// sequences it flags in `fallback_flags` untouched (output, state and
// checkpoint), so the token-serial kernel, filtered by the same flags,
// recomputes exactly those sequences from their initial state and never
// touches the others a second time.

namespace kda::host {

inline kda::PrefillCheckpoints make_checkpoints(
    const std::optional<torch::Tensor>& checkpoint_state,
    const std::optional<torch::Tensor>& checkpoint_offsets) {
  kda::PrefillCheckpoints checkpoints;
  if (checkpoint_state.has_value()) {
    checkpoints.offsets =
        reinterpret_cast<const int*>(checkpoint_offsets->data_ptr());
    checkpoints.state = {
        checkpoint_state->data_ptr(),
        checkpoint_state->stride(0),
        dtype_code(checkpoint_state->scalar_type(), "checkpoint_state")};
  }
  return checkpoints;
}

// Copies `cu_seqlens` into a sanitized form both prefill backends can trust:
// clamped to [0, num_tokens] and made non-decreasing (a running maximum). It
// is a no-op for valid metadata and keeps malformed metadata from walking
// outside the activations or the chunked pipeline's workspace, without a host
// round trip. One work-group scans the bounds in blocks, carrying the running
// maximum across them.
inline torch::Tensor sanitize_cu_seqlens(
    sycl::queue& queue, const torch::Tensor& cu_seqlens, int64_t num_tokens) {
  constexpr int block = 256;
  torch::Tensor clean = torch::empty_like(cu_seqlens);
  const int* src = reinterpret_cast<const int*>(cu_seqlens.data_ptr());
  int* dst = reinterpret_cast<int*>(clean.data_ptr());
  const int count = static_cast<int>(cu_seqlens.size(0));
  const int limit = static_cast<int>(num_tokens);
  queue.parallel_for(
      sycl::nd_range<1>(block, block), [=](sycl::nd_item<1> item) {
        const auto group = item.get_group();
        const int lane = static_cast<int>(item.get_local_id(0));
        int carry = 0;
        for (int base = 0; base < count; base += block) {
          const int i = base + lane;
          const int value =
              i < count ? sycl::min(sycl::max(src[i], 0), limit) : 0;
          const int prefix = sycl::max(
              sycl::inclusive_scan_over_group(
                  group, value, sycl::maximum<int>()),
              carry);
          if (i < count) {
            dst[i] = prefix;
          }
          carry = sycl::group_broadcast(group, prefix, block - 1);
        }
      });
  return clean;
}

// The chunked kernels use 2D block messages and wide loads on their tensors
// and state, which need a 64-byte aligned, dense base.
inline bool is_dense_aligned(const torch::Tensor& t) {
  return t.is_contiguous() &&
         reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 64 == 0;
}

#ifdef VLLM_XPU_ENABLE_XE2
// Copies tensors the chunked kernels cannot read in place.
inline torch::Tensor dense_aligned(const torch::Tensor& t) {
  if (is_dense_aligned(t)) {
    return t;
  }
  return t.clone(at::MemoryFormat::Contiguous);
}
#endif

// The dense fp32 state both backends work on: the caller's `final_state` when
// it already is a dense, aligned fp32 tensor (`is_final`), a scratch buffer
// otherwise.
struct WorkState {
  torch::Tensor state;
  bool is_final;
};

// Seeds the work state with the initial state, or with zeros for sequences
// without one whose final state is reported (an empty sequence reports its
// initial state as final).
inline WorkState prepare_work_state(
    const std::optional<torch::Tensor>& initial_state,
    const std::optional<torch::Tensor>& final_state,
    const Shape& shape,
    int64_t num_seqs,
    const torch::Device& device) {
  const bool is_final = final_state.has_value() &&
                        final_state->scalar_type() == at::kFloat &&
                        is_dense_aligned(*final_state);
  torch::Tensor work = is_final
                           ? *final_state
                           : torch::empty(
                                 {num_seqs, shape.heads, shape.dim, shape.dim},
                                 torch::dtype(torch::kFloat32).device(device));
  if (initial_state.has_value()) {
    if (!same_view(work, *initial_state)) {
      work.copy_(*initial_state);
    }
  } else if (final_state.has_value()) {
    work.zero_();
  }
  return {work, is_final};
}

inline void write_back_final_state(
    const WorkState& work, const std::optional<torch::Tensor>& final_state) {
  if (final_state.has_value() && !work.is_final) {
    final_state->copy_(work.state);
  }
}

// Runs the token-serial kernel over `work`; with `fallback_flags` defined,
// only the flagged sequences.
inline void launch_serial_prefill(
    sycl::queue& queue,
    torch::Tensor& out,
    const Activations& a,
    const torch::Tensor& cu,
    torch::Tensor& work,
    bool has_initial_state,
    const kda::PrefillCheckpoints& checkpoints,
    const torch::Tensor& fallback_flags) {
  dispatch_activation(a.q.scalar_type(), [&](auto tag) {
    using T = decltype(tag);
    auto args = make_args<T>(out, a, cu);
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
        a.shape.dim);
  });
}

#ifdef VLLM_XPU_ENABLE_XE2
// Runs the chunked pipeline into `out_dense`. Returns the per-sequence
// fallback flags when the gate can saturate its decay clamp, an undefined
// tensor otherwise.
inline torch::Tensor launch_chunk_prefill(
    sycl::queue& queue,
    torch::Tensor& out_dense,
    const Activations& a,
    const torch::Tensor& cu,
    torch::Tensor& work,
    bool has_initial_state,
    const kda::PrefillCheckpoints& checkpoints,
    int64_t num_seqs) {
  torch::Tensor fallback_flags;
  if (chunk_kda_xe2_decay_range_reachable(a.lower_bound)) {
    fallback_flags = torch::zeros(
        {num_seqs}, torch::dtype(torch::kInt32).device(a.q.device()));
  }
  std::optional<torch::Tensor> bias;
  if (a.dt_bias.has_value()) {
    bias = dense_aligned(*a.dt_bias);
  }
  // Like the Triton chunk kernels, the pipeline works on dense copies of
  // anything that is not already a dense, aligned tensor.
  chunk_kda_xe2(
      queue,
      out_dense,
      dense_aligned(a.q),
      dense_aligned(a.k),
      dense_aligned(a.v),
      dense_aligned(a.raw_g),
      make_raw_beta(a.raw_beta),
      a.a_log,
      bias.has_value() ? reinterpret_cast<const float*>(bias->data_ptr())
                       : nullptr,
      a.lower_bound,
      static_cast<float>(a.scale),
      a.use_qk_l2norm,
      cu,
      work,
      has_initial_state,
      checkpoints,
      fallback_flags.defined()
          ? reinterpret_cast<int*>(fallback_flags.data_ptr())
          : nullptr);
  return fallback_flags;
}
#endif

#ifdef VLLM_XPU_ENABLE_XE2
// The FlashKDA kernels move whole token rows with 16-byte messages, and read
// input rows via Xe2 block-2D prefetches whose pitch must cover the 64-byte
// aligned width and stay within the 24-bit pitch limit; other layouts are
// copied.
inline bool rows_aligned(const torch::Tensor& t, bool for_block2d = true) {
  const auto addr = reinterpret_cast<std::uintptr_t>(t.data_ptr());
  if (addr % 16 != 0 || t.stride(1) % 8 != 0) {
    return false;
  }
  if (!for_block2d) {
    return true;
  }
  const int64_t skew = static_cast<int64_t>(addr & 63);
  const int64_t width_bytes = skew + t.size(3) * 2;
  const int64_t pitch_bytes = t.stride(1) * 2;
  return pitch_bytes >= width_bytes && pitch_bytes <= (int64_t{1} << 24);
}

inline torch::Tensor
row_aligned(const torch::Tensor& t, bool for_block2d = true) {
  return rows_aligned(t, for_block2d) ? t
                                      : t.clone(at::MemoryFormat::Contiguous);
}

// Runs the 16-token FlashKDA pipeline, which needs no fallback.
inline void launch_flash_prefill(
    sycl::queue& queue,
    torch::Tensor& out,
    const Activations& a,
    const torch::Tensor& cu,
    torch::Tensor& work,
    bool has_initial_state,
    const kda::PrefillCheckpoints& checkpoints) {
  torch::Tensor out_rows = row_aligned(out, /*for_block2d=*/false);
  flash_kda_xe2(
      queue,
      out_rows,
      row_aligned(a.q),
      row_aligned(a.k),
      row_aligned(a.v),
      row_aligned(a.raw_g),
      make_raw_beta(a.raw_beta),
      a.a_log,
      a.dt_bias.has_value()
          ? reinterpret_cast<const float*>(a.dt_bias->data_ptr())
          : nullptr,
      a.lower_bound,
      static_cast<float>(a.scale),
      a.use_qk_l2norm,
      cu,
      work,
      has_initial_state,
      checkpoints);
  if (!out_rows.is_same(out)) {
    out.copy_(out_rows);
  }
}
#endif

// Runs the chosen backend over a non-empty batch, advancing `work` from the
// initial to the final states and writing `out` and the checkpoints.
inline void run_prefill(
    sycl::queue& queue,
    torch::Tensor& out,
    const Activations& a,
    const torch::Tensor& cu_seqlens,
    int64_t num_seqs,
    torch::Tensor& work,
    bool has_initial_state,
    const kda::PrefillCheckpoints& checkpoints,
    bool use_chunk) {
  const torch::Tensor cu =
      sanitize_cu_seqlens(queue, cu_seqlens, a.shape.tokens);
#ifdef VLLM_XPU_ENABLE_XE2
  if (use_chunk && use_flash_prefill(a.q, a.shape, a.lower_bound)) {
    launch_flash_prefill(
        queue, out, a, cu, work, has_initial_state, checkpoints);
    return;
  }
#endif
  torch::Tensor out_dense = out;
  torch::Tensor fallback_flags;
#ifdef VLLM_XPU_ENABLE_XE2
  if (use_chunk) {
    out_dense = dense_aligned(out);
    fallback_flags = launch_chunk_prefill(
        queue,
        out_dense,
        a,
        cu,
        work,
        has_initial_state,
        checkpoints,
        num_seqs);
  }
#endif
  if (!use_chunk || fallback_flags.defined()) {
    launch_serial_prefill(
        queue,
        out_dense,
        a,
        cu,
        work,
        has_initial_state,
        checkpoints,
        fallback_flags);
  }
  if (!out_dense.is_same(out)) {
    out.copy_(out_dense);
  }
}

}  // namespace kda::host
