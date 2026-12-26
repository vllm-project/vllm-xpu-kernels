#include <sycl/sycl.hpp>
#include <torch/all.h>
#include <ATen/DeviceGuard.h>

#include <optional>

#include "kda_dispatch.hpp"
#include "kda_launch.hpp"
#include "kda_prefill.hpp"
#include "kda_validation.hpp"
#include "utils.h"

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
// multiple of 64, long enough sequences, and no bounded gate steep enough to
// reach its decay clamp within one chunk) or the token-serial kernel. The
// chunked pipeline cannot represent a per-chunk log-decay below its clamp; the
// affected sequences are flagged on the device and recomputed by the
// token-serial kernel, which is always enqueued behind it with the flags as a
// filter, so no call synchronizes with the host. On BMG, bounded gates in
// [-5, 0) with head_dim 64 or 128 take the 16-token FlashKDA pipeline
// (xe_2/flash_kda_xe2.h) instead, whose tiles never reach a clamp.
// `VLLM_XPU_KDA_PREFILL_BACKEND=auto|chunk|serial` overrides the choice for
// debugging and tests; forcing `chunk` where it cannot run is an error.
//
// Index tensors (`cu_seqlens`, `ssm_state_indices`, `num_accepted_tokens`,
// `checkpoint_offsets`) are int32, as vLLM builds them. Their contents are
// checked on the device, never on the host: sequence bounds are clamped to the
// activations and made non-decreasing, and slots outside
// the state pool or spec columns outside `ssm_state_indices` act as padding.
// Writable outputs must not overlap each other or any other argument, except
// that `out` may be `v` itself and `final_state` may be `initial_state` itself.
//
// Host code layout:
//   kda_validation.hpp  shapes, dtypes, devices and aliasing rules
//   kda_dispatch.hpp    prefill backend override and selection
//   kda_launch.hpp      token-serial kernel launch, `kda_recurrent` body
//   kda_prefill.hpp     prefill work state, chunked pipelines and fallback
//
// Every check, including the backend choice, runs before the first write.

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
  using namespace kda::host;
  const at::DeviceGuard device_guard(q.device());
  const RecurrentLayout layout = check_recurrent(
      out,
      q,
      k,
      v,
      raw_g,
      raw_beta,
      A_log,
      dt_bias,
      state,
      cu_seqlens,
      ssm_state_indices,
      num_accepted_tokens);
  const float lb = resolve_lower_bound(lower_bound);
  if (layout.num_seqs == 0 || layout.shape.tokens == 0) {
    return;
  }
  const Activations acts{
      q,
      k,
      v,
      raw_g,
      raw_beta,
      A_log,
      dt_bias,
      lb,
      scale,
      use_qk_l2norm,
      layout.shape};
  run_recurrent(
      vllm::xpu::vllmGetQueue(),
      out,
      acts,
      state,
      cu_seqlens,
      ssm_state_indices,
      num_accepted_tokens,
      layout.spec);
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
  using namespace kda::host;
  const at::DeviceGuard device_guard(q.device());
  const PrefillLayout layout = check_prefill(
      out,
      q,
      k,
      v,
      raw_g,
      raw_beta,
      A_log,
      dt_bias,
      cu_seqlens,
      initial_state,
      final_state,
      checkpoint_state,
      checkpoint_offsets);
  const float lb = resolve_lower_bound(lower_bound);
  if (layout.num_seqs == 0) {
    return;
  }
  const Activations acts{
      q,
      k,
      v,
      raw_g,
      raw_beta,
      A_log,
      dt_bias,
      lb,
      scale,
      use_qk_l2norm,
      layout.shape};
  const bool use_chunk =
      layout.shape.tokens > 0 &&
      use_chunk_prefill(q, layout.shape, layout.num_seqs, acts.lower_bound);

  WorkState work = prepare_work_state(
      initial_state, final_state, layout.shape, layout.num_seqs, q.device());
  if (layout.shape.tokens > 0) {
    run_prefill(
        vllm::xpu::vllmGetQueue(),
        out,
        acts,
        cu_seqlens,
        layout.num_seqs,
        work.state,
        initial_state.has_value(),
        make_checkpoints(checkpoint_state, checkpoint_offsets),
        use_chunk);
  }
  write_back_final_state(work, final_state);
}
