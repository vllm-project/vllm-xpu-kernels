#pragma once

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "../kda_common.hpp"

// Xe2 (XMX/DPAS) chunked KDA prefill, instantiated for bf16 activations.
//
// All activations are dense: q/k/v/raw_gate/out are `[1, tokens, heads, dim]`
// contiguous tensors laid out by `cu_seqlens`. `state` is a contiguous fp32
// `[batch, heads, dim, dim]` buffer, one row per sequence, holding the initial
// state on entry (ignored when `has_initial_state` is false) and the final
// state on exit.
//
// `fallback_flags` is either null or a zero-filled int32 [batch] device
// buffer. When set, every sequence whose per-chunk cumulative log-decay hit
// the clamp is flagged there and left untouched: neither its rows of `out` nor
// its state or checkpoint rows are written. The caller must then run the
// token-serial kernel on the flagged sequences (it accepts the same buffer as
// a filter), which keeps the hand-off on the device. Pass null only when
// `chunk_kda_xe2_decay_range_reachable` is false.
void chunk_kda_xe2(
    sycl::queue& queue,
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_gate,
    const kda::RawBeta& raw_beta,
    const torch::Tensor& a_log,  // [heads]
    const float* dt_bias,        // [heads * dim] or null
    // < 0 selects the bounded sigmoid gate, 0 the unbounded softplus gate.
    const float lower_bound,
    const float scale,
    const bool use_qk_l2norm,
    const torch::Tensor& cu_seqlens,
    torch::Tensor& state,
    const bool has_initial_state,
    const kda::PrefillCheckpoints& checkpoints,
    int* fallback_flags);

// True when the chunked pipeline supports this head dimension.
bool chunk_kda_xe2_supported(int64_t head_dim);

// True when the gate can drive per-chunk cumulative log-decay into the clamp.
// The bounded sigmoid gate contributes more than `lower_bound` per token, so
// over one chunk the cumsum stays above `chunk_size * lower_bound`; if that
// already sits above the floor the clamp is unreachable and the fallback
// bookkeeping can be skipped. Always true for the unbounded softplus gate.
bool chunk_kda_xe2_decay_range_reachable(float lower_bound);

// Bytes of scratch the chunked pipeline needs for the given problem.
int64_t chunk_kda_xe2_workspace_bytes(
    int64_t batch_size,
    int64_t num_actual_tokens,
    int64_t num_heads,
    int64_t head_dim,
    int64_t element_size);
