// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Portions derived from FlashKDA (https://github.com/MoonshotAI/FlashKDA),
// Copyright (c) 2026 MoonshotAI
#pragma once

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "../kda_common.hpp"

// FlashKDA-style (16-token tile) KDA prefill on Xe2 for every gate (bounded
// sigmoid or unbounded softplus); see flash_kda_kernels_xe2.hpp.
//
// q/k/v/raw_gate/out are `[1, tokens, heads, dim]` bf16 views with dense heads
// whose token rows are 16-byte aligned (pointer and token stride); `out` may
// be `v` itself. `state` is a dense fp32 `[batch, heads, dim, dim]` buffer
// holding the initial states on entry (ignored without `has_initial_state`)
// and the final states on exit; it is the only state the pipeline reads.
// `cu_seqlens` must already be clamped and non-decreasing. Nothing is
// synchronized with the host.
void flash_kda_xe2(
    sycl::queue& queue,
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_gate,
    const kda::RawBeta& raw_beta,
    const torch::Tensor& a_log,  // [heads]
    const float* dt_bias,        // [heads * dim] or null
    float lower_bound,
    float scale,
    bool use_qk_l2norm,
    const torch::Tensor& cu_seqlens,
    torch::Tensor& state,
    bool has_initial_state,
    const kda::PrefillCheckpoints& checkpoints);

// The steepest bound whose tiles the factorized intra-tile products always
// represent: 2^-G reaches 2^(16 * 5 * log2(e)) ~= 2^115.4 at -5, which leaves
// 2^12 of bf16 headroom for the key magnitude. Steeper bounds and the
// unbounded softplus gate check every (tile, head) and compute the ones out
// of that range pairwise.
constexpr float flash_kda_xe2_min_lower_bound = -5.0f;

// True when the pipeline supports this head dimension.
bool flash_kda_xe2_supported(int64_t head_dim);

// Tiles per segment for a call of at most `tile_bound` tiles: as many as fit
// the 512 MiB scratch budget (up to all of them), 0 when not even one tile
// of all heads does. Host-only arithmetic.
int64_t flash_kda_xe2_segment_tiles(
    int64_t tile_bound, int64_t num_heads, int64_t head_dim, float lower_bound);
