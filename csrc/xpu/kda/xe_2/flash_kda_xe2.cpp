// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Portions derived from FlashKDA (https://github.com/MoonshotAI/FlashKDA),
// Copyright (c) 2026 MoonshotAI
#include <sycl/sycl.hpp>
#include <torch/all.h>

#include <algorithm>

#include "flash_kda_kernels_xe2.hpp"
#include "flash_kda_xe2.h"

namespace kda_flash_xe2 {
template <int D>
class FlashKdaXe2K1Kernel;
template <int D, int Parts>
class FlashKdaXe2K2Kernel;
class FlashKdaXe2PrefixKernel;
}  // namespace kda_flash_xe2

namespace {

using namespace kda_flash_xe2;

// Long prefills run K1 and K2 once per segment of global tiles, so the
// workspace holds one segment only: K2 resumes every sequence from the state
// the previous segment left in `state`. A segment's workspace stays below
// this budget (one tile of all heads at least).
constexpr int64_t segment_budget_bytes = int64_t{64} << 20;
constexpr int64_t plane_alignment = 256;

int64_t align_up(int64_t value) {
  return (value + plane_alignment - 1) / plane_alignment * plane_alignment;
}

// Qt, Kt, Kr, INV' | M and Gm of one (tile, head).
int64_t tile_head_bytes(int64_t head_dim) {
  return 3 * chunk * head_dim * 2 + chunk * im_width * 2 + head_dim * 4;
}

// Work-groups per (sequence, head) in K2. A head's sub-groups are
// independent, so with few heads they are spread over more Xe-cores.
int k2_parts(int64_t num_seqs, int64_t num_heads) {
  const int64_t items = num_seqs * num_heads;
  return items >= 64 ? 1 : items >= 32 ? 2 : 4;
}

template <int D, int Parts>
void launch_k2(sycl::queue& queue, const Params& p, int64_t num_seqs) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  using Shape = K2Shape<D, Parts>;
  syclex::properties props{
      syclex::sub_group_size<sub_group_size>, intelex::grf_size<256>};
  const int64_t groups = num_seqs * p.num_heads * Parts;
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<FlashKdaXe2K2Kernel<D, Parts>>(
        sycl::nd_range<1>(
            groups * Shape::work_group_size, Shape::work_group_size),
        props,
        [=](sycl::nd_item<1> item) { k2_kernel<D, Parts>(p, item); });
  });
}

void launch_prefix(sycl::queue& queue, const Params& p) {
  int* prefix = const_cast<int*>(p.prefix);
  const int* cu = p.cu_seqlens;
  const int n = p.num_seqs;
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<FlashKdaXe2PrefixKernel>(
        sycl::nd_range<1>(prefix_work_group_size, prefix_work_group_size),
        [=](sycl::nd_item<1> item) { prefix_kernel(prefix, cu, n, item); });
  });
}

template <int D>
void launch(
    sycl::queue& queue,
    Params p,
    int64_t num_seqs,
    int64_t tile_bound,
    int64_t segment_tiles) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  syclex::properties k1_props{
      syclex::sub_group_size<sub_group_size>, intelex::grf_size<256>};
  const int parts = k2_parts(num_seqs, p.num_heads);
  for (int64_t begin = 0; begin < tile_bound; begin += segment_tiles) {
    p.tile_begin = static_cast<int>(begin);
    p.tile_end = static_cast<int>(std::min(begin + segment_tiles, tile_bound));
    const int64_t groups =
        static_cast<int64_t>(p.tile_end - p.tile_begin) * p.num_heads;
    queue.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<uint16_t, 1> kh(
          sycl::range<1>(chunk * K1Shape<D>::kh_pitch), cgh);
      cgh.parallel_for<FlashKdaXe2K1Kernel<D>>(
          sycl::nd_range<1>(groups * sub_group_size, sub_group_size),
          k1_props,
          [=](sycl::nd_item<1> item) {
            k1_kernel<D>(
                p, kh.get_multi_ptr<sycl::access::decorated::no>().get(), item);
          });
    });
    if (parts == 1) {
      launch_k2<D, 1>(queue, p, num_seqs);
    } else if (parts == 2) {
      launch_k2<D, 2>(queue, p, num_seqs);
    } else {
      launch_k2<D, 4>(queue, p, num_seqs);
    }
  }
}

}  // namespace

bool flash_kda_xe2_supported(int64_t head_dim, float lower_bound) {
  return (head_dim == 64 || head_dim == 128) && lower_bound < 0.0f &&
         lower_bound >= flash_kda_xe2_min_lower_bound;
}

void flash_kda_xe2(
    sycl::queue& queue,
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& raw_gate,
    const kda::RawBeta& raw_beta,
    const torch::Tensor& a_log,
    const float* dt_bias,
    float lower_bound,
    float scale,
    bool use_qk_l2norm,
    const torch::Tensor& cu_seqlens,
    torch::Tensor& state,
    bool has_initial_state,
    const kda::PrefillCheckpoints& checkpoints) {
  const int64_t num_tokens = q.size(1);
  const int64_t num_heads = q.size(2);
  const int64_t head_dim = q.size(3);
  const int64_t num_seqs = cu_seqlens.size(0) - 1;
  TORCH_CHECK(
      flash_kda_xe2_supported(head_dim, lower_bound),
      "flash_kda_xe2 needs head_dim 64 or 128 and a gate lower bound in [",
      flash_kda_xe2_min_lower_bound,
      ", 0), got ",
      head_dim,
      " and ",
      lower_bound);
  TORCH_CHECK(
      q.scalar_type() == at::kBFloat16, "flash_kda_xe2 needs bf16 activations");
  TORCH_CHECK(
      state.scalar_type() == at::kFloat && state.is_contiguous(),
      "flash_kda_xe2 needs a dense fp32 state");

  // The tiles of all sequences sum to at most floor((T + 15 N) / 16).
  const int64_t tile_bound = (num_tokens + (chunk - 1) * num_seqs) / chunk;
  const int64_t per_tile = num_heads * tile_head_bytes(head_dim);
  const int64_t segment_tiles = std::min(
      tile_bound, std::max<int64_t>(1, segment_budget_bytes / per_tile));

  const int64_t pairs = segment_tiles * num_heads;
  int64_t offset = 0;
  auto take = [&](int64_t bytes) {
    const int64_t at = offset;
    offset = align_up(offset + bytes);
    return at;
  };
  const int64_t qt_at = take(pairs * chunk * head_dim * 2);
  const int64_t kt_at = take(pairs * chunk * head_dim * 2);
  const int64_t kr_at = take(pairs * chunk * head_dim * 2);
  const int64_t im_at = take(pairs * chunk * im_width * 2);
  const int64_t gm_at = take(pairs * head_dim * 4);
  const int64_t prefix_at = take((num_seqs + 1) * 4);
  torch::Tensor workspace =
      torch::empty({offset}, torch::dtype(torch::kUInt8).device(q.device()));
  auto* base = reinterpret_cast<char*>(workspace.data_ptr());

  Params p{};
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.out_stride = out.stride(1);
  p.q = reinterpret_cast<const uint16_t*>(q.data_ptr());
  p.q_stride = q.stride(1);
  p.k = reinterpret_cast<const uint16_t*>(k.data_ptr());
  p.k_stride = k.stride(1);
  p.v = reinterpret_cast<const uint16_t*>(v.data_ptr());
  p.v_stride = v.stride(1);
  p.gate = reinterpret_cast<const uint16_t*>(raw_gate.data_ptr());
  p.gate_stride = raw_gate.stride(1);
  p.beta = raw_beta;
  p.a_log = reinterpret_cast<const float*>(a_log.data_ptr());
  p.dt_bias = dt_bias;
  p.lower_bound_log2 = lower_bound * log2e;
  p.scale = scale;
  p.l2norm = use_qk_l2norm;
  p.cu_seqlens = reinterpret_cast<const int*>(cu_seqlens.data_ptr());
  p.prefix = reinterpret_cast<int*>(base + prefix_at);
  p.num_seqs = static_cast<int>(num_seqs);
  p.num_heads = static_cast<int>(num_heads);
  p.state = reinterpret_cast<float*>(state.data_ptr());
  p.state_stride = state.stride(0);
  p.has_initial_state = has_initial_state;
  p.checkpoints = checkpoints;
  p.qt = reinterpret_cast<uint16_t*>(base + qt_at);
  p.kt = reinterpret_cast<uint16_t*>(base + kt_at);
  p.kr = reinterpret_cast<uint16_t*>(base + kr_at);
  p.im = reinterpret_cast<uint16_t*>(base + im_at);
  p.gm = reinterpret_cast<float*>(base + gm_at);

  launch_prefix(queue, p);
  if (head_dim == 128) {
    launch<128>(queue, p, num_seqs, tile_bound, segment_tiles);
  } else {
    launch<64>(queue, p, num_seqs, tile_bound, segment_tiles);
  }
}
