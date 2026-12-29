// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Portions derived from FlashKDA (https://github.com/MoonshotAI/FlashKDA),
// Copyright (c) 2026 MoonshotAI
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>
#include <torch/all.h>

#include <algorithm>

#include "flash_kda_kernels_xe2.hpp"
#include "flash_kda_xe2.h"

namespace kda_flash_xe2 {
template <int D, bool Softplus, bool Checked>
class FlashKdaXe2K1Kernel;
template <int D, bool Softplus>
class FlashKdaXe2ExactKernel;
template <int D, bool Ckpt, bool Precise>
class FlashKdaXe2K2Kernel;
class FlashKdaXe2LayoutKernel;
}  // namespace kda_flash_xe2

namespace {

using namespace kda_flash_xe2;

// K1 and K2 run once per segment of global tiles: K2 resumes every sequence
// from the state the previous segment left in `state`, and the workspace
// holds one segment only, about 13.5 KiB per (tile, head) at head_dim 128.
// The round-robin tile order lets every segment advance all sequences of the
// batch. Larger segments were faster on B70 all the way to a single pass
// (fewer launches, more sequences in flight in K2), so the budget only bounds
// the scratch memory: 512 MiB is a single pass up to ~25K tokens at 24 heads.
// It is a hard cap: at very many heads segments shrink below 64 tiles, and a
// call whose single tile of all heads exceeds it runs token-serially
// (`flash_kda_xe2_segment_tiles` returns 0, checked before any write).
constexpr int64_t segment_budget_bytes = int64_t{512} << 20;
constexpr int64_t plane_alignment = 256;

int64_t align_up(int64_t value) {
  return (value + plane_alignment - 1) / plane_alignment * plane_alignment;
}

// Qt, Kt, Kr, INV' | M and Gm of one (tile, head), plus its exact-tile flag
// when the gate is `checked`.
int64_t tile_head_bytes(int64_t head_dim, bool checked) {
  return 3 * chunk * head_dim * 2 + chunk * im_width * 2 + head_dim * 4 +
         (checked ? 4 : 0);
}

// Gates the factorized L and M may not represent, see `launch_gate`.
bool checked_gate(float lower_bound) {
  return !kda_gate::use_lower_bound(lower_bound) ||
         lower_bound < flash_kda_xe2_min_lower_bound;
}

}  // namespace

int64_t flash_kda_xe2_segment_tiles(
    int64_t tile_bound,
    int64_t num_heads,
    int64_t head_dim,
    float lower_bound) {
  const int64_t per_tile =
      num_heads * tile_head_bytes(head_dim, checked_gate(lower_bound));
  return per_tile > 0 ? std::min(tile_bound, segment_budget_bytes / per_tile)
                      : tile_bound;
}

namespace {

static_assert(
    factorized_range_log2 == chunk * -flash_kda_xe2_min_lower_bound * log2e,
    "the factorized range is the one of the steepest unchecked bound");
static_assert(
    kda::checkpoint_alignment % chunk == 0,
    "prefill checkpoints must land on tile boundaries");

template <int D, bool Ckpt, bool Precise>
void launch_k2(sycl::queue& queue, const Params& p, int64_t num_seqs) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  using Shape = K2Shape<D, k2_atoms<D, Ckpt, Precise>>;
  syclex::properties props{
      syclex::sub_group_size<sub_group_size>, intelex::maximum_registers<256>};
  const int64_t groups = num_seqs * p.num_heads;
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<FlashKdaXe2K2Kernel<D, Ckpt, Precise>>(
        sycl::nd_range<1>(
            groups * Shape::work_group_size, Shape::work_group_size),
        props,
        [=](sycl::nd_item<1> item) { k2_kernel<D, Ckpt, Precise>(p, item); });
  });
}

void launch_layout(sycl::queue& queue, const Params& p, int* cnt, int* ties) {
  int* tiles = const_cast<int*>(p.tiles);
  int* off = const_cast<int*>(p.tile_offset);
  int* rank = const_cast<int*>(p.seq_rank);
  int* ranked = const_cast<int*>(p.ranked_seq);
  const int* cu = p.cu_seqlens;
  const int n = p.num_seqs;
  const int max_tiles = p.max_tiles;
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<FlashKdaXe2LayoutKernel>(
        sycl::nd_range<1>(layout_work_group_size, layout_work_group_size),
        [=](sycl::nd_item<1> item) {
          layout_kernel(
              tiles, cnt, off, rank, ranked, ties, cu, n, max_tiles, item);
        });
  });
}

template <int D, bool Softplus, bool Checked>
void launch(
    sycl::queue& queue,
    Params p,
    int64_t num_seqs,
    int64_t tile_bound,
    int64_t segment_tiles) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  syclex::properties k1_props{
      syclex::sub_group_size<sub_group_size>, intelex::maximum_registers<256>};
  for (int64_t begin = 0; begin < tile_bound; begin += segment_tiles) {
    p.tile_begin = static_cast<int>(begin);
    p.tile_end = static_cast<int>(std::min(begin + segment_tiles, tile_bound));
    const int64_t groups =
        static_cast<int64_t>(p.tile_end - p.tile_begin) * p.num_heads;
    queue.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<uint16_t, 1> kh(
          sycl::range<1>(chunk * K1Shape<D>::kh_pitch), cgh);
      cgh.parallel_for<FlashKdaXe2K1Kernel<D, Softplus, Checked>>(
          sycl::nd_range<1>(groups * sub_group_size, sub_group_size),
          k1_props,
          [=](sycl::nd_item<1> item) {
            k1_kernel<D, Softplus, Checked>(
                p, kh.get_multi_ptr<sycl::access::decorated::no>().get(), item);
          });
    });
    if constexpr (Checked) {
      queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm(
            sycl::range<1>(ExactShape<D>::slm_floats), cgh);
        cgh.parallel_for<FlashKdaXe2ExactKernel<D, Softplus>>(
            sycl::nd_range<1>(groups * sub_group_size, sub_group_size),
            k1_props,
            [=](sycl::nd_item<1> item) {
              exact_kernel<D, Softplus>(
                  p,
                  slm.get_multi_ptr<sycl::access::decorated::no>().get(),
                  item);
            });
      });
    }
    // The unbounded gates also take the precise state products.
    if (p.checkpoints.offsets != nullptr) {
      launch_k2<D, true, Checked>(queue, p, num_seqs);
    } else {
      launch_k2<D, false, Checked>(queue, p, num_seqs);
    }
  }
}

// Bounds in [-5, 0) keep every tile in the factorized range; every other
// gate needs the range check and the exact kernel.
template <int D>
void launch_gate(
    sycl::queue& queue,
    const Params& p,
    float lower_bound,
    int64_t num_seqs,
    int64_t tile_bound,
    int64_t segment_tiles) {
  if (!kda_gate::use_lower_bound(lower_bound)) {
    launch<D, true, true>(queue, p, num_seqs, tile_bound, segment_tiles);
  } else if (lower_bound < flash_kda_xe2_min_lower_bound) {
    launch<D, false, true>(queue, p, num_seqs, tile_bound, segment_tiles);
  } else {
    launch<D, false, false>(queue, p, num_seqs, tile_bound, segment_tiles);
  }
}

}  // namespace

bool flash_kda_xe2_supported(int64_t head_dim) {
  return head_dim == 64 || head_dim == 128;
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
      flash_kda_xe2_supported(head_dim),
      "flash_kda_xe2 needs head_dim 64 or 128, got ",
      head_dim);
  TORCH_CHECK(
      q.scalar_type() == at::kBFloat16, "flash_kda_xe2 needs bf16 activations");
  TORCH_CHECK(
      state.scalar_type() == at::kFloat && state.is_contiguous(),
      "flash_kda_xe2 needs a dense fp32 state");

  // The tiles of all sequences sum to at most floor((T + 15 N) / 16).
  const int64_t tile_bound = (num_tokens + (chunk - 1) * num_seqs) / chunk;
  const bool checked = checked_gate(lower_bound);
  const int64_t segment_tiles =
      flash_kda_xe2_segment_tiles(tile_bound, num_heads, head_dim, lower_bound);
  TORCH_CHECK(
      segment_tiles > 0,
      "flash_kda_xe2: one tile of ",
      num_heads,
      " heads exceeds the scratch budget");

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
  const int64_t exact_at = checked ? take(pairs * 4) : 0;
  // Every sequence has at most ceil(T / 16) tiles.
  const int64_t max_tiles = (num_tokens + chunk - 1) / chunk;
  const int64_t tiles_at = take(num_seqs * 4);
  const int64_t rank_at = take(num_seqs * 4);
  const int64_t ranked_at = take(num_seqs * 4);
  const int64_t cnt_at = take(max_tiles * 4);
  const int64_t ties_at = take(max_tiles * 4);
  const int64_t off_at = take((max_tiles + 1) * 4);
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
  p.lower_bound = lower_bound;
  p.scale = scale;
  p.l2norm = use_qk_l2norm;
  p.cu_seqlens = reinterpret_cast<const int*>(cu_seqlens.data_ptr());
  p.tiles = reinterpret_cast<int*>(base + tiles_at);
  p.tile_offset = reinterpret_cast<int*>(base + off_at);
  p.seq_rank = reinterpret_cast<int*>(base + rank_at);
  p.ranked_seq = reinterpret_cast<int*>(base + ranked_at);
  p.max_tiles = static_cast<int>(max_tiles);
  p.num_seqs = static_cast<int>(num_seqs);
  p.num_heads = static_cast<int>(num_heads);
  p.num_tokens = static_cast<int>(num_tokens);
  p.state = reinterpret_cast<float*>(state.data_ptr());
  p.state_stride = state.stride(0);
  p.has_initial_state = has_initial_state;
  p.checkpoints = checkpoints;
  p.qt = reinterpret_cast<uint16_t*>(base + qt_at);
  p.kt = reinterpret_cast<uint16_t*>(base + kt_at);
  p.kr = reinterpret_cast<uint16_t*>(base + kr_at);
  p.im = reinterpret_cast<uint16_t*>(base + im_at);
  p.gm = reinterpret_cast<float*>(base + gm_at);
  p.exact_tiles = checked ? reinterpret_cast<int*>(base + exact_at) : nullptr;

  launch_layout(
      queue,
      p,
      reinterpret_cast<int*>(base + cnt_at),
      reinterpret_cast<int*>(base + ties_at));
  if (head_dim == 128) {
    launch_gate<128>(
        queue, p, lower_bound, num_seqs, tile_bound, segment_tiles);
  } else {
    launch_gate<64>(queue, p, lower_bound, num_seqs, tile_bound, segment_tiles);
  }
}
