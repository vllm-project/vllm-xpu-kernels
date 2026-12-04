// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 (qwen4_exp) QSA sparse paged attention over a BF16 or INT8 KV cache.
//
// Each query row attends the tokens of its selected compressed blocks plus the
// causal tail of its open block:
//
//   seq_len = position + 1, visible = seq_len / ratio
//   tokens  = { b * ratio + i : b in block_ids[row][:min(visible, topk)],
//               b >= 0, 0 <= i < ratio }
//           + [visible * ratio, seq_len)
//
// with grouped-query heads, scale head_dim^-0.5, and the result multiplied by
// sigmoid(output_gate). Tokens are read through the request's block table.
//
// The work is split flash-decoding style: one work-group per (row, KV head,
// split of the row's token list), with one subgroup per query head of the GQA
// group. A work-group gathers 16-token tiles of K and V into shared local
// memory; each lane scores one token of the tile, the subgroup keeps an online
// softmax, and each lane accumulates 1/16 of the head dimension. With one
// split the kernel writes the gated output directly; otherwise a combine
// kernel merges the splits' partial results.
//
// An INT8 cache (vLLM's int8_per_token_head) holds symmetric int8 codes with
// one float32 dequant scale per (block, slot, KV head) for K and for V. Tiles
// stay int8 in SLM: K's scale multiplies the token's score and V's scale folds
// into its softmax weight, so the codes are never rounded through BF16.

#include "xpu/qwen4_exp/qwen4_exp_ops.h"

#include <ATen/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

#include "sycl_launch.h"

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kSubgroup = 16;
// Tokens per tile: one per lane of the scoring subgroup.
constexpr int kTile = kSubgroup;
constexpr int kMaxGroup = 16;
// Bytes per K/V vector load.
constexpr int kVecBytes = 16;

struct QsaAttentionParams {
  const bf16* q;
  int64_t q_row_stride;
  int64_t q_head_stride;
  const bf16* gate;
  int64_t gate_row_stride;
  int64_t gate_head_stride;
  bf16* out;
  int64_t out_row_stride;
  int64_t out_head_stride;
  const void* k;  // bf16 or int8 codes
  const void* v;
  int64_t k_block_stride;
  int64_t k_slot_stride;
  int64_t k_head_stride;
  int64_t v_block_stride;
  int64_t v_slot_stride;
  int64_t v_head_stride;
  // INT8 dequant scales, [blocks, page_size, kv_heads] float32 (else null).
  const float* k_scale;
  const float* v_scale;
  int64_t k_scale_block_stride;
  int64_t k_scale_slot_stride;
  int64_t k_scale_head_stride;
  int64_t v_scale_block_stride;
  int64_t v_scale_slot_stride;
  int64_t v_scale_head_stride;
  const int32_t* block_ids;
  int64_t block_ids_row_stride;
  int32_t block_topk;
  const int64_t* positions;
  const int32_t* block_table;
  int64_t block_table_row_stride;
  int32_t pages_per_request;
  const int32_t* token_to_req;
  int32_t page_size;
  int32_t compress_ratio;
  int32_t num_heads;
  int32_t num_kv_heads;
  int32_t group;
  int32_t num_splits;
  int32_t tiles_per_split;
  float softmax_scale;
  // Partial results, used when num_splits > 1:
  // acc [rows, heads, splits, head_dim], max/sum [rows, heads, splits, 2].
  float* partial_acc;
  float* partial_max_sum;
};

struct RowTokens {
  int64_t seq_len;
  int64_t visible;
  int64_t num_block_slots;  // min(visible, topk) * ratio
  int64_t total;            // num_block_slots + tail length
};

inline RowTokens row_tokens(const QsaAttentionParams& p, int64_t row) {
  RowTokens r{};
  const int64_t position = p.positions[row];
  r.seq_len = position + 1 > 0 ? position + 1 : 0;
  r.visible = r.seq_len / p.compress_ratio;
  const int64_t blocks =
      r.visible < p.block_topk ? r.visible : int64_t{p.block_topk};
  r.num_block_slots = blocks * p.compress_ratio;
  r.total = r.num_block_slots + (r.seq_len - r.visible * p.compress_ratio);
  return r;
}

// Logical token of slot `slot` of the row's token list, or -1 when the slot's
// block entry is unused (-1).
inline int64_t slot_token(
    const QsaAttentionParams& p,
    const RowTokens& r,
    const int32_t* row_block_ids,
    int64_t slot) {
  if (slot < r.num_block_slots) {
    const int32_t block = row_block_ids[slot / p.compress_ratio];
    if (block < 0) {
      return -1;
    }
    return int64_t{block} * p.compress_ratio + slot % p.compress_ratio;
  }
  return r.visible * p.compress_ratio + (slot - r.num_block_slots);
}

inline float sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

template <int HeadDim, typename CacheT>
class QsaSparseAttentionKernel : public vllm::xpu::SyclKernelConfigConvention {
 public:
  static constexpr bool kInt8 = std::is_same_v<CacheT, int8_t>;
  static constexpr int kDimsPerLane = HeadDim / kSubgroup;
  static constexpr int kVecElems = kVecBytes / sizeof(CacheT);
  // K rows in SLM are padded by 4 bytes so the 16 lanes scoring 16 different
  // tokens read from different banks.
  static constexpr int kKRow = HeadDim + 4 / sizeof(CacheT);

  explicit QsaSparseAttentionKernel(QsaAttentionParams params)
      : params_(params) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    q_slm_ = sycl::local_accessor<float, 1>(kMaxGroup * HeadDim, cgh);
    k_slm_ = sycl::local_accessor<CacheT, 1>(kTile * kKRow, cgh);
    v_slm_ = sycl::local_accessor<CacheT, 1>(kTile * HeadDim, cgh);
    k_scale_slm_ = sycl::local_accessor<float, 1>(kTile, cgh);
    v_scale_slm_ = sycl::local_accessor<float, 1>(kTile, cgh);
    // Element offsets of each tile slot's K and V rows; -1 = masked slot.
    k_off_slm_ = sycl::local_accessor<int64_t, 1>(kTile, cgh);
    v_off_slm_ = sycl::local_accessor<int64_t, 1>(kTile, cgh);
  }

  [[sycl::reqd_sub_group_size(kSubgroup)]] void
  operator()(sycl::nd_item<1> item) const {
    const auto& p = params_;
    const auto sg = item.get_sub_group();
    const int lane = sg.get_local_linear_id();
    const int head_in_group = sg.get_group_linear_id();
    const int tid = item.get_local_linear_id();
    const int threads = item.get_local_range(0);

    const int64_t wg = item.get_group(0);
    const int split = wg % p.num_splits;
    const int kv_head = (wg / p.num_splits) % p.num_kv_heads;
    const int64_t row = wg / (int64_t{p.num_splits} * p.num_kv_heads);
    const int head = kv_head * p.group + head_in_group;

    const RowTokens r = row_tokens(p, row);
    const int64_t tiles = (r.total + kTile - 1) / kTile;
    const int64_t tile_begin = int64_t{split} * p.tiles_per_split;
    const int64_t tile_end = sycl::min(tiles, tile_begin + p.tiles_per_split);
    const int32_t* row_block_ids = p.block_ids + row * p.block_ids_row_stride;
    const int32_t* row_pages =
        p.block_table + int64_t{p.token_to_req[row]} * p.block_table_row_stride;

    // Stage the group's queries, pre-scaled, in SLM as float.
    for (int i = tid; i < p.group * HeadDim; i += threads) {
      const int h = kv_head * p.group + i / HeadDim;
      const float qv = static_cast<float>(
          p.q[row * p.q_row_stride + h * p.q_head_stride + i % HeadDim]);
      q_slm_[i] = qv * p.softmax_scale;
    }

    float acc[kDimsPerLane];
#pragma unroll
    for (int j = 0; j < kDimsPerLane; ++j) {
      acc[j] = 0.0f;
    }
    float running_max = -std::numeric_limits<float>::infinity();
    float running_sum = 0.0f;

    for (int64_t tile = tile_begin; tile < tile_end; ++tile) {
      item.barrier(sycl::access::fence_space::local_space);
      if (tid < kTile) {
        const int64_t slot = tile * kTile + tid;
        int64_t k_off = -1;
        int64_t v_off = -1;
        if (slot < r.total) {
          const int64_t token = slot_token(p, r, row_block_ids, slot);
          if (token >= 0) {
            const int64_t page_index = token / p.page_size;
            const int64_t page = row_pages[page_index];
            const int64_t in_page = token % p.page_size;
            k_off = page * p.k_block_stride + in_page * p.k_slot_stride +
                    int64_t{kv_head} * p.k_head_stride;
            v_off = page * p.v_block_stride + in_page * p.v_slot_stride +
                    int64_t{kv_head} * p.v_head_stride;
          }
        }
        k_off_slm_[tid] = k_off;
        v_off_slm_[tid] = v_off;
        if constexpr (kInt8) {
          float k_scale = 0.0f;
          float v_scale = 0.0f;
          if (k_off >= 0) {
            const int64_t token = slot_token(p, r, row_block_ids, slot);
            const int64_t page = row_pages[token / p.page_size];
            const int64_t in_page = token % p.page_size;
            k_scale = p.k_scale
                          [page * p.k_scale_block_stride +
                           in_page * p.k_scale_slot_stride +
                           int64_t{kv_head} * p.k_scale_head_stride];
            v_scale = p.v_scale
                          [page * p.v_scale_block_stride +
                           in_page * p.v_scale_slot_stride +
                           int64_t{kv_head} * p.v_scale_head_stride];
          }
          k_scale_slm_[tid] = k_scale;
          v_scale_slm_[tid] = v_scale;
        }
      }
      item.barrier(sycl::access::fence_space::local_space);

      // Gather the tile's K and V rows, 16 bytes at a time; masked slots read
      // as zero so the arithmetic below needs no special cases.
      constexpr int kVecsPerRow = HeadDim / kVecElems;
      const CacheT* k_base = static_cast<const CacheT*>(p.k);
      const CacheT* v_base = static_cast<const CacheT*>(p.v);
      for (int i = tid; i < kTile * kVecsPerRow; i += threads) {
        const int t = i / kVecsPerRow;
        const int c = (i % kVecsPerRow) * kVecElems;
        const int64_t k_off = k_off_slm_[t];
        const int64_t v_off = v_off_slm_[t];
        sycl::vec<uint32_t, 4> kv{0u};
        sycl::vec<uint32_t, 4> vv{0u};
        if (k_off >= 0) {
          kv = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(
              k_base + k_off + c);
          vv = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(
              v_base + v_off + c);
        }
        // K rows are padded (kKRow), so they are only 4-byte aligned in SLM.
        uint32_t* k_dst = reinterpret_cast<uint32_t*>(&k_slm_[t * kKRow + c]);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          k_dst[w] = kv[w];
        }
        *reinterpret_cast<sycl::vec<uint32_t, 4>*>(&v_slm_[t * HeadDim + c]) =
            vv;
      }
      item.barrier(sycl::access::fence_space::local_space);

      // Lane `lane` scores tile slot `lane` for this subgroup's head.
      const bool valid = k_off_slm_[lane] >= 0;
      float score = 0.0f;
      const float* qh = &q_slm_[head_in_group * HeadDim];
      const CacheT* kr = &k_slm_[lane * kKRow];
      if constexpr (kInt8) {
#pragma unroll 8
        for (int d = 0; d < HeadDim; d += 4) {
          const auto k4 = sycl::bit_cast<sycl::vec<int8_t, 4>>(
              *reinterpret_cast<const uint32_t*>(kr + d));
          score += qh[d] * static_cast<float>(k4[0]) +
                   qh[d + 1] * static_cast<float>(k4[1]) +
                   qh[d + 2] * static_cast<float>(k4[2]) +
                   qh[d + 3] * static_cast<float>(k4[3]);
        }
        score *= k_scale_slm_[lane];
      } else {
#pragma unroll 8
        for (int d = 0; d < HeadDim; d += 2) {
          const sycl::vec<bf16, 2> k2 =
              *reinterpret_cast<const sycl::vec<bf16, 2>*>(kr + d);
          score += qh[d] * static_cast<float>(k2[0]) +
                   qh[d + 1] * static_cast<float>(k2[1]);
        }
      }
      if (!valid) {
        score = -std::numeric_limits<float>::infinity();
      }

      const float tile_max =
          sycl::reduce_over_group(sg, score, sycl::maximum<float>());
      if (tile_max == -std::numeric_limits<float>::infinity()) {
        continue;  // every slot of the tile is masked (uniform per subgroup)
      }
      const float new_max = sycl::fmax(running_max, tile_max);
      const float prob = valid ? sycl::exp(score - new_max) : 0.0f;
      const float correction =
          running_max == -std::numeric_limits<float>::infinity()
              ? 0.0f
              : sycl::exp(running_max - new_max);
      running_sum = running_sum * correction +
                    sycl::reduce_over_group(sg, prob, sycl::plus<float>());
      running_max = new_max;
#pragma unroll
      for (int j = 0; j < kDimsPerLane; ++j) {
        acc[j] *= correction;
      }
#pragma unroll
      for (int t = 0; t < kTile; ++t) {
        float pt = sycl::select_from_group(sg, prob, t);
        if constexpr (kInt8) {
          pt *= v_scale_slm_[t];
        }
        const CacheT* vr = &v_slm_[t * HeadDim + lane];
#pragma unroll
        for (int j = 0; j < kDimsPerLane; ++j) {
          acc[j] += pt * static_cast<float>(vr[j * kSubgroup]);
        }
      }
    }

    if (p.num_splits == 1) {
      const float inv = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
      const bf16* gate =
          p.gate + row * p.gate_row_stride + head * p.gate_head_stride;
      bf16* out = p.out + row * p.out_row_stride + head * p.out_head_stride;
#pragma unroll
      for (int j = 0; j < kDimsPerLane; ++j) {
        const int d = j * kSubgroup + lane;
        out[d] = static_cast<bf16>(
            acc[j] * inv * sigmoid(static_cast<float>(gate[d])));
      }
      return;
    }
    const int64_t part =
        (row * p.num_heads + head) * int64_t{p.num_splits} + split;
    float* part_acc = p.partial_acc + part * HeadDim;
#pragma unroll
    for (int j = 0; j < kDimsPerLane; ++j) {
      part_acc[j * kSubgroup + lane] = acc[j];
    }
    if (lane == 0) {
      p.partial_max_sum[part * 2] = running_max;
      p.partial_max_sum[part * 2 + 1] = running_sum;
    }
  }

 private:
  QsaAttentionParams params_;
  sycl::local_accessor<float, 1> q_slm_;
  sycl::local_accessor<CacheT, 1> k_slm_;
  sycl::local_accessor<CacheT, 1> v_slm_;
  sycl::local_accessor<float, 1> k_scale_slm_;
  sycl::local_accessor<float, 1> v_scale_slm_;
  sycl::local_accessor<int64_t, 1> k_off_slm_;
  sycl::local_accessor<int64_t, 1> v_off_slm_;
};

// Merges the splits of one (row, head): one subgroup, 1/16 of the head
// dimension per lane.
template <int HeadDim>
class QsaCombineSplitsKernel {
 public:
  static constexpr int kDimsPerLane = HeadDim / kSubgroup;

  explicit QsaCombineSplitsKernel(QsaAttentionParams params)
      : params_(params) {}

  [[sycl::reqd_sub_group_size(kSubgroup)]] void
  operator()(sycl::nd_item<1> item) const {
    const auto& p = params_;
    const int lane = item.get_sub_group().get_local_linear_id();
    const int64_t row_head = item.get_group(0);
    const int64_t row = row_head / p.num_heads;
    const int head = row_head % p.num_heads;
    const float* max_sum = p.partial_max_sum + row_head * p.num_splits * 2;
    const float* part_acc = p.partial_acc + row_head * p.num_splits * HeadDim;

    float global_max = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < p.num_splits; ++s) {
      if (max_sum[s * 2 + 1] > 0.0f) {
        global_max = sycl::fmax(global_max, max_sum[s * 2]);
      }
    }
    float acc[kDimsPerLane];
#pragma unroll
    for (int j = 0; j < kDimsPerLane; ++j) {
      acc[j] = 0.0f;
    }
    float total = 0.0f;
    for (int s = 0; s < p.num_splits; ++s) {
      const float sum = max_sum[s * 2 + 1];
      if (sum <= 0.0f) {
        continue;
      }
      const float w = sycl::exp(max_sum[s * 2] - global_max);
      total += sum * w;
#pragma unroll
      for (int j = 0; j < kDimsPerLane; ++j) {
        acc[j] += w * part_acc[s * HeadDim + j * kSubgroup + lane];
      }
    }
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    const bf16* gate =
        p.gate + row * p.gate_row_stride + head * p.gate_head_stride;
    bf16* out = p.out + row * p.out_row_stride + head * p.out_head_stride;
#pragma unroll
    for (int j = 0; j < kDimsPerLane; ++j) {
      const int d = j * kSubgroup + lane;
      out[d] = static_cast<bf16>(
          acc[j] * inv * sigmoid(static_cast<float>(gate[d])));
    }
  }

 private:
  QsaAttentionParams params_;
};

template <int HeadDim, typename CacheT>
void launch(
    sycl::queue& queue,
    QsaAttentionParams params,
    int64_t num_rows,
    const at::TensorOptions& float_options) {
  torch::Tensor partial_acc;
  torch::Tensor partial_max_sum;
  if (params.num_splits > 1) {
    partial_acc = torch::empty(
        {num_rows, params.num_heads, params.num_splits, HeadDim},
        float_options);
    partial_max_sum = torch::empty(
        {num_rows, params.num_heads, params.num_splits, 2}, float_options);
    params.partial_acc = partial_acc.data_ptr<float>();
    params.partial_max_sum = partial_max_sum.data_ptr<float>();
  }
  const int64_t local = int64_t{params.group} * kSubgroup;
  const int64_t groups =
      num_rows * params.num_kv_heads * int64_t{params.num_splits};
  vllm::xpu::sycl_kernel_submit(
      queue,
      sycl::nd_range<1>(sycl::range<1>(groups * local), sycl::range<1>(local)),
      QsaSparseAttentionKernel<HeadDim, CacheT>(params));
  if (params.num_splits > 1) {
    const int64_t row_heads = num_rows * params.num_heads;
    vllm::xpu::sycl_kernel_submit(
        queue,
        sycl::nd_range<1>(
            sycl::range<1>(row_heads * kSubgroup), sycl::range<1>(kSubgroup)),
        QsaCombineSplitsKernel<HeadDim>(params));
  }
}

void check_xpu(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_xpu(), name, " must be on XPU");
}

}  // namespace

void qwen4_exp_qsa_sparse_attention(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& block_ids,
    const torch::Tensor& positions,
    const torch::Tensor& block_table,
    const torch::Tensor& token_to_req,
    const torch::Tensor& output_gate,
    torch::Tensor& out,
    int64_t compress_ratio,
    const std::optional<torch::Tensor>& k_scale_cache,
    const std::optional<torch::Tensor>& v_scale_cache) {
  const auto check_input = [&q](const torch::Tensor& t, const char* name) {
    check_xpu(t, name);
    TORCH_CHECK(t.device() == q.device(), name, " must be on ", q.device());
  };
  check_input(q, "q");
  check_input(k_cache, "k_cache");
  check_input(v_cache, "v_cache");
  check_input(block_ids, "block_ids");
  check_input(positions, "positions");
  check_input(block_table, "block_table");
  check_input(token_to_req, "token_to_req");
  check_input(output_gate, "output_gate");
  check_input(out, "out");
  TORCH_CHECK(
      q.dim() == 3 && output_gate.sizes() == q.sizes() &&
          out.sizes() == q.sizes(),
      "q, output_gate and out must be [rows, heads, head_dim]");
  TORCH_CHECK(
      q.scalar_type() == at::kBFloat16 &&
          output_gate.scalar_type() == at::kBFloat16 &&
          out.scalar_type() == at::kBFloat16,
      "q, output_gate and out must be bfloat16");
  TORCH_CHECK(
      k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes(),
      "k_cache and v_cache must be [blocks, page_size, kv_heads, head_dim]");
  TORCH_CHECK(
      k_cache.scalar_type() == v_cache.scalar_type() &&
          (k_cache.scalar_type() == at::kBFloat16 ||
           k_cache.scalar_type() == at::kChar),
      "the KV cache must be bfloat16 or int8");
  const bool is_int8 = k_cache.scalar_type() == at::kChar;
  if (is_int8) {
    TORCH_CHECK(
        k_scale_cache.has_value() && v_scale_cache.has_value(),
        "an int8 KV cache needs k_scale_cache and v_scale_cache");
    for (const auto* t : {&*k_scale_cache, &*v_scale_cache}) {
      check_input(*t, "the KV scale caches");
      TORCH_CHECK(
          t->scalar_type() == at::kFloat && t->dim() == 3 &&
              t->sizes() == k_cache.sizes().slice(0, 3),
          "KV scale caches must be float32 [blocks, page_size, kv_heads]");
    }
  } else {
    TORCH_CHECK(
        !k_scale_cache.has_value() && !v_scale_cache.has_value(),
        "KV scale caches are only used with an int8 KV cache");
  }
  TORCH_CHECK(
      block_ids.dim() == 2 && block_ids.size(0) == q.size(0) &&
          block_ids.size(1) > 0 && block_ids.scalar_type() == at::kInt &&
          block_ids.stride(1) == 1,
      "block_ids must be [rows, block_topk] int32 with contiguous rows");
  TORCH_CHECK(
      positions.dim() == 1 && positions.size(0) == q.size(0) &&
          positions.scalar_type() == at::kLong && positions.stride(0) == 1,
      "positions must be one contiguous int64 entry per row");
  TORCH_CHECK(
      token_to_req.dim() == 1 && token_to_req.size(0) == q.size(0) &&
          token_to_req.scalar_type() == at::kInt && token_to_req.stride(0) == 1,
      "token_to_req must be one contiguous int32 entry per row");
  TORCH_CHECK(
      block_table.dim() == 2 && block_table.size(1) > 0 &&
          block_table.scalar_type() == at::kInt && block_table.stride(1) == 1,
      "block_table must be [requests, pages] int32 with contiguous rows");
  TORCH_CHECK(compress_ratio > 0, "compress_ratio must be positive");

  const int64_t rows = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t kv_heads = k_cache.size(2);
  TORCH_CHECK(k_cache.size(3) == head_dim, "KV cache head_dim must match q");
  TORCH_CHECK(
      kv_heads > 0 && heads % kv_heads == 0 && heads / kv_heads <= kMaxGroup,
      "heads must be a multiple of kv_heads, at most ",
      kMaxGroup,
      " query heads per KV head");
  const torch::Tensor* const dense[] = {
      &q, &output_gate, &out, &k_cache, &v_cache};
  for (const torch::Tensor* t : dense) {
    TORCH_CHECK(t->stride(-1) == 1, "the head_dim axis must be contiguous");
  }
  // 16-byte K/V row loads.
  const torch::Tensor* const caches[] = {&k_cache, &v_cache};
  for (const torch::Tensor* t : caches) {
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0 &&
            (t->stride(0) * t->element_size()) % kVecBytes == 0 &&
            (t->stride(1) * t->element_size()) % kVecBytes == 0 &&
            (t->stride(2) * t->element_size()) % kVecBytes == 0,
        "KV cache rows must be 16-byte aligned");
  }
  if (rows == 0) {
    return;
  }

  QsaAttentionParams p{};
  p.q = reinterpret_cast<const bf16*>(q.data_ptr());
  p.q_row_stride = q.stride(0);
  p.q_head_stride = q.stride(1);
  p.gate = reinterpret_cast<const bf16*>(output_gate.data_ptr());
  p.gate_row_stride = output_gate.stride(0);
  p.gate_head_stride = output_gate.stride(1);
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.out_row_stride = out.stride(0);
  p.out_head_stride = out.stride(1);
  p.k = k_cache.data_ptr();
  p.v = v_cache.data_ptr();
  if (is_int8) {
    p.k_scale = k_scale_cache->data_ptr<float>();
    p.v_scale = v_scale_cache->data_ptr<float>();
    p.k_scale_block_stride = k_scale_cache->stride(0);
    p.k_scale_slot_stride = k_scale_cache->stride(1);
    p.k_scale_head_stride = k_scale_cache->stride(2);
    p.v_scale_block_stride = v_scale_cache->stride(0);
    p.v_scale_slot_stride = v_scale_cache->stride(1);
    p.v_scale_head_stride = v_scale_cache->stride(2);
  }
  p.k_block_stride = k_cache.stride(0);
  p.k_slot_stride = k_cache.stride(1);
  p.k_head_stride = k_cache.stride(2);
  p.v_block_stride = v_cache.stride(0);
  p.v_slot_stride = v_cache.stride(1);
  p.v_head_stride = v_cache.stride(2);
  p.block_ids = block_ids.data_ptr<int32_t>();
  p.block_ids_row_stride = block_ids.stride(0);
  p.block_topk = static_cast<int32_t>(block_ids.size(1));
  p.positions = positions.data_ptr<int64_t>();
  p.block_table = block_table.data_ptr<int32_t>();
  p.block_table_row_stride = block_table.stride(0);
  p.pages_per_request = static_cast<int32_t>(block_table.size(1));
  p.token_to_req = token_to_req.data_ptr<int32_t>();
  p.page_size = static_cast<int32_t>(k_cache.size(1));
  p.compress_ratio = static_cast<int32_t>(compress_ratio);
  p.num_heads = static_cast<int32_t>(heads);
  p.num_kv_heads = static_cast<int32_t>(kv_heads);
  p.group = static_cast<int32_t>(heads / kv_heads);
  p.softmax_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  at::DeviceGuard guard(q.device());
  auto& queue = c10::xpu::getCurrentXPUStream().queue();

  // Split each row's token list so the launch fills the device; rows that
  // already fill it run unsplit and skip the combine kernel.
  const int64_t max_tokens = p.block_topk * compress_ratio + compress_ratio - 1;
  const int64_t max_tiles = (max_tokens + kTile - 1) / kTile;
  const int64_t compute_units =
      queue.get_device().get_info<sycl::info::device::max_compute_units>();
  const int64_t work_groups = rows * kv_heads;
  int64_t splits = (compute_units + work_groups - 1) / work_groups;
  splits = std::clamp<int64_t>(splits, 1, max_tiles);
  const int64_t tiles_per_split = (max_tiles + splits - 1) / splits;
  p.num_splits =
      static_cast<int32_t>((max_tiles + tiles_per_split - 1) / tiles_per_split);
  p.tiles_per_split = static_cast<int32_t>(tiles_per_split);

  const auto float_options = q.options().dtype(at::kFloat);
  const auto dispatch = [&](auto cache_tag) {
    using CacheT = decltype(cache_tag);
    switch (head_dim) {
      case 64:
        launch<64, CacheT>(queue, p, rows, float_options);
        break;
      case 128:
        launch<128, CacheT>(queue, p, rows, float_options);
        break;
      case 256:
        launch<256, CacheT>(queue, p, rows, float_options);
        break;
      default:
        TORCH_CHECK(false, "unsupported head_dim ", head_dim);
    }
  };
  if (is_int8) {
    dispatch(int8_t{});
  } else {
    dispatch(bf16{});
  }
}
