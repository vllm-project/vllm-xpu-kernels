// SPDX-License-Identifier: Apache-2.0
// Device-side helpers for speculative decode. Request b's q_len_b =
// min(cu_seqlens_q[b + 1] - cu_seqlens_q[b], spec_q_len) is read from device
// cu_seqlens_q, so uniform and ragged / graph-padded batches need no host sync.

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include <algorithm>
#include <limits>

#include "utils.h"

namespace FLASH_NAMESPACE {

namespace {

// Packed row ((b * num_heads_kv + kvh) * spec_q_len + j) * hg + g holds query
// head kvh * hg + g of request b's position j (j < q_len_b, else zero
// padding), the layout the native decode kernel reads with plain block loads
// (paged_decode_args_t::q_prepacked). Returns the native token row, or -1.
inline int64_t packed_token(const int* cu, int b, int j, int spec_q_len) {
  const int len = cu[b + 1] - cu[b];
  const int q_len_b = len < 0 ? 0 : (len > spec_q_len ? spec_q_len : len);
  return j < q_len_b ? int64_t{cu[b]} + j : int64_t{-1};
}

// Copy unit: 16 bytes when every row start is 16-byte aligned, else one
// element.
template <typename F>
void dispatch_unit(bool vec16, int64_t elem_size, F&& f) {
  if (vec16) {
    f(sycl::vec<uint32_t, 4>{});
  } else if (elem_size == 1) {
    f(uint8_t{});
  } else if (elem_size == 2) {
    f(uint16_t{});
  } else {
    TORCH_CHECK(elem_size == 4, "unsupported element size ", elem_size);
    f(uint32_t{});
  }
}

// 1-D launch of n work-items in 256-item work-groups.
inline sycl::nd_range<1> launch_range(int64_t n) {
  constexpr int64_t kWg = 256;
  return sycl::nd_range<1>(((n + kWg - 1) / kWg) * kWg, kWg);
}

inline bool aligned16(const void* p, int64_t a, int64_t b, int64_t c) {
  return reinterpret_cast<uintptr_t>(p) % 16 == 0 && a % 16 == 0 &&
         b % 16 == 0 && c % 16 == 0;
}

}  // namespace

// q [total_q, Hq, D] (last dim contiguous) -> q_packed [B, Hq * spec_q_len, D].
void spec_decode_pack(
    const at::Tensor& q,
    const at::Tensor& cu_seqlens_q,
    int64_t spec_q_len,
    int64_t num_heads_kv,
    at::Tensor& q_packed) {
  const int batch = static_cast<int>(cu_seqlens_q.size(0) - 1);
  if (batch <= 0) return;
  const int hkv = static_cast<int>(num_heads_kv);
  const int sq = static_cast<int>(spec_q_len);
  const int hg = static_cast<int>(q.size(1) / num_heads_kv);
  const int64_t es = q.element_size();
  const int64_t row_bytes = q.size(2) * es;
  const int64_t s0 = q.stride(0) * es;
  const int64_t s1 = q.stride(1) * es;
  const bool vec16 = aligned16(q.data_ptr(), row_bytes, s0, s1) &&
                     reinterpret_cast<uintptr_t>(q_packed.data_ptr()) % 16 == 0;
  const char* src = static_cast<const char*>(q.data_ptr());
  char* dst = static_cast<char*>(q_packed.data_ptr());
  const int* cu = cu_seqlens_q.data_ptr<int>();

  auto& queue = vllm::xpu::vllmGetQueue(q.device().index());
  dispatch_unit(vec16, es, [&](auto unit) {
    using U = decltype(unit);
    const int units = static_cast<int>(row_bytes / int64_t(sizeof(U)));
    const int rows_per_b = sq * hg;
    const int64_t n = int64_t(batch) * hkv * rows_per_b * units;
    TORCH_CHECK(n <= std::numeric_limits<int>::max(), "pack size overflow");
    queue.parallel_for(launch_range(n), [=](sycl::nd_item<1> it) {
      const int i = static_cast<int>(it.get_global_id(0));
      if (i >= n) return;
      const int r = i / units;
      const int u = i - r * units;
      const int bk = r / rows_per_b;
      const int jg = r - bk * rows_per_b;
      const int b = bk / hkv;
      const int kvh = bk - b * hkv;
      const int j = jg / hg;
      const int g = jg - j * hg;
      const int64_t t = packed_token(cu, b, j, sq);
      U* d = reinterpret_cast<U*>(dst + int64_t(r) * row_bytes) + u;
      *d = t >= 0 ? *(reinterpret_cast<const U*>(
                          src + t * s0 + int64_t(kvh * hg + g) * s1) +
                      u)
                  : U{0};
    });
  });
}

// Expanded speculative decode metadata: one single-row decode query per token
// t < total. Token t belongs to the request b with cu_seqlens_q[b] <= t <
// cu_seqlens_q[b + 1] and sees seqused_k[b] - (cu_seqlens_q[b + 1] - 1 - t)
// keys (clamped at 0); tokens past cu_seqlens_q[B] (graph padding) see none.
// Returns {cu_seqlens [total + 1] = 0..total, seqused_k [total],
// block_table [total, max_blocks] (row of the owning request)}.
std::vector<at::Tensor> spec_decode_expand_meta(
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& seqused_k,
    const at::Tensor& block_table,
    int64_t total) {
  CHECK_DEVICE(cu_seqlens_q);
  CHECK_DEVICE(seqused_k);
  CHECK_DEVICE(block_table);
  TORCH_CHECK(
      seqused_k.device() == cu_seqlens_q.device() &&
          block_table.device() == cu_seqlens_q.device(),
      "spec_decode_expand_meta expects all tensors on one device");
  TORCH_CHECK(
      cu_seqlens_q.scalar_type() == at::kInt &&
          seqused_k.scalar_type() == at::kInt &&
          block_table.scalar_type() == at::kInt,
      "spec_decode_expand_meta expects int32 tensors");
  TORCH_CHECK(cu_seqlens_q.is_contiguous() && seqused_k.is_contiguous());
  TORCH_CHECK(block_table.dim() == 2 && block_table.stride(1) == 1);
  TORCH_CHECK(
      cu_seqlens_q.dim() == 1 && cu_seqlens_q.size(0) >= 1 &&
          seqused_k.dim() == 1,
      "cu_seqlens_q and seqused_k must be 1-D, cu_seqlens_q non-empty");
  const int batch = static_cast<int>(cu_seqlens_q.size(0) - 1);
  TORCH_CHECK(
      seqused_k.size(0) >= batch && block_table.size(0) >= batch,
      "seqused_k and block_table need an entry per request");
  TORCH_CHECK(
      total >= 0 && total < std::numeric_limits<int>::max(),
      "total must be a non-negative int32");
  const int cols = static_cast<int>(block_table.size(1));
  const int64_t bt_stride = block_table.stride(0);
  auto cu_spec = at::empty({total + 1}, cu_seqlens_q.options());
  auto seq_spec = at::empty({total}, seqused_k.options());
  auto bt_spec = at::empty({total, cols}, block_table.options());
  const int* cu = cu_seqlens_q.data_ptr<int>();
  const int* kv = seqused_k.data_ptr<int>();
  const int* bt = block_table.data_ptr<int>();
  int* cu_o = cu_spec.data_ptr<int>();
  int* seq_o = seq_spec.data_ptr<int>();
  int* bt_o = bt_spec.data_ptr<int>();

  auto& queue = vllm::xpu::vllmGetQueue(cu_seqlens_q.device().index());
  queue.parallel_for(
      sycl::range<2>(size_t(total) + 1, size_t(cols > 0 ? cols : 1)),
      [=](sycl::item<2> it) {
        const int t = static_cast<int>(it[0]);
        const int c = static_cast<int>(it[1]);
        if (c == 0) cu_o[t] = t;
        if (t >= total) return;
        // First request whose end exceeds t.
        int lo = 0, hi = batch;
        while (lo < hi) {
          const int mid = (lo + hi) / 2;
          if (cu[mid + 1] > t) {
            hi = mid;
          } else {
            lo = mid + 1;
          }
        }
        const bool valid = lo < batch;
        const int b = valid ? lo : batch - 1;
        if (c == 0) {
          int keys = 0;
          if (valid && kv[b] > 0) {
            keys = kv[b] - (cu[b + 1] - 1 - t);
            keys = keys < 0 ? 0 : keys;
          }
          seq_o[t] = keys;
        }
        if (c < cols) {
          bt_o[int64_t(t) * cols + c] =
              b >= 0 ? bt[int64_t(b) * bt_stride + c] : 0;
        }
      });
  return {cu_spec, seq_spec, bt_spec};
}

}  // namespace FLASH_NAMESPACE
