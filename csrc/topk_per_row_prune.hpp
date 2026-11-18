#pragma once

// Top-k per row (decode): a pruning bound, then radix select over the staged
// keys.

#include <sycl/sycl.hpp>

#include <cstdint>

#include "radix_select.hpp"
#include "sycl_launch.h"

namespace vllm {
namespace topk_prune {

using radix_select::LocalAtomic;
using radix_select::order_key;

constexpr int kThreads = 512;
constexpr int kSgSize = 16;
constexpr int kCapacity = 4096;

template <int T>
struct TopKPerRowPruneKernel : vllm::xpu::SyclKernelScratchConvention {
  static_assert(T >= 1 && kThreads * T <= kCapacity);

  const float* logits;
  const int* seq_lens;
  int* indices;
  int64_t stride0;
  int top_k;
  int next_n;

  // hist[kBins], cand_key[kCapacity], cand_idx[kCapacity], misc[8],
  // small[kSmall], in one work-group scratch block.
  struct ScratchLayout {
    size_t hist_off;
    size_t cand_key_off;
    size_t cand_idx_off;
    size_t misc_off;
    size_t small_off;
    size_t total;
  };

  static constexpr ScratchLayout scratch_layout() {
    vllm::xpu::ScratchPlan plan;
    ScratchLayout l{};
    l.hist_off = plan.add<int>(radix_select::kBins);
    l.cand_key_off = plan.add<uint32_t>(kCapacity);
    l.cand_idx_off = plan.add<int>(kCapacity);
    l.misc_off = plan.add<int>(8);
    l.small_off = plan.add<uint32_t>(radix_select::kSmall);
    l.total = plan.bytes();
    return l;
  }

  size_t sycl_ker_scratch_bytes() const { return scratch_layout().total; }

  // f(key, index) over this work-item's elements.
  template <typename F>
  static void for_each(const float* row, int len, int lid, F&& f) {
    const int head = static_cast<int>(
        ((16 - (reinterpret_cast<uintptr_t>(row) & 15)) & 15) / 4);
    const int lead = head < len ? head : len;
    if (lid < lead) f(order_key(row[lid]), lid);
    const int body = lead + (len - lead) / 4 * 4;
    for (int i = lead + lid * 4; i < body; i += kThreads * 4) {
      const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(row + i);
#pragma unroll
      for (int e = 0; e < 4; ++e)
        f(order_key(v[e]), i + e);
    }
    if (body + lid < len) f(order_key(row[body + lid]), body + lid);
  }

  template <bool kLower, typename ForKeys>
  uint32_t select(sycl::nd_item<1> item, int need, ForKeys&& for_keys) const {
    constexpr ScratchLayout l = scratch_layout();
    return radix_select::select<kLower, kThreads>(
        item,
        vllm::xpu::scratch_ptr<int>(l.hist_off),
        vllm::xpu::scratch_ptr<int>(l.misc_off),
        vllm::xpu::scratch_ptr<uint32_t>(l.small_off),
        need,
        for_keys);
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(kSgSize)};
  }

  void operator()(sycl::nd_item<1> item) const {
    constexpr ScratchLayout l = scratch_layout();
    uint32_t* cand_key = vllm::xpu::scratch_ptr<uint32_t>(l.cand_key_off);
    int* cand_idx = vllm::xpu::scratch_ptr<int>(l.cand_idx_off);
    int* misc = vllm::xpu::scratch_ptr<int>(l.misc_off);

    auto group = item.get_group();
    const int row_id = static_cast<int>(item.get_group(0));
    const int lid = static_cast<int>(item.get_local_linear_id());

    const int len = seq_lens[row_id / next_n] - next_n + row_id % next_n + 1;
    const float* row = logits + row_id * stride0;
    int* out = indices + static_cast<int64_t>(row_id) * top_k;

    if (len <= top_k) {
      for (int i = lid; i < top_k; i += kThreads)
        out[i] = i < len ? i : -1;
      return;
    }

    uint32_t top[T];
#pragma unroll
    for (int j = 0; j < T; ++j)
      top[j] = 0u;
    for_each(row, len, lid, [&](uint32_t key, int) {
#pragma unroll
      for (int j = 0; j < T; ++j) {
        const uint32_t hi = sycl::max(top[j], key);
        key = sycl::min(top[j], key);
        top[j] = hi;
      }
    });
#pragma unroll
    for (int j = 0; j < T; ++j)
      cand_key[lid * T + j] = top[j];
    if (lid == 0) {
      misc[2] = 0;
      misc[3] = 0;
    }
    sycl::group_barrier(group);

    auto staged_keys = [&](int n) {
      return [&, n](auto&& f) {
        for (int i = lid; i < n; i += kThreads)
          f(cand_key[i]);
      };
    };
    const uint32_t bound = select<true>(item, top_k, staged_keys(kThreads * T));

    for_each(row, len, lid, [&](uint32_t key, int i) {
      if (key >= bound) {
        const int slot = LocalAtomic(misc[2]).fetch_add(1);
        if (slot < kCapacity) {
          cand_key[slot] = key;
          cand_idx[slot] = i;
        }
      }
    });
    sycl::group_barrier(group);
    const int staged = misc[2];

    if (staged <= kCapacity) {
      const uint32_t kth = select<false>(item, top_k, staged_keys(staged));
      for (int i = lid; i < staged; i += kThreads) {
        if (cand_key[i] > kth)
          out[LocalAtomic(misc[3]).fetch_add(1)] = cand_idx[i];
      }
      sycl::group_barrier(group);
      for (int i = lid; i < staged; i += kThreads) {
        if (cand_key[i] == kth) {
          const int slot = LocalAtomic(misc[3]).fetch_add(1);
          if (slot < top_k) out[slot] = cand_idx[i];
        }
      }
      return;
    }

    // Heavy ties: select over the row.
    const uint32_t kth = select<false>(item, top_k, [&](auto&& f) {
      for_each(row, len, lid, [&](uint32_t key, int) { f(key); });
    });
    for_each(row, len, lid, [&](uint32_t key, int i) {
      if (key > kth) out[LocalAtomic(misc[3]).fetch_add(1)] = i;
    });
    sycl::group_barrier(group);
    for_each(row, len, lid, [&](uint32_t key, int i) {
      if (key == kth) {
        const int slot = LocalAtomic(misc[3]).fetch_add(1);
        if (slot < top_k) out[slot] = i;
      }
    });
  }
};

// Shapes where this path is faster.
inline bool use_for_decode(int64_t num_rows, int64_t top_k, int64_t stride1) {
  return stride1 == 1 && num_rows >= 32 && (top_k == 512 || top_k == 1024);
}

inline void launch_decode(
    sycl::queue& q,
    const float* logits,
    const int* seq_lens,
    int* indices,
    int64_t num_rows,
    int64_t stride0,
    int top_k,
    int next_n) {
  auto submit = [&](auto t_c) {
    constexpr int T = decltype(t_c)::value;
    vllm::xpu::sycl_kernel_submit(
        q,
        sycl::nd_range<1>(num_rows * kThreads, kThreads),
        TopKPerRowPruneKernel<T>{
            {}, logits, seq_lens, indices, stride0, top_k, next_n});
  };
  if (top_k == 512) {
    submit(std::integral_constant<int, 2>{});
  } else {
    submit(std::integral_constant<int, 4>{});
  }
}

}  // namespace topk_prune
}  // namespace vllm
