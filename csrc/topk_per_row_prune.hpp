#pragma once

// Top-k per row: a pruning bound, then radix select over the staged keys.

#include <sycl/sycl.hpp>

#include <cstdint>

namespace vllm {
namespace topk_prune {

constexpr int kThreads = 512;
constexpr int kSgSize = 16;
constexpr int kBins = 2048;
constexpr int kCapacity = 4096;
constexpr int kSmall = 512;

using LocalAtomic = sycl::atomic_ref<
    int,
    sycl::memory_order::relaxed,
    sycl::memory_scope::work_group,
    sycl::access::address_space::local_space>;

// Order-preserving float -> uint key.
inline uint32_t order_key(float f) {
  const uint32_t u = sycl::bit_cast<uint32_t>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <int T, bool kDecode>
struct TopKPerRowPruneKernel {
  static_assert(T >= 1 && kThreads * T <= kCapacity);

  sycl::local_accessor<int, 1> hist;
  sycl::local_accessor<uint32_t, 1> cand_key;
  sycl::local_accessor<int, 1> cand_idx;
  sycl::local_accessor<int, 1> misc;
  sycl::local_accessor<uint32_t, 1> small;
  const float* logits;
  const int* seq_lens;    // decode
  const int* row_starts;  // prefill
  const int* row_ends;    // prefill
  int* indices;
  int64_t stride0;
  int top_k;
  int next_n;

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

  // need-th largest key; kLower returns a lower bound.
  template <bool kLower, typename Range, typename Count, typename Gather>
  uint32_t select(
      sycl::nd_item<1> item,
      int need,
      Range&& range,
      Count&& count,
      Gather&& gather) const {
    auto group = item.get_group();
    const int lid = static_cast<int>(item.get_local_linear_id());
    for (int i = lid; i < kBins; i += kThreads)
      hist[i] = 0;
    uint32_t lo = 0xFFFFFFFFu, hi = 0u;
    range(lo, hi);
    lo = sycl::reduce_over_group(group, lo, sycl::minimum<>());
    hi = sycl::reduce_over_group(group, hi, sycl::maximum<>());
    int bits = 32 - static_cast<int>(sycl::clz(hi - lo));
    uint32_t prefix = 0, known = 0;
    while (true) {
      const int width = bits > 11 ? 11 : bits;
      const int shift = bits - width;
      const uint32_t mask = (1u << width) - 1u;
      count(lo, prefix, known, shift, mask);
      sycl::group_barrier(group);
      int c[4], sum = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        c[i] = hist[kBins - 1 - (lid * 4 + i)];
        sum += c[i];
      }
      int run = sycl::exclusive_scan_over_group(group, sum, sycl::plus<>());
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (run < need && run + c[i] >= need) {
          misc[0] = kBins - 1 - (lid * 4 + i);
          misc[1] = run;
          misc[4] = c[i];
        }
        run += c[i];
      }
      sycl::group_barrier(group);
      const int in_bin = misc[4];
      prefix |= static_cast<uint32_t>(misc[0]) << shift;
      need -= misc[1];
      known |= mask << shift;
      bits = shift;
      if (bits == 0 || kLower) return prefix + lo;
      for (int i = lid; i < kBins; i += kThreads)
        hist[i] = 0;
      if (in_bin <= kSmall) {
        if (lid == 0) misc[5] = 0;
        sycl::group_barrier(group);
        gather(lo, prefix, known);
        sycl::group_barrier(group);
        if (lid < in_bin) {
          const uint32_t mine = small[lid];
          int above = 0;
          for (int j = 0; j < in_bin; ++j) {
            const uint32_t other = small[j];
            above += (other > mine) | ((other == mine) & (j < lid));
          }
          if (above == need - 1) misc[6] = static_cast<int>(mine);
        }
        sycl::group_barrier(group);
        return static_cast<uint32_t>(misc[6]) + lo;
      }
      sycl::group_barrier(group);
    }
  }

  [[sycl::reqd_sub_group_size(kSgSize)]] void
  operator()(sycl::nd_item<1> item) const {
    auto group = item.get_group();
    const int row_id = static_cast<int>(item.get_group(0));
    const int lid = static_cast<int>(item.get_local_linear_id());

    int start = 0, end;
    if constexpr (kDecode) {
      end = seq_lens[row_id / next_n] - next_n + row_id % next_n + 1;
    } else {
      start = row_starts[row_id];
      end = row_ends[row_id];
    }
    const int len = end - start;
    const float* row = logits + row_id * stride0 + start;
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

    auto range_staged = [&](int n) {
      return [&, n](uint32_t& lo, uint32_t& hi) {
        for (int i = lid; i < n; i += kThreads) {
          lo = sycl::min(lo, cand_key[i]);
          hi = sycl::max(hi, cand_key[i]);
        }
      };
    };
    auto count_staged = [&](int n) {
      return [&, n](
                 uint32_t lo,
                 uint32_t prefix,
                 uint32_t known,
                 int shift,
                 uint32_t mask) {
        for (int i = lid; i < n; i += kThreads) {
          const uint32_t key = cand_key[i] - lo;
          if ((key & known) == prefix) {
            LocalAtomic(hist[(key >> shift) & mask]).fetch_add(1);
          }
        }
      };
    };
    auto gather_staged = [&](int n) {
      return [&, n](uint32_t lo, uint32_t prefix, uint32_t known) {
        for (int i = lid; i < n; i += kThreads) {
          const uint32_t key = cand_key[i] - lo;
          if ((key & known) == prefix) {
            small[LocalAtomic(misc[5]).fetch_add(1)] = key;
          }
        }
      };
    };
    const int n_union = kThreads * T;
    const uint32_t bound = select<true>(
        item,
        top_k,
        range_staged(n_union),
        count_staged(n_union),
        gather_staged(n_union));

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
      const uint32_t kth = select<false>(
          item,
          top_k,
          range_staged(staged),
          count_staged(staged),
          gather_staged(staged));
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
    const uint32_t kth = select<false>(
        item,
        top_k,
        [&](uint32_t& lo, uint32_t& hi) {
          for_each(row, len, lid, [&](uint32_t key, int) {
            lo = sycl::min(lo, key);
            hi = sycl::max(hi, key);
          });
        },
        [&](uint32_t lo,
            uint32_t prefix,
            uint32_t known,
            int shift,
            uint32_t mask) {
          for_each(row, len, lid, [&](uint32_t key, int) {
            key -= lo;
            if ((key & known) == prefix) {
              LocalAtomic(hist[(key >> shift) & mask]).fetch_add(1);
            }
          });
        },
        [&](uint32_t lo, uint32_t prefix, uint32_t known) {
          for_each(row, len, lid, [&](uint32_t key, int) {
            key -= lo;
            if ((key & known) == prefix) {
              small[LocalAtomic(misc[5]).fetch_add(1)] = key;
            }
          });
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

template <bool kDecode>
void launch(
    sycl::queue& q,
    const float* logits,
    const int* seq_lens,
    const int* row_starts,
    const int* row_ends,
    int* indices,
    int64_t num_rows,
    int64_t stride0,
    int top_k,
    int next_n) {
  auto submit = [&](auto t_c) {
    constexpr int T = decltype(t_c)::value;
    q.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<int, 1> hist(kBins, cgh);
      sycl::local_accessor<uint32_t, 1> cand_key(kCapacity, cgh);
      sycl::local_accessor<int, 1> cand_idx(kCapacity, cgh);
      sycl::local_accessor<int, 1> misc(8, cgh);
      sycl::local_accessor<uint32_t, 1> small(kSmall, cgh);
      cgh.parallel_for(
          sycl::nd_range<1>(num_rows * kThreads, kThreads),
          TopKPerRowPruneKernel<T, kDecode>{
              hist,
              cand_key,
              cand_idx,
              misc,
              small,
              logits,
              seq_lens,
              row_starts,
              row_ends,
              indices,
              stride0,
              top_k,
              next_n});
    });
  };
  if (top_k == 512) {
    submit(std::integral_constant<int, 2>{});
  } else {
    submit(std::integral_constant<int, 4>{});
  }
}

}  // namespace topk_prune
}  // namespace vllm
