#pragma once

// Work-group radix select on order-preserving 32-bit keys.

#include <sycl/sycl.hpp>

#include <cstdint>

namespace vllm {
namespace radix_select {

constexpr int kBins = 2048;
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

inline float from_order_key(uint32_t k) {
  return sycl::bit_cast<float>((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

// need-th largest key; kLower returns a lower bound. for_keys(f) calls f(key)
// for this work-item's keys. Scratch: hist[kBins], misc[8], small[kSmall].
// kThreads: the work-group size if known at compile time.
template <
    bool kLower,
    int kThreads = 0,
    typename Item,
    typename Hist,
    typename Misc,
    typename Small,
    typename ForKeys>
uint32_t select(
    const Item& item,
    const Hist& hist,
    const Misc& misc,
    const Small& small,
    int need,
    ForKeys&& for_keys) {
  auto group = item.get_group();
  const int lid = static_cast<int>(item.get_local_linear_id());
  const int lr =
      kThreads > 0 ? kThreads : static_cast<int>(item.get_local_range().size());
  constexpr int kPer = kThreads > 0 ? kBins / kThreads : 1;
  const int per = kBins / lr;
  for (int i = lid; i < kBins; i += lr)
    hist[i] = 0;
  // Group reductions do not fence local memory; order the clear before the
  // first histogram pass.
  sycl::group_barrier(group);
  uint32_t lo = 0xFFFFFFFFu, hi = 0u;
  for_keys([&](uint32_t key) {
    lo = sycl::min(lo, key);
    hi = sycl::max(hi, key);
  });
  lo = sycl::reduce_over_group(group, lo, sycl::minimum<>());
  hi = sycl::reduce_over_group(group, hi, sycl::maximum<>());
  int bits = 32 - static_cast<int>(sycl::clz(hi - lo));
  uint32_t prefix = 0, known = 0;
  while (true) {
    const int width = bits > 11 ? 11 : bits;
    const int shift = bits - width;
    const uint32_t mask = (1u << width) - 1u;
    for_keys([&](uint32_t key) {
      key -= lo;
      if ((key & known) == prefix) {
        LocalAtomic(hist[(key >> shift) & mask]).fetch_add(1);
      }
    });
    sycl::group_barrier(group);
    // Work-item t owns per bins, scanned from the top.
    auto take = [&](int i, int count, int& run) {
      if (run < need && run + count >= need) {
        misc[0] = kBins - 1 - (lid * per + i);
        misc[1] = run;
        misc[4] = count;
      }
      run += count;
    };
    if constexpr (kThreads > 0) {
      int c[kPer], sum = 0;
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        c[i] = hist[kBins - 1 - (lid * kPer + i)];
        sum += c[i];
      }
      int run = sycl::exclusive_scan_over_group(group, sum, sycl::plus<>());
#pragma unroll
      for (int i = 0; i < kPer; ++i)
        take(i, c[i], run);
    } else {
      int sum = 0;
      for (int i = 0; i < per; ++i)
        sum += hist[kBins - 1 - (lid * per + i)];
      int run = sycl::exclusive_scan_over_group(group, sum, sycl::plus<>());
      for (int i = 0; i < per; ++i)
        take(i, hist[kBins - 1 - (lid * per + i)], run);
    }
    sycl::group_barrier(group);
    const int in_bin = misc[4];
    prefix |= static_cast<uint32_t>(misc[0]) << shift;
    need -= misc[1];
    known |= mask << shift;
    bits = shift;
    if (bits == 0 || kLower) return prefix + lo;
    for (int i = lid; i < kBins; i += lr)
      hist[i] = 0;
    if (in_bin <= kSmall) {
      if (lid == 0) misc[5] = 0;
      sycl::group_barrier(group);
      for_keys([&](uint32_t key) {
        key -= lo;
        if ((key & known) == prefix) {
          small[LocalAtomic(misc[5]).fetch_add(1)] = key;
        }
      });
      sycl::group_barrier(group);
      for (int i = lid; i < in_bin; i += lr) {
        const uint32_t mine = small[i];
        int above = 0;
        for (int j = 0; j < in_bin; ++j) {
          const uint32_t other = small[j];
          above += (other > mine) | ((other == mine) & (j < i));
        }
        if (above == need - 1) misc[6] = static_cast<int>(mine);
      }
      sycl::group_barrier(group);
      return static_cast<uint32_t>(misc[6]) + lo;
    }
    sycl::group_barrier(group);
  }
}

}  // namespace radix_select
}  // namespace vllm
