#pragma once

// Top-k pivot by radix select, used instead of bisection when possible.

#include <sycl/sycl.hpp>

#include <cstdint>

namespace TopkToppSamplerImpl {
namespace radix_pivot {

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

inline float from_order_key(uint32_t k) {
  return sycl::bit_cast<float>((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

struct Slm {
  sycl::local_accessor<int, 1> hist;
  sycl::local_accessor<uint32_t, 1> keys;
  sycl::local_accessor<int, 1> misc;
  sycl::local_accessor<uint32_t, 1> small;

  void init(sycl::handler& cgh) {
    hist = sycl::local_accessor<int, 1>(sycl::range<1>(kBins), cgh);
    keys = sycl::local_accessor<uint32_t, 1>(sycl::range<1>(kCapacity), cgh);
    misc = sycl::local_accessor<int, 1>(sycl::range<1>(8), cgh);
    small = sycl::local_accessor<uint32_t, 1>(sycl::range<1>(kSmall), cgh);
  }
};

// need-th largest of slm.keys[0, n); kLower returns a lower bound.
template <bool kLower>
inline uint32_t select(sycl::nd_item<1> item, const Slm& slm, int n, int need) {
  auto group = item.get_group();
  const int lid = static_cast<int>(item.get_local_linear_id());
  const int lr = static_cast<int>(item.get_local_range(0));
  for (int i = lid; i < kBins; i += lr)
    slm.hist[i] = 0;
  uint32_t lo = 0xFFFFFFFFu, hi = 0u;
  for (int i = lid; i < n; i += lr) {
    lo = sycl::min(lo, slm.keys[i]);
    hi = sycl::max(hi, slm.keys[i]);
  }
  lo = sycl::reduce_over_group(group, lo, sycl::minimum<>());
  hi = sycl::reduce_over_group(group, hi, sycl::maximum<>());
  int bits = 32 - static_cast<int>(sycl::clz(hi - lo));
  uint32_t prefix = 0, known = 0;
  while (true) {
    const int width = bits > 11 ? 11 : bits;
    const int shift = bits - width;
    const uint32_t mask = (1u << width) - 1u;
    for (int i = lid; i < n; i += lr) {
      const uint32_t key = slm.keys[i] - lo;
      if ((key & known) == prefix) {
        LocalAtomic(slm.hist[(key >> shift) & mask]).fetch_add(1);
      }
    }
    sycl::group_barrier(group);
    const int per = kBins / lr;
    int sum = 0;
    for (int i = 0; i < per; ++i)
      sum += slm.hist[kBins - 1 - (lid * per + i)];
    int run = sycl::exclusive_scan_over_group(group, sum, sycl::plus<>());
    for (int i = 0; i < per; ++i) {
      const int c = slm.hist[kBins - 1 - (lid * per + i)];
      if (run < need && run + c >= need) {
        slm.misc[0] = kBins - 1 - (lid * per + i);
        slm.misc[1] = run;
        slm.misc[4] = c;
      }
      run += c;
    }
    sycl::group_barrier(group);
    const int in_bin = slm.misc[4];
    prefix |= static_cast<uint32_t>(slm.misc[0]) << shift;
    need -= slm.misc[1];
    known |= mask << shift;
    bits = shift;
    if (bits == 0 || kLower) return prefix + lo;
    for (int i = lid; i < kBins; i += lr)
      slm.hist[i] = 0;
    if (in_bin <= kSmall) {
      if (lid == 0) slm.misc[5] = 0;
      sycl::group_barrier(group);
      for (int i = lid; i < n; i += lr) {
        const uint32_t key = slm.keys[i] - lo;
        if ((key & known) == prefix) {
          slm.small[LocalAtomic(slm.misc[5]).fetch_add(1)] = key;
        }
      }
      sycl::group_barrier(group);
      for (int i = lid; i < in_bin; i += lr) {
        const uint32_t mine = slm.small[i];
        int above = 0;
        for (int j = 0; j < in_bin; ++j) {
          const uint32_t other = slm.small[j];
          above += (other > mine) | ((other == mine) & (j < i));
        }
        if (above == need - 1) slm.misc[6] = static_cast<int>(mine);
      }
      sycl::group_barrier(group);
      return static_cast<uint32_t>(slm.misc[6]) + lo;
    }
    sycl::group_barrier(group);
  }
}

// pivot = exact k-th largest; false means the caller bisects.
inline bool find_pivot(
    sycl::nd_item<1> item,
    const Slm& slm,
    const float* chunk,
    int handle_size,
    int k,
    float thread_max,
    bool unordered,
    double low,
    double& pivot) {
  auto group = item.get_group();
  const int lid = static_cast<int>(item.get_local_linear_id());
  const int lr = static_cast<int>(item.get_local_range(0));
  if (k <= 0 || k > lr || kBins % lr != 0) return false;
  if (sycl::any_of_group(group, unordered)) return false;

  slm.keys[lid] = order_key(thread_max);
  sycl::group_barrier(group);
  const uint32_t bound = select<true>(item, slm, lr, k);
  if (lid == 0) slm.misc[2] = 0;
  sycl::group_barrier(group);
  for (int i = 0; i < handle_size; ++i) {
    const uint32_t key = order_key(chunk[i]);
    if (key >= bound) {
      const int slot = LocalAtomic(slm.misc[2]).fetch_add(1);
      if (slot < kCapacity) slm.keys[slot] = key;
    }
  }
  sycl::group_barrier(group);
  const int staged = slm.misc[2];
  if (staged > kCapacity) return false;
  const float kth = from_order_key(select<false>(item, slm, staged, k));
  // Fewer than k finite logits: keep them all.
  pivot = kth == -INFINITY ? low : static_cast<double>(kth);
  return true;
}

}  // namespace radix_pivot
}  // namespace TopkToppSamplerImpl
