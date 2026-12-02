#pragma once

// Top-k pivot by radix select, used instead of bisection when possible.

#include <sycl/sycl.hpp>

#include <cstdint>

#include "radix_select.hpp"

namespace TopkToppSamplerImpl {
namespace radix_pivot {

using vllm::radix_select::LocalAtomic;
using vllm::radix_select::order_key;

constexpr int kCapacity = 4096;

struct Slm {
  sycl::local_accessor<int, 1> hist;
  sycl::local_accessor<uint32_t, 1> keys;
  sycl::local_accessor<int, 1> misc;
  sycl::local_accessor<uint32_t, 1> small;

  void init(sycl::handler& cgh) {
    hist = sycl::local_accessor<int, 1>(
        sycl::range<1>(vllm::radix_select::kBins), cgh);
    keys = sycl::local_accessor<uint32_t, 1>(sycl::range<1>(kCapacity), cgh);
    misc = sycl::local_accessor<int, 1>(sycl::range<1>(8), cgh);
    small = sycl::local_accessor<uint32_t, 1>(
        sycl::range<1>(vllm::radix_select::kSmall), cgh);
  }
};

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
  if (k <= 0 || k > lr || vllm::radix_select::kBins % lr != 0) return false;
  if (sycl::any_of_group(group, unordered)) return false;

  auto staged_keys = [&](int n) {
    return [&, n](auto&& f) {
      for (int i = lid; i < n; i += lr)
        f(slm.keys[i]);
    };
  };
  slm.keys[lid] = order_key(thread_max);
  sycl::group_barrier(group);
  const uint32_t bound = vllm::radix_select::select<true>(
      item, slm.hist, slm.misc, slm.small, k, staged_keys(lr));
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
  const float kth = vllm::radix_select::from_order_key(
      vllm::radix_select::select<false>(
          item, slm.hist, slm.misc, slm.small, k, staged_keys(staged)));
  // Fewer than k finite logits: keep them all.
  pivot = kth == -INFINITY ? low : static_cast<double>(kth);
  return true;
}

}  // namespace radix_pivot
}  // namespace TopkToppSamplerImpl
