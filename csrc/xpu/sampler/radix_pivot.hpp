#pragma once

// Top-k pivot by radix select, used instead of bisection when possible.

#include <sycl/sycl.hpp>

#include <cstdint>

#include "radix_select.hpp"
#include "sycl_launch.h"

namespace TopkToppSamplerImpl {
namespace radix_pivot {

using vllm::radix_select::LocalAtomic;
using vllm::radix_select::order_key;

constexpr int kCapacity = 4096;

// Work-group scratch used by find_pivot. A kernel reports Slm::bytes() from
// sycl_ker_scratch_bytes() and builds the view with Slm::from_scratch() inside
// operator(); both go through layout(), so they cannot disagree.
struct Slm {
  int* hist;
  uint32_t* keys;
  int* misc;
  uint32_t* small;

  struct Layout {
    size_t hist_off;
    size_t keys_off;
    size_t misc_off;
    size_t small_off;
    size_t total;
  };

  static constexpr Layout layout() {
    vllm::xpu::ScratchPlan plan;
    Layout l{};
    l.hist_off = plan.add<int>(vllm::radix_select::kBins);
    l.keys_off = plan.add<uint32_t>(kCapacity);
    l.misc_off = plan.add<int>(8);
    l.small_off = plan.add<uint32_t>(vllm::radix_select::kSmall);
    l.total = plan.bytes();
    return l;
  }

  static constexpr size_t bytes() { return layout().total; }

  // Only callable from inside a kernel launched with
  // vllm::xpu::SyclKernelScratchConvention.
  static Slm from_scratch() {
    constexpr Layout l = layout();
    return Slm{
        vllm::xpu::scratch_ptr<int>(l.hist_off),
        vllm::xpu::scratch_ptr<uint32_t>(l.keys_off),
        vllm::xpu::scratch_ptr<int>(l.misc_off),
        vllm::xpu::scratch_ptr<uint32_t>(l.small_off)};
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
