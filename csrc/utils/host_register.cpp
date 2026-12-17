#include <sycl/sycl.hpp>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <utility>
#include <vector>

#include "ops.h"
#include "utils.h"
#include "utils/mem_cpy.h"

namespace vllm {
namespace xpu {

namespace {

// Ranges registered through hostRegister, tracked per SYCL context with their
// size and a ref count for repeated registrations of the same range in one
// context.
//
// Locking: hostRegister and hostUnregister hold the lock exclusive across
// both the SYCL call and the map update; lookups hold it shared across both
// range containment and sycl::get_pointer_type(). This prevents a concurrent
// register/unregister from exposing a partially covered range as USM host.
struct Registration {
  size_t n_bytes;
  size_t ref_count;
};
using RangeMap = std::map<uintptr_t, Registration>;

std::shared_mutex& registeredMutex() {
  static std::shared_mutex m;
  return m;
}
std::vector<std::pair<sycl::context, RangeMap>>& contextRanges() {
  static std::vector<std::pair<sycl::context, RangeMap>> r;
  return r;
}

RangeMap* findRanges(const sycl::context& ctx) {
  for (auto& [c, m] : contextRanges()) {
    if (c == ctx) return &m;
  }
  return nullptr;
}

RangeMap& getOrCreateRanges(const sycl::context& ctx) {
  if (auto* m = findRanges(ctx)) return *m;
  contextRanges().emplace_back(ctx, RangeMap{});
  return contextRanges().back().second;
}

const std::pair<const uintptr_t, Registration>*
findContaining(const RangeMap& ranges, uintptr_t p) {
  auto it = ranges.upper_bound(p);
  if (it == ranges.begin()) return nullptr;
  --it;
  if (p - it->first < it->second.n_bytes) return &(*it);
  return nullptr;
}

// The SYCL counterpart of cudaHostRegister: page-locks an existing host
// allocation and maps it into the current device's SYCL context as USM host
// memory via register_host_memory, so both DMA transfers and GPU kernels can
// access it directly. Both ptr and n_bytes must be page-aligned and every
// device in the context must have aspect::ext_oneapi_register_host_memory.
// Returns false if unsupported, unaligned, or registration failed.
bool hostRegister(void* ptr, size_t n_bytes) {
  if (ptr == nullptr || n_bytes == 0) return false;

  const auto page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
  const auto p = reinterpret_cast<uintptr_t>(ptr);
  if (p % page != 0 || n_bytes % page != 0) {
    TORCH_WARN(
        "xpu_host_register requires page-aligned ptr and n_bytes (page size ",
        page,
        ")");
    return false;
  }

  auto ctx = vllm::xpu::vllmGetQueue().get_context();

  std::unique_lock<std::shared_mutex> g(registeredMutex());
  auto& ranges = getOrCreateRanges(ctx);
  if (auto it = ranges.find(p); it != ranges.end()) {
    if (it->second.n_bytes == n_bytes) {
      ++it->second.ref_count;
      return true;
    }
    TORCH_WARN(
        "xpu_host_register: pointer already registered with a different size");
    return false;
  }

  try {
    syclex::register_host_memory(ptr, n_bytes, ctx);
  } catch (const sycl::exception& e) {
    TORCH_WARN("register_host_memory failed (", e.what(), ")");
    return false;
  }
  ranges[p] = {n_bytes, 1};
  return true;
}

// Releases a host range previously passed to hostRegister. Every command
// using the range must have completed.
bool hostUnregister(void* ptr) {
  if (ptr == nullptr) return false;

  auto ctx = vllm::xpu::vllmGetQueue().get_context();
  const auto p = reinterpret_cast<uintptr_t>(ptr);
  std::unique_lock<std::shared_mutex> g(registeredMutex());
  auto* ranges = findRanges(ctx);
  if (ranges == nullptr) return false;
  auto it = ranges->find(p);
  if (it == ranges->end()) return false;
  if (it->second.ref_count > 1) {
    --it->second.ref_count;
    return true;
  }
  try {
    syclex::unregister_host_memory(ptr, ctx);
  } catch (const sycl::exception& e) {
    TORCH_WARN("unregister_host_memory failed (", e.what(), ")");
    return false;
  }
  ranges->erase(it);
  return true;
}

}  // namespace

bool isUsmHostMemory(
    const void* ptr, size_t n_bytes, const sycl::context& ctx) {
  const auto p = reinterpret_cast<uintptr_t>(ptr);
  std::shared_lock<std::shared_mutex> g(registeredMutex());
  if (const auto* ranges = findRanges(ctx)) {
    if (const auto* entry = findContaining(*ranges, p)) {
      return n_bytes <= entry->second.n_bytes - (p - entry->first);
    }
  }
  return sycl::get_pointer_type(ptr, ctx) == sycl::usm::alloc::host;
}

}  // namespace xpu
}  // namespace vllm

bool xpu_host_register(int64_t ptr, int64_t n_bytes) {
  TORCH_CHECK(n_bytes >= 0, "n_bytes must be non-negative");
  if (ptr == 0 || n_bytes == 0) return false;
  return vllm::xpu::hostRegister(
      reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)),
      static_cast<size_t>(n_bytes));
}

bool xpu_host_unregister(int64_t ptr) {
  if (ptr == 0) return false;
  return vllm::xpu::hostUnregister(
      reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)));
}
