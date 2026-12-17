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
// size, whether they went through register_host_memory, and a ref count for
// repeated registrations of the same range in one context.
//
// Locking: hostRegister and hostUnregister hold the lock exclusive across
// both the SYCL call and the map update; lookups hold it shared across both
// range containment and sycl::get_pointer_type(). This prevents a concurrent
// register/unregister from exposing a partially covered range as USM host.
struct Registration {
  size_t n_bytes;
  bool usm_host;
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

// register_host_memory maps the range into the device address space as USM
// host memory, so kernels can read it directly. It needs page-aligned bounds
// and support on every device in the context.
bool tryRegisterUsmHost(void* ptr, size_t n_bytes, const sycl::context& ctx) {
  const auto page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
  if (reinterpret_cast<uintptr_t>(ptr) % page != 0 || n_bytes % page != 0)
    return false;
  for (const auto& dev : ctx.get_devices())
    if (!dev.has(sycl::aspect::ext_oneapi_register_host_memory)) return false;
  try {
    syclex::register_host_memory(ptr, n_bytes, ctx);
  } catch (const sycl::exception& e) {
    TORCH_WARN(
        "register_host_memory failed (",
        e.what(),
        "); falling back to prepare_for_device_copy");
    return false;
  }
  return true;
}

// The SYCL counterpart of cudaHostRegister: page-locks an existing host
// allocation for the current device's SYCL context. Host memory that cannot
// be obtained from the caching host allocator -- notably a shared mmap
// region -- is otherwise pageable, which forces staged (H2D) or synchronous
// (D2H) copies. Uses register_host_memory where supported, which also makes
// the range readable by kernels, and otherwise prepare_for_device_copy, which
// only speeds up copies. Registration is scoped to the device's context, so
// each device that transfers to or from the range must register it
// separately. Returns false if registration is unsupported or failed, in
// which case transfers remain correct but slower.
bool hostRegister(void* ptr, size_t n_bytes) {
  if (ptr == nullptr || n_bytes == 0) return false;

  auto ctx = vllm::xpu::vllmGetQueue().get_context();
  const auto p = reinterpret_cast<uintptr_t>(ptr);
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

  const bool usm_host = tryRegisterUsmHost(ptr, n_bytes, ctx);
  if (!usm_host) {
    try {
      syclex::prepare_for_device_copy(ptr, n_bytes, ctx);
    } catch (const sycl::exception& e) {
      TORCH_WARN(
          "prepare_for_device_copy failed (",
          e.what(),
          "); transfers stay correct but fall back to pageable host memory");
      return false;
    }
  }
  ranges[p] = {n_bytes, usm_host, 1};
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
    if (it->second.usm_host)
      syclex::unregister_host_memory(ptr, ctx);
    else
      syclex::release_from_device_copy(ptr, ctx);
  } catch (const sycl::exception& e) {
    TORCH_WARN("host unregister failed (", e.what(), ")");
    return false;
  }
  ranges->erase(it);
  return true;
}

}  // namespace

bool isPinnedHostMemory(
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

bool isUsmHostMemory(
    const void* ptr, size_t n_bytes, const sycl::context& ctx) {
  const auto p = reinterpret_cast<uintptr_t>(ptr);
  std::shared_lock<std::shared_mutex> g(registeredMutex());
  if (const auto* ranges = findRanges(ctx)) {
    if (const auto* entry = findContaining(*ranges, p)) {
      return entry->second.usm_host &&
             n_bytes <= entry->second.n_bytes - (p - entry->first);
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
