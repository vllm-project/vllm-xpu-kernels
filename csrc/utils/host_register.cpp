#include <sycl/sycl.hpp>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <shared_mutex>

#include "ops.h"
#include "utils.h"
#include "utils/mem_cpy.h"

namespace vllm {
namespace xpu {

namespace {

// Ranges registered through hostRegister, mapped to their size and to
// whether they went through register_host_memory. Lookups take the lock
// shared, register and unregister take it exclusive.
//
// Ordering: hostRegister records a range only after registration has
// succeeded, and hostUnregister forgets it before releasing it. A lookup
// therefore never reports a range that is not page-locked at the time of the
// lookup.
struct Registration {
  size_t n_bytes;
  bool usm_host;
};
std::shared_mutex& registeredMutex() {
  static std::shared_mutex m;
  return m;
}
std::map<uintptr_t, Registration>& registeredRanges() {
  static std::map<uintptr_t, Registration> r;
  return r;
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
  {
    std::unique_lock<std::shared_mutex> g(registeredMutex());
    registeredRanges()[reinterpret_cast<uintptr_t>(ptr)] = {n_bytes, usm_host};
  }
  return true;
}

// Releases a host range previously passed to hostRegister. Every command
// using the range must have completed.
bool hostUnregister(void* ptr) {
  if (ptr == nullptr) return false;

  bool usm_host = false;
  {
    std::unique_lock<std::shared_mutex> g(registeredMutex());
    auto& ranges = registeredRanges();
    auto it = ranges.find(reinterpret_cast<uintptr_t>(ptr));
    if (it != ranges.end()) {
      usm_host = it->second.usm_host;
      ranges.erase(it);
    }
  }
  auto ctx = vllm::xpu::vllmGetQueue().get_context();
  try {
    if (usm_host)
      syclex::unregister_host_memory(ptr, ctx);
    else
      syclex::release_from_device_copy(ptr, ctx);
  } catch (const sycl::exception& e) {
    TORCH_WARN("host unregister failed (", e.what(), ")");
    return false;
  }
  return true;
}

}  // namespace

bool isHostRegistered(const void* ptr, size_t n_bytes) {
  const auto p = reinterpret_cast<uintptr_t>(ptr);
  std::shared_lock<std::shared_mutex> g(registeredMutex());
  const auto& ranges = registeredRanges();
  // Check the last range starting at or before p. Registered ranges are not
  // expected to overlap; if they do, a miss here only means a staged copy.
  auto it = ranges.upper_bound(p);
  if (it == ranges.begin()) return false;
  --it;
  const uintptr_t offset = p - it->first;
  // Whole-range containment only: a source that runs past the end of its
  // range, even into an adjacent registered range, is not reported.
  return offset < it->second.n_bytes && n_bytes <= it->second.n_bytes - offset;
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
