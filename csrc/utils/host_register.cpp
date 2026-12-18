#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <linux/mempolicy.h>
#include <sycl/sycl.hpp>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

#include "ops.h"
#include "utils.h"
#include "utils/mem_cpy.h"

namespace vllm {
namespace xpu {

namespace {

// Ranges registered through hostRegister, with their size, the device they
// are mapped for, and a ref count for repeated registrations of the same range.
//
// Locking: hostRegister and hostUnregister hold the lock exclusive across
// both the SYCL call and the map update; lookups hold it shared across both
// range containment and sycl::get_pointer_type(). This prevents a concurrent
// register/unregister from exposing a partially covered range as USM host.
struct Registration {
  size_t n_bytes;
  sycl::device device;
  sycl::context ctx;
  size_t ref_count;
  bool mbind_applied;
  bool usm_registered;
};
using RangeMap = std::map<uintptr_t, Registration>;

std::shared_mutex& registeredMutex() {
  static std::shared_mutex m;
  return m;
}
RangeMap& registeredRanges() {
  static RangeMap r;
  return r;
}

// Level Zero maps an external host range only into the first device of the
// ze context it is registered with. All XPU devices share one default context,
// and SYCL contexts for a device subset still get a ze context spanning every
// device, so registering through either maps the range for device 0 only.
// Registering through a ze context created for just the target device maps it
// there; the mapping is driver-global, so queues in the default context on
// that device can then access the range.
const sycl::context& deviceContext(const sycl::device& dev) {
  static std::unordered_map<sycl::device, sycl::context> contexts;
  if (auto it = contexts.find(dev); it != contexts.end()) return it->second;
  constexpr auto kL0 = sycl::backend::ext_oneapi_level_zero;
  if (dev.get_backend() != kL0) {
    return contexts.emplace(dev, vllm::xpu::vllmGetQueue().get_context())
        .first->second;
  }
  auto ze_dev = sycl::get_native<kL0>(dev);
  ze_context_desc_t desc{ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0};
  ze_context_handle_t ze_ctx = nullptr;
  if (zeContextCreateEx(
          sycl::get_native<kL0>(dev.get_platform()),
          &desc,
          1,
          &ze_dev,
          &ze_ctx) != ZE_RESULT_SUCCESS) {
    throw sycl::exception(sycl::errc::runtime, "zeContextCreateEx failed");
  }
  return contexts.emplace(dev, sycl::make_context<kL0>({ze_ctx, {dev}}))
      .first->second;
}

// A single register_host_memory call fails beyond the device's
// max_mem_alloc_size, so larger ranges are registered in page-aligned chunks
// of at most that size.
size_t chunkBytes(const sycl::device& dev) {
  const size_t page = sysconf(_SC_PAGESIZE);
  return dev.get_info<sycl::info::device::max_mem_alloc_size>() / page * page;
}

bool unregisterChunks(uintptr_t p, size_t n_bytes, const sycl::device& dev) {
  const size_t chunk = chunkBytes(dev);
  const auto& ctx = deviceContext(dev);
  bool ok = true;
  for (size_t off = 0; off < n_bytes; off += chunk) {
    try {
      syclex::unregister_host_memory(reinterpret_cast<void*>(p + off), ctx);
    } catch (const sycl::exception& e) {
      TORCH_WARN("unregister_host_memory failed (", e.what(), ")");
      ok = false;
    }
  }
  return ok;
}

// Registered ranges are userptr mappings that the driver rebinds whenever the
// kernel invalidates them. NUMA balancing keeps invalidating private anonymous
// memory, and a rebind that keeps failing bans the device's VM (DEVICE_LOST).
// An explicit MPOL_LOCAL policy places pages like the default one but takes
// the range out of NUMA balancing.
bool setMemPolicy(uintptr_t p, size_t n_bytes, int mode) {
  if (syscall(SYS_mbind, p, n_bytes, mode, nullptr, 0, 0) != 0) {
    TORCH_WARN_ONCE("xpu_host_register: mbind failed (errno ", errno, ")");
    return false;
  }
  return true;
}

bool hasOverlap(const RangeMap& ranges, uintptr_t p, size_t n_bytes) {
  if (n_bytes > std::numeric_limits<uintptr_t>::max() - p) return true;
  const uintptr_t end = p + n_bytes;
  auto next = ranges.upper_bound(p);
  if (next != ranges.end() && next->first < end) return true;
  if (next != ranges.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second.n_bytes > p) return true;
  }
  return false;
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
// allocation and maps it into the current device. On devices with
// aspect::ext_oneapi_register_host_memory, uses register_host_memory so both
// DMA transfers and GPU kernels on that device can access it directly. On
// devices without that aspect (e.g. PVC), falls back to
// prepare_for_device_copy for async DMA transfers. A range is mapped for one
// device at a time. Both ptr and n_bytes must be page-aligned.
// Returns false if unaligned or registration failed.
bool hostRegister(void* ptr, size_t n_bytes) {
  const auto page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
  const auto p = reinterpret_cast<uintptr_t>(ptr);
  if (p % page != 0 || n_bytes % page != 0) {
    TORCH_WARN(
        "xpu_host_register requires page-aligned ptr and n_bytes (page size ",
        page,
        ")");
    return false;
  }

  const auto queue = vllm::xpu::vllmGetQueue();
  const auto dev = queue.get_device();
  const bool use_usm = dev.has(sycl::aspect::ext_oneapi_register_host_memory);

  std::unique_lock<std::shared_mutex> g(registeredMutex());
  auto& ranges = registeredRanges();
  if (auto it = ranges.find(p); it != ranges.end()) {
    if (it->second.n_bytes == n_bytes && it->second.device == dev) {
      ++it->second.ref_count;
      return true;
    }
    TORCH_WARN(
        "xpu_host_register: pointer already registered with a different size "
        "or device");
    return false;
  }
  if (hasOverlap(ranges, p, n_bytes)) {
    TORCH_WARN(
        "xpu_host_register: range overlaps an existing registered range");
    return false;
  }
  if (!use_usm) {
    const bool mbind_applied = setMemPolicy(p, n_bytes, MPOL_LOCAL);
    const auto ctx = queue.get_context();
    try {
      syclex::prepare_for_device_copy(ptr, n_bytes, ctx);
    } catch (const sycl::exception& e) {
      TORCH_WARN("prepare_for_device_copy failed (", e.what(), ")");
      if (mbind_applied) setMemPolicy(p, n_bytes, MPOL_DEFAULT);
      return false;
    }
    ranges.emplace(p, Registration{n_bytes, dev, ctx, 1, mbind_applied, false});
    return true;
  }

  const size_t chunk = chunkBytes(dev);
  if (chunk == 0) return false;
  size_t done = 0;
  const bool mbind_applied = setMemPolicy(p, n_bytes, MPOL_LOCAL);
  try {
    const auto& ctx = deviceContext(dev);
    for (; done < n_bytes; done += chunk) {
      syclex::register_host_memory(
          reinterpret_cast<void*>(p + done),
          std::min(chunk, n_bytes - done),
          ctx);
    }
    ranges.emplace(p, Registration{n_bytes, dev, ctx, 1, mbind_applied, true});
  } catch (const sycl::exception& e) {
    TORCH_WARN("register_host_memory failed (", e.what(), ")");
    if (done > 0) unregisterChunks(p, done, dev);
    if (mbind_applied) setMemPolicy(p, n_bytes, MPOL_DEFAULT);
    return false;
  }
  return true;
}

// Releases a host range previously passed to hostRegister. Every command
// using the range must have completed.
bool hostUnregister(void* ptr) {
  const auto p = reinterpret_cast<uintptr_t>(ptr);
  std::unique_lock<std::shared_mutex> g(registeredMutex());
  auto& ranges = registeredRanges();
  auto it = ranges.find(p);
  if (it == ranges.end()) return false;
  if (it->second.ref_count > 1) {
    --it->second.ref_count;
    return true;
  }
  bool ok = true;
  if (it->second.usm_registered) {
    ok = unregisterChunks(p, it->second.n_bytes, it->second.device);
  } else {
    try {
      syclex::release_from_device_copy(ptr, it->second.ctx);
    } catch (const sycl::exception& e) {
      TORCH_WARN("release_from_device_copy failed (", e.what(), ")");
      ok = false;
    }
  }
  if (it->second.mbind_applied) {
    setMemPolicy(p, it->second.n_bytes, MPOL_DEFAULT);
  }
  // Erase even on failure: the range is no longer wholly registered.
  ranges.erase(it);
  return ok;
}

}  // namespace

PointerKind
classifyPointer(const void* ptr, size_t n_bytes, const sycl::queue& queue) {
  const auto p = reinterpret_cast<uintptr_t>(ptr);
  std::shared_lock<std::shared_mutex> g(registeredMutex());
  if (const auto* entry = findContaining(registeredRanges(), p)) {
    const bool ok = entry->second.device == queue.get_device() &&
                    n_bytes <= entry->second.n_bytes - (p - entry->first);
    return ok ? PointerKind::PinnedHost : PointerKind::PageableHost;
  }
  const auto type = sycl::get_pointer_type(ptr, queue.get_context());
  if (type == sycl::usm::alloc::device || type == sycl::usm::alloc::shared) {
    return PointerKind::Device;
  }
  return type == sycl::usm::alloc::host ? PointerKind::PinnedHost
                                        : PointerKind::PageableHost;
}

bool isUsmHostMemory(
    const void* ptr, size_t n_bytes, const sycl::queue& queue) {
  return classifyPointer(ptr, n_bytes, queue) == PointerKind::PinnedHost;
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
