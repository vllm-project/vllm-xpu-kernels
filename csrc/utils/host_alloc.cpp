#include <ATen/Context.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <exception>

#include "ops.h"

namespace {

constexpr size_t kHostPageSize = 4096;

// Frees a block from xpu_host_alloc once no kernel or copy can still use it.
// The caching host allocator tracks that with events; this memory is outside
// it, so wait for the device instead. Runs from a tensor deleter and must not
// throw: if the device is unusable, leak the block rather than free memory
// that may be in use.
void hostFree(void* ptr, c10::DeviceIndex device) noexcept {
  try {
    c10::xpu::syncStreamsOnDevice(device);
    sycl::free(ptr, c10::xpu::get_device_context());
  } catch (const std::exception& e) {
    TORCH_WARN("xpu_host_alloc: leaking a host block (", e.what(), ")");
  }
}

}  // namespace

torch::Tensor xpu_host_alloc(int64_t n_bytes) {
  TORCH_CHECK(n_bytes > 0, "n_bytes must be positive, got ", n_bytes);
  // As pin_memory=True does; Tensor.is_pinned() is false before this.
  at::globalContext().lazyInitDevice(at::kXPU);
  const auto device = c10::xpu::current_device();
  // Some drivers abort the process on absurd sizes instead of returning
  // nullptr. Leave any other limit to the driver: newer ones allocate host
  // memory beyond the device's max_mem_alloc_size.
  const auto host_bytes = static_cast<uint64_t>(sysconf(_SC_PHYS_PAGES)) *
                          static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
  TORCH_CHECK(
      static_cast<uint64_t>(n_bytes) <= host_bytes,
      "Cannot allocate ",
      n_bytes,
      " bytes of USM host memory: the host has ",
      host_bytes,
      " bytes of physical memory.");
  void* ptr = sycl::aligned_alloc_host(
      kHostPageSize,
      static_cast<size_t>(n_bytes),
      c10::xpu::get_device_context());
  TORCH_CHECK(
      ptr != nullptr,
      "Failed to allocate ",
      n_bytes,
      " bytes of USM host memory. Host memory may be short, or the driver may "
      "limit a single allocation to the device's max_mem_alloc_size (",
      c10::xpu::get_raw_device(device)
          .get_info<sycl::info::device::max_mem_alloc_size>(),
      " bytes).");
  return torch::from_blob(
      ptr,
      {n_bytes},
      [device](void* p) { hostFree(p, device); },
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
}
