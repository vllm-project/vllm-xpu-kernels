// Virtual memory management (VMM) on PyTorch's SYCL context, for device
// buffers that grow in place, such as vLLM's extensible KV cache. Memory mapped
// here is usable by every kernel on PyTorch's queues. Mirrors the CUDA cuMem*
// API: pointers and sizes are passed as int64, and physical memory as an opaque
// int64 handle.
//
// Uses Level Zero directly since the SYCL VMM extension cannot export
// physical memory.

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <fcntl.h>
#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>

#include "xpu/ops.h"

namespace {

std::string ze_error_string(ze_result_t result) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%x", static_cast<unsigned>(result));
  return buf;
}

#define VMM_ZE_CALL(call)                       \
  do {                                          \
    ze_result_t result_ = (call);               \
    TORCH_CHECK(                                \
        result_ == ZE_RESULT_SUCCESS,           \
        #call " failed with Level Zero error ", \
        ze_error_string(result_));              \
  } while (0)

// The driver returns the same dma-buf fd on every export and never closes
// it, so it is kept here and closed with the memory.
struct PhysicalMem {
  ze_physical_mem_handle_t handle = nullptr;
  ze_context_handle_t context = nullptr;
  bool exportable = false;
  int export_fd = -1;

  PhysicalMem() = default;
  PhysicalMem(ze_physical_mem_handle_t h, ze_context_handle_t c, bool e)
      : handle(h), context(c), exportable(e) {}
  PhysicalMem(const PhysicalMem&) = delete;
  PhysicalMem& operator=(const PhysicalMem&) = delete;
  PhysicalMem(PhysicalMem&& other) noexcept { *this = std::move(other); }
  PhysicalMem& operator=(PhysicalMem&& other) noexcept {
    if (this != &other) {
      destroy();
      handle = other.handle;
      context = other.context;
      exportable = other.exportable;
      export_fd = other.export_fd;
      other.handle = nullptr;
      other.export_fd = -1;
    }
    return *this;
  }
  ~PhysicalMem() { destroy(); }

  void destroy() {
    if (export_fd >= 0) {
      close(export_fd);
      export_fd = -1;
    }
    if (handle != nullptr) {
      ze_result_t result = zePhysicalMemDestroy(context, handle);
      if (result != ZE_RESULT_SUCCESS) {
        TORCH_WARN(
            "zePhysicalMemDestroy failed with Level Zero error ",
            ze_error_string(result));
      }
      handle = nullptr;
    }
  }
};

// Physical memory objects keyed by the handle returned to Python; dropping the
// last reference releases the memory.
std::mutex g_handles_mutex;
std::unordered_map<int64_t, PhysicalMem> g_handles;
int64_t g_next_handle = 1;

ze_context_handle_t ze_context() {
  return sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
      c10::xpu::get_device_context());
}

sycl::device& vmm_device(int64_t device_index) {
  TORCH_CHECK(
      device_index >= 0 && device_index < c10::xpu::device_count(),
      "Invalid XPU device index ",
      device_index,
      ".");
  return c10::xpu::get_raw_device(static_cast<c10::DeviceIndex>(device_index));
}

ze_device_handle_t ze_device(int64_t device_index) {
  return sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
      vmm_device(device_index));
}

int64_t store_handle(PhysicalMem mem) {
  std::lock_guard<std::mutex> lock(g_handles_mutex);
  int64_t handle = g_next_handle++;
  g_handles.emplace(handle, std::move(mem));
  return handle;
}

PhysicalMem take_handle(int64_t handle) {
  std::lock_guard<std::mutex> lock(g_handles_mutex);
  auto it = g_handles.find(handle);
  TORCH_CHECK(it != g_handles.end(), "Unknown VMM handle ", handle, ".");
  PhysicalMem mem = std::move(it->second);
  g_handles.erase(it);
  return mem;
}

template <typename Fn>
void with_handle(int64_t handle, Fn&& fn) {
  std::lock_guard<std::mutex> lock(g_handles_mutex);
  auto it = g_handles.find(handle);
  TORCH_CHECK(it != g_handles.end(), "Unknown VMM handle ", handle, ".");
  fn(it->second);
}

PhysicalMem physical_mem_create(
    int64_t size,
    int64_t device_index,
    const void* ext_desc,
    bool exportable = false) {
  TORCH_CHECK(size > 0, "VMM physical memory size must be positive.");
  ze_physical_mem_desc_t desc = {};
  desc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
  desc.pNext = ext_desc;
  desc.flags = 0;
  desc.size = static_cast<size_t>(size);
  ze_physical_mem_handle_t handle = nullptr;
  ze_context_handle_t context = ze_context();
  VMM_ZE_CALL(
      zePhysicalMemCreate(context, ze_device(device_index), &desc, &handle));
  return PhysicalMem(handle, context, exportable);
}

}  // namespace

// Exportable physical memory must be a multiple of the page size L0 picks for
// its size (2 MiB for large allocations), so report the largest page size.
int64_t vmm_granularity(int64_t device_index, bool exportable) {
  auto& device = vmm_device(device_index);
  const size_t query_size =
      exportable ? device.get_info<sycl::info::device::global_mem_size>() : 1;
  size_t granularity = 0;
  VMM_ZE_CALL(zeVirtualMemQueryPageSize(
      ze_context(), ze_device(device_index), query_size, &granularity));
  return static_cast<int64_t>(granularity);
}

int64_t vmm_reserve(int64_t size) {
  TORCH_CHECK(size > 0, "VMM reservation size must be positive.");
  void* ptr = nullptr;
  VMM_ZE_CALL(zeVirtualMemReserve(
      ze_context(), nullptr, static_cast<size_t>(size), &ptr));
  return reinterpret_cast<int64_t>(ptr);
}

void vmm_free_reserved(int64_t ptr, int64_t size) {
  VMM_ZE_CALL(zeVirtualMemFree(
      ze_context(),
      reinterpret_cast<const void*>(ptr),
      static_cast<size_t>(size)));
}

int64_t vmm_create(int64_t size, int64_t device_index, bool exportable) {
  if (!exportable) {
    return store_handle(physical_mem_create(size, device_index, nullptr));
  }
  ze_external_memory_export_desc_t export_desc = {};
  export_desc.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC;
  export_desc.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
  return store_handle(
      physical_mem_create(size, device_index, &export_desc, true));
}

// Returns a CLOEXEC dup owned by the caller.
int64_t vmm_export_fd(int64_t handle) {
  int fd = -1;
  with_handle(handle, [&](PhysicalMem& mem) {
    TORCH_CHECK(
        mem.exportable,
        "VMM handle ",
        handle,
        " was not created with exportable=True.");
    if (mem.export_fd < 0) {
      ze_external_memory_export_fd_t export_fd = {};
      export_fd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD;
      export_fd.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
      export_fd.fd = -1;
      ze_physical_mem_properties_t props = {};
      props.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_PROPERTIES;
      props.pNext = &export_fd;
      VMM_ZE_CALL(zePhysicalMemGetProperties(mem.context, mem.handle, &props));
      TORCH_CHECK(
          export_fd.fd >= 0, "Level Zero returned no dma-buf descriptor.");
      mem.export_fd = export_fd.fd;
      fcntl(mem.export_fd, F_SETFD, FD_CLOEXEC);
    }
    fd = fcntl(mem.export_fd, F_DUPFD_CLOEXEC, 0);
    TORCH_CHECK(fd >= 0, "Could not duplicate the dma-buf descriptor.");
  });
  return fd;
}

// Does not take ownership of fd.
int64_t vmm_import_fd(int64_t fd, int64_t size, int64_t device_index) {
  TORCH_CHECK(fd >= 0, "Invalid file descriptor ", fd, ".");
  ze_external_memory_import_fd_t import_desc = {};
  import_desc.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD;
  import_desc.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
  import_desc.fd = static_cast<int>(fd);
  return store_handle(physical_mem_create(size, device_index, &import_desc));
}

void vmm_map(int64_t ptr, int64_t size, int64_t handle) {
  with_handle(handle, [&](PhysicalMem& mem) {
    VMM_ZE_CALL(zeVirtualMemMap(
        mem.context,
        reinterpret_cast<const void*>(ptr),
        static_cast<size_t>(size),
        mem.handle,
        0,
        ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE));
  });
}

void vmm_set_access(int64_t ptr, int64_t size, int64_t device_index) {
  // Access applies to the whole context, which spans every device.
  vmm_device(device_index);
  VMM_ZE_CALL(zeVirtualMemSetAccessAttribute(
      ze_context(),
      reinterpret_cast<const void*>(ptr),
      static_cast<size_t>(size),
      ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE));
}

void vmm_unmap(int64_t ptr, int64_t size) {
  VMM_ZE_CALL(zeVirtualMemUnmap(
      ze_context(),
      reinterpret_cast<const void*>(ptr),
      static_cast<size_t>(size)));
}

void vmm_release(int64_t handle) { take_handle(handle); }

// Wraps mapped memory as a uint8 tensor without taking ownership. The device is
// given explicitly: PyTorch cannot infer it from a VMM address, which is not a
// USM allocation.
torch::Tensor
vmm_tensor_from_ptr(int64_t ptr, int64_t num_bytes, int64_t device_index) {
  TORCH_CHECK(num_bytes >= 0, "num_bytes must be non-negative.");
  vmm_device(device_index);
  const at::Device device(
      at::kXPU, static_cast<c10::DeviceIndex>(device_index));
  return at::for_blob(reinterpret_cast<void*>(ptr), {num_bytes})
      .options(at::TensorOptions().dtype(at::kByte).device(device))
      .target_device(device)
      .deleter([](void*) {})
      .make_tensor();
}

// Like vmm_tensor_from_ptr, but the tensor owns the mapping: unmap, release
// and free happen when the last view is gone.
torch::Tensor vmm_owning_tensor(
    int64_t ptr, int64_t size, int64_t device_index, int64_t handle) {
  TORCH_CHECK(size > 0, "size must be positive.");
  TORCH_CHECK(ptr != 0, "ptr must be non-null.");
  vmm_device(device_index);
  const at::Device device(
      at::kXPU, static_cast<c10::DeviceIndex>(device_index));
  auto deleter = [size, device_index, handle](void* data) {
    const auto base = reinterpret_cast<int64_t>(data);
    try {
      c10::xpu::syncStreamsOnDevice(
          static_cast<c10::DeviceIndex>(device_index));
      vmm_unmap(base, size);
      vmm_release(handle);
      vmm_free_reserved(base, size);
    } catch (const std::exception& e) {
      TORCH_WARN("vmm_owning_tensor cleanup failed: ", e.what());
    }
  };
  return at::for_blob(reinterpret_cast<void*>(ptr), {size})
      .options(at::TensorOptions().dtype(at::kByte).device(device))
      .target_device(device)
      .deleter(std::move(deleter))
      .make_tensor();
}
