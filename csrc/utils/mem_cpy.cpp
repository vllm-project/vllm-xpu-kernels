#include <ATen/xpu/CachingHostAllocator.h>
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#include "ops.h"
#include "utils.h"
#include "utils/mem_cpy.h"

namespace vllm {
namespace xpu {

namespace {

inline void record_host_alloc_event_if_possible(void* ptr, const void* hctx) {
  // hctx is only valid when the host memory is actually allocated
  // by PyTorch’s XPU caching host allocator; otherwise,
  // calling recordEvent may be invalid.
  if (ptr != nullptr && hctx != nullptr) {
    at::getHostAllocator(at::kXPU)->record_event(
        ptr, const_cast<void*>(hctx), at::xpu::getCurrentXPUStream());
  }
}

inline void
memcpy_sync(sycl::queue& queue, void* dst, const void* src, size_t n_bytes) {
  queue.memcpy(dst, src, n_bytes).wait();
}

inline void
memcpy_async(sycl::queue& queue, void* dst, const void* src, size_t n_bytes) {
  queue.memcpy(dst, src, n_bytes);
}

inline void async_h2d_with_staging(
    sycl::queue& queue,
    void* dst_device,
    const void* src_host_pageable,
    size_t n_bytes) {
  auto staging = at::getHostAllocator(at::kXPU)->allocate(n_bytes);
  void* staging_ptr = staging.get();
  TORCH_CHECK(staging_ptr, "Failed to allocate pinned host memory for staging");

  std::memcpy(staging_ptr, src_host_pageable, n_bytes);

  memcpy_async(queue, dst_device, staging_ptr, n_bytes);

  // The staging buffer is managed by the allocator,
  // so record the event on it to ensure the staging buffer remains alive
  // until the DMA transfer completes.
  record_host_alloc_event_if_possible(staging_ptr, staging.get_context());
}

}  // namespace

void memcpyHostToDevice(
    void* dst,
    const void* src,
    size_t n_bytes,
    bool async,
    const void* hctx,
    bool is_pinned) {
  if (n_bytes == 0) return;

  auto& queue = vllm::xpu::vllmGetQueue();

  if (!async) {
    memcpy_sync(queue, dst, src, n_bytes);
    return;
  }

  if (is_pinned) {
    // Pinned host → device: can be transferred via direct asynchronous DMA
    memcpy_async(queue, dst, src, n_bytes);
    // Only record the event if src is pinned memory allocated
    // by the caching host allocator
    record_host_alloc_event_if_possible(const_cast<void*>(src), hctx);
    return;
  }

  // Pageable host → device: requires a staging buffer.
  async_h2d_with_staging(queue, dst, src, n_bytes);
}

void memcpyDeviceToHost(
    void* dst,
    const void* src,
    size_t n_bytes,
    bool async,
    const void* hctx,
    bool is_pinned) {
  if (n_bytes == 0) return;

  auto& queue = vllm::xpu::vllmGetQueue();

  if (!async) {
    memcpy_sync(queue, dst, src, n_bytes);
    return;
  }

  if (is_pinned) {
    // Device → pinned host: supports asynchronous copies;
    // use recordEvent to defer reuse until the copy completes
    memcpy_async(queue, dst, src, n_bytes);
    record_host_alloc_event_if_possible(dst, hctx);
    return;
  }

  // Device → pageable host: asynchronous copies are unsafe
  // unless you introduce staging plus a completion callback.
  // Async device-to-host copy to non-pinned memory is unsafe;
  // falling back to synchronous to avoid data corruption.");
  memcpy_sync(queue, dst, src, n_bytes);
}

void memcpyDeviceToDevice(
    void* dst, const void* src, size_t n_bytes, bool async) {
  if (n_bytes == 0) return;

  auto& queue = vllm::xpu::vllmGetQueue();
  if (!async) {
    memcpy_sync(queue, dst, src, n_bytes);
    return;
  }
  memcpy_async(queue, dst, src, n_bytes);
}

// The caller must specify whether the host pointer is pinned,
// and provide hctx if the pointer comes from the caching host allocator.
void xpuAsyncMemcpy(
    void* dst,
    const void* src,
    size_t n_bytes,
    xpuMemcpyKind kind,
    const void* hctx,
    bool is_pinned) {
  switch (kind) {
    case HostToDevice:
      memcpyHostToDevice(dst, src, n_bytes, /*async=*/true, hctx, is_pinned);
      break;
    case DeviceToHost:
      memcpyDeviceToHost(dst, src, n_bytes, /*async=*/true, hctx, is_pinned);
      break;
    case DeviceToDevice:
      memcpyDeviceToDevice(dst, src, n_bytes, /*async=*/true);
      break;
    default:
      TORCH_CHECK(false, "Unknown dpcpp memory kind");
  }
}

// Infer which XPU device a USM device pointer was allocated on.
// Returns the device index on success.
//
// NOTE: on Intel GPUs all XPU (sub-)devices share a single SYCL/Level-Zero
// context, so sycl::get_pointer_type() reports usm::alloc::device for a given
// device pointer against EVERY device's context.  A first-match loop over
// get_pointer_type() therefore always returns device 0, no matter which device
// actually owns the allocation.  The DeviceGuard installed by the caller would
// then flip the current device to 0 and vllmGetQueue() would return device 0's
// in-order queue -- a queue with no ordering relationship to the compute stream
// that produced/consumes the data on the true device.  For a D2H KV-cache store
// this silently defeats the stream.wait_stream(compute) fence in gpu_worker.py
// and races the copy against the still-live cache write (nondeterministic
// corruption).  Use get_pointer_device(), which returns the actual owning
// device, and map it back to the c10 device index.
static at::DeviceIndex infer_xpu_device_from_ptr(const void* device_ptr) {
  const int n_devs = c10::xpu::device_count();
  auto ctx = vllm::xpu::vllmGetQueue(0).get_context();
  sycl::device owner = sycl::get_pointer_device(device_ptr, ctx);
  for (int i = 0; i < n_devs; i++) {
    if (vllm::xpu::vllmGetQueue(i).get_device() == owner) {
      return static_cast<at::DeviceIndex>(i);
    }
  }
  TORCH_CHECK(false, "Cannot determine XPU device from pointer");
  return -1;
}

int64_t xpuMemcpyBatchAsync(
    const uint64_t* dst_ptrs,
    const uint64_t* src_ptrs,
    const uint64_t* sizes,
    int64_t n,
    int64_t src_access_order,
    int64_t& fail_idx,
    bool infer_device) {
  fail_idx = 0;
  if (src_access_order < kSrcAccessOrderStream ||
      src_access_order > kSrcAccessOrderAny) {
    return kMemcpyErrorInvalidValue;
  }
  if (n == 0) return kMemcpySuccess;

  for (int64_t i = 0; i < n; i++) {
    if (sizes[i] == 0) continue;
    if (src_ptrs[i] == 0 || dst_ptrs[i] == 0) {
      fail_idx = i;
      return kMemcpyErrorInvalidValue;
    }
  }

  std::optional<at::DeviceGuard> device_guard;
  if (infer_device) {
    bool has_nonzero = false;
    const void* device_probe = nullptr;
    for (int64_t i = 0; i < n; i++) {
      if (sizes[i] == 0) continue;
      has_nonzero = true;
      const void* first_src = reinterpret_cast<const void*>(src_ptrs[i]);
      const void* first_dst = reinterpret_cast<const void*>(dst_ptrs[i]);
      auto probe_ctx = vllm::xpu::vllmGetQueue(0).get_context();
      if (sycl::get_pointer_type(first_dst, probe_ctx) ==
          sycl::usm::alloc::device) {
        device_probe = first_dst;
      } else if (
          sycl::get_pointer_type(first_src, probe_ctx) ==
          sycl::usm::alloc::device) {
        device_probe = first_src;
      }
      break;
    }
    if (!has_nonzero) return kMemcpySuccess;
    if (device_probe != nullptr) {
      device_guard.emplace(
          at::Device(at::kXPU, infer_xpu_device_from_ptr(device_probe)));
    }
  }

  auto& queue = vllm::xpu::vllmGetQueue();

  // Host sources read during the call: pageable ones always, since the
  // device cannot write them asynchronously, and all with DURING_API_CALL.
  const bool snapshot_all = src_access_order == kSrcAccessOrderDuringApiCall;
  std::vector<uint8_t> stage_src(n), sync_dst(n);
  size_t staging_bytes = 0;
  size_t max_sync_dst_bytes = 0;
  for (int64_t i = 0; i < n; i++) {
    if (sizes[i] == 0) continue;
    const auto src_kind = classifyPointer(
        reinterpret_cast<const void*>(src_ptrs[i]), sizes[i], queue);
    const auto dst_kind = classifyPointer(
        reinterpret_cast<const void*>(dst_ptrs[i]), sizes[i], queue);
    stage_src[i] = snapshot_all ? (src_kind != PointerKind::Device)
                                : (src_kind == PointerKind::PageableHost);
    sync_dst[i] = (dst_kind == PointerKind::PageableHost);
    if (stage_src[i]) staging_bytes += sizes[i];
    if (sync_dst[i]) {
      max_sync_dst_bytes =
          std::max(max_sync_dst_bytes, static_cast<size_t>(sizes[i]));
    }
  }

  at::DataPtr staging, d2h_staging;
  char* staging_ptr = nullptr;
  char* d2h_ptr = nullptr;
  if (staging_bytes > 0) {
    staging = at::getHostAllocator(at::kXPU)->allocate(staging_bytes);
    staging_ptr = static_cast<char*>(staging.get());
    TORCH_CHECK(staging_ptr, "Failed to allocate pinned staging buffer");
  }
  if (max_sync_dst_bytes > 0) {
    d2h_staging = at::getHostAllocator(at::kXPU)->allocate(max_sync_dst_bytes);
    d2h_ptr = static_cast<char*>(d2h_staging.get());
    TORCH_CHECK(d2h_ptr, "Failed to allocate pinned D2H staging buffer");
  }

  // Snapshot all staged sources up front when there are no synchronous D2H
  // copies in the batch, avoiding interleaved CPU work during DMA submission.
  const bool pre_stage = staging_bytes > 0 && max_sync_dst_bytes == 0;
  if (pre_stage) {
    size_t offset = 0;
    for (int64_t i = 0; i < n; i++) {
      if (!stage_src[i]) continue;
      size_t size = sizes[i];
      std::memcpy(
          staging_ptr + offset,
          reinterpret_cast<const void*>(src_ptrs[i]),
          size);
      offset += size;
    }
  }

  int64_t i = 0;
  int64_t err = kMemcpySuccess;
  try {
    size_t offset = 0;
    for (; i < n; i++) {
      size_t size = sizes[i];
      if (size == 0) continue;
      const void* src = reinterpret_cast<const void*>(src_ptrs[i]);
      void* dst = reinterpret_cast<void*>(dst_ptrs[i]);
      if (stage_src[i]) {
        if (!pre_stage) {
          std::memcpy(staging_ptr + offset, src, size);
        }
        src = staging_ptr + offset;
        offset += size;
      }
      if (sync_dst[i]) {
        // Stage pageable/cross-device destinations through queue-accessible
        // host memory so DMA never targets a mapping owned by another device.
        queue.memcpy(d2h_ptr, src, size).wait();
        std::memcpy(dst, d2h_ptr, size);
      } else {
        queue.memcpy(dst, src, size);
      }
    }
  } catch (const sycl::exception&) {
    fail_idx = i;
    err = kMemcpyErrorUnknown;
  }
  // Copies already submitted may still read the staging buffer.
  record_host_alloc_event_if_possible(staging.get(), staging.get_context());
  record_host_alloc_event_if_possible(
      d2h_staging.get(), d2h_staging.get_context());
  return err;
}

}  // namespace xpu
}  // namespace vllm

enum class MemcpyKind : int64_t {
  HostToDevice = 0,
  DeviceToHost = 1,
  DeviceToDevice = 2,
};

void xpu_memcpy_sync(
    int64_t dst_ptr,
    int64_t src_ptr,
    int64_t n_bytes,
    int64_t kind,
    int64_t device) {
  TORCH_CHECK(n_bytes >= 0, "n_bytes must be non-negative");
  if (n_bytes == 0) {
    return;
  }

  if (device >= 0) {
    c10::xpu::check_device_index(static_cast<int>(device));
    c10::xpu::set_device(static_cast<int>(device));
  }

  void* dst = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_ptr));
  const void* src =
      reinterpret_cast<const void*>(static_cast<uintptr_t>(src_ptr));

  switch (static_cast<MemcpyKind>(kind)) {
    case MemcpyKind::HostToDevice:
      vllm::xpu::memcpyHostToDevice(
          dst,
          src,
          static_cast<size_t>(n_bytes),
          /*async=*/false,
          /*hctx=*/nullptr,
          /*is_pinned=*/false);
      break;
    case MemcpyKind::DeviceToHost:
      vllm::xpu::memcpyDeviceToHost(
          dst,
          src,
          static_cast<size_t>(n_bytes),
          /*async=*/false,
          /*hctx=*/nullptr,
          /*is_pinned=*/false);
      break;
    case MemcpyKind::DeviceToDevice:
      vllm::xpu::memcpyDeviceToDevice(
          dst, src, static_cast<size_t>(n_bytes), /*async=*/false);
      break;
    default:
      TORCH_CHECK(
          false, "Unsupported memcpy kind: ", kind, " (0=H2D, 1=D2H, 2=D2D)");
  }
}
