#pragma once
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace vllm {
namespace xpu {

enum xpuMemcpyKind { HostToDevice, DeviceToHost, DeviceToDevice };

/**
 * @brief Performs asynchronous memory copy between host and XPU device.
 *
 * Handles data transfer in three directions: host-to-device, device-to-host,
 * and device-to-device. For host-involved transfers, supports both pinned
 * (page-locked) and pageable host memory through the caching host allocator.
 *
 * @param dst        Destination memory address (device or host pointer)
 * @param src        Source memory address (device or host pointer)
 * @param n_bytes    Number of bytes to copy
 * @param kind       Direction of memory transfer (HostToDevice, DeviceToHost,
 *                   or DeviceToDevice)
 * @param hctx       Host context pointer from caching host allocator. Required
 *                   when is_pinned is true for optimized DMA transfer; nullptr
 *                   for non-pinned memory or D2D transfers
 * @param is_pinned  Whether the host pointer is page-locked (pinned) memory.
 *                   Must be true for hctx to be valid
 */
void xpuAsyncMemcpy(
    void* dst,
    const void* src,
    size_t n_bytes,
    xpuMemcpyKind kind,
    const void* hctx,
    bool is_pinned);

// Classification of [ptr, ptr + n_bytes) for a given SYCL queue:
//   Device:       USM device or shared allocation (not host-only)
//   PinnedHost:   USM host allocation, or wholly inside one xpu_host_register
//                 range for the queue's device
//   PageableHost: any other host memory (unregistered, partly covered, or
//                 registered only for another device)
enum class PointerKind { Device, PinnedHost, PageableHost };

// Thread-safe; the answer holds at the time of the call only.
PointerKind
classifyPointer(const void* ptr, size_t n_bytes, const sycl::queue& queue);

// True if [ptr, ptr + n_bytes) is USM host memory usable by queue: either
// lying wholly inside one range registered with xpu_host_register for the
// queue's device, or (when ptr does not start inside a registered range) a USM
// host allocation in the queue's context.
// Thread-safe; the answer holds at the time of the call only.
bool isUsmHostMemory(const void* ptr, size_t n_bytes, const sycl::queue& queue);

// Values match CUmemcpySrcAccessOrder and CUresult.
constexpr int64_t kSrcAccessOrderStream = 1;
constexpr int64_t kSrcAccessOrderDuringApiCall = 2;
constexpr int64_t kSrcAccessOrderAny = 3;
constexpr int64_t kMemcpySuccess = 0;
constexpr int64_t kMemcpyErrorInvalidValue = 1;
constexpr int64_t kMemcpyErrorUnknown = 999;

/**
 * @brief cuMemcpyBatchAsync counterpart: submits N copies to the current
 *        XPU stream (or, when infer_device is true, the device inferred from
 *        the first non-zero entry's device pointer), after all work already
 *        queued on it.
 *
 * Host memory that is USM host memory, or lies wholly inside one range
 * registered with xpu_host_register for the stream's device, is copied
 * asynchronously: with kSrcAccessOrderStream or kSrcAccessOrderAny a source
 * is read when the stream reaches the copy, with kSrcAccessOrderDuringApiCall
 * during the call. Like CUDA with pageable memory, other host sources are
 * read during the call and copies to other host destinations complete before
 * the call returns. The caller owns every other pointer until the copies
 * complete.
 *
 * @param fail_idx      Index of the failing copy when the result is not
 * success.
 * @param infer_device  If true, infer the target XPU device from the first
 *                      non-zero entry's device pointer instead of using the
 *                      current device.
 * @return              kMemcpySuccess, or kMemcpyErrorInvalidValue for an
 *                      invalid src_access_order, or kMemcpyErrorUnknown if
 *                      submission failed (copies before fail_idx may have been
 *                      submitted).
 */
int64_t xpuMemcpyBatchAsync(
    const uint64_t* dst_ptrs,
    const uint64_t* src_ptrs,
    const uint64_t* sizes,
    int64_t n,
    int64_t src_access_order,
    int64_t& fail_idx,
    bool infer_device = false);

}  // namespace xpu
}  // namespace vllm
