// SPDX-License-Identifier: Apache-2.0
#include "minicpm5/mono.h"

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <unistd.h>

#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#include "utils.h"

namespace vllm::minicpm5::mono {
using at::Tensor;

static void ze_check(ze_result_t value, const char* operation) {
  TORCH_CHECK(value == ZE_RESULT_SUCCESS, operation, " failed: ", int(value));
}

static bool supported_on(const c10::xpu::XPUStream& stream) {
  constexpr size_t RequiredSlm = 128 * 1024;
  const auto& queue = stream.queue();
  if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero ||
      !vllm::xpu::is_bmg(stream.device_index()) || !queue.is_in_order()) {
    return false;
  }
  const auto device = queue.get_device();
  const auto cores =
      device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      device
          .get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
  return cores == Groups &&
         device.get_info<sycl::info::device::max_work_group_size>() >= Local &&
         device.get_info<sycl::info::device::local_mem_size>() >= RequiredSlm;
}

bool supports_device(int64_t device_index) {
  if (device_index < 0 || device_index >= c10::xpu::device_count()) {
    return false;
  }
  return supported_on(
      c10::xpu::getCurrentXPUStream(
          static_cast<c10::DeviceIndex>(device_index)));
}

bool supported() {
  return c10::xpu::device_count() > 0 &&
         supported_on(c10::xpu::getCurrentXPUStream());
}

class Region : public torch::CustomClassHolder {
 public:
  explicit Region(int64_t bytes)
      : stream_(c10::xpu::getCurrentXPUStream()), bytes_(0) {
    TORCH_CHECK(
        bytes > 0 && bytes <= std::numeric_limits<int64_t>::max() - 64 &&
            supported_on(stream_) && !stream_.is_capturing(),
        "MiniCPM mono regions require Xe2 with 32 Xe cores outside capture");
    bytes_ = bytes + 64;
    health_ = at::zeros(
        {8},
        at::TensorOptions().dtype(at::kInt).device(
            at::kXPU, stream_.device_index()));
    auto& queue = stream_.queue();
    context_ = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
        queue.get_context());
    device_ = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
        queue.get_device());
    ze_device_mem_alloc_desc_t descriptor{
        ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    void* pointer = nullptr;
    ze_check(
        zeMemAllocDevice(
            context_, &descriptor, bytes_, 4096, device_, &pointer),
        "zeMemAllocDevice");
    own_ = static_cast<char*>(pointer);
    try {
      queue.memset(own_, 0, bytes_).wait_and_throw();
      cookie_ = (uint64_t(getpid()) << 32) ^ uint64_t(uintptr_t(own_)) ^
                0x9e3779b97f4a7c15ull;
      queue.memcpy(own_, &cookie_, sizeof(cookie_)).wait_and_throw();
    } catch (...) {
      zeMemFree(context_, own_);
      own_ = nullptr;
      throw;
    }
  }

  ~Region() override {
    try {
      stream_.queue().wait_and_throw();
      if (peer_) zeMemCloseIpcHandle(context_, peer_);
      if (exported_) zeMemPutIpcHandle(context_, handle_);
      if (own_) zeMemFree(context_, own_);
      if (imported_fd_ >= 0) close(imported_fd_);
    } catch (...) {
      // Retain mappings if their queue failed rather than free live storage.
    }
  }

  std::vector<int64_t> export_info() {
    check_stream();
    TORCH_CHECK(!stream_.is_capturing(), "IPC export inside graph capture");
    if (!exported_) {
      ze_check(
          zeMemGetIpcHandle(context_, own_, &handle_), "zeMemGetIpcHandle");
      exported_ = true;
    }
    uint64_t fd = 0;
    if (zeMemGetFileDescriptorFromIpcHandleExp(context_, handle_, &fd) !=
        ZE_RESULT_SUCCESS) {
      int32_t value;
      std::memcpy(&value, handle_.data, sizeof(value));
      fd = value;
    }
    std::vector<int64_t> result{
        1,
        getpid(),
        int64_t(fd),
        int64_t(bytes_),
        int64_t(uint32_t(cookie_)),
        int64_t(uint32_t(cookie_ >> 32))};
    uint32_t words[ZE_MAX_IPC_HANDLE_SIZE / 4];
    std::memcpy(words, handle_.data, sizeof(words));
    for (auto word : words)
      result.push_back(word);
    return result;
  }

  void open(const std::vector<int64_t>& info, int64_t fd) {
    check_stream();
    TORCH_CHECK(
        !stream_.is_capturing() && !peer_ && fd >= 0 &&
            fd <= std::numeric_limits<int32_t>::max() &&
            info.size() == 6 + ZE_MAX_IPC_HANDLE_SIZE / 4 && info[0] == 1 &&
            info[3] == bytes_ && info[1] != getpid(),
        "invalid MiniCPM peer IPC info");
    ze_ipc_mem_handle_t handle{};
    uint32_t words[ZE_MAX_IPC_HANDLE_SIZE / 4];
    for (size_t i = 0; i < ZE_MAX_IPC_HANDLE_SIZE / 4; ++i)
      words[i] = uint32_t(info[6 + i]);
    std::memcpy(handle.data, words, sizeof(words));
    const int32_t local = fd;
    std::memcpy(handle.data, &local, sizeof(local));
    // The exported Intel handle can embed the exporter PID alongside its fd.
    for (size_t i = 1; i < ZE_MAX_IPC_HANDLE_SIZE / 4; ++i)
      if (words[i] == uint32_t(info[1])) words[i] = uint32_t(getpid());
    std::memcpy(handle.data + 4, words + 1, sizeof(words) - 4);
    void* pointer = nullptr;
    ze_check(
        zeMemOpenIpcHandle(context_, device_, handle, 0, &pointer),
        "zeMemOpenIpcHandle");
    const uint64_t expected =
        uint32_t(info[4]) | (uint64_t(uint32_t(info[5])) << 32);
    auto& queue = stream_.queue();
    uint64_t* readback = nullptr;
    try {
      readback = sycl::malloc_shared<uint64_t>(1, queue);
      TORCH_CHECK(readback, "peer IPC cookie readback allocation failed");
      // Validate the actual device load used by the mailbox protocol. A SYCL
      // memcpy can select a copy engine that cannot access the imported peer.
      queue
          .single_task(
              [=]() { readback[0] = *static_cast<const uint64_t*>(pointer); })
          .wait_and_throw();
      const uint64_t actual = readback[0];
      sycl::free(readback, queue);
      readback = nullptr;
      TORCH_CHECK(actual == expected, "peer IPC cookie mismatch");
    } catch (...) {
      if (readback) sycl::free(readback, queue);
      zeMemCloseIpcHandle(context_, pointer);
      throw;
    }
    peer_ = static_cast<char*>(pointer);
    imported_fd_ = fd;
  }

  void check_stream() const {
    TORCH_CHECK(
        c10::xpu::getCurrentXPUStream() == stream_,
        "MiniCPM mono owner belongs to another XPU stream");
  }

  void rebind() {
    const auto current = c10::xpu::getCurrentXPUStream();
    auto& queue = current.queue();
    TORCH_CHECK(
        !current.is_capturing() && queue.is_in_order() &&
            sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
                queue.get_context()) == context_ &&
            sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
                queue.get_device()) == device_,
        "MiniCPM mono region stream transfer requires the same device/context "
        "outside capture");
    if (current != stream_) {
      stream_.queue().wait_and_throw();
      stream_ = current;
    }
  }

  Tensor health() const { return health_; }

  uint32_t* health_pointer() const {
    return reinterpret_cast<uint32_t*>(health_.data_ptr<int>());
  }

  uint64_t* pointer(int64_t slot, bool peer) const {
    TORCH_CHECK(
        slot >= 0 && uint64_t(slot) < uint64_t(bytes_ - 64) /
                                          (MailboxWords * sizeof(uint64_t)),
        "MiniCPM mono mailbox outside owned region");
    const size_t offset = size_t(slot) * MailboxWords * sizeof(uint64_t) + 64;
    auto* base = peer ? peer_ : own_;
    TORCH_CHECK(base, "MiniCPM mono peer is not mapped");
    return reinterpret_cast<uint64_t*>(base + offset);
  }

 private:
  Tensor health_;
  c10::xpu::XPUStream stream_;
  int64_t bytes_;
  ze_context_handle_t context_ = nullptr;
  ze_device_handle_t device_ = nullptr;
  ze_ipc_mem_handle_t handle_{};
  char *own_ = nullptr, *peer_ = nullptr;
  uint64_t cookie_ = 0;
  int imported_fd_ = -1;
  bool exported_ = false;
};

void check_tensor(
    const Tensor& tensor,
    at::ScalarType dtype,
    at::IntArrayRef shape,
    const char* name,
    int device) {
  TORCH_CHECK(
      tensor.is_xpu() && tensor.get_device() == device &&
          tensor.scalar_type() == dtype && tensor.sizes() == shape &&
          tensor.is_contiguous(),
      "MiniCPM mono ",
      name,
      ": expected contiguous ",
      dtype,
      " ",
      shape,
      " on XPU ",
      device,
      ", got ",
      tensor.scalar_type(),
      " ",
      tensor.sizes());
}

const uint8_t*
nk(const Tensor& tensor, int64_t n, int64_t k, const char* name, int device) {
  // Online XPU FP8 stores a transposed [K,N] view of physical [N,K].
  TORCH_CHECK(
      tensor.is_xpu() && tensor.get_device() == device &&
          tensor.scalar_type() == at::kFloat8_e4m3fn && tensor.dim() == 2 &&
          tensor.size(0) == k && tensor.size(1) == n && tensor.stride(0) == 1 &&
          tensor.stride(1) == k,
      "MiniCPM mono ",
      name,
      " requires [K,N] view of contiguous [N,K]: ",
      tensor.sizes(),
      " strides ",
      tensor.strides());
  const auto* pointer = static_cast<const uint8_t*>(tensor.data_ptr());
  constexpr size_t Alignment = alignof(sycl::uint4);
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(pointer) % Alignment == 0,
      "MiniCPM mono ",
      name,
      " requires a ",
      Alignment,
      "-byte aligned base");
  return pointer;
}

const float* scale(const Tensor& tensor, int64_t elements, int device) {
  TORCH_CHECK(
      tensor.is_xpu() && tensor.get_device() == device &&
          tensor.scalar_type() == at::kFloat && tensor.numel() == elements &&
          tensor.is_contiguous(),
      "MiniCPM mono requires ",
      elements,
      " contiguous FP32 scale elements");
  return tensor.data_ptr<float>();
}

constexpr size_t Block2dAlignment = 64;

Weights check_weights(
    const std::vector<Tensor>& t,
    int tp,
    bool dense,
    int device,
    at::ScalarType dtype) {
  TORCH_CHECK(
      (t.size() == 16 || t.size() == 17) && (tp == 1 || tp == 2),
      "invalid MiniCPM mono weights/TP");
  const int qdim = 32 / tp * D, kvdim = 2 / tp * D, inter = 512 / tp;
  Weights w{};
  check_tensor(t[0], dtype, {H}, "input norm", device);
  check_tensor(t[1], dtype, {H}, "post norm", device);
  w.input_norm = reinterpret_cast<const scalar_t*>(t[0].data_ptr());
  w.post_norm = reinterpret_cast<const scalar_t*>(t[1].data_ptr());
  w.qkv = nk(t[2], 2 * qdim + 2 * kvdim, H, "QKV", device);
  if (t.size() == 17) nk(t[16], 2 * qdim + 2 * kvdim, H, "tiled QKV", device);
  w.qkv_scale = scale(t[3], 1, device);
  w.out = nk(t[4], H, qdim, "O projection", device);
  w.out_scale = scale(t[5], 1, device);
  if (dense) {
    w.w13 = nk(t[8], 2 * 8192 / tp, H, "dense gate/up", device);
    w.w2 = nk(t[10], H, 8192 / tp, "dense down", device);
    w.w13_scale = scale(t[9], 1, device);
    w.w2_scale = scale(t[11], 1, device);
  } else {
    check_tensor(t[6], dtype, {E, H}, "router", device);
    check_tensor(t[7], at::kFloat, {E}, "correction bias", device);
    check_tensor(
        t[8], at::kFloat8_e4m3fn, {E, H, 2 * inter}, "expert gate/up", device);
    check_tensor(
        t[10], at::kFloat8_e4m3fn, {E, inter, H}, "expert down", device);
    w.router = reinterpret_cast<const scalar_t*>(t[6].data_ptr());
    w.bias = t[7].data_ptr<float>();
    w.w13 = static_cast<const uint8_t*>(t[8].data_ptr());
    w.w2 = static_cast<const uint8_t*>(t[10].data_ptr());
    // Subgroup block-2D loads use each expert matrix as a cache-line-aligned
    // surface. Both expert strides are multiples of the same alignment.
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(w.w13) % Block2dAlignment == 0 &&
            reinterpret_cast<uintptr_t>(w.w2) % Block2dAlignment == 0,
        "MiniCPM mono routed FP8 weights require 64-byte aligned bases");
    w.w13_scale = scale(t[9], E, device);
    w.w2_scale = scale(t[11], E, device);
    w.shared13 = nk(t[12], 2 * inter, H, "shared gate/up", device);
    w.shared13_scale = scale(t[13], 1, device);
    w.shared2 = nk(t[14], H, inter, "shared down", device);
    w.shared2_scale = scale(t[15], 1, device);
  }
  return w;
}

Workspace check_workspace(
    const std::vector<Tensor>& t, int tp, int device, at::ScalarType dtype) {
  TORCH_CHECK(t.size() == 10, "MiniCPM mono workspace needs 10 tensors");
  const int q = 32 / tp, qdim = q * D, inter = 512 / tp;
  const int stride = (Top + 1) * inter;
  check_tensor(t[0], dtype, {MaxRows, H}, "normed scratch", device);
  check_tensor(
      t[1],
      dtype,
      {MaxRows, 2 * qdim + 2 * (2 / tp) * D},
      "QKV scratch",
      device);
  check_tensor(t[2], dtype, {MaxRows, qdim}, "attention scratch", device);
  check_tensor(
      t[3],
      at::kFloat,
      {MaxRows, attention_partial_groups(tp), q, D + 2},
      "attention partials",
      device);
  check_tensor(t[4], dtype, {MaxRows, stride}, "MLP scratch", device);
  check_tensor(t[5], at::kFloat, {MaxRows, E}, "router scratch", device);
  check_tensor(t[6], at::kFloat, {MaxRows, Top}, "routing weights", device);
  check_tensor(t[7], at::kInt, {MaxRows, Top}, "expert IDs", device);
  check_tensor(
      t[8],
      at::kFloat,
      {MaxRows, Top, 2 * inter, 8},
      "gate/up partials",
      device);
  check_tensor(t[9], dtype, {MaxRows, Top + 1, H}, "expert outputs", device);
  return {
      reinterpret_cast<scalar_t*>(t[0].data_ptr()),
      reinterpret_cast<scalar_t*>(t[1].data_ptr()),
      reinterpret_cast<scalar_t*>(t[2].data_ptr()),
      reinterpret_cast<scalar_t*>(t[4].data_ptr()),
      reinterpret_cast<scalar_t*>(t[9].data_ptr()),
      t[3].data_ptr<float>(),
      t[5].data_ptr<float>(),
      t[6].data_ptr<float>(),
      t[8].data_ptr<float>(),
      t[7].data_ptr<int>()};
}

void check_cache_alignment(const Tensor& cache) {
  // The admitted packed layouts keep each token/head row aligned to the
  // cache-line-aligned base required by the attention block-2D loads.
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(cache.data_ptr()) % Block2dAlignment == 0,
      "MiniCPM mono KV cache requires a 64-byte aligned base");
}

void validate(
    const std::vector<Tensor>& weights,
    const Tensor& cache,
    const std::vector<Tensor>& workspace,
    int64_t tp,
    bool dense) {
  TORCH_CHECK(
      supported(),
      "MiniCPM mono requires an in-order Xe2 GPU with 32 Xe cores");
  TORCH_CHECK(tp == 1 || tp == 2, "MiniCPM mono TP1/TP2 only");
  const int device = c10::xpu::current_device();
  const auto dtype = cache.scalar_type();
  TORCH_CHECK(
      dtype == at::kBFloat16, "MiniCPM mono requires BF16 activations/KV");
  check_weights(weights, tp, dense, device, dtype);
  check_workspace(workspace, tp, device, dtype);
  TORCH_CHECK(
      cache.is_xpu() && cache.get_device() == device &&
          cache.scalar_type() == dtype && cache.dim() == 4 &&
          cache.size(0) > 0 &&
          cache.size(0) <= std::numeric_limits<int>::max() &&
          cache.size(1) == 2 / tp && cache.size(2) > 0 &&
          cache.size(2) <= 32768 && cache.size(2) % 64 == 0 &&
          cache.size(3) == 2 * D &&
          (cache.is_contiguous() ||
           cache.permute({0, 2, 1, 3}).is_contiguous()),
      "MiniCPM mono requires packed BF16 cache "
      "[blocks,2/TP,block_size,256] "
      "with BHND or BNHD physical order, got ",
      cache.sizes(),
      " strides ",
      cache.strides());
  check_cache_alignment(cache);
}

void check_disjoint(
    const std::vector<Tensor>& writes, const std::vector<Tensor>& reads) {
  for (size_t i = 0; i < writes.size(); ++i) {
    for (size_t j = i + 1; j < writes.size(); ++j)
      TORCH_CHECK(
          at::get_overlap_status(writes[i], writes[j]) ==
              at::MemOverlapStatus::No,
          "MiniCPM mono mutable tensors overlap");
    for (const auto& read : reads)
      TORCH_CHECK(
          at::get_overlap_status(writes[i], read) == at::MemOverlapStatus::No,
          "MiniCPM mono mutable tensor overlaps an input or weight");
  }
}

void decode(
    const Tensor& hidden,
    const c10::optional<Tensor>& residual,
    const Tensor& positions,
    const Tensor& blocks,
    const Tensor& lengths,
    const Tensor& slots,
    Tensor output,
    Tensor res_out,
    std::vector<Tensor> workspace,
    Tensor control,
    std::vector<Tensor> tensors,
    Tensor cache,
    const c10::intrusive_ptr<Region>& region,
    int64_t mailbox_slot,
    int64_t tp,
    bool dense,
    bool ignore_padding,
    const c10::optional<Tensor>& rope_cache) {
  region->check_stream();
  TORCH_CHECK(
      hidden.dim() == 2 && (tp == 1 || tp == 2),
      "invalid MiniCPM decode shape/TP");
  const int rows = hidden.size(0), device = hidden.get_device();
  const auto dtype = hidden.scalar_type();
  TORCH_CHECK(dtype == at::kBFloat16, "MiniCPM mono requires BF16 activations");
  TORCH_CHECK(
      cache.scalar_type() == dtype,
      "MiniCPM mono hidden and KV cache precision must match");
  TORCH_CHECK(rows >= 1 && rows <= 8, "MiniCPM mono rows1..8 only");
  TORCH_CHECK(
      !ignore_padding || (rows == 4 || rows == 8),
      "MiniCPM mono padding mode requires physical rows4 or8");
  check_tensor(hidden, dtype, {rows, H}, "hidden", device);
  check_tensor(output, dtype, {rows, H}, "output", device);
  check_tensor(res_out, dtype, {rows, H}, "residual output", device);
  if (residual) check_tensor(*residual, dtype, {rows, H}, "residual", device);
  check_tensor(positions, at::kLong, {rows}, "positions", device);
  check_tensor(slots, at::kLong, {rows}, "slot mapping", device);
  if (rope_cache)
    TORCH_CHECK(
        rope_cache->is_xpu() && rope_cache->get_device() == device &&
            rope_cache->scalar_type() == dtype && rope_cache->dim() == 2 &&
            rope_cache->size(0) > 0 && rope_cache->size(1) == D &&
            rope_cache->is_contiguous(),
        "MiniCPM mono requires contiguous activation-dtype RoPE cache [N,128] "
        "on the hidden device");
  TORCH_CHECK(
      lengths.is_xpu() && lengths.get_device() == device &&
          lengths.scalar_type() == at::kInt && lengths.is_contiguous() &&
          lengths.numel() >= rows,
      "invalid MiniCPM sequence lengths");
  const bool shared_pages =
      rows == 8 && blocks.dim() == 2 && blocks.size(0) == 1;
  TORCH_CHECK(
      blocks.is_xpu() && blocks.get_device() == device &&
          blocks.scalar_type() == at::kInt && blocks.dim() == 2 &&
          (blocks.size(0) >= rows || shared_pages) && blocks.size(1) > 0 &&
          blocks.stride(1) == 1 && blocks.stride(0) >= blocks.size(1) &&
          blocks.stride(0) <=
              (std::numeric_limits<int64_t>::max() - blocks.size(1)) /
                  std::max(1, rows - 1),
      "invalid MiniCPM block table");
  check_tensor(control, at::kInt, {ControlWords}, "control", device);
  // Validation remains host-only under capture and precedes the first submit.
  validate(tensors, cache, workspace, tp, dense);
  auto weights = check_weights(tensors, tp, dense, device, dtype);
  auto work = check_workspace(workspace, tp, device, dtype);
  auto writes = workspace;
  writes.insert(writes.end(), {output, res_out, control, cache});
  auto reads = tensors;
  reads.insert(reads.end(), {hidden, positions, blocks, lengths, slots});
  if (residual) reads.push_back(*residual);
  if (rope_cache) reads.push_back(*rope_cache);
  check_disjoint(writes, reads);
  Step step{
      reinterpret_cast<const scalar_t*>(hidden.data_ptr()),
      residual ? reinterpret_cast<const scalar_t*>(residual->data_ptr())
               : nullptr,
      reinterpret_cast<scalar_t*>(output.data_ptr()),
      reinterpret_cast<scalar_t*>(res_out.data_ptr()),
      reinterpret_cast<scalar_t*>(cache.data_ptr()),
      positions.data_ptr<int64_t>(),
      slots.data_ptr<int64_t>(),
      blocks.data_ptr<int>(),
      lengths.data_ptr<int>(),
      int(cache.size(2)),
      shared_pages ? 0 : blocks.stride(0),
      cache.size(0),
      blocks.size(1),
      cache.stride(0),
      cache.stride(1),
      cache.stride(2),
      reinterpret_cast<uint32_t*>(control.data_ptr<int>()),
      region->pointer(mailbox_slot, false),
      tp == 2 ? region->pointer(mailbox_slot, true) : nullptr,
      region->health_pointer(),
      rope_cache ? reinterpret_cast<const scalar_t*>(rope_cache->data_ptr())
                 : nullptr,
      rope_cache ? rope_cache->size(0) : 0};
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  if (rows == 8 && !dense && ignore_padding) {
    constexpr int PageTokens = 64;
    const bool fixed_pages =
        step.block_size == PageTokens &&
        (step.cache_token_stride == 2 * D ||
         step.cache_token_stride == (2 / tp) * (2 * D)) &&
        step.cache_block_stride == PageTokens * (2 / tp) * (2 * D);
    if (tp == 1) {
      if (fixed_pages)
        launch<1, 8, false, true, false, true, true>(
            queue, weights, work, step);
      else
        launch<1, 8, false, true, false, true>(queue, weights, work, step);
    } else {
      if (fixed_pages)
        launch<2, 8, false, true, false, true, true>(
            queue, weights, work, step);
      else
        launch<2, 8, false, true, false, true>(queue, weights, work, step);
    }
    return;
  }
  if (tensors.size() == 17 && rows == 1) {
    weights.qkv = nk(tensors[16], 8704 / tp, H, "tiled QKV", device);
    if (tp == 1) {
      if (dense)
        launch<1, 1, true, false, true>(queue, weights, work, step);
      else
        launch<1, 1, false, false, true>(queue, weights, work, step);
    } else {
      if (dense)
        launch<2, 1, true, false, true>(queue, weights, work, step);
      else
        launch<2, 1, false, false, true>(queue, weights, work, step);
    }
    return;
  }
#define LAUNCH(T, R) \
  dispatch_layer<T, R>(queue, weights, work, step, dense, ignore_padding)
#define ROWS(T)     \
  switch (rows) {   \
    case 1: {       \
      LAUNCH(T, 1); \
      break;        \
    }               \
    case 2: {       \
      LAUNCH(T, 2); \
      break;        \
    }               \
    case 4: {       \
      LAUNCH(T, 4); \
      break;        \
    }               \
    case 3: {       \
      LAUNCH(T, 3); \
      break;        \
    }               \
    case 5: {       \
      LAUNCH(T, 5); \
      break;        \
    }               \
    case 6: {       \
      LAUNCH(T, 6); \
      break;        \
    }               \
    case 7: {       \
      LAUNCH(T, 7); \
      break;        \
    }               \
    case 8: {       \
      LAUNCH(T, 8); \
      break;        \
    }               \
  }
  if (tp == 1) {
    ROWS(1);
  } else {
    ROWS(2);
  }
#undef ROWS
#undef LAUNCH
}

void decode_pre_o(
    const Tensor& attention,
    const Tensor& residual,
    const Tensor& slots,
    Tensor output,
    Tensor res_out,
    const std::vector<Tensor>& workspace,
    Tensor control,
    const std::vector<Tensor>& tensors,
    const c10::intrusive_ptr<Region>& region,
    int64_t mailbox_slot) {
  region->check_stream();
  const int device = c10::xpu::current_device();
  TORCH_CHECK(attention.dim() == 2, "MiniCPM pre-O requires a matrix");
  const int64_t rows = attention.size(0);
  TORCH_CHECK(
      rows == 1 || rows == 4 || rows == 8,
      "MiniCPM pre-O requires 1, 4 or 8 rows");
  check_tensor(attention, at::kBFloat16, {rows, H}, "pre-O input", device);
  check_tensor(
      residual, at::kBFloat16, {rows, H}, "pre-O residual input", device);
  check_tensor(output, at::kBFloat16, {rows, H}, "pre-O output", device);
  check_tensor(
      res_out, at::kBFloat16, {rows, H}, "pre-O residual output", device);
  check_tensor(slots, at::kLong, {rows}, "pre-O slots", device);
  check_tensor(control, at::kInt, {ControlWords}, "pre-O control", device);
  const auto weights = check_weights(tensors, 2, false, device, at::kBFloat16);
  const auto work = check_workspace(workspace, 2, device, at::kBFloat16);
  std::vector<Tensor> mutable_tensors{output, res_out, control};
  mutable_tensors.insert(
      mutable_tensors.end(), workspace.begin(), workspace.end());
  std::vector<Tensor> read_tensors{attention, residual, slots};
  read_tensors.insert(read_tensors.end(), tensors.begin(), tensors.end());
  check_disjoint(mutable_tensors, read_tensors);

  Step step{};
  step.hidden = static_cast<const scalar_t*>(attention.data_ptr());
  step.residual = static_cast<const scalar_t*>(residual.data_ptr());
  step.output = static_cast<scalar_t*>(output.data_ptr());
  step.res_out = static_cast<scalar_t*>(res_out.data_ptr());
  step.slots = slots.data_ptr<int64_t>();
  step.control = reinterpret_cast<uint32_t*>(control.data_ptr<int>());
  step.health = region->health_pointer();
  step.mailbox = region->pointer(mailbox_slot, false);
  step.peer = region->pointer(mailbox_slot, true);
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  if (rows == 1)
    launch<2, 1, false, false, false, false, false, LayerInput::GatedAttention>(
        queue, weights, work, step);
  else if (rows == 4)
    launch<2, 4, false, true, false, false, false, LayerInput::GatedAttention>(
        queue, weights, work, step);
  else
    launch<2, 8, false, true, false, true, true, LayerInput::GatedAttention>(
        queue, weights, work, step);
}

void decode_tail(
    const Tensor& hidden,
    const Tensor& slots,
    Tensor output,
    const std::vector<Tensor>& workspace,
    Tensor control,
    const std::vector<Tensor>& tensors,
    const c10::intrusive_ptr<Region>& region,
    int64_t mailbox_slot) {
  region->check_stream();
  const int device = c10::xpu::current_device();
  TORCH_CHECK(hidden.dim() == 2, "MiniCPM tail requires a matrix");
  const int64_t rows = hidden.size(0);
  TORCH_CHECK(rows == 4 || rows == 8, "MiniCPM tail requires 4 or 8 rows");
  check_tensor(hidden, at::kBFloat16, {rows, H}, "tail input", device);
  check_tensor(output, at::kBFloat16, {rows, H}, "tail output", device);
  check_tensor(slots, at::kLong, {rows}, "tail slots", device);
  check_tensor(control, at::kInt, {ControlWords}, "tail control", device);
  const auto weights = check_weights(tensors, 1, false, device, at::kBFloat16);
  const auto work = check_workspace(workspace, 1, device, at::kBFloat16);
  std::vector<Tensor> mutable_tensors{output, control};
  mutable_tensors.insert(
      mutable_tensors.end(), workspace.begin(), workspace.end());
  std::vector<Tensor> read_tensors{hidden, slots};
  read_tensors.insert(read_tensors.end(), tensors.begin(), tensors.end());
  check_disjoint(mutable_tensors, read_tensors);

  Step step{};
  step.hidden = static_cast<const scalar_t*>(hidden.data_ptr());
  step.output = static_cast<scalar_t*>(output.data_ptr());
  step.slots = slots.data_ptr<int64_t>();
  step.control = reinterpret_cast<uint32_t*>(control.data_ptr<int>());
  step.health = region->health_pointer();
  step.mailbox = region->pointer(mailbox_slot, false);
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  if (rows == 4)
    launch<
        1,
        4,
        false,
        true,
        false,
        false,
        false,
        LayerInput::PostAttentionNorm>(queue, weights, work, step);
  else
    launch<1, 8, false, true, false, true, true, LayerInput::PostAttentionNorm>(
        queue, weights, work, step);
}

void draft_decode(
    const Tensor& hidden,
    const c10::optional<Tensor>& residual,
    const Tensor& positions,
    const Tensor& blocks,
    const Tensor& lengths,
    const Tensor& slots,
    Tensor output,
    Tensor res_out,
    std::vector<Tensor> workspace,
    Tensor control,
    const std::vector<Tensor>& tensors,
    Tensor cache,
    const c10::intrusive_ptr<Region>& region,
    int64_t mailbox_slot,
    const Tensor& rope) {
  region->check_stream();
  TORCH_CHECK(
      cache.dim() == 4 && (cache.size(1) == 1 || cache.size(1) == 2),
      "MiniCPM draft KV heads must match TP1 or TP2");
  const int tp = 2 / cache.size(1);
  const int QDim = 32 / tp * D, QKV = (32 + 4) / tp * D;
  const int Intermediate = 8192 / tp;
  constexpr int R = DraftRows;
  const int device = c10::xpu::current_device();
  constexpr auto dtype = at::kBFloat16;
  check_tensor(hidden, dtype, {R, H}, "draft hidden", device);
  if (residual)
    check_tensor(*residual, dtype, {R, H}, "draft residual", device);
  check_tensor(output, dtype, {R, H}, "draft output", device);
  check_tensor(res_out, dtype, {R, H}, "draft residual output", device);
  check_tensor(positions, at::kLong, {R}, "draft positions", device);
  check_tensor(slots, at::kLong, {R}, "draft slot mapping", device);
  check_tensor(lengths, at::kInt, {R}, "draft context lengths", device);
  check_tensor(control, at::kInt, {ControlWords}, "draft control", device);
  TORCH_CHECK(
      blocks.is_xpu() && blocks.get_device() == device &&
          blocks.scalar_type() == at::kInt && blocks.dim() == 2 &&
          blocks.size(0) == R && blocks.size(1) > 0 && blocks.stride(1) == 1 &&
          blocks.stride(0) >= blocks.size(1) &&
          blocks.stride(0) <=
              (std::numeric_limits<int64_t>::max() - blocks.size(1)) /
                  std::max(1, R - 1),
      "MiniCPM mono draft requires one page table per query row");
  TORCH_CHECK(
      cache.is_xpu() && cache.get_device() == device &&
          cache.scalar_type() == dtype && cache.dim() == 4 &&
          cache.size(0) > 0 &&
          cache.size(0) <= std::numeric_limits<int>::max() &&
          cache.size(1) == 2 / tp && cache.size(2) >= 64 &&
          cache.size(2) <= 32768 && cache.size(2) % 64 == 0 &&
          cache.size(3) == 2 * D &&
          (cache.is_contiguous() ||
           cache.permute({0, 2, 1, 3}).is_contiguous()),
      "MiniCPM mono draft requires a contiguous TP1/TP2 BF16 K/V cache");
  check_cache_alignment(cache);
  TORCH_CHECK(
      rope.is_xpu() && rope.get_device() == device &&
          rope.scalar_type() == dtype && rope.dim() == 2 && rope.size(0) > 0 &&
          rope.size(1) == D && rope.is_contiguous(),
      "invalid MiniCPM draft RoPE cache");
  TORCH_CHECK(tensors.size() == 8, "MiniCPM mono draft needs eight weights");
  check_tensor(tensors[0], dtype, {H}, "draft input norm", device);
  check_tensor(tensors[1], dtype, {H}, "draft post norm", device);
  check_tensor(tensors[2], dtype, {D}, "draft query norm", device);
  check_tensor(tensors[3], dtype, {D}, "draft key norm", device);
  check_tensor(
      tensors[4], dtype, {QKV / 16, H / 16, 8, 16, 2}, "draft QKV", device);
  check_tensor(
      tensors[5],
      dtype,
      {H / 16, QDim / 16, 8, 16, 2},
      "draft out projection",
      device);
  check_tensor(
      tensors[6],
      dtype,
      {2 * Intermediate / 16, H / 16, 8, 16, 2},
      "draft gate up",
      device);
  check_tensor(
      tensors[7],
      dtype,
      {H / 16, Intermediate / 16, 8, 16, 2},
      "draft down",
      device);
  const auto bf16_data = [](const Tensor& tensor) {
    return static_cast<const scalar_t*>(tensor.data_ptr());
  };
  for (size_t i = 4; i < tensors.size(); ++i)
    TORCH_CHECK(
        uintptr_t(tensors[i].data_ptr()) % 32 == 0,
        "MiniCPM mono draft projection weights must be 32-byte aligned");
  const DraftWeights<scalar_t> weights{
      bf16_data(tensors[0]),
      bf16_data(tensors[1]),
      bf16_data(tensors[2]),
      bf16_data(tensors[3]),
      bf16_data(tensors[4]),
      bf16_data(tensors[5]),
      bf16_data(tensors[6]),
      bf16_data(tensors[7])};
  auto work = check_workspace(workspace, tp, device, dtype).as<scalar_t>();
  auto writes = workspace;
  writes.insert(writes.end(), {output, res_out, control, cache});
  auto reads = tensors;
  reads.insert(reads.end(), {hidden, positions, blocks, lengths, slots, rope});
  if (residual) reads.push_back(*residual);
  check_disjoint(writes, reads);
  const StepPointers<scalar_t> step{
      bf16_data(hidden),
      residual ? bf16_data(*residual) : nullptr,
      static_cast<scalar_t*>(output.data_ptr()),
      static_cast<scalar_t*>(res_out.data_ptr()),
      static_cast<scalar_t*>(cache.data_ptr()),
      positions.data_ptr<int64_t>(),
      slots.data_ptr<int64_t>(),
      blocks.data_ptr<int>(),
      lengths.data_ptr<int>(),
      int(cache.size(2)),
      blocks.stride(0),
      cache.size(0),
      blocks.size(1),
      cache.stride(0),
      cache.stride(1),
      cache.stride(2),
      reinterpret_cast<uint32_t*>(control.data_ptr<int>()),
      region->pointer(mailbox_slot, false),
      tp == 2 ? region->pointer(mailbox_slot, true) : nullptr,
      region->health_pointer(),
      bf16_data(rope),
      rope.size(0)};
  dispatch_draft(
      c10::xpu::getCurrentXPUStream().queue(), weights, work, step, tp);
}

void mailbox_exchange(
    const Tensor& input,
    Tensor output,
    Tensor control,
    c10::intrusive_ptr<Region> region,
    int64_t send_tag_delta) {
  TORCH_CHECK(supported(), "MiniCPM mailbox requires qualified Xe2");
  TORCH_CHECK(
      input.dim() == 2 && input.size(0) >= 1 && input.size(0) <= MaxRows,
      "MiniCPM mailbox requires 1..8 rows");
  TORCH_CHECK(send_tag_delta == 0 || send_tag_delta == 1);
  const int device = c10::xpu::current_device();
  check_tensor(input, at::kFloat, {input.size(0), H}, "mailbox input", device);
  check_tensor(output, at::kFloat, input.sizes(), "mailbox output", device);
  check_tensor(control, at::kInt, {ControlWords}, "mailbox control", device);
  check_disjoint({output, control}, {input});
  region->check_stream();
  Step step{};
  step.control = reinterpret_cast<uint32_t*>(control.data_ptr<int>());
  step.health = region->health_pointer();
  step.mailbox = region->pointer(0, false);
  step.peer = region->pointer(0, true);
  const auto* source = input.data_ptr<float>();
  auto* target = output.data_ptr<float>();
  const int count = input.numel();
  const uint32_t delta = send_tag_delta;
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  queue.submit([&](sycl::handler& handler) {
    handler.parallel_for(
        sycl::nd_range<1>(Groups * Local, Local),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
          const uint32_t call = Flag(step.control[Epoch]).load() + 1;
          const uint32_t tag = read_pair_tag<1>(step);
          const int n = item.get_global_linear_id();
          if (!grid_barrier(item, step.control, 14, call, step.health)) return;
          if (n < count) {
            const size_t offset = size_t(call & 1u) * MaxRows * H + n;
            const uint32_t sent = delta ? next_pair_tag(tag) : tag;
            Mail(step.peer[offset])
                .store(encode_mail(sycl::bit_cast<uint32_t>(source[n]), sent));
            uint32_t payload;
            if (receive_payload(
                    step.mailbox + offset,
                    tag,
                    step.control,
                    offset,
                    payload,
                    step.health))
              target[n] = source[n] + sycl::bit_cast<float>(payload);
          }
          finish_layer<1>(item, step, call, tag);
        });
  });
}
}  // namespace vllm::minicpm5::mono

TORCH_LIBRARY(minicpm5_mono, m) {
  using namespace vllm::minicpm5::mono;
  m.class_<Region>("Region")
      .def(torch::init<int64_t>())
      .def("export_info", &Region::export_info)
      .def("open", &Region::open)
      .def("rebind", &Region::rebind)
      .def("health", &Region::health);
  m.def("abi_version() -> int", []() -> int64_t { return 4; });
  m.def("max_context_len() -> int", []() -> int64_t {
    return vllm::minicpm5::MaxContext;
  });
  m.def("rotary_cache_version() -> int", []() -> int64_t { return 1; });
  m.def("padding_mask_version() -> int", []() -> int64_t { return 1; });
  m.def("padding_mask_rows() -> int[]", []() -> std::vector<int64_t> {
    return {4, 8};
  });
  m.def("padding_mask_supported_tps() -> int[]", []() -> std::vector<int64_t> {
    return {1, 2};
  });
  m.def("supported_rows() -> int[]", []() -> std::vector<int64_t> {
    return {1, 2, 3, 4, 5, 6, 7, 8};
  });
  m.def("stage_timing_enabled() -> bool", []() -> bool { return false; });
  m.def("runtime_variant() -> str", []() -> std::string {
    return "reference-shared-health-parallel-page-validation";
  });
  m.def("handoff_variant() -> str", []() -> std::string {
    return "global-uc-counter-poll;leader-acquire;last-arrival-epoch";
  });
  m.def("projection_variant() -> str", []() -> std::string {
    return "tiled-qkv-m1;scaled-half-fp8-dpas;fp32-accumulation";
  });
  m.def("mlp_phase_variant() -> str", []() -> std::string {
    return "shared-activation-local-router-slm-no-phase14-moe";
  });
  m.def("activation_dtypes() -> str[]", []() -> std::vector<std::string> {
    return {"bfloat16"};
  });
  m.def("attention_overlap_enabled() -> bool", []() -> bool { return false; });
  m.def("supported() -> bool", &supported);
  m.def("supports_device(int device_index) -> bool", &supports_device);
  m.def("attention_variant() -> str", []() -> std::string {
    return "tp2-row2-row4-pr-parallel-merge-8chains;reference-sg-context-"
           "chunks-tickets-slm-q-block2d-qk-pv-4tile-"
           "single-body-row4-8-packed-probability-row1-merge8parts-8chains-"
           "default-head8;full64-unchecked-kv;score-mask-rounded";
  });
  m.def("attention_partial_groups(int tp) -> int", [](int64_t tp) -> int64_t {
    TORCH_CHECK(tp == 1 || tp == 2, "MiniCPM mono TP1/TP2 only");
    return attention_partial_groups(tp);
  });
  m.def("expert_union_variant() -> str", []() -> std::string {
    return "reference-union-native-kn32-kn64-row1-2-gateup-kn64-kparts8-slm-"
           "down-topk-order-rows1-2-4-8";
  });
  m.def("fp8_decode_variant() -> str", []() -> std::string {
    return "row-scaled-half-activation;finite-e4m3-scaled-half";
  });
  m.def("control_words() -> int", []() -> int64_t { return ControlWords; });
  m.def("router_logits_dtype() -> str", []() -> std::string {
    return "float32";
  });
  m.def("router_variant() -> str", []() -> std::string {
    return "tp2-row1-reference-prt-canonical-top16-unroll32;other-cases-"
           "activation-dpas-k64-wg-local-top16-no-phase7-rows1-2-4-8";
  });
  m.def("health_offset() -> int", []() -> int64_t { return Failed; });
  m.def("mailbox_bytes() -> int", []() -> int64_t {
    return MailboxWords * sizeof(uint64_t);
  });
  m.def("shared_verify_pages_version() -> int", []() -> int64_t { return 2; });
  m.def(
      "shared_verify_pages_supported_tps() -> int[]",
      []() -> std::vector<int64_t> { return {1, 2}; });
  m.def("qkv_layout_version() -> int", []() -> int64_t { return 1; });
  m.def("tiled_qkv_supports_tp1() -> bool", []() { return true; });
  m.def(
      "mailbox_exchange(Tensor input, Tensor(a!) output, Tensor(b!) control, "
      "__torch__.torch.classes.minicpm5_mono.Region region, int "
      "send_tag_delta=0) -> ()",
      &mailbox_exchange);
  m.def("draft_weight_layout_version() -> int", []() -> int64_t { return 2; });
  m.def("draft_tensor_parallel_sizes() -> int[]", []() -> std::vector<int64_t> {
    return {1, 2};
  });
  m.def(
      "decode_pre_o(Tensor attention, Tensor residual, Tensor slots, "
      "Tensor(a!) output, Tensor(b!) res_out, Tensor(c!)[] workspace, "
      "Tensor(d!) control, Tensor[] weights, "
      "__torch__.torch.classes.minicpm5_mono.Region region, int mailbox_slot) "
      "-> ()",
      &decode_pre_o);
  m.def(
      "decode_tail(Tensor hidden, Tensor slots, Tensor(a!) output, "
      "Tensor(b!)[] workspace, Tensor(c!) control, Tensor[] weights, "
      "__torch__.torch.classes.minicpm5_mono.Region region, int mailbox_slot) "
      "-> ()",
      &decode_tail);
  m.def(
      "draft_decode(Tensor hidden, Tensor? residual, Tensor positions, Tensor "
      "blocks, "
      "Tensor lengths, Tensor slots, Tensor(a!) output, Tensor(b!) res_out, "
      "Tensor(c!)[] workspace, Tensor(d!) control, Tensor[] weights, "
      "Tensor(e!) cache, "
      "__torch__.torch.classes.minicpm5_mono.Region region, int mailbox_slot, "
      "Tensor rope_cache) -> ()",
      &draft_decode);
  m.def(
      "validate(Tensor[] weights, Tensor cache, Tensor[] workspace, int tp, "
      "bool dense) -> ()",
      &validate);
  m.def(
      "decode(Tensor hidden, Tensor? residual, Tensor positions, Tensor "
      "blocks, "
      "Tensor lengths, Tensor slots, Tensor(a!) output, Tensor(b!) res_out, "
      "Tensor(c!)[] workspace, Tensor(d!) control, Tensor[] weights, "
      "Tensor(e!) cache, "
      "__torch__.torch.classes.minicpm5_mono.Region region, int mailbox_slot, "
      "int tp, bool dense, bool ignore_padding=False, Tensor? rope_cache=None) "
      "-> ()",
      &decode);
}
