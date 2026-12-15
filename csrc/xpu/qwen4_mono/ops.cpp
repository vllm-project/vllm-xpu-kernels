// SPDX-License-Identifier: Apache-2.0
#include "decode.h"

#include <ATen/ATen.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <unistd.h>

#include <cstring>
#include <limits>
#include <vector>

#include "utils.h"

namespace vllm::xpu::qwen4_mono {
namespace {

using at::Tensor;

// E4M3FN reserves the positive and negative 0x7f magnitude for NaN.
void require_finite_fp8(const Tensor& weight) {
  using Packed = uint32_t __attribute__((may_alias));
  const auto* raw = weight.const_data_ptr();
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(raw) % sizeof(Packed) == 0 &&
          weight.numel() % sizeof(Packed) == 0,
      "Qwen4 mono FP8 validation requires packed weights");
  const auto* words = static_cast<const Packed*>(raw);
  const size_t count = weight.numel() / sizeof(Packed);
  auto invalid = at::zeros({1}, weight.options().dtype(at::kInt));
  auto* flag = invalid.data_ptr<int32_t>();
  auto& queue = c10::xpu::getCurrentXPUStream(weight.get_device()).queue();
  constexpr int ScanThreads = 256, ScanGroups = 128;
  queue
      .parallel_for(
          sycl::nd_range<1>(ScanGroups * ScanThreads, ScanThreads),
          [=](sycl::nd_item<1> item) {
            uint32_t bad = 0;
            for (size_t i = item.get_global_linear_id(); i < count;
                 i += ScanGroups * ScanThreads)
              bad |= (words[i] & 0x7f7f7f7fu) + 0x01010101u;
            if ((bad & 0x80808080u) != 0) {
              sycl::atomic_ref<
                  int32_t,
                  sycl::memory_order::relaxed,
                  sycl::memory_scope::device,
                  sycl::access::address_space::global_space>(*flag)
                  .store(1);
            }
          })
      .wait_and_throw();
  TORCH_CHECK(
      invalid.item<int32_t>() == 0,
      "Qwen4 mono FP8 weight contains 0x7F or 0xFF");
}

void ze_check(ze_result_t value, const char* operation) {
  TORCH_CHECK(value == ZE_RESULT_SUCCESS, operation, " failed: ", int(value));
}

bool supported_on(const c10::xpu::XPUStream& stream) {
  const auto& queue = stream.queue();
  if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero ||
      !is_bmg(stream.device_index()) || !queue.is_in_order())
    return false;
  const auto device = queue.get_device();
  const auto cores =
      device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      device
          .get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
  return cores >= Groups &&
         device.get_info<sycl::info::device::max_work_group_size>() >=
             Threads &&
         device.get_info<sycl::info::device::local_mem_size>() >=
             SlmFloats * sizeof(float);
}

bool supported() {
  return c10::xpu::device_count() > 0 &&
         supported_on(c10::xpu::getCurrentXPUStream());
}

// Peer mapping follows the MiniCPM5 TP2 Region contract. The exported fd is
// exchanged by the model owner, and the importing GPU verifies a cookie.
class Region : public torch::CustomClassHolder {
 public:
  explicit Region(int64_t bytes)
      : stream_(c10::xpu::getCurrentXPUStream()), bytes_(0) {
    TORCH_CHECK(
        bytes > 0 && bytes <= std::numeric_limits<int64_t>::max() - 64 &&
            supported_on(stream_) && !stream_.is_capturing(),
        "Qwen4 mono regions require Xe2 >=32 cores outside capture");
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
        "invalid Qwen4 peer IPC info");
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

  int device_index() const { return stream_.device_index(); }
  Tensor health() const { return health_; }

  uint64_t* pointer(int64_t slot, bool peer) const {
    TORCH_CHECK(
        slot >= 0 && size_t(slot) < size_t(bytes_ - 64) / MailboxBytes,
        "Qwen4 mono layer outside IPC region");
    auto* base = peer ? peer_ : own_;
    TORCH_CHECK(base, "Qwen4 mono peer region is not mapped");
    return reinterpret_cast<uint64_t*>(base + 64 + slot * MailboxBytes);
  }

 private:
  void check_stream() const {
    TORCH_CHECK(
        c10::xpu::getCurrentXPUStream() == stream_,
        "Qwen4 mono IPC setup must use its owner stream");
  }

  c10::xpu::XPUStream stream_;
  int64_t bytes_;
  Tensor health_;
  ze_context_handle_t context_ = nullptr;
  ze_device_handle_t device_ = nullptr;
  ze_ipc_mem_handle_t handle_{};
  char *own_ = nullptr, *peer_ = nullptr;
  uint64_t cookie_ = 0;
  int imported_fd_ = -1;
  bool exported_ = false;
};

const Bf16* bf(const Tensor& t) {
  return static_cast<const Bf16*>(t.const_data_ptr());
}

Bf16* mutable_bf(const Tensor& t) { return static_cast<Bf16*>(t.data_ptr()); }

constexpr int64_t WorkspaceBytes = sizeof(Workspace);
constexpr int64_t ScoreColumnBytes = Rows * sizeof(float);

int64_t workspace_bytes_for_context(int64_t context) {
  TORCH_CHECK(
      context > 0 && context <= MaxContext,
      "Qwen4 mono context must be between 1 and ",
      MaxContext,
      " tokens");
  if (context <= ShortContext) return WorkspaceBytes;
  return WorkspaceBytes +
         (context + Compress - 1) / Compress * ScoreColumnBytes;
}

class Layer : public torch::CustomClassHolder {
 public:
  Layer(
      c10::intrusive_ptr<Region> region,
      int64_t slot,
      Tensor workspace,
      Tensor control,
      std::vector<Tensor> weights,
      bool qsa,
      double epsilon)
      : region_(std::move(region)),
        scratch_(std::move(workspace)),
        counters_(std::move(control)),
        storage_(std::move(weights)),
        is_qsa_(qsa),
        epsilon_(epsilon),
        device_(region_->device_index()),
        layer_slot_(slot) {
    TORCH_CHECK(epsilon > 0, "Qwen4 mono requires a positive RMS epsilon");
    auto& t = storage_;
    TORCH_CHECK(t.size() == (qsa ? 25 : 26), "invalid Qwen4 mono weight count");
    on_device(scratch_, at::kByte);
    const int64_t score_bytes = scratch_.numel() - WorkspaceBytes;
    TORCH_CHECK(
        scratch_.dim() == 1 && scratch_.is_contiguous() &&
            (score_bytes == 0 ||
             (score_bytes > IndexColumns * ScoreColumnBytes &&
              score_bytes <= MaxContext / Compress * ScoreColumnBytes &&
              score_bytes % ScoreColumnBytes == 0)),
        "invalid Qwen4 mono workspace size");
    score_stride_ = score_bytes / ScoreColumnBytes;
    owned(counters_, at::kInt, {sizeof(Control) / sizeof(int32_t)});
    own_ = region_->pointer(slot, false);
    peer_ = region_->pointer(slot, true);
    for (int i = 0; i < 2; ++i) {
      owned(t[3 * i], at::kBFloat16, {Streams});
      auto& up = t[3 * i + 2];
      on_device(up, at::kBFloat16);
      TORCH_CHECK(
          up.dim() == 2 && up.size(0) == Streams && up.size(1) == Rank,
          "Qwen4 mono invalid HC up shape");
      up = up.reshape({Branches, Groups, HcColumns / Branches, Rank})
               .permute({3, 1, 0, 2})
               .contiguous()
               .view({Rank, Streams})
               .transpose(0, 1);
      params_.hc[i] = {
          bf(t[3 * i]),
          matrix(t[3 * i + 1], {}, Streams, MergeWidth),
          matrix(up, {}, Rank, Streams)};
    }
    params_.out = matrix(t[6], t[7], Hidden, Hidden);
    params_.router = matrix(t[8], {}, Hidden, Experts);
    params_.shared_gate = matrix(t[9], {}, Hidden, 1);
    params_.gate_up = matrix(t[10], t[11], Hidden, 2 * ExpertWidth, Experts);
    params_.down = matrix(t[12], t[13], ExpertWidth, Hidden, Experts);
    params_.shared_gate_up = matrix(t[14], t[15], Hidden, 2 * ExpertWidth);
    params_.shared_down = matrix(t[16], t[17], ExpertWidth, Hidden);
    if (qsa) {
      params_.projection = matrix(t[18], t[19], Hidden, QkvIndex);
      for (int i = 0; i < 4; ++i) {
        owned(t[20 + i], at::kBFloat16, {i < 2 ? HeadDim : IndexDim});
        params_.projection_norm[i] = bf(t[20 + i]);
      }
      TORCH_CHECK(
          t[24].dim() == 2 && t[24].size(0) > 0 &&
              (t[24].scalar_type() == at::kBFloat16 ||
               t[24].scalar_type() == at::kFloat),
          "Qwen4 mono requires a BF16 or FP32 RoPE table");
      owned(t[24], t[24].scalar_type(), {t[24].size(0), 64});
      params_.rope = t[24].const_data_ptr();
      params_.rope_length = t[24].size(0);
      params_.rope_fp32 = t[24].scalar_type() == at::kFloat;
    } else {
      params_.projection = matrix(t[18], t[19], Hidden, GdnProjection);
      params_.ba = matrix(t[20], t[21], Hidden, 2 * ValueHeads);
      owned(t[22], at::kBFloat16, {ConvChannels, 1, 4});
      owned(t[23], at::kFloat, {ValueHeads});
      owned(t[24], at::kBFloat16, {ValueHeads});
      owned(t[25], at::kBFloat16, {StateDim});
      params_.conv_weight = bf(t[22]);
      params_.a_log = t[23].const_data_ptr<float>();
      params_.dt_bias = bf(t[24]);
      params_.projection_norm[0] = bf(t[25]);
    }
  }

  void
  gdn(Tensor input,
      std::optional<Tensor> previous,
      std::optional<Tensor> injection,
      Tensor hidden,
      Tensor output,
      Tensor next_injection,
      Tensor conv,
      Tensor state,
      Tensor slots,
      std::optional<Tensor> accepted,
      int64_t width,
      bool sigmoid_gate) {
    auto p = step(input, previous, injection, hidden, output, next_injection);
    TORCH_CHECK(
        !is_qsa_ && width >= 1 && width <= 8 && p.rows % width == 0 &&
            (width == 1 || accepted),
        "invalid Qwen4 mono GDN decode step");
    on_device(conv, at::kBFloat16);
    const bool state_bf16 = state.scalar_type() == at::kBFloat16;
    on_device(state, state_bf16 ? at::kBFloat16 : at::kFloat);
    TORCH_CHECK(
        conv.dim() == 3 && state.dim() == 4 && state.size(1) == ValueHeads &&
            state.size(2) == StateDim && state.size(3) == StateDim &&
            state.stride(3) == 1 && state.stride(2) == StateDim &&
            state.stride(1) == StateDim * StateDim,
        "unsupported Qwen4 mono GDN cache layout");
    const bool dim_first = conv.size(1) == ConvChannels;
    const int dim = dim_first ? 1 : 2, time = dim_first ? 2 : 1;
    TORCH_CHECK(
        conv.size(dim) == ConvChannels && conv.size(time) >= width + 2,
        "Qwen4 mono GDN conv state is too small");
    const auto table = page_table(slots);
    TORCH_CHECK(table.columns >= width, "Qwen4 mono GDN state table width");
    if (accepted) vector(*accepted, at::kInt, table.requests);
    p.gdn = {
        mutable_bf(conv),
        state.data_ptr(),
        state_bf16,
        sigmoid_gate,
        conv.stride(0),
        state.stride(0),
        int(conv.stride(time)),
        int(conv.stride(dim)),
        int(conv.size(time)),
        int(conv.size(0)),
        int(state.size(0)),
        table,
        accepted ? accepted->const_data_ptr<int32_t>() : nullptr,
        int(width)};
    launch(vllmGetQueue(device_), p, false);
  }

  void
  qsa(Tensor input,
      std::optional<Tensor> previous,
      std::optional<Tensor> injection,
      Tensor hidden,
      Tensor output,
      Tensor next_injection,
      Tensor positions,
      std::vector<Tensor> meta,
      std::vector<Tensor> caches,
      Tensor selection,
      int64_t active_rows,
      bool skip_topk) {
    auto p = step(input, previous, injection, hidden, output, next_injection);
    TORCH_CHECK(
        is_qsa_ && caches.size() == 3 && meta.size() == 8 && active_rows > 0 &&
            active_rows <= p.rows,
        "invalid Qwen4 mono QSA decode step");
    auto& q = p.qsa;
    // Main cache is [pages, 1, tokens, 512]. Side caches are QSA's
    // transposed [pages, tokens, 1, width] views of the same block layout.
    q.kv = paged(caches[0], 2, 2 * HeadDim);
    q.raw_has_rope = caches[1].size(-1) == IndexDim + 12;
    q.raw = paged(caches[1], 1, q.raw_has_rope ? IndexDim + 12 : IndexDim);
    q.compressed = paged(caches[2], 1, IndexDim);
    q.kv_pages = page_table(meta[0]);
    q.raw_pages = page_table(meta[1]);
    q.compressed_pages = page_table(meta[2]);
    for (int i = 3; i < 7; ++i)
      vector(meta[i], at::kLong, active_rows);
    vector(meta[7], at::kInt, active_rows);
    q.kv_slots = meta[3].const_data_ptr<int64_t>();
    q.raw_slots = meta[4].const_data_ptr<int64_t>();
    q.compressed_slots = meta[5].const_data_ptr<int64_t>();
    q.logical = meta[6].const_data_ptr<int64_t>();
    q.requests = meta[7].const_data_ptr<int32_t>();
    on_device(positions, at::kLong);
    TORCH_CHECK(
        (positions.dim() == 1 ||
         (positions.dim() == 2 && positions.size(0) == 3)) &&
            positions.size(-1) == p.rows,
        "Qwen4 mono expects one or three RoPE coordinates per row");
    q.positions = positions.const_data_ptr<int64_t>();
    q.position_stride = positions.stride(-1);
    q.axis_stride = positions.dim() == 2 ? positions.stride(0) : 0;
    on_device(selection, at::kInt);
    TORCH_CHECK(
        selection.dim() == 2 && selection.size(0) >= p.rows &&
            selection.size(1) == SelectionWidth && selection.stride(1) == 1,
        "invalid Qwen4 mono QSA selection buffer");
    q.selection = selection.data_ptr<int32_t>();
    q.selection_stride = selection.stride(0);
    q.active_rows = active_rows;
    q.skip_topk = skip_topk;
    q.score_stride = score_stride_;
    if (score_stride_)
      q.long_scores = reinterpret_cast<float*>(
          scratch_.data_ptr<uint8_t>() + WorkspaceBytes);
    if (p.rows == 1 && !skip_topk) {
      // One WG-specialized launch (P groups 0..31, I groups 32..63), then K3,
      // in order on the current queue. skip_topk keeps the single-kernel path.
      auto& queue = vllmGetQueue(device_);
      if (q.long_scores)
        launch_qsa_spec_long(queue, p);
      else
        launch_qsa_spec(queue, p);
      launch_qsa_co_back(queue, p);
      return;
    }
    launch(vllmGetQueue(device_), p, true);
  }

 private:
  void on_device(const Tensor& t, at::ScalarType dtype) const {
    TORCH_CHECK(
        t.is_xpu() && t.get_device() == device_ && t.scalar_type() == dtype,
        "Qwen4 mono expected ",
        dtype,
        " XPU:",
        device_,
        " tensor, got ",
        t.scalar_type(),
        " ",
        t.device(),
        " ",
        t.sizes());
  }

  void
  owned(const Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) const {
    on_device(t, dtype);
    TORCH_CHECK(
        t.sizes() == shape && t.is_contiguous(),
        "Qwen4 mono expected contiguous ",
        dtype,
        " ",
        shape,
        ", got ",
        t.sizes(),
        " stride ",
        t.strides());
  }

  void vector(const Tensor& t, at::ScalarType dtype, int64_t size) const {
    on_device(t, dtype);
    TORCH_CHECK(
        t.dim() == 1 && t.size(0) >= size && t.stride(0) == 1,
        "Qwen4 mono invalid metadata vector ",
        t.sizes());
  }

  Matrix
  matrix(Tensor& w, const Tensor& s, int k, int n, int experts = 0) const {
    on_device(w, s.defined() ? at::kFloat8_e4m3fn : at::kBFloat16);
    TORCH_CHECK(
        w.dim() == (experts ? 3 : 2) && w.size(-2) == n && w.size(-1) == k,
        "Qwen4 mono expected weight [",
        n,
        ",",
        k,
        "], got ",
        w.sizes());
    TORCH_CHECK(
        !experts || w.size(0) == experts, "Qwen4 mono invalid expert count");
    if (s.defined()) {
      on_device(s, at::kFloat);
      TORCH_CHECK(
          s.is_contiguous() && s.numel() == (experts ? experts : 1),
          "Qwen4 mono expects one scale per FP8 weight matrix");
    }
    // Keep the existing tensor lifetime in storage_. A KN view of an
    // already packed expert is reused; the model's prefill weight is untouched.
    if (n > 1) {
      TORCH_CHECK(n % Subgroup == 0, "Qwen4 mono projection width alignment");
      w = w.transpose(-1, -2).contiguous().transpose(-1, -2);
    } else {
      TORCH_CHECK(w.is_contiguous(), "Qwen4 mono requires a dense scalar gate");
    }
    if (s.defined()) require_finite_fp8(w);
    return {
        w.const_data_ptr(),
        s.defined() ? s.const_data_ptr<float>() : nullptr,
        int(w.stride(-1))};
  }

  Table page_table(const Tensor& t) const {
    on_device(t, at::kInt);
    TORCH_CHECK(
        t.dim() == 2 && t.size(1) && t.stride(1) == 1,
        "Qwen4 mono expected row-major page or state-slot table");
    return {
        t.const_data_ptr<int32_t>(),
        int(t.stride(0)),
        int(t.size(1)),
        int(t.size(0))};
  }

  PagedCache paged(const Tensor& t, int time_dim, int cols) const {
    on_device(t, at::kBFloat16);
    TORCH_CHECK(
        t.dim() == 4 && t.size(3 - time_dim) == 1 && t.size(3) == cols &&
            t.stride(3) == 1 && t.size(time_dim) > 0 &&
            t.stride(time_dim) % 4 == 0 && t.stride(0) % 4 == 0,
        "Qwen4 mono unsupported paged cache layout ",
        t.sizes(),
        " stride ",
        t.strides());
    return {
        mutable_bf(t),
        t.stride(0),
        t.stride(time_dim),
        int(t.size(time_dim)),
        int(t.size(0))};
  }

  Step step(
      const Tensor& input,
      const std::optional<Tensor>& previous,
      const std::optional<Tensor>& injection,
      const Tensor& hidden,
      const Tensor& output,
      const Tensor& next_injection) const {
    TORCH_CHECK(
        input.dim() == 2 && input.size(0) >= 1 && input.size(0) <= Rows,
        "Qwen4 mono supports 1 to 32 rows");
    const auto rows = input.size(0);
    owned(input, at::kBFloat16, {rows, Streams});
    owned(hidden, at::kBFloat16, {rows, Streams});
    owned(output, at::kBFloat16, {rows, Hidden});
    owned(next_injection, at::kBFloat16, {rows, Branches});
    if (previous) owned(*previous, at::kBFloat16, {rows, Hidden});
    if (injection) {
      on_device(*injection, at::kBFloat16);
      TORCH_CHECK(
          previous && injection->sizes() == at::IntArrayRef({rows, Branches}) &&
              injection->stride(1) == 1,
          "Qwen4 mono invalid HC injection view");
    }
    Step p{};
    p.layer_slot = layer_slot_;
    p.input = bf(input);
    p.previous = previous ? bf(*previous) : nullptr;
    p.injection = injection ? bf(*injection) : nullptr;
    p.injection_stride = injection ? injection->stride(0) : 0;
    p.hidden = mutable_bf(hidden);
    p.output = mutable_bf(output);
    p.next_injection = mutable_bf(next_injection);
    p.rows = rows;
    p.epsilon = epsilon_;
    p.weights = params_;
    p.work = static_cast<Workspace*>(scratch_.data_ptr());
    p.control = static_cast<Control*>(counters_.data_ptr());
    p.health = region_->health().data_ptr<int32_t>();
    p.own = own_;
    p.peer = peer_;
    return p;
  }

  c10::intrusive_ptr<Region> region_;
  Tensor scratch_, counters_;
  std::vector<Tensor> storage_;
  Weights params_{};
  bool is_qsa_;
  float epsilon_;
  int device_;
  uint32_t layer_slot_;
  int score_stride_;
  uint64_t *own_, *peer_;
};

}  // namespace

TORCH_LIBRARY(qwen4_mono, m) {
  m.def("supported", &supported);
  m.def(
      "kernel_resources", +[](bool qsa) {
        TORCH_CHECK(supported(), "Qwen4 mono requires an eligible Xe2 device");
        return kernel_resources(vllmGetQueue(), qsa);
      });
  m.def(
      "long_qsa_kernel_resources", +[]() {
        TORCH_CHECK(supported(), "Qwen4 mono requires an eligible Xe2 device");
        return kernel_resources(vllmGetQueue(), true, true);
      });
  m.def("mailbox_bytes", +[]() -> int64_t { return MailboxBytes; });
  m.def("workspace_bytes", +[]() -> int64_t { return WorkspaceBytes; });
  m.def("workspace_bytes_for_context", &workspace_bytes_for_context);
  m.def(
      "control_words",
      +[]() -> int64_t { return sizeof(Control) / sizeof(int32_t); });
  m.class_<Region>("Region")
      .def(torch::init<int64_t>())
      .def("export_info", &Region::export_info)
      .def("open", &Region::open)
      .def("health", &Region::health);
  m.class_<Layer>("Layer")
      .def(
          torch::init<
              c10::intrusive_ptr<Region>,
              int64_t,
              Tensor,
              Tensor,
              std::vector<Tensor>,
              bool,
              double>())
      .def("gdn", &Layer::gdn)
      .def("qsa", &Layer::qsa);
}

}  // namespace vllm::xpu::qwen4_mono
