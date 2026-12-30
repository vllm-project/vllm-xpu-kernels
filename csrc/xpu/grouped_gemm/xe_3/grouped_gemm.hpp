#include <torch/all.h>
#include <limits>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "runner/greedy_dispatch.hpp"
#include "csrc/utils.h"

namespace gpu::cutlass_kernel {

// Ring of zeroed int32 tile counters per XPU stream.
inline int32_t* stream_tile_counter(
    c10::xpu::XPUStream const& stream, at::TensorOptions const& opts) {
  constexpr int kSlots = 1 << 22;
  struct Ring {
    c10::DeviceIndex dev;
    c10::StreamId sid;
    at::Tensor buf;
    int next = 0;
  };
  static std::mutex mutex;
  static std::vector<Ring> pool;
  const auto dev = stream.device_index();
  const auto sid = stream.id();
  const std::lock_guard<std::mutex> lock(mutex);
  for (auto& r : pool) {
    if (r.dev == dev && r.sid == sid) {
      int32_t* base = r.buf.data_ptr<int32_t>();
      if (r.next == kSlots) {
        stream.queue().fill<int32_t>(base, 0, kSlots);
        r.next = 0;
      }
      return base + r.next++;
    }
  }
  at::Tensor buf = at::zeros({kSlots}, opts.dtype(at::kInt));
  int32_t* ptr = buf.data_ptr<int32_t>();
  pool.push_back(Ring{dev, sid, std::move(buf), 1});
  return ptr;
}

// Record a fresh zeroed counter during graph capture; use the ring otherwise.
inline int32_t* acquire_tile_counter(
    c10::xpu::XPUStream const& stream,
    at::TensorOptions const& opts,
    at::Tensor& cap_holder) {
  if (stream.is_capturing()) {
    cap_holder = at::zeros({1}, opts.dtype(at::kInt));
    return cap_holder.data_ptr<int32_t>();
  }
  return stream_tile_counter(stream, opts);
}

// K atoms per prepack group the Xe3 kernel expects for a weight dtype, 0 when
// it reads the weights unpacked. dtype is one of bf16, fp16, mxfp8, mxfp4,
// w4a8, fp8_tensor, int4, int4_fp8 or fp8_block.
inline int64_t grouped_gemm_b_prepack_group(const std::string& dtype) {
  using grouped_gemm::greedy_b_prepack_group;
  using grouped_gemm::GreedyDtype;
  // INT4 interleaves weights and scales in a separate prepack step.
  if (dtype == "int4" || dtype == "int4_fp8") return 0;
  if (dtype == "bf16") return greedy_b_prepack_group(GreedyDtype::BF16);
  if (dtype == "fp16") return greedy_b_prepack_group(GreedyDtype::FP16);
  if (dtype == "mxfp8") return greedy_b_prepack_group(GreedyDtype::MXFP8);
  if (dtype == "mxfp4") return greedy_b_prepack_group(GreedyDtype::MXFP4);
  if (dtype == "w4a8") return greedy_b_prepack_group(GreedyDtype::W4A8);
  if (dtype == "fp8_tensor")
    return greedy_b_prepack_group(GreedyDtype::FP8Tensor);
  if (dtype == "fp8_block")
    return greedy_b_prepack_group(GreedyDtype::FP8Block);
  TORCH_CHECK(
      false,
      "unknown grouped GEMM dtype \"",
      dtype,
      "\"; expected int4, int4_fp8, bf16, fp16, mxfp8, mxfp4, w4a8, fp8_tensor "
      "or fp8_block");
}

/* gemm2(group_A, w2, output, offset) */

at::Tensor grouped_gemm_func(
    at::Tensor& ptr_A,
    const c10::optional<at::Tensor>& ptr_A_scale,
    at::Tensor& ptr_B,
    const c10::optional<at::Tensor>& ptr_B_scale,
    const c10::optional<at::Tensor>& ptr_bias,
    at::Tensor& ptr_D,
    at::Tensor& rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t groups,
    const std::string& scheduler = "default",
    int64_t num_tokens = 0,
    bool b_prepacked = false,
    bool w2 = false,
    const c10::optional<at::Tensor>& expert_plan = c10::nullopt,
    bool expert_plan_ready = false) {
  auto xpu_stream = at::xpu::getCurrentXPUStream(ptr_A.device().index());
  auto& dpcpp_queue = xpu_stream.queue();
  auto A_dtype = ptr_A.dtype();

  // How tile indices are handed out across workgroups; the greedy tile shapes
  // are identical under all three. "default" dispatches per shape and is what
  // serving wants, the other two pin one schedule for debugging.
  TORCH_CHECK(
      scheduler == "default" || scheduler == "dynamic" || scheduler == "static",
      "scheduler must be \"default\", \"static\" or \"dynamic\", but got: ",
      scheduler);
  const auto scheduler_mode =
      scheduler == "dynamic"  ? grouped_gemm::GreedyScheduler::Dynamic
      : scheduler == "static" ? grouped_gemm::GreedyScheduler::Static
                              : grouped_gemm::GreedyScheduler::Default;

  // Every stride is rebuilt from {N, K, groups} via make_cute_packed_stride()
  // and the tensors' own strides are never read, so a mismatched layout is
  // silently wrong instead of an error. LayoutA/C/D are RowMajor for all
  // policies; LayoutB is RowMajor (dense along N) except for the 4-bit weight
  // policies (mxfp4, w4a8) which are ColumnMajor (dense along K). Both scale
  // surfaces are MN-major.
  const bool a_is_fp4 = A_dtype == at::kFloat4_e2m1fn_x2;
  const bool b_is_fp4 = ptr_B.dtype() == at::kFloat4_e2m1fn_x2;
  const int64_t A_K = a_is_fp4 ? K / 2 : K;

  TORCH_CHECK(groups > 0 && N > 0 && K > 0, "N, K and num_experts must be > 0");
  TORCH_CHECK(!a_is_fp4 || K % 2 == 0, "K must be even for 4-bit ptr_A");

  // The XE 2D block copies need each row of B and D to start on a 128-bit
  // boundary, and cutlass reports a violation by aborting the process rather
  // than returning, so reject it here instead.
  const int64_t b_bits = ptr_B.dtype().itemsize() * 8 / (b_is_fp4 ? 2 : 1);
  const int64_t a_bits = ptr_A.dtype().itemsize() * 8 / (a_is_fp4 ? 2 : 1);
  const int64_t d_bits = ptr_D.dtype().itemsize() * 8;
  TORCH_CHECK(
      (N * b_bits) % 128 == 0 && (N * d_bits) % 128 == 0,
      "N must be a multiple of 128 bits of the weight and output element type, "
      "so N must be a multiple of 32 for 4-bit, 16 for 8-bit and 8 for 16-bit "
      "weights");
  TORCH_CHECK(
      K % (128 / a_bits) == 0 && (!b_is_fp4 || K % (128 / b_bits) == 0),
      "K must provide 128-bit aligned activation and packed-weight rows");

  TORCH_CHECK(
      ptr_A.dim() == 2 && ptr_A.size(1) == A_K && ptr_A.is_contiguous(),
      "ptr_A must be a contiguous 2D [total_M, K] tensor, with K halved when "
      "it is 4-bit packed");

  TORCH_CHECK(
      ptr_D.dim() == 2 && ptr_D.size(0) == ptr_A.size(0) &&
          ptr_D.size(1) == N && ptr_D.is_contiguous(),
      "ptr_D must be a contiguous 2D [total_M, N] tensor");

  TORCH_CHECK(
      ptr_B.dim() == 3 && ptr_B.size(0) == groups,
      "ptr_B must be 3D with one leading entry per expert");
  // B's K extent: K itself, or for prepacked weights K rounded up to a whole
  // prepack group (checked against the dtype's group in CHECK_B_PREPACK).
  int64_t b_k = K;
  if (b_is_fp4) {
    b_k = 2 * ptr_B.size(2);
    TORCH_CHECK(
        ptr_B.size(1) == N && b_k >= K && ptr_B.is_contiguous(),
        "4-bit ptr_B must be a contiguous [num_experts, N, K/2] tensor");
  } else {
    // Element (e, n, k) must sit at e * N * b_k + n + k * N. Callers spell
    // that either as a contiguous (E, b_k, N) or as an (E, N, b_k) view of it.
    const bool kn = ptr_B.size(2) == N && ptr_B.is_contiguous();
    b_k = kn ? ptr_B.size(1) : ptr_B.size(2);
    TORCH_CHECK(
        b_k >= K && (kn || (ptr_B.size(1) == N && ptr_B.stride(0) == N * b_k &&
                            (N == 1 || ptr_B.stride(1) == 1) &&
                            (b_k == 1 || ptr_B.stride(2) == N))),
        "ptr_B must be dense along N: either a contiguous [num_experts, K, N] "
        "tensor or its [num_experts, N, K] transposed view");
  }
  TORCH_CHECK(
      b_prepacked || b_k == K,
      "ptr_B spans K=",
      b_k,
      " but K=",
      K,
      "; only prepacked weights pad K");

  TORCH_CHECK(
      rows_per_expert.dim() == 1 && rows_per_expert.numel() == groups &&
          rows_per_expert.scalar_type() == at::kInt &&
          rows_per_expert.is_contiguous(),
      "rows_per_expert must be a contiguous 1D int32 tensor with one entry "
      "per expert");

  // cutlass_grouped_gemm_xe3() has already expanded the caller's
  // [num_experts, N] bias into one fp32 row per token (ElementC).
  if (ptr_bias) {
    TORCH_CHECK(
        ptr_bias->dim() == 2 && ptr_bias->size(0) == ptr_A.size(0) &&
            ptr_bias->size(1) == N && ptr_bias->is_contiguous() &&
            ptr_bias->scalar_type() == at::kFloat,
        "ptr_bias must expand to a contiguous fp32 [total_M, N] tensor, so the "
        "caller's bias must be [num_experts, N]");
  }

  if (ptr_A_scale && ptr_A_scale->dtype() == at::kFloat8_e8m0fnu) {
    const int64_t scale_k = (K + 31) / 32;
    TORCH_CHECK(
        ptr_B_scale && ptr_B_scale->dtype() == at::kFloat8_e8m0fnu,
        "block-scaled grouped GEMM requires an e8m0 ptr_B_scale");
    // reorder_mxfp_scales() hands over a plain [padded_M, scale_k] buffer that
    // it filled MN-major, so only its extent is meaningful here. Each expert's
    // row count is rounded up to a multiple of 4.
    TORCH_CHECK(
        ptr_A_scale->dim() == 2 && ptr_A_scale->size(1) == scale_k &&
            ptr_A_scale->is_contiguous(),
        "ptr_A_scale must be a contiguous [padded_M, ceil(K/32)] tensor");
    TORCH_CHECK(
        ptr_A_scale->size(0) >= ptr_A.size(0) &&
            ptr_A_scale->size(0) <= ptr_A.size(0) + 3 * groups,
        "ptr_A_scale must have total_M rows with each expert padded up to a "
        "multiple of 4");
    // Element (e, n, k) must sit at e * N * scale_k + n + k * N.
    TORCH_CHECK(
        ptr_B_scale->dim() == 3 && ptr_B_scale->size(0) == groups &&
            ((ptr_B_scale->size(1) == scale_k && ptr_B_scale->size(2) == N &&
              ptr_B_scale->is_contiguous()) ||
             (ptr_B_scale->size(1) == N && ptr_B_scale->size(2) == scale_k &&
              ptr_B_scale->stride(0) == N * scale_k &&
              (N == 1 || ptr_B_scale->stride(1) == 1) &&
              (scale_k == 1 || ptr_B_scale->stride(2) == N))),
        "ptr_B_scale must be dense along N: either a contiguous "
        "[num_experts, ceil(K/32), N] tensor or its [num_experts, N, "
        "ceil(K/32)] transposed view");
  } else if (ptr_A_scale && ptr_A_scale->dtype() == at::kFloat) {
    TORCH_CHECK(
        ptr_B_scale && ptr_B_scale->dtype() == at::kFloat,
        "fp8 grouped GEMM requires a float32 ptr_B_scale");
    if (ptr_A_scale->numel() == 1) {
      TORCH_CHECK(
          ptr_B_scale->numel() == groups,
          "per-tensor fp8 ptr_B_scale must hold one scale per expert");
    } else {
      const int64_t scale_k = (K + 127) / 128;
      const int64_t scale_n = (N + 127) / 128;
      TORCH_CHECK(
          ptr_A_scale->numel() == ptr_A.size(0) * scale_k,
          "block fp8 ptr_A_scale must hold total_M * ceil(K/128) scales");
      TORCH_CHECK(
          ptr_B_scale->dim() == 3 && ptr_B_scale->size(0) == groups &&
              ptr_B_scale->size(1) == scale_n &&
              ptr_B_scale->size(2) == scale_k && ptr_B_scale->is_contiguous(),
          "block fp8 ptr_B_scale must be a contiguous [num_experts, "
          "ceil(N/128), ceil(K/128)] tensor");
    }
  }

  TORCH_CHECK(
      N <= std::numeric_limits<int>::max() &&
          K <= std::numeric_limits<int>::max() &&
          groups <= std::numeric_limits<int>::max(),
      "Xe3 greedy GEMM requires N, K and num_experts to fit in int32");

  // A prepacked build reads every eligible dtype's weights as the DPAS B
  // register image (see prepack_xe3_grouped_gemm_weight), so the caller's
  // layout must match what the kernel was built for. The image is kept per
  // expert, so the shape checks above still describe its extent.
#define CHECK_B_PREPACK(DTYPE)                                                \
  do {                                                                        \
    constexpr int prepack_group = grouped_gemm::greedy_b_prepack_group(       \
        grouped_gemm::GreedyDtype::DTYPE);                                    \
    TORCH_CHECK(                                                              \
        b_prepacked == (prepack_group > 0),                                   \
        prepack_group > 0                                                     \
            ? "this build reads " #DTYPE                                      \
              " weights prepacked: pass b_prepacked=True with weights from "  \
              "prepack_xe3_grouped_gemm_weight()"                             \
            : "this build reads " #DTYPE                                      \
              " weights unpacked, so b_prepacked must be False");             \
    if constexpr (prepack_group > 0) {                                        \
      const int64_t group_k = prepack_group * 256 / b_bits;                   \
      TORCH_CHECK(                                                            \
          N % 16 == 0 && b_k == (K + group_k - 1) / group_k * group_k,        \
          "prepacked " #DTYPE " weights need N % 16 == 0 and K padded to a ", \
          "multiple of ",                                                     \
          group_k,                                                            \
          ", but got N=",                                                     \
          N,                                                                  \
          ", K=",                                                             \
          K,                                                                  \
          " over a B of K=",                                                  \
          b_k);                                                               \
    }                                                                         \
  } while (0)

  // The layer's shared decode plan (GreedyArguments::plan_offset): the MXFP4
  // w13 entry writes it and the w2 entry reads it, whenever both see a row
  // total and token count under which every expert fits one Tiny row tile,
  // and it lies within an int32 byte offset of rows_per_expert. Other dtypes
  // ignore it.
  if (expert_plan) {
    TORCH_CHECK(
        expert_plan->scalar_type() == at::kInt &&
            expert_plan->is_contiguous() &&
            expert_plan->numel() >= 4 * (groups + 1) &&
            expert_plan->device() == ptr_A.device() &&
            reinterpret_cast<uintptr_t>(expert_plan->data_ptr()) % 16 == 0,
        "expert_plan must be a contiguous, 16-byte aligned int32 tensor of at "
        "least 4 * (num_experts + 1) elements on the GEMM's device");
  }
  int plan_offset = 0;
  if (expert_plan && grouped_gemm::shares_decode_plan(
                         ptr_A.size(0), int(groups), num_tokens)) {
    const int64_t bytes =
        int64_t(reinterpret_cast<uintptr_t>(expert_plan->data_ptr())) -
        int64_t(reinterpret_cast<uintptr_t>(rows_per_expert.data_ptr()));
    if (bytes != 0 && bytes == int64_t(int32_t(bytes)))
      plan_offset = int(bytes);
  }

#define CALL_GREEDY(DTYPE)                                                  \
  do {                                                                      \
    CHECK_B_PREPACK(DTYPE);                                                 \
    const bool dynamic_scheduler =                                          \
        !grouped_gemm::mxfp4_decode_takes(                                  \
            grouped_gemm::GreedyDtype::DTYPE,                               \
            int(N),                                                         \
            int(K),                                                         \
            int(groups),                                                    \
            int64_t(ptr_A.size(0)),                                         \
            int(num_tokens),                                                \
            ptr_bias.has_value(),                                           \
            plan_offset != 0 && expert_plan_ready) &&                       \
        !grouped_gemm::mxfp8_decode_takes(                                  \
            grouped_gemm::GreedyDtype::DTYPE,                               \
            int(N),                                                         \
            int(K),                                                         \
            int(groups),                                                    \
            int64_t(ptr_A.size(0)),                                         \
            int(num_tokens),                                                \
            ptr_bias.has_value()) &&                                        \
        (scheduler_mode == grouped_gemm::GreedyScheduler::Dynamic ||        \
         (scheduler_mode == grouped_gemm::GreedyScheduler::Default &&       \
          grouped_gemm::greedy_wants_dynamic<                               \
              grouped_gemm::GreedyDtype::DTYPE>(                            \
              dpcpp_queue,                                                  \
              int(N),                                                       \
              int(K),                                                       \
              int(groups),                                                  \
              int64_t(ptr_A.size(0)),                                       \
              int(num_tokens))));                                           \
    at::Tensor cap_counter;                                                 \
    int32_t* tile_counter = nullptr;                                        \
    if (dynamic_scheduler) {                                                \
      if (plan_offset && grouped_gemm::GreedyDtype::DTYPE ==                \
                             grouped_gemm::GreedyDtype::MXFP4W2) {          \
        tile_counter = expert_plan->data_ptr<int>() +                       \
                       grouped_gemm::shared_plan_counter(int(groups));      \
      } else {                                                              \
        tile_counter =                                                      \
            acquire_tile_counter(xpu_stream, ptr_A.options(), cap_counter); \
      }                                                                     \
    }                                                                       \
    grouped_gemm::launch_greedy<grouped_gemm::GreedyDtype::DTYPE>(          \
        dpcpp_queue,                                                        \
        {ptr_A.data_ptr(),                                                  \
         ptr_A_scale ? ptr_A_scale->data_ptr() : nullptr,                   \
         ptr_B.data_ptr(),                                                  \
         ptr_B_scale ? ptr_B_scale->data_ptr() : nullptr,                   \
         ptr_bias ? ptr_bias->data_ptr<float>() : nullptr,                  \
         ptr_D.data_ptr(),                                                  \
         rows_per_expert.data_ptr<int>(),                                   \
         int(N),                                                            \
         int(K),                                                            \
         int(groups),                                                       \
         int64_t(ptr_A.size(0)),                                            \
         tile_counter,                                                      \
         dynamic_scheduler,                                                 \
         false,                                                             \
         int(b_k),                                                          \
         grouped_gemm::is_mxfp4(grouped_gemm::GreedyDtype::DTYPE)           \
             ? plan_offset                                                  \
             : 0,                                                           \
         scheduler_mode != grouped_gemm::GreedyScheduler::Default,          \
         grouped_gemm::is_mxfp4(grouped_gemm::GreedyDtype::DTYPE) &&        \
             plan_offset != 0 && expert_plan_ready},                        \
        int(num_tokens));                                                   \
  } while (0)

  if (A_dtype == at::kBFloat16) {
    CALL_GREEDY(BF16);
  } else if (A_dtype == at::kHalf) {
    CALL_GREEDY(FP16);
  } else if (
      A_dtype == at::kFloat8_e4m3fn && ptr_A_scale &&
      ptr_A_scale->dtype() == at::kFloat8_e8m0fnu) {
    if (ptr_B.dtype() == at::kFloat4_e2m1fn_x2) {
      // W4A8: MXFP8 activation (A=e4m3) x MXFP4 weight (B=e2m1). Same e8m0
      // block scales as the symmetric recipes; only the weight is 4-bit.
      CALL_GREEDY(W4A8);
    } else {
      CALL_GREEDY(MXFP8);
    }
  } else if (
      A_dtype == at::kFloat4_e2m1fn_x2 && ptr_A_scale &&
      ptr_A_scale->dtype() == at::kFloat8_e8m0fnu) {
    if (w2)
      CALL_GREEDY(MXFP4W2);
    else
      CALL_GREEDY(MXFP4);
  } else if (
      A_dtype == at::kFloat8_e4m3fn && ptr_A_scale &&
      ptr_A_scale->dtype() == at::kFloat) {
    // Per-tensor FP8 carries a single scalar A scale [1] and one scalar per
    // expert [E]; anything else is the 128x128 block-scaled recipe.
    if (ptr_A_scale->numel() == 1) {
      CALL_GREEDY(FP8Tensor);
    } else {
      CALL_GREEDY(FP8Block);
    }
  } else {
    TORCH_CHECK(
        false,
        "grouped_gemm_func only supports BF16/FP16/MXFP8/MXFP4/FP8(block) "
        "dtypes, but got: ",
        A_dtype);
  }
#undef CALL_GREEDY
#undef CHECK_B_PREPACK
  return ptr_D;
}

// Fused gate/up: grouped gemm1 (w13 = gate+up, 2*inter-wide) with the gate/up
// activation folded into the epilogue, writing the activated inter-wide output.
// ptr_A is [total_M, K], ptr_B is [num_experts, *, *] spelling the 2*inter-wide
// weight (gate then up along N), ptr_D is [total_M, inter]. Phase 1 supports
// BF16 / FP16 only. `activation` is the MoEActivationKind enum value.
at::Tensor grouped_gemm_gate_up_func(
    at::Tensor& ptr_A,
    const c10::optional<at::Tensor>& ptr_A_scale,
    at::Tensor& ptr_B,
    const c10::optional<at::Tensor>& ptr_B_scale,
    const c10::optional<at::Tensor>& ptr_bias,
    at::Tensor& ptr_D,
    at::Tensor& rows_per_expert,
    int64_t inter,
    int64_t K,
    int64_t groups,
    int64_t activation,
    double clamp_limit,
    const std::string& scheduler = "default",
    int64_t num_tokens = 0,
    bool b_prepacked = false,
    const c10::optional<at::Tensor>& ptr_D_scale = c10::nullopt,
    // Rows of A that rows_per_expert covers, where the caller knows that
    // (under expert parallelism only part of A is routed to these experts).
    int64_t routed_rows = 0) {
  auto xpu_stream = at::xpu::getCurrentXPUStream(ptr_A.device().index());
  auto& dpcpp_queue = xpu_stream.queue();
  auto A_dtype = ptr_A.dtype();
  const int64_t N2 = 2 * inter;
  // Fused MXFP4 output: ptr_D is packed e2m1 [total_M, inter/2] and
  // ptr_D_scale the e8m0 gemm2 A-scale surface (per-expert MN-major, rows
  // padded to 4: at least (total_M + 3 * num_experts) * inter/32 bytes).
  const bool quant_d = ptr_D_scale.has_value();
  const int64_t routed = routed_rows > 0 && routed_rows < ptr_A.size(0)
                             ? routed_rows
                             : ptr_A.size(0);
  const bool quant_large =
      quant_d && routed > groups * grouped_gemm::kGateUpQuantLargeRows;

  TORCH_CHECK(
      scheduler == "default" || scheduler == "dynamic" || scheduler == "static",
      "scheduler must be \"default\", \"static\" or \"dynamic\", but got: ",
      scheduler);
  const auto scheduler_mode =
      scheduler == "dynamic"  ? grouped_gemm::GreedyScheduler::Dynamic
      : scheduler == "static" ? grouped_gemm::GreedyScheduler::Static
                              : grouped_gemm::GreedyScheduler::Default;

  TORCH_CHECK(
      groups > 0 && inter > 0 && K > 0, "inter, K and num_experts must be > 0");
  // MXFP8: A=e4m3 with e8m0 A/B block scales. Per-tensor FP8: A=e4m3 with
  // float scalars (A one global, B one per expert). Block FP8: A=e4m3 with
  // float 128x128 block scales. Otherwise BF16/FP16.
  const bool is_mxfp8 = A_dtype == at::kFloat8_e4m3fn && ptr_A_scale &&
                        ptr_A_scale->dtype() == at::kFloat8_e8m0fnu;
  // W4A8: e4m3 activation x e2m1 4-bit weight, e8m0 block scales (same MXBlock
  // mainloop as MXFP8, different Cfg element types). Distinguished from MXFP8
  // by the 4-bit weight dtype.
  const bool is_w4a8 = is_mxfp8 && ptr_B.dtype() == at::kFloat4_e2m1fn_x2;
  // MXFP4: 4-bit e2m1 activation and weight, e8m0 block scales.
  const bool is_mxfp4 = A_dtype == at::kFloat4_e2m1fn_x2 && ptr_A_scale &&
                        ptr_A_scale->dtype() == at::kFloat8_e8m0fnu;
  const bool is_fp8_tensor = A_dtype == at::kFloat8_e4m3fn && ptr_A_scale &&
                             ptr_A_scale->dtype() == at::kFloat &&
                             ptr_A_scale->numel() == 1;
  const bool is_fp8_block = A_dtype == at::kFloat8_e4m3fn && ptr_A_scale &&
                            ptr_A_scale->dtype() == at::kFloat &&
                            ptr_A_scale->numel() > 1;
  TORCH_CHECK(
      A_dtype == at::kBFloat16 || A_dtype == at::kHalf || is_mxfp8 ||
          is_mxfp4 || is_fp8_tensor || is_fp8_block,
      "fused gate/up supports BF16/FP16, MXFP8/MXFP4/W4A8, per-tensor or block "
      "FP8 ptr_A, but got: ",
      A_dtype);
  if (is_mxfp8 || is_mxfp4) {
    TORCH_CHECK(
        ptr_B_scale && ptr_B_scale->dtype() == at::kFloat8_e8m0fnu,
        "MX fused gate/up requires an e8m0 ptr_B_scale");
  } else if (is_fp8_tensor) {
    TORCH_CHECK(
        ptr_B_scale && ptr_B_scale->dtype() == at::kFloat &&
            ptr_B_scale->numel() == groups,
        "per-tensor FP8 fused gate/up requires a float ptr_B_scale with one "
        "scale per expert");
  } else if (is_fp8_block) {
    const int64_t sk = (K + 127) / 128;
    const int64_t sn = (N2 + 127) / 128;
    TORCH_CHECK(
        ptr_B_scale && ptr_B_scale->dtype() == at::kFloat &&
            ptr_B_scale->dim() == 3 && ptr_B_scale->size(0) == groups &&
            ptr_B_scale->size(1) == sn && ptr_B_scale->size(2) == sk &&
            ptr_B_scale->is_contiguous(),
        "block FP8 fused gate/up requires a contiguous float ptr_B_scale "
        "[num_experts, ceil(2*inter/128), ceil(K/128)]");
    TORCH_CHECK(
        ptr_A_scale->numel() == ptr_A.size(0) * sk,
        "block FP8 ptr_A_scale must hold total_M * ceil(K/128) scales");
  } else {
    TORCH_CHECK(
        !ptr_A_scale.has_value() && !ptr_B_scale.has_value(),
        "unquantized fused gate/up takes no A/B scales");
  }

  const bool a_is_fp4 = A_dtype == at::kFloat4_e2m1fn_x2;
  const bool b_is_fp4 = ptr_B.dtype() == at::kFloat4_e2m1fn_x2;
  const int64_t A_K = a_is_fp4 ? K / 2 : K;
  const int64_t b_bits = ptr_B.dtype().itemsize() * 8 / (b_is_fp4 ? 2 : 1);
  const int64_t a_bits = ptr_A.dtype().itemsize() * 8 / (a_is_fp4 ? 2 : 1);
  const int64_t d_bits = ptr_D.dtype().itemsize() * 8;
  TORCH_CHECK(
      (N2 * b_bits) % 128 == 0 && (inter * d_bits) % 128 == 0,
      "2*inter must be a multiple of 128 weight bits and inter a multiple of "
      "128 output bits");
  TORCH_CHECK(K % (128 / a_bits) == 0, "K alignment");

  TORCH_CHECK(
      ptr_A.dim() == 2 && ptr_A.size(1) == A_K && ptr_A.is_contiguous(),
      "ptr_A must be a contiguous 2D [total_M, K] tensor (K halved for 4-bit)");
  if (quant_d) {
    // MXFP4 writes packed e2m1 [total_M, inter/2]; MXFP8 and W4A8 (MXFP8
    // activations) write e4m3 [total_M, inter].
    TORCH_CHECK(
        (is_mxfp4 || is_mxfp8) && inter % 32 == 0,
        "fused gate/up output quantization (ptr_D_scale) needs MXFP4, MXFP8 "
        "or W4A8 inputs and inter % 32 == 0");
    const bool fp4_out = is_mxfp4;
    TORCH_CHECK(
        (fp4_out ? (ptr_D.scalar_type() == at::kFloat4_e2m1fn_x2 ||
                    ptr_D.scalar_type() == at::kByte)
                 : (ptr_D.scalar_type() == at::kFloat8_e4m3fn ||
                    ptr_D.scalar_type() == at::kByte)) &&
            ptr_D.dim() == 2 && ptr_D.size(0) == ptr_A.size(0) &&
            ptr_D.size(1) == (fp4_out ? inter / 2 : inter) &&
            ptr_D.is_contiguous(),
        "quantized ptr_D must be a contiguous packed e2m1 [total_M, inter/2] "
        "(MXFP4) or e4m3 [total_M, inter] (MXFP8 / W4A8) tensor");
    TORCH_CHECK(
        (ptr_D_scale->scalar_type() == at::kFloat8_e8m0fnu ||
         ptr_D_scale->scalar_type() == at::kByte) &&
            ptr_D_scale->device() == ptr_A.device() &&
            ptr_D_scale->is_contiguous() &&
            ptr_D_scale->numel() >= (ptr_A.size(0) + 3 * groups) * (inter / 32),
        "ptr_D_scale must be a contiguous e8m0 surface on ptr_A's device of "
        "at least (total_M + 3 * num_experts) * inter/32 scales");
  } else {
    TORCH_CHECK(
        ptr_D.dim() == 2 && ptr_D.size(0) == ptr_A.size(0) &&
            ptr_D.size(1) == inter && ptr_D.is_contiguous(),
        "ptr_D must be a contiguous 2D [total_M, inter] tensor");
  }
  TORCH_CHECK(
      ptr_B.dim() == 3 && ptr_B.size(0) == groups,
      "ptr_B must be 3D with one leading entry per expert");

  // B's K extent: K, or K padded to a whole prepack group for prepacked
  // weights. 4-bit weights are [E, 2*inter, K/2] contiguous (dense along K);
  // wider weights are dense along N: a contiguous (E, K, 2*inter) or its (E,
  // 2*inter, K) view.
  int64_t b_k;
  if (b_is_fp4) {
    b_k = 2 * ptr_B.size(2);
    TORCH_CHECK(
        ptr_B.size(1) == N2 && b_k >= K && ptr_B.is_contiguous(),
        "4-bit ptr_B must be a contiguous [num_experts, 2*inter, K/2] tensor");
  } else {
    const bool kn = ptr_B.size(2) == N2 && ptr_B.is_contiguous();
    b_k = kn ? ptr_B.size(1) : ptr_B.size(2);
    TORCH_CHECK(
        b_k >= K &&
            (kn || (ptr_B.size(1) == N2 && ptr_B.stride(0) == N2 * b_k &&
                    (N2 == 1 || ptr_B.stride(1) == 1) &&
                    (b_k == 1 || ptr_B.stride(2) == N2))),
        "ptr_B must be dense along N (2*inter): a contiguous "
        "[num_experts, K, 2*inter] tensor or its [num_experts, 2*inter, K] "
        "view");
  }
  TORCH_CHECK(b_prepacked || b_k == K, "ptr_B spans K=", b_k, " but K=", K);

  TORCH_CHECK(
      rows_per_expert.dim() == 1 && rows_per_expert.numel() == groups &&
          rows_per_expert.scalar_type() == at::kInt &&
          rows_per_expert.is_contiguous(),
      "rows_per_expert must be a contiguous 1D int32 tensor per expert");

  // Bias is expanded to fp32 [total_M, 2*inter] (gate then up along N).
  if (ptr_bias) {
    TORCH_CHECK(
        ptr_bias->dim() == 2 && ptr_bias->size(0) == ptr_A.size(0) &&
            ptr_bias->size(1) == N2 && ptr_bias->is_contiguous() &&
            ptr_bias->scalar_type() == at::kFloat,
        "ptr_bias must expand to a contiguous fp32 [total_M, 2*inter] tensor");
  }

  TORCH_CHECK(
      N2 <= std::numeric_limits<int>::max() &&
          K <= std::numeric_limits<int>::max() &&
          groups <= std::numeric_limits<int>::max(),
      "fused gate/up requires 2*inter, K and num_experts to fit in int32");

  TORCH_CHECK(
      activation >= 0 && activation <= 5,
      "activation must be one of the MoEActivationKind values 0..5");
  const auto act = static_cast<grouped_gemm::MoEActivationKind>(activation);
  const bool has_clamp = clamp_limit > 0.0;

#define CHECK_GATE_UP_PREPACK(DTYPE)                                    \
  do {                                                                  \
    constexpr int prepack_group = grouped_gemm::greedy_b_prepack_group( \
        grouped_gemm::GreedyDtype::DTYPE);                              \
    TORCH_CHECK(                                                        \
        b_prepacked == (prepack_group > 0),                             \
        "fused gate/up weight prepack mismatch for " #DTYPE);           \
    if constexpr (prepack_group > 0) {                                  \
      const int64_t group_k = prepack_group * 256 / b_bits;             \
      TORCH_CHECK(                                                      \
          N2 % 16 == 0 && b_k == (K + group_k - 1) / group_k * group_k, \
          "prepacked " #DTYPE                                           \
          " gate/up weights need 2*inter % 16 == 0 and "                \
          "K padded to a multiple of ",                                 \
          group_k);                                                     \
    }                                                                   \
  } while (0)

#define CALL_GATE_UP(DTYPE)                                                  \
  do {                                                                       \
    CHECK_GATE_UP_PREPACK(DTYPE);                                            \
    const bool dynamic_scheduler =                                           \
        scheduler_mode == grouped_gemm::GreedyScheduler::Dynamic ||          \
        (scheduler_mode == grouped_gemm::GreedyScheduler::Default &&         \
         grouped_gemm::gate_up_wants_dynamic<                                \
             grouped_gemm::GreedyDtype::DTYPE>(                              \
             dpcpp_queue,                                                    \
             int(inter),                                                     \
             int(K),                                                         \
             int(groups),                                                    \
             int64_t(ptr_A.size(0)),                                         \
             int(num_tokens)));                                              \
    at::Tensor cap_counter;                                                  \
    int32_t* tile_counter =                                                  \
        dynamic_scheduler                                                    \
            ? acquire_tile_counter(xpu_stream, ptr_A.options(), cap_counter) \
            : nullptr;                                                       \
    grouped_gemm::launch_gate_up<grouped_gemm::GreedyDtype::DTYPE>(          \
        dpcpp_queue,                                                         \
        {ptr_A.data_ptr(),                                                   \
         ptr_A_scale ? ptr_A_scale->data_ptr() : nullptr,                    \
         ptr_B.data_ptr(),                                                   \
         ptr_B_scale ? ptr_B_scale->data_ptr() : nullptr,                    \
         ptr_bias ? ptr_bias->data_ptr<float>() : nullptr,                   \
         ptr_D.data_ptr(),                                                   \
         rows_per_expert.data_ptr<int>(),                                    \
         int(inter),                                                         \
         int(K),                                                             \
         int(groups),                                                        \
         int64_t(ptr_A.size(0)),                                             \
         tile_counter,                                                       \
         dynamic_scheduler,                                                  \
         quant_large,                                                        \
         int(b_k),                                                           \
         act,                                                                \
         has_clamp,                                                          \
         float(clamp_limit),                                                 \
         quant_d ? ptr_D_scale->data_ptr() : nullptr});                      \
  } while (0)

  if (is_w4a8) {
    CALL_GATE_UP(W4A8);
  } else if (is_mxfp8) {
    CALL_GATE_UP(MXFP8);
  } else if (is_mxfp4) {
    CALL_GATE_UP(MXFP4);
  } else if (is_fp8_block) {
    CALL_GATE_UP(FP8Block);
  } else if (is_fp8_tensor) {
    CALL_GATE_UP(FP8Tensor);
  } else if (A_dtype == at::kBFloat16) {
    CALL_GATE_UP(BF16);
  } else {
    CALL_GATE_UP(FP16);
  }
#undef CALL_GATE_UP
#undef CHECK_GATE_UP_PREPACK
  return ptr_D;
}

}  // namespace gpu::cutlass_kernel
