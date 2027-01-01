#include <algorithm>
#include <limits>
#include <vector>
#include "fp4_gemm_w4a4.h"
#include "fp8_gemm_w8a8.h"
#include "fp8_gemm_w8a16.h"
#include "int4_gemm_w4a16.h"
#include "int4_gemm_w4a8.h"
#include "mxfp4_gemm_w4a16.h"
#ifdef VLLM_MXFP4_BMG_AVAILABLE
  #include "utils.h"
  #include "xpu/gemv/xe_2/mxfp4_w4a16.h"
#endif

inline bool is_supported_fp8(at::ScalarType t) {
  return (t == at::ScalarType::Float8_e5m2) ||
         (t == at::ScalarType::Float8_e4m3fn);
}

inline bool is_supported_fp4(at::ScalarType t) {
  return t == at::ScalarType::Float4_e2m1fn_x2;
}

// If `out` is given, it is validated against A/B (device, dtype, and shape)
// and returned as-is so the result can be written in place into it;
// otherwise a new output tensor is allocated using `out_dtype` (defaulting
// to fp16).
torch::Tensor check_and_create_output_tensor(
    const torch::Tensor& A,
    const torch::Tensor& B,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& out = std::nullopt) {
  TORCH_CHECK(
      A.dim() == 2 || A.dim() == 3,
      "OneDNN Matmul only support 2D and 3D inputs!\n");
  TORCH_CHECK(
      B.dim() == 2 || B.dim() == 3,
      "OneDNN Matmul only support 2D and 3D weights!\n");
  if (B.dim() == 3) {
    TORCH_CHECK(
        A.dim() == 3,
        "OneDNN Matmul expects 3D input when using batched weights!\n");
    TORCH_CHECK(
        A.size(0) == B.size(0),
        "OneDNN Matmul expects input and weight batches to match, got ",
        A.size(0),
        " and ",
        B.size(0),
        ".");
  }

  if (B.scalar_type() == at::ScalarType::Int) {
    TORCH_CHECK(
        B.strides()[B.dim() - 2] == 1, "Int4 weight must be in NT format!\n");
  }

  std::vector<int64_t> result_shape;

  if (A.dim() == 2) {
    result_shape = {A.size(0), B.size(-1)};
    // src{m, k}, wei{k, n}, bias{n}, dst{m, n}
  } else {
    result_shape = {A.size(0), A.size(1), B.size(-1)};
    // src{b, m, k}, wei{k, n}, bias{n}, dst{b, m, n}
  }

  if (out.has_value()) {
    const auto& out_ = out.value();
    const c10::IntArrayRef expected_shape(result_shape);
    TORCH_CHECK(
        out_.device() == A.device(),
        "OneDNN Matmul expects out on device ",
        A.device(),
        ", got ",
        out_.device(),
        ".");
    TORCH_CHECK(
        out_.sizes() == expected_shape,
        "OneDNN Matmul expects out of shape ",
        expected_shape,
        ", got ",
        out_.sizes(),
        ".");
    TORCH_CHECK(
        !out_dtype.has_value() || out_.scalar_type() == out_dtype.value(),
        "OneDNN Matmul expects out of dtype ",
        out_dtype.value_or(out_.scalar_type()),
        ", got ",
        out_.scalar_type(),
        ".");
    return out_;
  }

  // deal with input shape [m, b, k] stride [k, m * k, 1]
  auto k = A.size(A.dim() - 1);
  auto n = result_shape.back();
  auto res_stride = A.strides().vec();
  for (int i = 0; i < res_stride.size() - 1; i++) {
    res_stride[i] = res_stride[i] / k * n;
  }

  // If out_dtype is not given, use fp16 as default
  const auto out_dtype_ = out_dtype.value_or(torch::kHalf);
  auto options = A.options().dtype(out_dtype_);
  return at::empty_strided(result_shape, res_stride, options);
}

static torch::Tensor fp8_gemm_common(
    const torch::Tensor& A,  // [b, m ,k]
    const torch::Tensor& B,  // [k, n]
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& A_scale_,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_,
    std::optional<torch::Tensor> out) {
  const at::DeviceGuard device_guard(A.device());
  // The weight B may be provided in a transposed (NT) layout, and A supports
  // strided layouts, so both are excluded from the contiguity check.
  TORCH_CHECK(
      !A_scale_.has_value() || A_scale_.value().is_contiguous(),
      "A_scale must be contiguous for fp8 matmul");
  TORCH_CHECK(
      !B_scale_.has_value() || B_scale_.value().is_contiguous(),
      "B_scale must be contiguous for fp8 matmul");
  TORCH_CHECK(
      !bias_.has_value() || bias_.value().is_contiguous(),
      "bias must be contiguous for fp8 matmul");
  // When `out` is given, it is validated and written in place; otherwise a
  // new output tensor is allocated.
  torch::Tensor result = check_and_create_output_tensor(A, B, out_dtype, out);
  auto a_st = A.scalar_type();
  auto b_st = B.scalar_type();
  TORCH_CHECK(
      is_supported_fp8(a_st) && is_supported_fp8(b_st) && a_st == b_st,
      "input and weight must be f8_e5m2 or f8_e4m3fn for fp8 matmul");
  TORCH_CHECK(
      result.scalar_type() == torch::kFloat16 ||
          result.scalar_type() == torch::kBFloat16,
      "output must be float16 or bfloat16 for fp8 matmul");
  // check if nt format
  bool is_nt = B.strides()[B.dim() - 2] == 1;

  torch::Tensor A_scale = A_scale_.value_or(at::ones({1}, torch::kFloat));
  torch::Tensor B_scale = B_scale_.value_or(at::ones({1}, torch::kFloat));
  oneDNN::dnnl_matmul_w8a8_fp8(result, A, B, is_nt, bias_, A_scale, B_scale);
  return result;
}

torch::Tensor fp8_gemm(
    const torch::Tensor& A,
    const torch::Tensor& B,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& A_scale_,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_) {
  return fp8_gemm_common(
      A, B, out_dtype, A_scale_, B_scale_, bias_, std::nullopt);
}

torch::Tensor fp8_gemm_out(
    torch::Tensor out,
    const torch::Tensor& A,
    const torch::Tensor& B,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& A_scale_,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_) {
  return fp8_gemm_common(
      A, B, out_dtype, A_scale_, B_scale_, bias_, std::move(out));
}

torch::Tensor fp8_bmm(
    const torch::Tensor& A,  // [b, m ,k]
    const torch::Tensor& B,  // [b, k, n]
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& A_scale_,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_) {
  const at::DeviceGuard device_guard(A.device());
  TORCH_CHECK(A.dim() == 3, "fp8_bmm expects A to be a 3D tensor");
  TORCH_CHECK(B.dim() == 3, "fp8_bmm expects B to be a 3D tensor");
  TORCH_CHECK(
      !A_scale_.has_value() || A_scale_.value().is_contiguous(),
      "A_scale must be contiguous for fp8 matmul");
  TORCH_CHECK(
      !B_scale_.has_value() || B_scale_.value().is_contiguous(),
      "B_scale must be contiguous for fp8 matmul");
  torch::Tensor result = check_and_create_output_tensor(A, B, out_dtype);
  auto a_st = A.scalar_type();
  auto b_st = B.scalar_type();
  TORCH_CHECK(
      is_supported_fp8(a_st) && is_supported_fp8(b_st) && a_st == b_st,
      "input and weight must be f8_e5m2 or f8_e4m3fn for fp8 matmul");
  TORCH_CHECK(
      result.scalar_type() == torch::kFloat16 ||
          result.scalar_type() == torch::kBFloat16,
      "output must be float16 or bfloat16 for fp8 matmul");
  // check if nt format
  bool is_nt = B.strides()[B.dim() - 2] == 1;

  torch::Tensor A_scale = A_scale_.value_or(at::ones({1}, torch::kFloat));
  torch::Tensor B_scale = B_scale_.value_or(at::ones({1}, torch::kFloat));
  oneDNN::dnnl_batch_matmul_w8a8_fp8(
      result, A, B, is_nt, bias_, A_scale, B_scale);
  return result;
}

torch::Tensor fp8_gemm_w8a16(
    const torch::Tensor& A,
    const torch::Tensor& B,
    const std::optional<torch::Tensor>& B_scale_,
    const std::optional<torch::Tensor>& bias_) {
  const at::DeviceGuard device_guard(A.device());
  // The weight B may be provided in a transposed (NT) layout, and A supports
  // strided layouts, so both are excluded from the contiguity check.
  TORCH_CHECK(
      !B_scale_.has_value() || B_scale_.value().is_contiguous(),
      "B_scale must be contiguous for fp8 matmul");
  TORCH_CHECK(
      !bias_.has_value() || bias_.value().is_contiguous(),
      "bias must be contiguous for fp8 matmul");
  torch::Tensor result = check_and_create_output_tensor(A, B, A.scalar_type());
  TORCH_CHECK(
      is_supported_fp8(B.scalar_type()),
      "weight must be f8_e5m2 or f8_e4m3fn for fp8 matmul");
  // check if nt format
  bool is_nt = B.strides()[B.dim() - 2] == 1;

  torch::Tensor B_scale = B_scale_.has_value()
                              ? B_scale_.value()
                              : at::ones({1}, B.options().dtype(A.dtype()));
  oneDNN::dnnl_matmul_w8a16_fp8(result, A, B, is_nt, bias_, B_scale);
  return result;
}

torch::Tensor fp4_gemm(
    const torch::Tensor& A,
    const torch::Tensor& B,
    const torch::Tensor& A_scale,
    const torch::Tensor& B_scale,
    std::optional<c10::ScalarType> out_dtype,
    const std::optional<torch::Tensor>& bias) {
  const at::DeviceGuard device_guard(A.device());
  TORCH_CHECK(
      A_scale.is_contiguous(), "A_scale must be contiguous for fp4 matmul");
  TORCH_CHECK(
      B_scale.is_contiguous(), "B_scale must be contiguous for fp4 matmul");
  torch::Tensor result = check_and_create_output_tensor(A, B, out_dtype);
  auto a_st = A.scalar_type();
  auto b_st = B.scalar_type();
  TORCH_CHECK(
      is_supported_fp4(a_st) && is_supported_fp4(b_st) && a_st == b_st,
      "input and weight must be f4_e2m1x2 or f4_e2m1x2 for fp4 matmul");
  TORCH_CHECK(
      result.scalar_type() == torch::kFloat16 ||
          result.scalar_type() == torch::kBFloat16,
      "output must be float16 or bfloat16 for fp4 matmul");
  // check if nt format
  bool is_nt = B.strides()[B.dim() - 2] == 1;
  oneDNN::dnnl_matmul_w4a4_fp4(result, A, B, is_nt, bias, A_scale, B_scale);
  return result;
}

#ifdef VLLM_MXFP4_BMG_AVAILABLE
namespace {
bool aligned64(const at::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 64 == 0;
}

bool use_bmg_mxfp4(int64_t m, int64_t n, int64_t k, at::ScalarType dtype) {
  if (m < 9 || m > 24 || (dtype != at::kHalf && dtype != at::kBFloat16)) {
    return false;
  }
  // Each lane reads a 64-byte line of B, and a group covers 16 columns.
  if (k % 128 != 0 || n % 16 != 0) return false;

  // Bound dispatch to the dense projection sizes evaluated on G31.
  // Narrow outputs need a third DPAS tile to win on queued calls.
  if (k < 4096 || k > 32768) return false;
  if (n >= 2048 && n <= 4096) return m >= 17;
  return n >= 8192 && n <= 16384 && k >= 8192;
}
}  // namespace
#endif

torch::Tensor mxfp4_gemm_w4a16(
    const torch::Tensor& A,
    const torch::Tensor& B,
    const torch::Tensor& B_scale,
    const std::optional<torch::Tensor>& bias) {
  const at::DeviceGuard device_guard(A.device());
  TORCH_CHECK(
      A.dim() == 2 && A.stride(1) == 1, "A must be [M, K] contiguous along K");
  TORCH_CHECK(
      is_supported_fp4(B.scalar_type()) && B.dim() == 2 && B.stride(0) == 1,
      "B must be a [K/2, N] f4_e2m1x2 view of an [N, K/2] tensor");
  const int64_t K = A.size(1), N = B.size(1);
  TORCH_CHECK(K == 2 * B.size(0), "K mismatch");
  TORCH_CHECK(K % 32 == 0, "K must be a multiple of 32, got ", K);
  TORCH_CHECK(
      std::max({A.size(0), K, N}) <= std::numeric_limits<int>::max(),
      "M, N and K must fit in int32");
  TORCH_CHECK(
      B_scale.scalar_type() == at::ScalarType::Float8_e8m0fnu &&
          B_scale.is_contiguous() && B_scale.dim() == 2 &&
          B_scale.size(0) == K / 32 && B_scale.size(1) == N,
      "B_scale must be contiguous [K/32, N] e8m0");
  TORCH_CHECK(
      !bias.has_value() || bias->is_contiguous(), "bias must be contiguous");
  torch::Tensor result = at::empty({A.size(0), B.size(1)}, A.options());
#ifdef VLLM_MXFP4_BMG_AVAILABLE
  const auto M = A.size(0);
  const auto dev_id = A.get_device();
  if (!bias && use_bmg_mxfp4(M, N, K, A.scalar_type()) && A.stride(0) == K &&
      B.stride(1) == K / 2 && B_scale.stride(0) == N &&
      B_scale.stride(1) == 1 && aligned64(A) && aligned64(B) &&
      aligned64(B_scale) && aligned64(result) && A.device() == B.device() &&
      A.device() == B_scale.device() && vllm::xpu::is_bmg_g31(dev_id)) {
    vllm::xpu::mxfp4_w4a16_bmg(
        vllm::xpu::vllmGetQueue(dev_id),
        A.data_ptr(),
        static_cast<const uint8_t*>(B.data_ptr()),
        static_cast<const uint8_t*>(B_scale.data_ptr()),
        result.data_ptr(),
        M,
        N,
        K,
        A.scalar_type() == at::kBFloat16);
    return result;
  }
#endif
  if (A.size(0) > 0) {
    oneDNN::dnnl_matmul_w4a16_mxfp4(result, A, B, bias, B_scale);
  }
  return result;
}

torch::Tensor int4_gemm_w4a16(
    const torch::Tensor& A_,  // src, [b, m, k]
    const torch::Tensor& B,   // quantized weight, [k, n]
    const std::optional<torch::Tensor>& bias,
    const torch::Tensor& B_scale,  // [k/group_size, n]
    const torch::Tensor& B_zp,     // [k/group_size, n/8]
    int64_t group_size,
    const std::optional<torch::Tensor>& g_idx) {
  const at::DeviceGuard device_guard(A_.device());

  TORCH_CHECK(
      B_scale.is_contiguous(), "B_scale must be contiguous for int4 matmul");

  // For GPTQ with desc_act=True scenario
  auto A = g_idx.has_value() ? A_.index_select(-1, g_idx.value()) : A_;
  torch::Tensor result = check_and_create_output_tensor(A, B, A.scalar_type());

  oneDNN::dnnl_matmul_w4a16_int4(result, A, B, bias, B_scale, B_zp, group_size);
  return result;
}

torch::Tensor int4_gemm_w4a8(
    const torch::Tensor& A_,       // quantized inputs, [b, m, k]
    const torch::Tensor& A_scale,  // [b * m, 1] or [b]
    const torch::Tensor& A_zp,     // [b * m, 1] or [b]
    const torch::Tensor& B,        // quantized weight, [k, n]
    const torch::Tensor& B_scale,  // [k/group_size, n]
    const torch::Tensor& B_zp,     // [k/group_size, n/8]
    int64_t group_size,
    const std::optional<torch::Tensor>& g_idx,
    const std::optional<torch::Tensor>& bias) {
  const at::DeviceGuard device_guard(A_.device());

  TORCH_CHECK(
      A_scale.is_contiguous(), "A_scale must be contiguous for int4 matmul");
  TORCH_CHECK(
      B_scale.is_contiguous(), "B_scale must be contiguous for int4 matmul");

  // Select indices if provided (for GPTQ with desc_act=True)
  const torch::Tensor& A =
      g_idx.has_value() ? A_.index_select(-1, g_idx.value()) : A_;

  // Validate quantization format for input A
  const bool per_token_A =
      (A_scale.dim() == 2 && A_scale.size(1) == 1 && A_zp.dim() == 2 &&
       A_zp.size(1) == 1);
  const bool per_tensor_A = (A_scale.dim() == 1 && A_zp.dim() == 1);
  TORCH_CHECK(
      per_token_A || per_tensor_A,
      "Int4-Int8 matmul expects quantized input A to be per-token ([b*m,1]) or "
      "per-tensor ([b]) quantized!");

  torch::Tensor result = check_and_create_output_tensor(A, B, torch::kHalf);

  oneDNN::dnnl_matmul_w4a8_int4(
      result, A, A_scale, A_zp, B, B_scale, B_zp, group_size, bias);

  return result;
}
