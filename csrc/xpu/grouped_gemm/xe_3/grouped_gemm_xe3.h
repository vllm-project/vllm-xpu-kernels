#pragma once

#include <torch/all.h>
#include <string>

torch::Tensor cutlass_grouped_gemm_xe3(
    torch::Tensor ptr_A,
    const c10::optional<at::Tensor>& ptr_A_scale,
    torch::Tensor ptr_B,
    const c10::optional<at::Tensor>& ptr_B_scale,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    const std::string& scheduler = "default",
    int64_t num_tokens = 0,
    bool b_prepacked = false,
    bool w2 = false,
    const c10::optional<at::Tensor>& expert_plan = c10::nullopt,
    bool expert_plan_ready = false);

int64_t cutlass_grouped_gemm_xe3_b_prepack_group(const std::string& dtype);

torch::Tensor cutlass_grouped_gemm_gate_up_xe3(
    torch::Tensor ptr_A,
    const c10::optional<at::Tensor>& ptr_A_scale,
    torch::Tensor ptr_B,
    const c10::optional<at::Tensor>& ptr_B_scale,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor ptr_D,
    torch::Tensor rows_per_expert,
    int64_t inter,
    int64_t K,
    int64_t num_experts,
    int64_t activation,
    double clamp_limit = 0.0,
    const std::string& scheduler = "default",
    int64_t num_tokens = 0,
    bool b_prepacked = false,
    const c10::optional<at::Tensor>& ptr_D_scale = c10::nullopt,
    int64_t routed_rows = 0);

// Comma-separated "dtype:activation:clamp" list of the fused gate/up kernels
// this build compiled (see cutlass_grouped_gemm_gate_up_supported in the .cpp).
std::string cutlass_grouped_gemm_gate_up_supported();

namespace gpu::cutlass_kernel::grouped_gemm {
// Signed INT4 pairs along K. Bias and scales retain their expert dimension.
at::Tensor run_int4(
    const at::Tensor& a,
    const std::optional<at::Tensor>& a_scale,
    const at::Tensor& b,
    const at::Tensor& scales,
    const std::optional<at::Tensor>& bias,
    at::Tensor d,
    const at::Tensor& counts,
    int64_t n,
    int64_t k,
    int64_t experts,
    const std::optional<at::Tensor>& expert_plan,
    bool expert_plan_ready,
    bool b_prepacked);
}  // namespace gpu::cutlass_kernel::grouped_gemm
