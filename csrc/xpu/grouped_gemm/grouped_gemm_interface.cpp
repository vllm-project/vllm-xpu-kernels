#include "csrc/utils.h"
#include "grouped_gemm_interface.h"
#include <stdio.h>

#ifdef VLLM_XPU_ENABLE_XE2
  #include "xe_2/grouped_gemm_xe2.h"
  #include "xe_2/moe_decode_gemv_xe2.h"
#endif
#ifdef VLLM_XPU_ENABLE_XE3P
  #include "xe_3/grouped_gemm_xe3.h"
#endif

static torch::Tensor grouped_gemm_dispatch(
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
    const std::string& scheduler,
    int64_t num_tokens,
    bool b_prepacked,
    bool w2,
    const c10::optional<at::Tensor>& expert_plan,
    bool expert_plan_ready) {
  const bool force_xe3p = vllm::xpu::force_xe3p_kernel();
#ifdef VLLM_XPU_ENABLE_XE3P
  if (force_xe3p || vllm::xpu::is_xe3p_arch()) {
    // Xe3P consumes block-scaled activations (MXFP8 / MXFP4 / block-FP8)
    // natively, so ptr_A_scale is forwarded to the device kernel.
    return cutlass_grouped_gemm_xe3(
        ptr_A,
        ptr_A_scale,
        ptr_B,
        ptr_B_scale,
        ptr_bias,
        ptr_D,
        rows_per_expert,
        N,
        K,
        num_experts,
        scheduler,
        num_tokens,
        b_prepacked,
        w2,
        expert_plan,
        expert_plan_ready);
  }
#else
  TORCH_CHECK(
      !force_xe3p,
      "FORCE_XE3P_KERNEL is set, but XE3P grouped GEMM is not enabled in "
      "this build.");
#endif
  // Only the Xe3P kernel reads prepacked weights.
  TORCH_CHECK(
      !b_prepacked,
      "b_prepacked weights are only supported by the Xe3P grouped GEMM "
      "kernel");
#ifdef VLLM_XPU_ENABLE_XE2
  // BMG / PVC / LNL and the Xe3 client parts run the xe_2 kernel, which
  // consumes high-precision activations only.
  (void)ptr_A_scale;
  if (MoE::try_moe_decode_gemv_xe2(
          ptr_A,
          ptr_B,
          ptr_B_scale,
          ptr_bias,
          ptr_D,
          rows_per_expert,
          N,
          K,
          num_experts)) {
    return ptr_D;
  }
  return cutlass_grouped_gemm_xe2(
      ptr_A,
      ptr_B,
      ptr_B_scale,
      ptr_bias,
      ptr_D,
      rows_per_expert,
      N,
      K,
      num_experts);
#else
  TORCH_CHECK(
      false, "No cutlass grouped GEMM kernel is enabled in this build.");
#endif
}

torch::Tensor cutlass_grouped_gemm_interface(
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
    const std::string& scheduler,
    int64_t num_tokens,
    bool b_prepacked,
    const c10::optional<at::Tensor>& expert_plan,
    bool expert_plan_ready) {
  return grouped_gemm_dispatch(
      ptr_A,
      ptr_A_scale,
      ptr_B,
      ptr_B_scale,
      ptr_bias,
      ptr_D,
      rows_per_expert,
      N,
      K,
      num_experts,
      scheduler,
      num_tokens,
      b_prepacked,
      false,
      expert_plan,
      expert_plan_ready);
}

torch::Tensor cutlass_grouped_gemm_w2_interface(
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
    const std::string& scheduler,
    int64_t num_tokens,
    bool b_prepacked,
    const c10::optional<at::Tensor>& expert_plan,
    bool expert_plan_ready) {
  return grouped_gemm_dispatch(
      ptr_A,
      ptr_A_scale,
      ptr_B,
      ptr_B_scale,
      ptr_bias,
      ptr_D,
      rows_per_expert,
      N,
      K,
      num_experts,
      scheduler,
      num_tokens,
      b_prepacked,
      true,
      expert_plan,
      expert_plan_ready);
}

int64_t xe3_grouped_gemm_b_prepack_group(const std::string& dtype) {
#ifdef VLLM_XPU_ENABLE_XE3P
  return cutlass_grouped_gemm_xe3_b_prepack_group(dtype);
#else
  return 0;
#endif
}

torch::Tensor cutlass_grouped_gemm_gate_up_interface(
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
    double clamp_limit,
    const std::string& scheduler,
    int64_t num_tokens,
    bool b_prepacked,
    const c10::optional<at::Tensor>& ptr_D_scale,
    int64_t routed_rows) {
  // Fused gate/up is an Xe3P-only kernel. Callers must route other devices to
  // the plain grouped GEMM + activation path.
#ifdef VLLM_XPU_ENABLE_XE3P
  TORCH_CHECK(
      vllm::xpu::force_xe3p_kernel() || vllm::xpu::is_xe3p_arch(),
      "fused gate/up grouped GEMM is only available on Xe3P (CRI/NVL-P)");
  return cutlass_grouped_gemm_gate_up_xe3(
      ptr_A,
      ptr_A_scale,
      ptr_B,
      ptr_B_scale,
      ptr_bias,
      ptr_D,
      rows_per_expert,
      inter,
      K,
      num_experts,
      activation,
      clamp_limit,
      scheduler,
      num_tokens,
      b_prepacked,
      ptr_D_scale,
      routed_rows);
#else
  TORCH_CHECK(
      false, "fused gate/up grouped GEMM requires the Xe3P kernel build");
#endif
}

std::string cutlass_grouped_gemm_gate_up_supported_interface() {
#ifdef VLLM_XPU_ENABLE_XE3P
  return cutlass_grouped_gemm_gate_up_supported();
#else
  return std::string();
#endif
}
