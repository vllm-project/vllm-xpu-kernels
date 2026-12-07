#include <torch/all.h>
#include <string>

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
    const std::string& scheduler = "default",
    int64_t num_tokens = 0,
    bool b_prepacked = false,
    const c10::optional<at::Tensor>& expert_plan = c10::nullopt,
    bool expert_plan_ready = false);

// expert_plan: an int32 buffer of at least 4 * (num_experts + 1) elements
// shared by one layer's two GEMMs. The w13 entry writes the layer's compacted
// decode plan into it and the w2 entry reads it, when the dtype (MXFP4) and
// the routing (every expert within one 128-row tile) allow; pass the same
// buffer and rows_per_expert to both, w13 first. Otherwise, or when it lies
// 2 GiB or more from rows_per_expert, it is ignored.
// expert_plan_ready: remap_hidden_states already wrote the plan.

// MoE down projection (w2); same arguments as cutlass_grouped_gemm_interface.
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
    const std::string& scheduler = "default",
    int64_t num_tokens = 0,
    bool b_prepacked = false,
    const c10::optional<at::Tensor>& expert_plan = c10::nullopt,
    bool expert_plan_ready = false);

int64_t xe3_grouped_gemm_b_prepack_group(const std::string& dtype);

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
    double clamp_limit = 0.0,
    const std::string& scheduler = "default",
    int64_t num_tokens = 0,
    bool b_prepacked = false,
    const c10::optional<at::Tensor>& ptr_D_scale = c10::nullopt,
    int64_t routed_rows = 0);

// Comma-separated "dtype:activation:clamp" list of the fused gate/up kernels
// this build compiled; empty on non-Xe3 builds. The Python fused path queries
// this to fall back to the non-fused kernel for triples it did not build.
std::string cutlass_grouped_gemm_gate_up_supported_interface();
