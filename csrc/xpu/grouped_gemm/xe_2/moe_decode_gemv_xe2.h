#pragma once

#include <torch/all.h>

namespace MoE {

// Returns true if the call was handled by the 128-GRF Battlemage decode GEMV
// path for NVFP4 (E2M1 x E4M3, gs=16) or MXFP4 (E2M1 x E8M0, gs=32), false if
// the caller should fall back to cutlass_grouped_gemm_xe2.
bool try_moe_decode_gemv_xe2(
    const torch::Tensor& ptr_A,
    const torch::Tensor& ptr_B,
    const c10::optional<at::Tensor>& ptr_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor& ptr_D,
    const torch::Tensor& rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t num_experts);

}  // namespace MoE
