#pragma once
#include <ATen/ATen.h>

at::Tensor grouped_gemm_w4a16_xe3(
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& scales,
    const std::optional<at::Tensor>& bias,
    at::Tensor d,
    const at::Tensor& counts,
    int64_t n,
    int64_t k,
    int64_t experts);
