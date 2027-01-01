// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace vllm::xpu {
// BMG G31 only. The caller validates the small-M window, 64-byte alignment,
// N % 16 == 0 and K % 128 == 0. All pointers refer to the original storage.
void mxfp4_w4a16_bmg(
    sycl::queue& queue,
    const void* a,
    const uint8_t* b,
    const uint8_t* scales,
    void* out,
    int m,
    int n,
    int k,
    bool bf16);
}  // namespace vllm::xpu
