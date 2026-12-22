// SPDX-License-Identifier: Apache-2.0
// MXFP8 decode launchers.
#include "greedy_traits_mxfp8.hpp"
#include "../kernel/xe_moe_decode_mxfp8.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {
template bool launch_mxfp8_decode<GreedyDtype::MXFP8>(
    sycl::queue&, GreedyArguments const&, int);
}  // namespace gpu::cutlass_kernel::grouped_gemm
