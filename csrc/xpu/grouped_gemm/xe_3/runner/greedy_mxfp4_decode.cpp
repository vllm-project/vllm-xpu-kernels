// SPDX-License-Identifier: Apache-2.0
// MXFP4 decode launchers, both entries.
#include "greedy_mxfp4_traits.hpp"
#include "../kernel/xe_moe_decode_mxfp4.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {
template bool launch_mxfp4_decode<GreedyDtype::MXFP4>(
    sycl::queue&, GreedyArguments const&, int);
template bool launch_mxfp4_decode<GreedyDtype::MXFP4W2>(
    sycl::queue&, GreedyArguments const&, int);
}  // namespace gpu::cutlass_kernel::grouped_gemm
