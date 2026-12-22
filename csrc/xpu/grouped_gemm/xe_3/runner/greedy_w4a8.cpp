// SPDX-License-Identifier: Apache-2.0
#include "greedy_traits_w4a8.hpp"
#include "../kernel/xe_moe_gemm_greedy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {
template void
launch_greedy<GreedyDtype::W4A8>(sycl::queue&, GreedyArguments, int);
template bool greedy_wants_dynamic<GreedyDtype::W4A8>(
    sycl::queue&, int, int, int, int64_t, int);
}  // namespace gpu::cutlass_kernel::grouped_gemm
