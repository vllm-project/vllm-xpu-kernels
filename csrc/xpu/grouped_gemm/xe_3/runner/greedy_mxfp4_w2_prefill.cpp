// SPDX-License-Identifier: Apache-2.0
#include "greedy_mxfp4_traits.hpp"
#include "../kernel/xe_moe_gemm_greedy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {
template void launch_greedy_config<
    GreedyDtype::MXFP4W2,
    GreedyTraits<GreedyDtype::MXFP4W2>::MidN,
    GreedyTraits<GreedyDtype::MXFP4W2>::TileK,
    GreedyStore::NativeNoBias>(sycl::queue&, GreedyArguments, int);
}  // namespace gpu::cutlass_kernel::grouped_gemm
