// SPDX-License-Identifier: Apache-2.0
#include "greedy_mxfp4_traits.hpp"
#include "../kernel/xe_moe_gemm_greedy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

extern template void launch_greedy_config<
    GreedyDtype::MXFP4,
    GreedyTraits<GreedyDtype::MXFP4>::MidN,
    GreedyTraits<GreedyDtype::MXFP4>::TileK,
    GreedyStore::Aligned>(sycl::queue&, GreedyArguments, int);

template void
launch_greedy<GreedyDtype::MXFP4>(sycl::queue&, GreedyArguments, int);
template bool greedy_wants_dynamic<GreedyDtype::MXFP4>(
    sycl::queue&, int, int, int, int64_t, int);
}  // namespace gpu::cutlass_kernel::grouped_gemm
