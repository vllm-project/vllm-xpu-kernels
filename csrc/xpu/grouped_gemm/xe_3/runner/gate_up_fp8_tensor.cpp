// SPDX-License-Identifier: Apache-2.0
//
// Lightweight switch TU: instantiates only launch_gate_up<FP8Tensor> (the
// activation switch) and gate_up_wants_dynamic<FP8Tensor>. The per-activation
// CuTe kernels are instantiated in the generated gate_up_*_<act>.cpp TUs.
#include "gate_up_switch.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {
template void
launch_gate_up<GreedyDtype::FP8Tensor>(sycl::queue&, GateUpArguments);
template bool gate_up_wants_dynamic<GreedyDtype::FP8Tensor>(
    sycl::queue&, int, int, int, int64_t, int);
}  // namespace gpu::cutlass_kernel::grouped_gemm
