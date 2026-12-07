// SPDX-License-Identifier: Apache-2.0
//
// Lightweight switch TU: instantiates only launch_gate_up<MXFP8> (the
// activation switch) and gate_up_wants_dynamic<MXFP8>. The per-activation CuTe
// kernels are instantiated in the generated gate_up_*_<act>.cpp TUs.
#include "gate_up_switch.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {
template void launch_gate_up<GreedyDtype::MXFP8>(sycl::queue&, GateUpArguments);
template bool gate_up_wants_dynamic<GreedyDtype::MXFP8>(
    sycl::queue&, int, int, int, int64_t, int);
}  // namespace gpu::cutlass_kernel::grouped_gemm
