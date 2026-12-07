cmake_minimum_required(VERSION 3.18)

# The CuTe grouped GEMM tiles are sized for 512 GRF per thread. Override the
# Xe3p pin for this library whenever the toolchain's SYCL grf_size property
# accepts 512 (add_xe3_kernel_library still forces 256 for NVL).
get_filename_component(_icpx_bindir "${CMAKE_CXX_COMPILER}" DIRECTORY)
set(_sycl_grf_props
    "${_icpx_bindir}/../include/sycl/ext/intel/experimental/grf_size_properties.hpp"
)
if(EXISTS "${_sycl_grf_props}")
  file(STRINGS "${_sycl_grf_props}" _grf_512_lines REGEX "Size == 512")
  if(_grf_512_lines)
    set(VLLM_XPU_XE3P_GRF_SIZE 512)
  endif()
endif()

add_xe3_kernel_library(grouped_gemm_xe_3 INCLUDE_CMAKE_SOURCE_DIR)

# Split device code per kernel so the SYCL post-link / device-image step does
# not fold every grouped-GEMM + fused gate/up kernel into one huge image. That
# single image was optimized by one clang process at ~44 GB RSS for several
# minutes (single-threaded, so llvm-foreach's worker threads sat idle). Adding
# the 42 fused gate/up kernels made it worse. per_kernel yields many small
# images that llvm-foreach processes in parallel with a far lower peak per
# process. The main _xpu_C target already uses per_kernel; this sublibrary was
# the one place still defaulting to per_source.
target_link_options(grouped_gemm_xe_3 PRIVATE
                    -fsycl-device-code-split=per_kernel)

# Match the CUTLASS MoE benchmark's vector-alias spill workaround.
target_link_options(grouped_gemm_xe_3 PRIVATE -Xs
                    "-options \"-igc_opts 'VectorAliasBBThreshold=10000'\"")

# ---------------------------------------------------------------------------
# Fused gate/up (gemm1 + activation): one generated TU per (dtype, activation,
# clamp) triple, so each compile process instantiates exactly one CuTe kernel. A
# single TU that instantiated many kernels blew past the ~8 GB/process budget
# and the build was OOM-killed. The lightweight runtime switch
# (gate_up_<dtype>.cpp -> launch_gate_up / gate_up_wants_dynamic, already picked
# up by the glob above) dispatches to these kernels.
#
# Which triples are built is a whitelist (kernel_configs/gate_up_*.conf), so a
# deployment only compiles the kernels it will actually dispatch. gate_up_
# configure() parses the whitelist, generates the TUs, defines
# GATE_UP_HAS_<ACT>_<CLAMP> for the built triples, routes the heavy ones through
# the heavy_compile job pool, and writes the generated supported-set header.
# -DVLLM_GATE_UP_CONFIG=gate_up_full   # or a path; default is gate_up_default
# export GATE_UP_ACTS=silu             # dev override: build a subset of acts
# ---------------------------------------------------------------------------
include(${CMAKE_CURRENT_SOURCE_DIR}/gate_up_configure.cmake)
gate_up_configure(grouped_gemm_xe_3)
