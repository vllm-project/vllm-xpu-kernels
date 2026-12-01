cmake_minimum_required(VERSION 3.18)

# The CuTe grouped GEMM tiles are sized for 512 GRF per thread, so override the
# Xe3p pin for this library (add_xe3_kernel_library still forces 256 for NVL).
set(VLLM_XPU_XE3P_GRF_SIZE 512)

add_xe3_kernel_library(grouped_gemm_xe_3 INCLUDE_CMAKE_SOURCE_DIR)

# Match the CUTLASS MoE benchmark's vector-alias spill workaround.
target_link_options(grouped_gemm_xe_3 PRIVATE -Xs
                    "-options \"-igc_opts 'VectorAliasBBThreshold=10000'\"")
