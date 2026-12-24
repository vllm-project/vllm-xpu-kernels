cmake_minimum_required(VERSION 3.26)

# When building directly using CMake, make sure you run the install step (it
# places the .so files in the correct location).
#
# Example: mkdir build && cd build cmake -G Ninja
# -DVLLM_PYTHON_EXECUTABLE=`which python3` -DCMAKE_INSTALL_PREFIX=.. .. cmake
# --build . --target install
#
# If you want to only build one target, make sure to install it manually: cmake
# --build . --target _C cmake --install . --component _C
project(vllm_extensions LANGUAGES CXX)

# Ninja job pool that caps how many memory-heavy SYCL/CuTe translation units
# compile at once. A handful of grouped-GEMM TUs (mxfp4 / w4a8 / fp8 / mxfp8 and
# the fused gate/up instantiations) peak well above the ~8 GB/process the build
# normally assumes, so running several of them concurrently OOM-kills the
# compiler even on a 187 GB host (greedy runner TUs peak at up to ~90 GB each).
# Sources tagged with the JOB_POOL_COMPILE source property (CMake >= 4.4) set to
# heavy_compile share this pool and so serialize against each other, while all
# the light TUs keep compiling at full MAX_JOBS parallelism. Override the cap
# with -DVLLM_HEAVY_COMPILE_JOBS=<n> (only meaningful for the Ninja generator).
if(NOT DEFINED VLLM_HEAVY_COMPILE_JOBS)
  set(VLLM_HEAVY_COMPILE_JOBS 4)
endif()
# Append to (do not overwrite) any existing JOB_POOLS: setup.py already defines
# the default `compile` pool via -DCMAKE_JOB_POOLS, and clobbering it leaves
# Ninja with an "unknown pool name 'compile'" error. The JOB_POOLS global
# property is initialized from the CMAKE_JOB_POOLS cache variable, so merge both
# sources before appending our pool.
get_property(_existing_job_pools GLOBAL PROPERTY JOB_POOLS)
if(NOT _existing_job_pools AND DEFINED CMAKE_JOB_POOLS)
  set(_existing_job_pools "${CMAKE_JOB_POOLS}")
endif()
list(APPEND _existing_job_pools "heavy_compile=${VLLM_HEAVY_COMPILE_JOBS}")
set_property(GLOBAL PROPERTY JOB_POOLS ${_existing_job_pools})

# XPU by default, used by setup.py
set(VLLM_TARGET_DEVICE
    "xpu"
    CACHE STRING "Target device backend for vLLM")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Target device: ${VLLM_TARGET_DEVICE}")

include(${CMAKE_CURRENT_LIST_DIR}/cmake/utils.cmake)

list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake/Modules)

# Suppress potential warnings about unused manually-specified variables
set(ignoreMe "${VLLM_PYTHON_PATH}")

# Prevent installation of dependencies (cutlass) by default.
install(CODE "set(CMAKE_INSTALL_LOCAL_ONLY TRUE)" ALL_COMPONENTS)

#
# Supported python versions.  These versions will be searched in order, the
# first match will be selected.  These should be kept in sync with setup.py.
#
set(PYTHON_SUPPORTED_VERSIONS "3.9" "3.10" "3.11" "3.12" "3.13" "3.14")

# Supported Intel GPU architectures.
set(SYCL_SUPPORTED_ARCHS "intel_gpu_pvc;intel_gpu_bmg_g21;intel_gpu_bmg_g31")

#
# Supported/expected torch versions for XPU.
#
# Currently, having an incorrect pytorch version results in a warning rather
# than an error.
#
# TODO: we need to align torch version with used in vLLM.
#
set(TORCH_SUPPORTED_VERSION_XPU "2.16.0")

set(BUILD_SYCL_TLA_KERNELS
    ON
    CACHE BOOL "Build SYCL-TLA based kernels for XPU")

set(ONEDNN_GIT_REPO
    "https://github.com/uxlfoundation/oneDNN.git"
    CACHE STRING "oneDNN git repository URL")

set(ONEDNN_GIT_TAG
    "v3.15"
    CACHE STRING "oneDNN git commit hash or tag")
# ARCHITECTURE OPTIONS
option(VLLM_XPU_ENABLE_XE2 "Enable XE2 architecture kernels" ON)
option(VLLM_XPU_ENABLE_XE3P "Enable XE3 architecture kernels" ON)
# Xe3(p)-only companion libraries (see add_xe3_companion_library). Can be turned
# OFF independently of VLLM_XPU_ENABLE_XE3P to work around IGC versions that
# miscompile them. Build-time env: BUILD_QUANT_ASM_XE3=OFF.
option(BUILD_QUANT_ASM_XE3 "Build the Xe3 companion (asm) libraries" ON)

# KERNEL OPTIONS — each controls whether the corresponding Python extension is
# built. Override from the command line with -D<NAME>=OFF or via the
# identically-named environment variable (read by setup.py).
option(BASIC_KERNELS_ENABLED "Build basic kernels (_C extension)" ON)
option(FA2_KERNELS_ENABLED
       "Build Flash Attention 2 kernels (_vllm_fa2_C extension)" ON)
option(MOE_KERNELS_ENABLED
       "Build MoE kernels (_moe_C extension + grouped_gemm TLA)" ON)
option(GDN_KERNELS_ENABLED "Build GDN attention kernels (gdn_attn TLA)" ON)
option(MQA_LOGITS_KERNELS_ENABLED "Build MQA logits kernels" ON)
option(MHC_KERNELS_ENABLED
       "Build MHC (Manifold-Constrained Hyper-Connections) kernels" ON)
option(XPU_SPECIFIC_KERNELS_ENABLED
       "Build XPU-specific kernels (_xpu_C extension)" ON)
option(XPUMEM_ALLOCATOR_ENABLED "Build xpumem_allocator extension" ON)
option(VLLM_XPU_ENABLE_ONEDNN
       "Build oneDNN-backed kernels (GEMM ops in _xpu_C extension)" ON)

option(MINICPM5_MONO_KERNELS_ENABLED
       "Build MiniCPM5 FP8 resident decoder kernels (Xe2)" ON)

# KERNEL CONFIGURATION — controls which paged decode kernel variants are
# compiled. Use model-specific configs to dramatically reduce compile time. See
# csrc/xpu/attn/kernel_configs/ for available presets.
set(VLLM_PAGED_DECODE_CONFIG
    ""
    CACHE
      STRING
      "Path to paged decode kernel config (empty=default, or filename like paged_decode_full.conf)"
)

# Resolve shorthand config names to full paths
if(VLLM_PAGED_DECODE_CONFIG AND NOT IS_ABSOLUTE "${VLLM_PAGED_DECODE_CONFIG}")
  # Allow e.g. "paged_decode_full.conf" or "paged_decode_full"
  if(NOT VLLM_PAGED_DECODE_CONFIG MATCHES "\\.conf$")
    set(VLLM_PAGED_DECODE_CONFIG "${VLLM_PAGED_DECODE_CONFIG}.conf")
  endif()
  set(VLLM_PAGED_DECODE_CONFIG
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/xpu/attn/kernel_configs/${VLLM_PAGED_DECODE_CONFIG}"
  )
endif()

# Default to full config if not specified
if(NOT VLLM_PAGED_DECODE_CONFIG OR "${VLLM_PAGED_DECODE_CONFIG}" STREQUAL "")
  set(VLLM_PAGED_DECODE_CONFIG
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/xpu/attn/kernel_configs/paged_decode_full.conf"
  )
endif()

# KERNEL CONFIGURATION — controls which chunk prefill kernel variants are
# compiled. Use model-specific configs to reduce compile time.
set(VLLM_CHUNK_PREFILL_CONFIG
    ""
    CACHE
      STRING
      "Path to chunk prefill kernel config (empty=default, or filename like chunk_prefill_full.conf)"
)

# Resolve shorthand config names to full paths
if(VLLM_CHUNK_PREFILL_CONFIG AND NOT IS_ABSOLUTE "${VLLM_CHUNK_PREFILL_CONFIG}")
  if(NOT VLLM_CHUNK_PREFILL_CONFIG MATCHES "\\.conf$")
    set(VLLM_CHUNK_PREFILL_CONFIG "${VLLM_CHUNK_PREFILL_CONFIG}.conf")
  endif()
  set(VLLM_CHUNK_PREFILL_CONFIG
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/xpu/attn/kernel_configs/${VLLM_CHUNK_PREFILL_CONFIG}"
  )
endif()

# Default to full config if not specified
if(NOT VLLM_CHUNK_PREFILL_CONFIG OR "${VLLM_CHUNK_PREFILL_CONFIG}" STREQUAL "")
  set(VLLM_CHUNK_PREFILL_CONFIG
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/xpu/attn/kernel_configs/chunk_prefill_full.conf"
  )
endif()

message(STATUS "Kernel build configuration:")
message(STATUS "  ONEDNN_GIT_REPO              = ${ONEDNN_GIT_REPO}")
message(STATUS "  ONEDNN_GIT_TAG               = ${ONEDNN_GIT_TAG}")
message(STATUS "  BUILD_SYCL_TLA_KERNELS       = ${BUILD_SYCL_TLA_KERNELS}")
message(STATUS "  VLLM_XPU_ENABLE_XE2          = ${VLLM_XPU_ENABLE_XE2}")
message(STATUS "  VLLM_XPU_ENABLE_XE3P          = ${VLLM_XPU_ENABLE_XE3P}")
message(STATUS "  BASIC_KERNELS_ENABLED        = ${BASIC_KERNELS_ENABLED}")
message(STATUS "  FA2_KERNELS_ENABLED          = ${FA2_KERNELS_ENABLED}")
message(STATUS "  MOE_KERNELS_ENABLED          = ${MOE_KERNELS_ENABLED}")
message(STATUS "  GDN_KERNELS_ENABLED          = ${GDN_KERNELS_ENABLED}")
message(STATUS "  MQA_LOGITS_KERNELS_ENABLED   = ${MQA_LOGITS_KERNELS_ENABLED}")
message(STATUS "  MHC_KERNELS_ENABLED          = ${MHC_KERNELS_ENABLED}")
message(
  STATUS "  XPU_SPECIFIC_KERNELS_ENABLED = ${XPU_SPECIFIC_KERNELS_ENABLED}")
message(STATUS "  XPUMEM_ALLOCATOR_ENABLED     = ${XPUMEM_ALLOCATOR_ENABLED}")
message(STATUS "  VLLM_XPU_ENABLE_ONEDNN       = ${VLLM_XPU_ENABLE_ONEDNN}")
message(STATUS "  VLLM_PAGED_DECODE_CONFIG     = ${VLLM_PAGED_DECODE_CONFIG}")
message(STATUS "  VLLM_CHUNK_PREFILL_CONFIG    = ${VLLM_CHUNK_PREFILL_CONFIG}")
message(STATUS "")

#
# Try to find python package with an executable that exactly matches
# `VLLM_PYTHON_EXECUTABLE` and is one of the supported versions.
#
if(VLLM_PYTHON_EXECUTABLE)
  find_python_from_executable(${VLLM_PYTHON_EXECUTABLE}
                              "${PYTHON_SUPPORTED_VERSIONS}")
else()
  message(
    FATAL_ERROR
      "Please set VLLM_PYTHON_EXECUTABLE to the path of the desired python version"
      " before running cmake configure.")
endif()

#
# Update cmake's `CMAKE_PREFIX_PATH` with torch location.
#
append_cmake_prefix_path("torch" "torch.utils.cmake_prefix_path")
if(XPU_SYCL_COMPILER STREQUAL "dpclang")
  # FindPkgConfig searches this prefix for sycl-dpcpp-*.pc.
  list(PREPEND CMAKE_PREFIX_PATH "${CMPLR_ROOT}")
endif()

#
# Import torch cmake configuration.
find_package(Torch REQUIRED)

if(VLLM_XPU_ENABLE_ONEDNN)
  find_package(oneDNN REQUIRED)
endif()

#
# Forward the non-CUDA device extensions to external CMake scripts.
#
if(NOT VLLM_TARGET_DEVICE STREQUAL "xpu")
  message(STATUS "Not support building non-XPU device extensions.")
  return()
endif()

#
# Set up GPU language and check the torch version and warn if it isn't what is
# expected.
#
if(VLLM_TARGET_DEVICE STREQUAL "xpu")
  message(STATUS "Building XPU")
  set(VLLM_GPU_LANG "SYCL")
else()
  message(FATAL_ERROR "Can't find non-XPU installation.")
endif()

if(VLLM_TARGET_DEVICE STREQUAL "xpu")
  #
  # For other GPU targets override the GPU architectures detected by cmake/torch
  # and filter them by the supported versions for the current language. The
  # final set of arches is stored in `VLLM_GPU_ARCHES`.
  #

  # TODO: add sycl architectures
  override_gpu_arches(VLLM_GPU_ARCHES ${VLLM_GPU_LANG}
                      "${${VLLM_GPU_LANG}_SUPPORTED_ARCHS}")
endif()

#
# Query torch for additional GPU compilation flags for the given
# `VLLM_GPU_LANG`. The final set of arches is stored in `VLLM_GPU_FLAGS`.
#

message(STATUS "Querying torch for GPU compiler flags for ${VLLM_GPU_LANG}...")
get_torch_gpu_compiler_flags(VLLM_GPU_FLAGS ${VLLM_GPU_LANG})
message(STATUS "Torch GPU compiler flags: ${VLLM_GPU_FLAGS}")

#
# Use FetchContent for C++ dependencies that are compiled as part of vLLM's
# build process. setup.py will override FETCHCONTENT_BASE_DIR to play nicely
# with sccache. Each dependency that produces build artifacts should override
# its BINARY_DIR to avoid conflicts between build types. It should instead be
# set to ${CMAKE_BINARY_DIR}/<dependency>.
#
include(FetchContent)
file(MAKE_DIRECTORY ${FETCHCONTENT_BASE_DIR}) # Ensure the directory exists
message(STATUS "FetchContent base directory: ${FETCHCONTENT_BASE_DIR}")

# Set RPATH to $ORIGIN so that the extensions can find their shared libraries
# when loaded by Python.
set(CMAKE_INSTALL_RPATH "$ORIGIN")

if(VLLM_GPU_LANG STREQUAL "SYCL")
  # Kernels use the SYCL maximum_registers property and the
  # -fsycl-targets=intel_gpu_<arch> AOT targets, both need DPC++ >= 2026.2.
  # Torch's FindSYCLToolkit maps dpclang 7.2.0 to oneAPI 20260200.
  if(XPU_SYCL_COMPILER STREQUAL "dpclang")
    if(NOT SYCL_COMPILER_VERSION OR SYCL_COMPILER_VERSION LESS 20260200)
      message(FATAL_ERROR "dpclang >= 7.2 is required.")
    endif()
  elseif(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "2026.2")
    message(
      FATAL_ERROR
        "DPC++ >= 2026.2 is required (found ${CMAKE_CXX_COMPILER_VERSION}).")
  endif()

  #
  # For SYCL we want to use the same flags as CUDA, so we set them here. Note
  # that SYCL does not support all CUDA flags, so some of them will be ignored.
  #
  # TODO: check SYCL flags
  set(CMAKE_${VLLM_GPU_LANG}_FLAGS "${CMAKE_${VLLM_GPU_LANG}_FLAGS}")
  set(SYCL_FIRST_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/csrc/sycl_first.h")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -include ${SYCL_FIRST_HEADER}")

  # AOT devices can be overridden via environment variables:
  # VLLM_XPU_AOT_DEVICES and VLLM_XPU_XE2_AOT_DEVICES Example: export
  # VLLM_XPU_AOT_DEVICES="pvc,bmg-g21-a0" export
  # VLLM_XPU_XE2_AOT_DEVICES="pvc,bmg-g31-a0"
  set(AOT_DEVICES "pvc,bmg")
  set(XE2_AOT_DEVICES "pvc,bmg")
  # XE3 (Xe3p / CRI) AOT targets. Only used when VLLM_XPU_ENABLE_XE3P is ON;
  # add_xe3_kernel_library links the XE3 kernel lib for these devices.
  set(XE3_AOT_DEVICES "cri,cri-a0")

  # Allow overriding via env, including explicitly disabling AOT by setting an
  # empty env var (e.g. export VLLM_XPU_AOT_DEVICES="").
  if(DEFINED ENV{VLLM_XPU_AOT_DEVICES})
    set(AOT_DEVICES $ENV{VLLM_XPU_AOT_DEVICES})
  endif()
  if(DEFINED ENV{VLLM_XPU_XE2_AOT_DEVICES})
    set(XE2_AOT_DEVICES $ENV{VLLM_XPU_XE2_AOT_DEVICES})
  endif()
  if(DEFINED ENV{VLLM_XPU_XE3P_AOT_DEVICES})
    set(XE3_AOT_DEVICES $ENV{VLLM_XPU_XE3P_AOT_DEVICES})
  endif()
  # Fold the XE3 targets into the general AOT device list so the _vllm_fa2_C
  # extension (which links the XE3 kernel lib) is AOT-compiled for them too.
  if(VLLM_XPU_ENABLE_XE3P AND AOT_DEVICES)
    set(AOT_DEVICES "${AOT_DEVICES},${XE3_AOT_DEVICES}")
  endif()

  # SPIR-V extensions passed to llvm-spirv. resolve_sycl_aot_flags() forwards
  # them once per -fsycl-targets entry (-Xspirv-translator=<target>), since the
  # implicit form cannot be used with more than one target.
  set(SYCL_SPIRV_EXT_FLAGS
      "-spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate"
  )

  # Resolve AOT compile and link flags for the combined AOT_DEVICES list:
  # supported Intel GPUs map to -fsycl-targets=intel_gpu_<arch>,..., anything
  # else (e.g. stepping-specific names) falls back to spir64_gen.
  resolve_sycl_aot_flags(
    "${AOT_DEVICES}" COMPILE_FLAGS_OUT AOT_SYCL_COMPILE_FLAGS LINK_FLAGS_OUT
    AOT_SYCL_LINK_FLAGS)

  # ============= COMPILE OPTIONS ==================
  set(SYCL_FLAGS "")
  set(SYCL_KERNEL_OPTIONS)

  list(APPEND SYCL_FLAGS "-fsycl")
  # For l0 ops like getMemoryInfo
  list(APPEND SYCL_FLAGS "-lze_loader")
  list(APPEND SYCL_FLAGS "-Wno-unused-command-line-argument")

  # Target-agnostic base compile flags shared with arch-specific sub-libraries
  # (XE2/XE3/companion) so each target adds its own -fsycl-targets=... cleanly.
  set(SYCL_COMPILE_FLAGS_BASE ${SYCL_FLAGS} "-O3" "-DNDEBUG")
  set(SYCL_COMPILE_FLAGS ${SYCL_COMPILE_FLAGS_BASE} ${AOT_SYCL_COMPILE_FLAGS})
  # Final build option be like: icpx -fsycl -fsycl-targets=intel_gpu_cri
  # ${SYCL_KERNEL_OPTIONS} -fsycl-host-compiler=gcc
  # -fsycl-host-compiler-options='${CMAKE_HOST_FLAGS}' kernel.cpp -o kernel.o
  set(VLLM_GPU_COMPILE_FLAGS ${SYCL_COMPILE_FLAGS})

  # ============= LINK OPTIONS ==================
  set(SYCL_LINK_FLAGS "")
  list(APPEND SYCL_LINK_FLAGS "-fsycl")
  # For l0 ops like getMemoryInfo
  list(APPEND SYCL_LINK_FLAGS "-lze_loader")
  list(APPEND SYCL_LINK_FLAGS "-Wno-unused-command-line-argument")
  # Target-agnostic base device link flags; each target appends its own resolved
  # AOT flags from resolve_sycl_aot_flags().
  set(SYCL_DEVICE_LINK_FLAGS ${SYCL_LINK_FLAGS})
  set(SYCL_DEVICE_LINK_FLAGS
      ${SYCL_DEVICE_LINK_FLAGS} -fsycl-max-parallel-link-jobs=16
      -flink-huge-device-code)

  # Final link option be like: icpx -fsycl -fsycl-targets=...
  # ${SYCL_DEVICE_LINK_FLAGS} -Xspirv-translator=<target> '-spirv-ext=...'
  # [-Xsycl-target-backend=spir64_gen '-device ...'] kernel.o -o device-code.o
  set(FINAL_LINK_OPTIONS ${SYCL_DEVICE_LINK_FLAGS} ${AOT_SYCL_LINK_FLAGS})

  set(VLLM_GPU_LINK_FLAGS ${FINAL_LINK_OPTIONS})

  message(STATUS "Final SYCL compile options: ${VLLM_GPU_COMPILE_FLAGS}")
  message(STATUS "Final SYCL link options: ${VLLM_GPU_LINK_FLAGS}")
endif()

# sycl-tla setup. Fetch SYCL-TLA code base, and setup related FLAGs
if(VLLM_GPU_LANG STREQUAL "SYCL")
  message(STATUS "Setting up SYCL-TLA dependency...")
  # add cutlass dependency
  set(CUTLASS_ENABLE_HEADERS_ONLY
      "ON"
      CACHE BOOL "Enable only the header library")

  # Set CUTLASS_REVISION. Used for FetchContent. Also fixes some bogus messages
  # when building.
  set(CUTLASS_REVISION
      "7b112378bc05c5155a61f71156de3aa08bc153f9"
      CACHE STRING "CUTLASS revision to use")

  if(DEFINED ENV{VLLM_CUTLASS_SRC_DIR})
    set(VLLM_CUTLASS_SRC_DIR $ENV{VLLM_CUTLASS_SRC_DIR})
  endif()

  if(VLLM_CUTLASS_SRC_DIR)
    if(NOT IS_ABSOLUTE VLLM_CUTLASS_SRC_DIR)
      get_filename_component(VLLM_CUTLASS_SRC_DIR "${VLLM_CUTLASS_SRC_DIR}"
                             ABSOLUTE)
    endif()
    message(
      STATUS
        "The VLLM_CUTLASS_SRC_DIR is set, using ${VLLM_CUTLASS_SRC_DIR} for compilation"
    )
    FetchContent_Declare(cutlass-sycl SOURCE_DIR ${VLLM_CUTLASS_SRC_DIR})
  else()
    # Use the specified CUTLASS source directory for compilation if
    # VLLM_CUTLASS_SRC_DIR  is provided
    FetchContent_Declare(
      cutlass-sycl
      GIT_REPOSITORY https://github.com/intel/sycl-tla.git
      # Please keep this in sync with CUTLASS_REVISION line above.
      GIT_TAG ${CUTLASS_REVISION}
      GIT_PROGRESS TRUE
      # Speed up CUTLASS download by retrieving only the specified GIT_TAG
      # instead of   the history. Important: If GIT_SHALLOW is enabled then
      # GIT_TAG works only with branch names  and tags. So if the GIT_TAG above
      # is updated to a commit hash, GIT_SHALLOW must be set to   FALSE
      GIT_SHALLOW FALSE)
  endif()

  # cutlass compilation flags
  set(CUTLASS_ENABLE_SYCL "ON")
  # TODO: make this a list
  if(VLLM_XPU_ENABLE_XE3P)
    set(DPCPP_SYCL_TARGET
        "intel_gpu_cri"
        CACHE STRING "DPC++ SYCL target architectures")
  else()
    set(DPCPP_SYCL_TARGET
        "intel_gpu_bmg_g21"
        CACHE STRING "DPC++ SYCL target architectures")
  endif()
  set(CMAKE_EXPORT_COMPILE_COMMANDS "ON")
  set(CUTLASS_ENABLE_BENCHMARKS "OFF")
  # disable cuda
  set(CUTLASS_ENABLE_GDC_FOR_SM100_DEFAULT
      OFF
      CACHE BOOL "DISABLE CUDA")

  # SYCL-TLA checks for Clang >= 19, not the DPC++ release number.
  block(PROPAGATE cutlass-sycl_SOURCE_DIR)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "DPClang")
    set(CMAKE_CXX_COMPILER_VERSION "${CMAKE_CXX_COMPILER_VERSION_INTERNAL}")
  endif()
  FetchContent_MakeAvailable(cutlass-sycl)
  endblock()
  set(CUTLASS_INCLUDE_DIR
      ${cutlass-sycl_SOURCE_DIR}/include
      CACHE PATH "CUTLASS Header Library")
  set(CUTLASS_TOOLS_UTIL_INCLUDE_DIR
      ${cutlass-sycl_SOURCE_DIR}/tools/util/include
      CACHE INTERNAL "")
  set(CUTLASS_APP_INCLUDE_DIR
      ${cutlass-sycl_SOURCE_DIR}/applications
      CACHE INTERNAL "")
  message(
    STATUS
      "cutlass dir: ${CUTLASS_INCLUDE_DIR} and ${CUTLASS_TOOLS_UTIL_INCLUDE_DIR} and ${CUTLASS_APP_INCLUDE_DIR}"
  )

  # header only library
  list(APPEND VLLM_CUTLASS_FLAGS "-DCUTLASS_ENABLE_HEADERS_ONLY")
  list(APPEND VLLM_CUTLASS_FLAGS "-DCUTLASS_ENABLE_SYCL")
  list(APPEND VLLM_CUTLASS_FLAGS "-DSYCL_INTEL_TARGET")
  list(APPEND VLLM_CUTLASS_FLAGS "-DCUTLASS_VERSIONS_GENERATED")
  list(APPEND VLLM_CUTLASS_FLAGS "-ftemplate-backtrace-limit=0")
  list(APPEND VLLM_CUTLASS_FLAGS "-fdiagnostics-color=always")
endif()

set(ATTN_KERNEL_LIB_NAME "")
set(GROUPED_GEMM_LIB_NAME "")
set(GDN_ATTN_LIB_NAME "")
set(MQA_LOGITS_LIB_NAME "")
set(MHC_LIB_NAME "")

if(BUILD_SYCL_TLA_KERNELS)

  set(SYCL_TLA_INCLUDE_DIRS
      ${CUTLASS_INCLUDE_DIR} ${CUTLASS_TOOLS_UTIL_INCLUDE_DIR}
      ${CUTLASS_APP_INCLUDE_DIR})

  # Per-library AOT targets are appended in add_xe{2,3}_kernel_library.
  set(SYCL_TLA_KERNELS_COMPILE_FLAGS ${SYCL_COMPILE_FLAGS_BASE})
  list(APPEND SYCL_TLA_KERNELS_COMPILE_FLAGS ${VLLM_CUTLASS_FLAGS})
  list(APPEND SYCL_TLA_KERNELS_COMPILE_FLAGS "-fno-sycl-instrument-device-code")

  # compile static library for attn and grouped_gemm, link this library to vLLM
  # extensions shared library
  set(SYCL_TLA_COMPILE_OPTIONS "")
  if(VLLM_XPU_ENABLE_XE2)
    include_directories(${CMAKE_SOURCE_DIR}/csrc)
    if(MOE_KERNELS_ENABLED)
      add_subdirectory(csrc/xpu/grouped_gemm/xe_2)
      list(APPEND GROUPED_GEMM_LIB_NAME "grouped_gemm_xe_2")
    endif()
    if(FA2_KERNELS_ENABLED)
      add_subdirectory(csrc/xpu/attn/xe_2)
      list(APPEND ATTN_KERNEL_LIB_NAME "attn_kernels_xe_2")
    endif()
    if(GDN_KERNELS_ENABLED)
      add_subdirectory(csrc/xpu/gdn_attn/xe_2)
      list(APPEND GDN_ATTN_LIB_NAME "gdn_attn_kernels_xe_2")
    endif()
    if(MQA_LOGITS_KERNELS_ENABLED)
      add_subdirectory(csrc/xpu/mqa_logits/xe_2)
      list(APPEND MQA_LOGITS_LIB_NAME "mqa_logits_kernels_xe_2")
    endif()
    if(MHC_KERNELS_ENABLED)
      add_subdirectory(csrc/xpu/mhc/xe_2)
      list(APPEND MHC_LIB_NAME "mhc_kernels_xe_2")
    endif()
    list(APPEND SYCL_TLA_COMPILE_OPTIONS -DVLLM_XPU_ENABLE_XE2)
  endif()
  if(VLLM_XPU_ENABLE_XE3P)
    include_directories(${CMAKE_SOURCE_DIR}/csrc)
    # The CRI/Xe3p SYCL target is selected via a compile define so headers can
    # branch on it (mirrors intel_gpu_cri DPC++ target above).
    list(APPEND SYCL_TLA_KERNELS_COMPILE_FLAGS
         "-D__SYCL_TARGET_INTEL_GPU_CRI__")
    if(MOE_KERNELS_ENABLED)
      add_subdirectory(csrc/xpu/grouped_gemm/xe_3)
      list(APPEND GROUPED_GEMM_LIB_NAME "grouped_gemm_xe_3")
    endif()
    if(FA2_KERNELS_ENABLED)
      add_subdirectory(csrc/xpu/attn/xe_3)
      list(APPEND ATTN_KERNEL_LIB_NAME "attn_kernels_xe_3")
    endif()
    list(APPEND SYCL_TLA_COMPILE_OPTIONS -DVLLM_XPU_ENABLE_XE3P)
  endif()
  list(APPEND VLLM_GPU_COMPILE_FLAGS ${SYCL_TLA_COMPILE_OPTIONS})

endif()

# Feature compile defines — these guard op registrations and interface code so
# that disabled features don't pull in unbuilt TLA library symbols.
if(MOE_KERNELS_ENABLED)
  list(APPEND VLLM_GPU_COMPILE_FLAGS -DVLLM_MOE_ENABLED)
endif()
if(GDN_KERNELS_ENABLED)
  list(APPEND VLLM_GPU_COMPILE_FLAGS -DVLLM_GDN_ENABLED)
endif()
if(MQA_LOGITS_KERNELS_ENABLED)
  list(APPEND VLLM_GPU_COMPILE_FLAGS -DVLLM_MQA_LOGITS_ENABLED)
endif()
if(MHC_KERNELS_ENABLED)
  list(APPEND VLLM_GPU_COMPILE_FLAGS -DVLLM_MHC_ENABLED)
endif()

# define vLLM XPU cmake variables

set(VLLM_XPU_INCLUDE_DIR "")
list(APPEND VLLM_XPU_INCLUDE_DIR ${CMPLR_ROOT}/include/)
list(APPEND VLLM_XPU_INCLUDE_DIR ${CMPLR_ROOT}/include/sycl/)
list(APPEND VLLM_XPU_INCLUDE_DIR ${CMPLR_ROOT}/include/syclcompat/)
message(STATUS "VLLM_XPU_INCLUDE_DIR: ${VLLM_XPU_INCLUDE_DIR}")

set(VLLM_XPU_LINK_LIBRARIES "")
list(
  APPEND
  VLLM_XPU_LINK_LIBRARIES
  "sycl"
  "OpenCL"
  "pthread"
  "m"
  "dl"
  "torch")

#
# xpumem_allocator extension - XPU memory allocator with Python callbacks
#
if(XPUMEM_ALLOCATOR_ENABLED)
  message(STATUS "Enabling xpumem_allocator extension.")

  set(XPUMEM_ALLOCATOR_SRC "csrc/utils/mem_alloc.cpp")
  include_directories("/usr/include")

  # Create Python module for xpumem_allocator
  find_package(Python REQUIRED COMPONENTS Development)
  find_package(Torch REQUIRED)
  list(APPEND PYTORCH_INCLUDES ${TORCH_INCLUDE_DIRS})
  python_add_library(xpumem_allocator MODULE USE_SABI 3 WITH_SOABI
                     "${XPUMEM_ALLOCATOR_SRC}")

  set_property(TARGET xpumem_allocator PROPERTY CXX_STANDARD 20)

  if(VLLM_GPU_LANG STREQUAL "SYCL")
    target_compile_options(xpumem_allocator PRIVATE ${VLLM_GPU_COMPILE_FLAGS})
  endif()
  get_target_property(EXISTING_DEFS xpumem_allocator COMPILE_DEFINITIONS)
  if(EXISTING_DEFS)
    list(REMOVE_ITEM EXISTING_DEFS "Py_LIMITED_API=3")
    set_target_properties(xpumem_allocator PROPERTIES COMPILE_DEFINITIONS
                                                      "${EXISTING_DEFS}")
  endif()
  target_include_directories(xpumem_allocator PRIVATE ${Python_INCLUDE_DIRS}
                                                      ${PYTORCH_INCLUDES} csrc)

  target_link_libraries(xpumem_allocator PRIVATE torch ${TORCH_LIBRARIES})

  if(VLLM_GPU_LANG STREQUAL "SYCL")
    target_link_options(xpumem_allocator PRIVATE ${VLLM_GPU_LINK_FLAGS})
  endif()

  install(TARGETS xpumem_allocator LIBRARY DESTINATION vllm_xpu_kernels
                                           COMPONENT xpumem_allocator)
endif()

#
# Define other extension targets
#

if(MINICPM5_MONO_KERNELS_ENABLED AND VLLM_XPU_ENABLE_XE2)
  set(MINICPM5_COMPILE_FLAGS ${VLLM_GPU_COMPILE_FLAGS})
  set(MINICPM5_LINK_FLAGS ${VLLM_GPU_LINK_FLAGS})
  list(REMOVE_ITEM MINICPM5_COMPILE_FLAGS -DVLLM_XPU_ENABLE_XE3P
       -DVLLM_XPU_HAS_INTEL_GPU_CRI)
  if(AOT_DEVICES)
    # The common extension AOT list can include PVC and Xe3/CRI.
    string(REPLACE "," ";" MINICPM5_AOT_DEVICES "${AOT_DEVICES}")
    list(FILTER MINICPM5_AOT_DEVICES INCLUDE REGEX "^bmg(-g(21|31)(-a0)?)?$")
    list(REMOVE_DUPLICATES MINICPM5_AOT_DEVICES)
    list(REMOVE_ITEM MINICPM5_LINK_FLAGS "-device ${AOT_DEVICES}")
    if(MINICPM5_AOT_DEVICES)
      list(JOIN MINICPM5_AOT_DEVICES "," MINICPM5_AOT_DEVICES)
      list(APPEND MINICPM5_LINK_FLAGS "-device ${MINICPM5_AOT_DEVICES}")
    else()
      list(REMOVE_ITEM MINICPM5_COMPILE_FLAGS -fsycl-targets=spir64_gen)
      list(REMOVE_ITEM MINICPM5_LINK_FLAGS -fsycl-targets=spir64_gen
           -Xsycl-target-backend=spir64_gen)
    endif()
  endif()
  define_gpu_extension_target(
    _minicpm5_mono_C
    DESTINATION
    vllm_xpu_kernels
    LANGUAGE
    ${VLLM_GPU_LANG}
    SOURCES
    "csrc/minicpm5/mono.cpp"
    "csrc/minicpm5/draft.cpp"
    COMPILE_FLAGS
    ${MINICPM5_COMPILE_FLAGS}
    "-ffp-contract=fast"
    LINK_FLAGS
    ${MINICPM5_LINK_FLAGS}
    "-fsycl-device-code-split=per_kernel"
    LIBRARIES
    ze_loader
    INCLUDE_DIRECTORIES
    csrc
    WITH_SOABI)
endif()

#
# Xe3(p)-only companion libraries.
#
# An extension is AOT compiled for every device in AOT_DEVICES, so it cannot
# carry an Xe3-only instruction -- ocloc rejects it for the Xe2 targets. Such
# sources are compiled a second time into a companion library built for Xe3
# alone; a dispatcher picks the copy to call at runtime.
#
# add_xe3_companion_library(<target> <guard_variable> <source> [<define>...])
#
function(add_xe3_companion_library target guard source)
  if(NOT VLLM_XPU_ENABLE_XE3P
     OR NOT BUILD_QUANT_ASM_XE3
     OR NOT ${guard})
    return()
  endif()
  message(STATUS "Enabling ${target} library (Xe3-only companion).")

  add_library(${target} SHARED "${source}")
  set_property(TARGET ${target} PROPERTY CXX_STANDARD 20)
  # Unlike VLLM_GPU_COMPILE_FLAGS / VLLM_GPU_LINK_FLAGS, which may also carry
  # Xe2 devices such as bmg/pvc in a combined build, these libraries must only
  # compile and AOT-link for Xe3 devices (cri/nvl).
  set(_xe3_devices "")
  if(AOT_DEVICES)
    set(_xe3_devices "${XE3_AOT_DEVICES}")
  endif()
  resolve_sycl_aot_flags("${_xe3_devices}" COMPILE_FLAGS_OUT _xe3_compile_flags
                         LINK_FLAGS_OUT _xe3_link_flags)
  set(_compile_flags ${VLLM_GPU_COMPILE_FLAGS})
  list(FILTER _compile_flags EXCLUDE REGEX "^-fsycl-targets=")
  target_compile_options(${target} PRIVATE ${_compile_flags}
                                           ${_xe3_compile_flags} -fPIC)
  # Keep the fast path on regardless of how VLLM_GPU_COMPILE_FLAGS is built.
  target_compile_definitions(${target} PRIVATE ${ARGN})
  target_include_directories(${target} PRIVATE csrc ${VLLM_XPU_INCLUDE_DIR})
  target_link_libraries(${target} PRIVATE torch ${TORCH_LIBRARIES})

  target_link_options(${target} PRIVATE ${SYCL_DEVICE_LINK_FLAGS}
                      ${_xe3_link_flags})

  # Ship alongside the extensions; global rpath is already $ORIGIN.
  set_target_properties(${target} PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                             "${CMAKE_BINARY_DIR}/")
  install(TARGETS ${target} LIBRARY DESTINATION vllm_xpu_kernels
                                    COMPONENT ${target})
endfunction()

# link_xe3_companion(<extension> <target> <available_define>)
function(link_xe3_companion extension target available_define)
  if(NOT VLLM_XPU_ENABLE_XE3P)
    return()
  endif()
  if(TARGET ${target})
    target_link_libraries(${extension} PRIVATE ${target})
    target_compile_definitions(${extension} PRIVATE ${available_define}=1)
  else()
    message(STATUS "${target} disabled; ${extension} keeps the portable "
                   "implementation for every device.")
  endif()
endfunction()

add_xe3_companion_library(quant_asm_xe_3 BASIC_KERNELS_ENABLED
                          "csrc/quant_asm_entry.cpp" VLLM_XPU_ENABLE_XE3=1)
if(TARGET quant_asm_xe_3)
  target_sources(quant_asm_xe_3 PRIVATE "csrc/hy4_mla_norm_rope_cache.cpp")
endif()

add_xe3_companion_library(
  inv_rope_asm_xe_3 XPU_SPECIFIC_KERNELS_ENABLED
  "csrc/xpu/inv_rope_asm_entry.cpp" VLLM_XPU_SYCL_FCVT_ENABLED=1)

#
# _C extension
#
if(BASIC_KERNELS_ENABLED)
  message(STATUS "Enabling C extension.")
  set(VLLM_EXT_SRC
      "csrc/cache.cpp"
      "csrc/hisparse.cpp"
      "csrc/layernorm.cpp"
      "csrc/layernorm_quant.cpp"
      "csrc/activation.cpp"
      "csrc/pos_encoding_kernels.cpp"
      "csrc/fused_qknorm_rope.cpp"
      "csrc/torch_bindings.cpp"
      "csrc/quantization/fp8/fp8_quant.cpp"
      "csrc/quantization/fp4/mxfp4_quant.cpp"
      "csrc/quant_dispatch.cpp"
      "csrc/quantization/fused_kernels/fused_gelu_mxfp8_quant.cpp"
      "csrc/quantization/fused_kernels/fused_silu_mul_block_quant.cpp"
      "csrc/quantization/fused_kernels/fused_silu_mul_mxfp4_quant.cpp"
      "csrc/xpu_view.cpp"
      "csrc/attention/merge_attn_states.cpp"
      "csrc/tensor_utils.cpp"
      "csrc/utils/mem_cpy.cpp"
      "csrc/utils/host_register.cpp"
      "csrc/utils/host_alloc.cpp"
      "csrc/utils/mem_info.cpp"
      "csrc/topk_per_row.cpp"
      "csrc/ngram_embedding_kernels.cpp")
  # mla_norm_rope_cache lives in the Xe3 companion when it is built; otherwise
  # _C carries the portable copy so the op stays resolvable.
  if(NOT TARGET quant_asm_xe_3)
    list(APPEND VLLM_EXT_SRC "csrc/hy4_mla_norm_rope_cache.cpp")
  endif()
  include_directories("/usr/include")

  define_gpu_extension_target(
    _C
    DESTINATION
    vllm_xpu_kernels
    LANGUAGE
    ${VLLM_GPU_LANG}
    SOURCES
    ${VLLM_EXT_SRC}
    COMPILE_FLAGS
    ${VLLM_GPU_COMPILE_FLAGS}
    LINK_FLAGS
    ${VLLM_GPU_LINK_FLAGS}
    ARCHITECTURES
    ${VLLM_GPU_ARCHES}
    INCLUDE_DIRECTORIES
    ${VLLM_XPU_INCLUDE_DIR}
    USE_SABI
    3
    WITH_SOABI)

  target_compile_definitions(_C PRIVATE VLLM_FP8_QUANT_DISABLE_ASM=1
                                        VLLM_MXFP4_QUANT_DISABLE_ASM=1)

  link_xe3_companion(_C quant_asm_xe_3 VLLM_QUANT_ASM_AVAILABLE)

endif()

#
# flash attention _C extension
#
if(FA2_KERNELS_ENABLED AND NOT ATTN_KERNEL_LIB_NAME)
  message(
    WARNING
      "FA2_KERNELS_ENABLED is ON but no attention kernel libraries are available. "
      "The _vllm_fa2_C extension will be built without kernel libraries and may "
      "fail at runtime. Enable BUILD_SYCL_TLA_KERNELS and VLLM_XPU_ENABLE_XE2 "
      "for full FA2 functionality.")
endif()
if(FA2_KERNELS_ENABLED)
  message(STATUS "Enabling fa2 extension.")
  file(GLOB FA2_GEN_SRCS "csrc/flash_attn/*.cpp"
       "csrc/xpu/attn/attn_interface.cpp")

  define_gpu_extension_target(
    _vllm_fa2_C
    DESTINATION
    vllm_xpu_kernels
    LANGUAGE
    ${VLLM_GPU_LANG}
    SOURCES
    ${FA2_GEN_SRCS}
    COMPILE_FLAGS
    ${VLLM_GPU_COMPILE_FLAGS}
    LINK_FLAGS
    ${VLLM_GPU_LINK_FLAGS}
    ARCHITECTURES
    ${VLLM_GPU_ARCHES}
    INCLUDE_DIRECTORIES
    ${VLLM_XPU_INCLUDE_DIR}
    USE_SABI
    3
    LIBRARIES
    ${ATTN_KERNEL_LIB_NAME}
    WITH_SOABI)
endif()

#
# xpu only ops/kernels, implemented with cutlass/onednn/sycl.
#
if(XPU_SPECIFIC_KERNELS_ENABLED)
  message(STATUS "Enabling _xpu_C extension.")

  set(VLLM_EXT_XPU_SRC
      "csrc/xpu/torch_bindings.cpp"
      "csrc/xpu/lora/lora_shrink.cpp"
      "csrc/xpu/lora/lora_expand.cpp"
      "csrc/xpu/lora/lora_ops.cpp"
      "csrc/xpu/sampler/topk_topp_sampler.cpp"
      "csrc/xpu/sampler/compact_sampling_mask.cpp"
      "csrc/xpu/sycl/deepseek_scaling_rope.cpp"
      "csrc/xpu/sycl/deepseek_qnorm_rope_kv_insert.cpp"
      "csrc/xpu/sycl/deepseek_inv_rope_bf16.cpp"
      "csrc/xpu/sycl/deepseek_inv_rope_fp8_quant.cpp"
      "csrc/xpu/inv_rope_dispatch.cpp"
      "csrc/xpu/sycl/deepseek_fused_indexer_q_rope_fp8.cpp"
      "csrc/xpu/sycl/deepseek_fused_indexer_qk_rope_fp8_cache.cpp"
      "csrc/xpu/sycl/deepseek_fused_indexer_q_rope_mxfp4.cpp"
      "csrc/xpu/sycl/fused_input_norm.cpp"
      "csrc/xpu/sycl/fused_kv_compress_norm_rope_insert_sparse_attn.cpp"
      "csrc/xpu/sycl/fused_rope_norm_store_kv_fp8.cpp"
      "csrc/xpu/sycl/multimodal_rope.cpp"
      "csrc/xpu/sycl/apply_rotary_emb.cpp"
      "csrc/xpu/qwen4_exp/qwen4_exp_ops.cpp"
      "csrc/xpu/rand/exponential.cpp"
      "csrc/xpu/utils.cpp"
      "csrc/xpu/vmm.cpp")
  if(MOE_KERNELS_ENABLED)
    list(APPEND VLLM_EXT_XPU_SRC
         "csrc/xpu/grouped_gemm/grouped_gemm_interface.cpp"
         "csrc/xpu/grouped_gemm/moe_shared_fused_interface.cpp")
  endif()
  if(GDN_KERNELS_ENABLED)
    list(APPEND VLLM_EXT_XPU_SRC "csrc/xpu/gdn_attn/gdn_attn_interface.cpp")
  endif()
  if(MQA_LOGITS_KERNELS_ENABLED)
    list(APPEND VLLM_EXT_XPU_SRC "csrc/xpu/mqa_logits/mqa_logits_interface.cpp")
  endif()
  include_directories("/usr/include")
  # TODO: check if we need this flags list(APPEND VLLM_GPU_FLAGS
  # "-gline-tables-only")

  if(VLLM_XPU_ENABLE_ONEDNN)
    if(ONEDNN_FOUND)
      set(_ONEDNN_SRC)
      file(GLOB _ONEDNN_SRC csrc/xpu/onednn/*.cpp)
      # The stub only backs the disabled build; drop it here.
      list(REMOVE_ITEM _ONEDNN_SRC
           "${CMAKE_CURRENT_SOURCE_DIR}/csrc/xpu/onednn/onednn_stub.cpp")
      list(APPEND VLLM_EXT_XPU_SRC ${_ONEDNN_SRC})
      include_directories(${ONEDNN_INCLUDE_DIR})
      link_libraries(${ONEDNN_LIBRARY})
    else()
      message(FATAL_ERROR "oneDNN not found!")
    endif()
  else()
    # oneDNN disabled: build stub ops that raise a runtime error when called so
    # the torch ops stay registered.
    list(APPEND VLLM_EXT_XPU_SRC "csrc/xpu/onednn/onednn_stub.cpp")
  endif()

  define_gpu_extension_target(
    _xpu_C
    DESTINATION
    vllm_xpu_kernels
    LANGUAGE
    ${VLLM_GPU_LANG}
    SOURCES
    ${VLLM_EXT_XPU_SRC}
    COMPILE_FLAGS
    ${VLLM_GPU_COMPILE_FLAGS}
    LINK_FLAGS
    ${VLLM_GPU_LINK_FLAGS}
    ARCHITECTURES
    ${VLLM_GPU_ARCHES}
    INCLUDE_DIRECTORIES
    ${VLLM_XPU_INCLUDE_DIR}
    LIBRARIES
    ${GROUPED_GEMM_LIB_NAME};${GDN_ATTN_LIB_NAME};${MQA_LOGITS_LIB_NAME};${MHC_LIB_NAME}
    USE_SABI
    3
    WITH_SOABI)

  link_xe3_companion(_xpu_C inv_rope_asm_xe_3 VLLM_INV_ROPE_ASM_AVAILABLE)
endif()

#
# _moe_C extension
#
if(MOE_KERNELS_ENABLED)
  message(STATUS "Enabling _moe_C extension.")
  file(GLOB VLLM_MOE_EXT_SRC "csrc/moe/*.cpp")

  define_gpu_extension_target(
    _moe_C
    DESTINATION
    vllm_xpu_kernels
    LANGUAGE
    ${VLLM_GPU_LANG}
    SOURCES
    ${VLLM_MOE_EXT_SRC}
    COMPILE_FLAGS
    ${VLLM_GPU_COMPILE_FLAGS}
    LINK_FLAGS
    ${VLLM_GPU_LINK_FLAGS}
    ARCHITECTURES
    ${VLLM_GPU_ARCHES}
    INCLUDE_DIRECTORIES
    ${VLLM_XPU_INCLUDE_DIR}
    USE_SABI
    3
    WITH_SOABI)
endif()
