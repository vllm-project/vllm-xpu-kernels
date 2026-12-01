#
# Attempt to find the python package that uses the same python executable as
# `EXECUTABLE` and is one of the `SUPPORTED_VERSIONS`.
#
macro(find_python_from_executable EXECUTABLE SUPPORTED_VERSIONS)
  file(REAL_PATH ${EXECUTABLE} EXECUTABLE)
  set(Python_EXECUTABLE ${EXECUTABLE})
  find_package(Python COMPONENTS Interpreter Development Development.Module
                                 Development.SABIModule)
  if(NOT Python_FOUND)
    message(FATAL_ERROR "Unable to find python matching: ${EXECUTABLE}.")
  endif()
  set(_VER "${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}")
  set(_SUPPORTED_VERSIONS_LIST ${SUPPORTED_VERSIONS} ${ARGN})
  if(NOT _VER IN_LIST _SUPPORTED_VERSIONS_LIST)
    message(
      FATAL_ERROR
        "Python version (${_VER}) is not one of the supported versions: "
        "${_SUPPORTED_VERSIONS_LIST}.")
  endif()
  message(STATUS "Found python matching: ${EXECUTABLE}.")
  message(STATUS "Python include dirs: ${Python_INCLUDE_DIRS}")
  message(STATUS "Python libraries: ${Python_LIBRARIES}")
  message(STATUS "Python version: ${Python_VERSION}")
endmacro()

#
# Run `EXPR` in python.  The standard output of python is stored in `OUT` and
# has trailing whitespace stripped.  If an error is encountered when running
# python, a fatal message `ERR_MSG` is issued.
#
function(run_python OUT EXPR ERR_MSG)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" "-c" "${EXPR}"
    OUTPUT_VARIABLE PYTHON_OUT
    RESULT_VARIABLE PYTHON_ERROR_CODE
    ERROR_VARIABLE PYTHON_STDERR
    OUTPUT_STRIP_TRAILING_WHITESPACE)

  if(NOT PYTHON_ERROR_CODE EQUAL 0)
    message(FATAL_ERROR "${ERR_MSG}: ${PYTHON_STDERR}")
  endif()
  set(${OUT}
      ${PYTHON_OUT}
      PARENT_SCOPE)
endfunction()

# Run `EXPR` in python after importing `PKG`. Use the result of this to extend
# `CMAKE_PREFIX_PATH` so the torch cmake configuration can be imported.
macro(append_cmake_prefix_path PKG EXPR)
  run_python(_PREFIX_PATH "import ${PKG}; print(${EXPR})"
             "Failed to locate ${PKG} path")
  list(APPEND CMAKE_PREFIX_PATH ${_PREFIX_PATH})
endmacro()

#
# Add a target named `hipify${NAME}` that runs the hipify preprocessor on a set
# of CUDA source files. The names of the corresponding "hipified" sources are
# stored in `OUT_SRCS`.
#
function(hipify_sources_target OUT_SRCS NAME ORIG_SRCS)
  #
  # Split into C++ and non-C++ (i.e. CUDA) sources.
  #
  set(SRCS ${ORIG_SRCS})
  set(CXX_SRCS ${ORIG_SRCS})
  list(FILTER SRCS EXCLUDE REGEX "\.(cc)|(cpp)|(hip)$")
  list(FILTER CXX_SRCS INCLUDE REGEX "\.(cc)|(cpp)|(hip)$")

  #
  # Generate ROCm/HIP source file names from CUDA file names. Since HIP files
  # are generated code, they will appear in the build area
  # `CMAKE_CURRENT_BINARY_DIR` directory rather than the original csrc dir.
  #
  set(HIP_SRCS)
  foreach(SRC ${SRCS})
    string(REGEX REPLACE "\.cu$" "\.hip" SRC ${SRC})
    string(REGEX REPLACE "cuda" "hip" SRC ${SRC})
    list(APPEND HIP_SRCS "${CMAKE_CURRENT_BINARY_DIR}/${SRC}")
  endforeach()

  set(CSRC_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR}/csrc)
  add_custom_target(
    hipify${NAME}
    COMMAND ${CMAKE_SOURCE_DIR}/cmake/hipify.py -p ${CMAKE_SOURCE_DIR}/csrc -o
            ${CSRC_BUILD_DIR} ${SRCS}
    DEPENDS ${CMAKE_SOURCE_DIR}/cmake/hipify.py ${SRCS}
    BYPRODUCTS ${HIP_SRCS}
    COMMENT "Running hipify on ${NAME} extension source files.")

  # Swap out original extension sources with hipified sources.
  list(APPEND HIP_SRCS ${CXX_SRCS})
  set(${OUT_SRCS}
      ${HIP_SRCS}
      PARENT_SCOPE)
endfunction()

#
# Get additional GPU compiler flags from torch.
#
function(get_torch_gpu_compiler_flags OUT_GPU_FLAGS GPU_LANG)
  if(${GPU_LANG} STREQUAL "CUDA")
    #
    # Get common NVCC flags from torch.
    #
    run_python(
      GPU_FLAGS
      "from torch.utils.cpp_extension import COMMON_NVCC_FLAGS; print(';'.join(COMMON_NVCC_FLAGS))"
      "Failed to determine torch nvcc compiler flags")

    if(CUDA_VERSION VERSION_GREATER_EQUAL 11.8)
      list(APPEND GPU_FLAGS "-DENABLE_FP8")
    endif()
    if(CUDA_VERSION VERSION_GREATER_EQUAL 12.0)
      list(REMOVE_ITEM GPU_FLAGS "-D__CUDA_NO_HALF_OPERATORS__"
           "-D__CUDA_NO_HALF_CONVERSIONS__"
           "-D__CUDA_NO_BFLOAT16_CONVERSIONS__" "-D__CUDA_NO_HALF2_OPERATORS__")
    endif()

  elseif(${GPU_LANG} STREQUAL "HIP")
    #
    # Get common HIP/HIPCC flags from torch.
    #
    run_python(
      GPU_FLAGS
      "import torch.utils.cpp_extension as t; print(';'.join(t.COMMON_HIP_FLAGS + t.COMMON_HIPCC_FLAGS))"
      "Failed to determine torch nvcc compiler flags")

    list(
      APPEND
      GPU_FLAGS
      "-DUSE_ROCM"
      "-DENABLE_FP8"
      "-U__HIP_NO_HALF_CONVERSIONS__"
      "-U__HIP_NO_HALF_OPERATORS__"
      "-fno-gpu-rdc")

  elseif(${GPU_LANG} STREQUAL "SYCL")
    #
    # Get common SYCL flags from torch.
    #
    run_python(
      GPU_FLAGS
      "import torch.utils.cpp_extension as t; print(';'.join(t._COMMON_SYCL_FLAGS))"
      "Failed to determine torch SYCL compiler flags")

  else()
    message(FATAL_ERROR "Unsupported GPU language: ${GPU_LANG}")
  endif()
  set(${OUT_GPU_FLAGS}
      ${GPU_FLAGS}
      PARENT_SCOPE)
endfunction()

# Macro for converting a `gencode` version number to a cmake version number.
macro(string_to_ver OUT_VER IN_STR)
  string(REGEX REPLACE "\([0-9]+\)\([0-9]\)" "\\1.\\2" ${OUT_VER} ${IN_STR})
endmacro()

#
# Clear all `-gencode` flags from `CMAKE_CUDA_FLAGS` and store them in
# `CUDA_ARCH_FLAGS`.
#
# Example: CMAKE_CUDA_FLAGS="-Wall -gencode arch=compute_70,code=sm_70 -gencode
# arch=compute_75,code=sm_75" clear_cuda_arches(CUDA_ARCH_FLAGS)
# CUDA_ARCH_FLAGS="-gencode arch=compute_70,code=sm_70;-gencode
# arch=compute_75,code=sm_75" CMAKE_CUDA_FLAGS="-Wall"
#
macro(clear_cuda_arches CUDA_ARCH_FLAGS)
  # Extract all `-gencode` flags from `CMAKE_CUDA_FLAGS`
  string(REGEX MATCHALL "-gencode arch=[^ ]+" CUDA_ARCH_FLAGS
               ${CMAKE_CUDA_FLAGS})

  # Remove all `-gencode` flags from `CMAKE_CUDA_FLAGS` since they will be
  # modified and passed back via the `CUDA_ARCHITECTURES` property.
  string(REGEX REPLACE "-gencode arch=[^ ]+ *" "" CMAKE_CUDA_FLAGS
                       ${CMAKE_CUDA_FLAGS})
endmacro()

#
# Extract unique CUDA architectures from a list of compute capabilities codes in
# the form `<major><minor>[<letter>]`, convert them to the form sort
# `<major>.<minor>`, dedupes them and then sorts them in ascending order and
# stores them in `OUT_ARCHES`.
#
# Example: CUDA_ARCH_FLAGS="-gencode arch=compute_75,code=sm_75;...;-gencode
# arch=compute_90a,code=sm_90a" extract_unique_cuda_archs_ascending(OUT_ARCHES
# CUDA_ARCH_FLAGS) OUT_ARCHES="7.5;...;9.0"
function(extract_unique_cuda_archs_ascending OUT_ARCHES CUDA_ARCH_FLAGS)
  set(_CUDA_ARCHES)
  foreach(_ARCH ${CUDA_ARCH_FLAGS})
    string(REGEX MATCH "arch=compute_\([0-9]+a?\)" _COMPUTE ${_ARCH})
    if(_COMPUTE)
      set(_COMPUTE ${CMAKE_MATCH_1})
    endif()

    string_to_ver(_COMPUTE_VER ${_COMPUTE})
    list(APPEND _CUDA_ARCHES ${_COMPUTE_VER})
  endforeach()

  list(REMOVE_DUPLICATES _CUDA_ARCHES)
  list(
    SORT _CUDA_ARCHES
    COMPARE NATURAL
    ORDER ASCENDING)
  set(${OUT_ARCHES}
      ${_CUDA_ARCHES}
      PARENT_SCOPE)
endfunction()

#
# For a specific file set the `-gencode` flag in compile options conditionally
# for the CUDA language.
#
# Example: set_gencode_flag_for_srcs( SRCS "foo.cu" ARCH "compute_75" CODE
# "sm_75") adds: "-gencode arch=compute_75,code=sm_75" to the compile options
# for `foo.cu` (only for the CUDA language).
#
macro(set_gencode_flag_for_srcs)
  set(options)
  set(oneValueArgs ARCH CODE)
  set(multiValueArgs SRCS)
  cmake_parse_arguments(arg "${options}" "${oneValueArgs}" "${multiValueArgs}"
                        ${ARGN})
  set(_FLAG -gencode arch=${arg_ARCH},code=${arg_CODE})
  set_property(
    SOURCE ${arg_SRCS}
    APPEND
    PROPERTY COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:${_FLAG}>")

  message(DEBUG "Setting gencode flag for ${arg_SRCS}: ${_FLAG}")
endmacro(set_gencode_flag_for_srcs)

#
# For a list of source files set the `-gencode` flags in the files specific
# compile options (specifically for the CUDA language).
#
# arguments are: SRCS: list of source files CUDA_ARCHS: list of CUDA
# architectures in the form `<major>.<minor>[letter]` BUILD_PTX_FOR_ARCH: if set
# to true, then the PTX code will be built for architecture `BUILD_PTX_FOR_ARCH`
# if there is a CUDA_ARCH in CUDA_ARCHS that is larger than BUILD_PTX_FOR_ARCH.
#
macro(set_gencode_flags_for_srcs)
  set(options)
  set(oneValueArgs BUILD_PTX_FOR_ARCH)
  set(multiValueArgs SRCS CUDA_ARCHS)
  cmake_parse_arguments(arg "${options}" "${oneValueArgs}" "${multiValueArgs}"
                        ${ARGN})

  foreach(_ARCH ${arg_CUDA_ARCHS})
    # handle +PTX suffix: generate both sm and ptx codes if requested
    string(FIND "${_ARCH}" "+PTX" _HAS_PTX)
    if(NOT _HAS_PTX EQUAL -1)
      string(REPLACE "+PTX" "" _BASE_ARCH "${_ARCH}")
      string(REPLACE "." "" _STRIPPED_ARCH "${_BASE_ARCH}")
      set_gencode_flag_for_srcs(
        SRCS ${arg_SRCS} ARCH "compute_${_STRIPPED_ARCH}" CODE
        "sm_${_STRIPPED_ARCH}")
      set_gencode_flag_for_srcs(
        SRCS ${arg_SRCS} ARCH "compute_${_STRIPPED_ARCH}" CODE
        "compute_${_STRIPPED_ARCH}")
    else()
      string(REPLACE "." "" _STRIPPED_ARCH "${_ARCH}")
      set_gencode_flag_for_srcs(
        SRCS ${arg_SRCS} ARCH "compute_${_STRIPPED_ARCH}" CODE
        "sm_${_STRIPPED_ARCH}")
    endif()
  endforeach()

  if(${arg_BUILD_PTX_FOR_ARCH})
    list(
      SORT arg_CUDA_ARCHS
      COMPARE NATURAL
      ORDER ASCENDING)
    list(GET arg_CUDA_ARCHS -1 _HIGHEST_ARCH)
    if(_HIGHEST_ARCH VERSION_GREATER_EQUAL ${arg_BUILD_PTX_FOR_ARCH})
      string(REPLACE "." "" _PTX_ARCH "${arg_BUILD_PTX_FOR_ARCH}")
      set_gencode_flag_for_srcs(SRCS ${arg_SRCS} ARCH "compute_${_PTX_ARCH}"
                                CODE "compute_${_PTX_ARCH}")
    endif()
  endif()
endmacro()

#
# For the given `SRC_CUDA_ARCHS` list of gencode versions in the form
# `<major>.<minor>[letter]` compute the "loose intersection" with the
# `TGT_CUDA_ARCHS` list of gencodes. We also support the `+PTX` suffix in
# `SRC_CUDA_ARCHS` which indicates that the PTX code should be built when there
# is a CUDA_ARCH in `TGT_CUDA_ARCHS` that is equal to or larger than the
# architecture in `SRC_CUDA_ARCHS`. The loose intersection is defined as: { max{
# x \in tgt | x <= y } | y \in src, { x \in tgt | x <= y } != {} } where `<=` is
# the version comparison operator. In other words, for each version in
# `TGT_CUDA_ARCHS` find the highest version in `SRC_CUDA_ARCHS` that is less or
# equal to the version in `TGT_CUDA_ARCHS`. We have special handling for x.0a,
# if x.0a is in `SRC_CUDA_ARCHS` and x.0 is in `TGT_CUDA_ARCHS` then we should
# remove x.0a from `SRC_CUDA_ARCHS` and add x.0a to the result (and remove x.0
# from TGT_CUDA_ARCHS). The result is stored in `OUT_CUDA_ARCHS`.
#
# Example: SRC_CUDA_ARCHS="7.5;8.0;8.6;9.0;9.0a" TGT_CUDA_ARCHS="8.0;8.9;9.0"
# cuda_archs_loose_intersection(OUT_CUDA_ARCHS SRC_CUDA_ARCHS TGT_CUDA_ARCHS)
# OUT_CUDA_ARCHS="8.0;8.6;9.0;9.0a"
#
# Example With PTX: SRC_CUDA_ARCHS="8.0+PTX" TGT_CUDA_ARCHS="9.0"
# cuda_archs_loose_intersection(OUT_CUDA_ARCHS SRC_CUDA_ARCHS TGT_CUDA_ARCHS)
# OUT_CUDA_ARCHS="8.0+PTX"
#
function(cuda_archs_loose_intersection OUT_CUDA_ARCHS SRC_CUDA_ARCHS
         TGT_CUDA_ARCHS)
  set(_SRC_CUDA_ARCHS "${SRC_CUDA_ARCHS}")
  set(_TGT_CUDA_ARCHS ${TGT_CUDA_ARCHS})

  # handle +PTX suffix: separate base arch for matching, record PTX requests
  set(_PTX_ARCHS)
  foreach(_arch ${_SRC_CUDA_ARCHS})
    if(_arch MATCHES "\\+PTX$")
      string(REPLACE "+PTX" "" _base "${_arch}")
      list(APPEND _PTX_ARCHS "${_base}")
      list(REMOVE_ITEM _SRC_CUDA_ARCHS "${_arch}")
      list(APPEND _SRC_CUDA_ARCHS "${_base}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _PTX_ARCHS)
  list(REMOVE_DUPLICATES _SRC_CUDA_ARCHS)

  # if x.0a is in SRC_CUDA_ARCHS and x.0 is in CUDA_ARCHS then we should remove
  # x.0a from SRC_CUDA_ARCHS and add x.0a to _CUDA_ARCHS
  set(_CUDA_ARCHS)
  if("9.0a" IN_LIST _SRC_CUDA_ARCHS)
    list(REMOVE_ITEM _SRC_CUDA_ARCHS "9.0a")
    if("9.0" IN_LIST TGT_CUDA_ARCHS)
      list(REMOVE_ITEM _TGT_CUDA_ARCHS "9.0")
      set(_CUDA_ARCHS "9.0a")
    endif()
  endif()

  if("10.0a" IN_LIST _SRC_CUDA_ARCHS)
    list(REMOVE_ITEM _SRC_CUDA_ARCHS "10.0a")
    if("10.0" IN_LIST TGT_CUDA_ARCHS)
      list(REMOVE_ITEM _TGT_CUDA_ARCHS "10.0")
      set(_CUDA_ARCHS "10.0a")
    endif()
  endif()

  list(
    SORT _SRC_CUDA_ARCHS
    COMPARE NATURAL
    ORDER ASCENDING)

  # for each ARCH in TGT_CUDA_ARCHS find the highest arch in SRC_CUDA_ARCHS that
  # is less or equal to ARCH (but has the same major version since SASS binary
  # compatibility is only forward compatible within the same major version).
  foreach(_ARCH ${_TGT_CUDA_ARCHS})
    set(_TMP_ARCH)
    # Extract the major version of the target arch
    string(REGEX REPLACE "^([0-9]+)\\..*$" "\\1" TGT_ARCH_MAJOR "${_ARCH}")
    foreach(_SRC_ARCH ${_SRC_CUDA_ARCHS})
      # Extract the major version of the source arch
      string(REGEX REPLACE "^([0-9]+)\\..*$" "\\1" SRC_ARCH_MAJOR
                           "${_SRC_ARCH}")
      # Check version-less-or-equal, and allow PTX arches to match across majors
      if(_SRC_ARCH VERSION_LESS_EQUAL _ARCH)
        if(_SRC_ARCH IN_LIST _PTX_ARCHS OR SRC_ARCH_MAJOR STREQUAL
                                           TGT_ARCH_MAJOR)
          set(_TMP_ARCH "${_SRC_ARCH}")
        endif()
      else()
        # If we hit a version greater than the target, we can break
        break()
      endif()
    endforeach()

    # If we found a matching _TMP_ARCH, append it to _CUDA_ARCHS
    if(_TMP_ARCH)
      list(APPEND _CUDA_ARCHS "${_TMP_ARCH}")
    endif()
  endforeach()

  list(REMOVE_DUPLICATES _CUDA_ARCHS)

  # reapply +PTX suffix to architectures that requested PTX
  set(_FINAL_ARCHS)
  foreach(_arch ${_CUDA_ARCHS})
    if(_arch IN_LIST _PTX_ARCHS)
      list(APPEND _FINAL_ARCHS "${_arch}+PTX")
    else()
      list(APPEND _FINAL_ARCHS "${_arch}")
    endif()
  endforeach()
  set(_CUDA_ARCHS ${_FINAL_ARCHS})

  set(${OUT_CUDA_ARCHS}
      ${_CUDA_ARCHS}
      PARENT_SCOPE)
endfunction()

#
# Override the GPU architectures detected by cmake/torch and filter them by
# `GPU_SUPPORTED_ARCHES`. Sets the final set of architectures in `GPU_ARCHES`.
# This only applies to the HIP language since for CUDA we set the architectures
# on a per file basis.
#
# Note: this is defined as a macro since it updates `CMAKE_CUDA_FLAGS`.
#
macro(override_gpu_arches GPU_ARCHES GPU_LANG GPU_SUPPORTED_ARCHES)
  set(_GPU_SUPPORTED_ARCHES_LIST ${GPU_SUPPORTED_ARCHES} ${ARGN})
  message(STATUS "${GPU_LANG} supported arches: ${_GPU_SUPPORTED_ARCHES_LIST}")

  if(${GPU_LANG} STREQUAL "HIP")
    #
    # `GPU_ARCHES` controls the `--offload-arch` flags.
    #
    # If PYTORCH_ROCM_ARCH env variable exists, then we take it as a list, if
    # not, then we use CMAKE_HIP_ARCHITECTURES which was generated by calling
    # "rocm_agent_enumerator" in "enable_language(HIP)" (in file
    # Modules/CMakeDetermineHIPCompiler.cmake)
    #
    if(DEFINED ENV{PYTORCH_ROCM_ARCH})
      set(HIP_ARCHITECTURES $ENV{PYTORCH_ROCM_ARCH})
    else()
      set(HIP_ARCHITECTURES ${CMAKE_HIP_ARCHITECTURES})
    endif()
    #
    # Find the intersection of the supported + detected architectures to set the
    # module architecture flags.
    #
    set(${GPU_ARCHES})
    foreach(_ARCH ${HIP_ARCHITECTURES})
      if(_ARCH IN_LIST _GPU_SUPPORTED_ARCHES_LIST)
        list(APPEND ${GPU_ARCHES} ${_ARCH})
      endif()
    endforeach()

    if(NOT ${GPU_ARCHES})
      message(
        FATAL_ERROR
          "None of the detected ROCm architectures: ${HIP_ARCHITECTURES} is"
          " supported. Supported ROCm architectures are: ${_GPU_SUPPORTED_ARCHES_LIST}."
      )
    endif()
  endif()
endmacro()

#
# Define a target named `GPU_MOD_NAME` for a single extension. The arguments
# are:
#
# DESTINATION <dest>         - Module destination directory. LANGUAGE <lang> -
# The GPU language for this module, e.g CUDA, HIP, etc. SOURCES <sources> - List
# of source files relative to CMakeLists.txt directory.
#
# Optional arguments:
#
# ARCHITECTURES <arches>     - A list of target GPU architectures in cmake
# format. Refer `CMAKE_CUDA_ARCHITECTURES` documentation and
# `CMAKE_HIP_ARCHITECTURES` for more info. ARCHITECTURES will use cmake's
# defaults if not provided. COMPILE_FLAGS <flags>      - Extra compiler flags
# passed to NVCC/hip. INCLUDE_DIRECTORIES <dirs> - Extra include directories.
# LIBRARIES <libraries>      - Extra link libraries. LINK_FLAGS <flags> - Extra
# link flags. WITH_SOABI                 - Generate library with python SOABI
# suffix name. USE_SABI <version>         - Use python stable api <version>
#
# Note: optimization level/debug info is set via cmake build type.
#
function(define_gpu_extension_target GPU_MOD_NAME)
  cmake_parse_arguments(
    PARSE_ARGV
    1
    GPU
    "WITH_SOABI"
    "DESTINATION;LANGUAGE;USE_SABI"
    "SOURCES;ARCHITECTURES;COMPILE_FLAGS;INCLUDE_DIRECTORIES;LIBRARIES;LINK_FLAGS"
  )

  # Add hipify preprocessing step when building with HIP/ROCm.
  if(GPU_LANGUAGE STREQUAL "HIP")
    hipify_sources_target(GPU_SOURCES ${GPU_MOD_NAME} "${GPU_SOURCES}")
  endif()

  if(GPU_WITH_SOABI)
    set(GPU_WITH_SOABI WITH_SOABI)
  else()
    set(GPU_WITH_SOABI)
  endif()

  if(GPU_USE_SABI)
    python_add_library(${GPU_MOD_NAME} MODULE USE_SABI ${GPU_USE_SABI}
                       ${GPU_WITH_SOABI} "${GPU_SOURCES}")
  else()
    python_add_library(${GPU_MOD_NAME} MODULE ${GPU_WITH_SOABI}
                       "${GPU_SOURCES}")
  endif()

  if(GPU_LANGUAGE STREQUAL "HIP")
    # Make this target dependent on the hipify preprocessor step.
    add_dependencies(${GPU_MOD_NAME} hipify${GPU_MOD_NAME})
  endif()

  if(GPU_ARCHITECTURES)
    set_target_properties(
      ${GPU_MOD_NAME} PROPERTIES ${GPU_LANGUAGE}_ARCHITECTURES
                                 "${GPU_ARCHITECTURES}")
  endif()

  set_property(TARGET ${GPU_MOD_NAME} PROPERTY CXX_STANDARD 20)

  message(
    STATUS "-------${GPU_MOD_NAME} , ${COMPILE_LANGUAGE}, ${GPU_LANGUAGE}")
  target_compile_options(
    ${GPU_MOD_NAME}
    PRIVATE $<$<COMPILE_LANGUAGE:${GPU_LANGUAGE}>:${GPU_COMPILE_FLAGS}>)

  if(GPU_LANGUAGE STREQUAL "SYCL")
    target_compile_options(${GPU_MOD_NAME} PRIVATE ${GPU_COMPILE_FLAGS})
  endif()

  target_compile_definitions(${GPU_MOD_NAME}
                             PRIVATE "-DTORCH_EXTENSION_NAME=${GPU_MOD_NAME}")

  message(STATUS "GPU_MOD_NAME: ${GPU_MOD_NAME}")
  target_include_directories(${GPU_MOD_NAME} PRIVATE csrc
                                                     ${GPU_INCLUDE_DIRECTORIES})

  target_link_libraries(${GPU_MOD_NAME} PRIVATE torch ${GPU_LIBRARIES})

  if(GPU_LANGUAGE STREQUAL "SYCL")
    target_link_options(${GPU_MOD_NAME} PRIVATE ${GPU_LINK_FLAGS})
  endif()

  # Don't use `TORCH_LIBRARIES` for CUDA since it pulls in a bunch of
  # dependencies that are not necessary and may not be installed.
  if(GPU_LANGUAGE STREQUAL "CUDA")
    target_link_libraries(${GPU_MOD_NAME} PRIVATE CUDA::cudart
                                                  CUDA::cuda_driver)
  else()
    target_link_libraries(${GPU_MOD_NAME} PRIVATE ${TORCH_LIBRARIES})
  endif()

  install(TARGETS ${GPU_MOD_NAME} LIBRARY DESTINATION ${GPU_DESTINATION}
                                          COMPONENT ${GPU_MOD_NAME})
endfunction()

#
# Resolve SYCL AOT compile and link flags for a comma-separated device list.
#
# Supported Intel GPU devices (BMG, CRI, NVL-P, PTL) are mapped directly to
# -fsycl-targets=intel_gpu_<arch>,... (deduplicated), avoiding the deprecated
# spir64_gen backend and enabling per-arch target macros. Other devices or
# stepping-specific overrides (for example "pvc", "bmg-g21-a0", or a hex ID)
# fall back to spir64_gen with -Xsycl-target-backend=spir64_gen "-device
# <remaining>". An empty device list yields no target flags (JIT, generic
# spir64). The SPIR-V extensions in SYCL_SPIRV_EXT_FLAGS (if set) are forwarded
# to llvm-spirv for every target.
#
# Usage: resolve_sycl_aot_flags("<devices_csv>" COMPILE_FLAGS_OUT <out_var>
# LINK_FLAGS_OUT <out_var>)
#
function(resolve_sycl_aot_flags DEVICES_CSV)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" "COMPILE_FLAGS_OUT;LINK_FLAGS_OUT"
                        "")

  set(_compile_flags "")
  set(_link_flags "")

  # Normalize: collapse empty entries and strip leading/trailing commas.
  set(_devices "${DEVICES_CSV}")
  string(REGEX REPLACE ",+" "," _devices "${_devices}")
  string(REGEX REPLACE "^,|,$" "" _devices "${_devices}")

  set(_arch_targets "")
  set(_spirgen_devices "")
  string(REPLACE "," ";" _dev_list "${_devices}")
  foreach(_dev IN LISTS _dev_list)
    string(STRIP "${_dev}" _dev)
    if(NOT _dev)
      continue()
    endif()
    string(TOLOWER "${_dev}" _dev_lower)
    set(_mapped "")
    if(_dev_lower MATCHES "^intel_gpu_")
      set(_mapped "${_dev_lower}")
    elseif(_dev_lower STREQUAL "cri" OR _dev_lower STREQUAL "cri-a0")
      set(_mapped "intel_gpu_cri")
    elseif(
      _dev_lower STREQUAL "nvl-p"
      OR _dev_lower STREQUAL "nvl_p"
      OR _dev_lower STREQUAL "nvl-p-a0")
      set(_mapped "intel_gpu_nvl_p")
    elseif(_dev_lower STREQUAL "bmg")
      set(_mapped "intel_gpu_bmg")
    elseif(_dev_lower STREQUAL "bmg-g21" OR _dev_lower STREQUAL "bmg_g21")
      set(_mapped "intel_gpu_bmg_g21")
    elseif(_dev_lower STREQUAL "bmg-g31" OR _dev_lower STREQUAL "bmg_g31")
      set(_mapped "intel_gpu_bmg_g31")
    elseif(_dev_lower STREQUAL "ptl-h" OR _dev_lower STREQUAL "ptl_h")
      set(_mapped "intel_gpu_ptl_h")
    elseif(_dev_lower STREQUAL "ptl-u" OR _dev_lower STREQUAL "ptl_u")
      set(_mapped "intel_gpu_ptl_u")
    endif()

    if(_mapped)
      list(APPEND _arch_targets "${_mapped}")
    else()
      list(APPEND _spirgen_devices "${_dev}")
    endif()
  endforeach()
  if(_arch_targets)
    list(REMOVE_DUPLICATES _arch_targets)
  endif()
  if(_spirgen_devices)
    list(REMOVE_DUPLICATES _spirgen_devices)
  endif()

  set(_targets "")
  if(_spirgen_devices)
    list(APPEND _targets "spir64_gen")
  endif()
  list(APPEND _targets ${_arch_targets})

  if(_targets)
    string(REPLACE ";" "," _targets_csv "${_targets}")
    list(APPEND _compile_flags "-fsycl-targets=${_targets_csv}")
    list(APPEND _link_flags "-fsycl-targets=${_targets_csv}")
  endif()
  # llvm-spirv options: the implicit -Xspirv-translator form only works with a
  # single target, so pass them explicitly for each -fsycl-targets entry. SHELL:
  # keeps each pair together; target_link_options de-duplicates bare options.
  if(SYCL_SPIRV_EXT_FLAGS)
    if(_targets)
      foreach(_target IN LISTS _targets)
        list(APPEND _link_flags
             "SHELL:-Xspirv-translator=${_target} ${SYCL_SPIRV_EXT_FLAGS}")
      endforeach()
    else()
      list(APPEND _link_flags
           "SHELL:-Xspirv-translator ${SYCL_SPIRV_EXT_FLAGS}")
    endif()
  endif()
  if(_spirgen_devices)
    string(REPLACE ";" "," _spirgen_csv "${_spirgen_devices}")
    list(APPEND _link_flags "-Xsycl-target-backend=spir64_gen"
         "-device ${_spirgen_csv}")
  endif()

  set(${ARG_COMPILE_FLAGS_OUT}
      "${_compile_flags}"
      PARENT_SCOPE)
  set(${ARG_LINK_FLAGS_OUT}
      "${_link_flags}"
      PARENT_SCOPE)
endfunction()

#
# Create a static library for XE2 kernels with common configuration.
#
# Arguments: LIBRARY_NAME: Name of the library to create (e.g.,
# attn_kernels_xe_2) DESTINATION: Installation destination directory (optional,
# defaults to vllm_xpu_kernels) INCLUDE_CMAKE_SOURCE_DIR: Optional flag to
# include ${CMAKE_SOURCE_DIR} in include directories
#
function(add_xe2_kernel_library LIBRARY_NAME)
  cmake_parse_arguments(
    PARSE_ARGV 1 ARG "INCLUDE_CMAKE_SOURCE_DIR" # Boolean options
    "DESTINATION" # Single value keywords
    "" # Multi-value keywords
  )

  # Set default destination if not provided
  if(NOT ARG_DESTINATION)
    set(ARG_DESTINATION "vllm_xpu_kernels")
  endif()

  # Find all source files
  file(GLOB_RECURSE KERNEL_SOURCES "*.cpp" ${ATTN_KERNEL_SRCS_GEN})

  # Create static library
  add_library(${LIBRARY_NAME} SHARED ${KERNEL_SOURCES})

  # Set include directories
  target_include_directories(
    ${LIBRARY_NAME}
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/..
           ${CMAKE_CURRENT_BINARY_DIR})

  # Optionally add CMAKE_SOURCE_DIR
  if(ARG_INCLUDE_CMAKE_SOURCE_DIR)
    target_include_directories(${LIBRARY_NAME} PUBLIC ${CMAKE_SOURCE_DIR})
  endif()

  # Set C++ standard
  set_property(TARGET ${LIBRARY_NAME} PROPERTY CXX_STANDARD 20)

  # Resolve XE2-only AOT flags so XE2 kernels never compile for XE3 targets.
  resolve_sycl_aot_flags(
    "${XE2_AOT_DEVICES}" COMPILE_FLAGS_OUT XE2_AOT_COMPILE_FLAGS LINK_FLAGS_OUT
    XE2_AOT_LINK_FLAGS)

  # Set compile options and definitions
  target_compile_options(
    ${LIBRARY_NAME} PRIVATE ${SYCL_TLA_KERNELS_COMPILE_FLAGS}
                            ${XE2_AOT_COMPILE_FLAGS} -fPIC)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE -DVLLM_XPU_ENABLE_XE2)
  target_include_directories(${LIBRARY_NAME} PRIVATE ${SYCL_TLA_INCLUDE_DIRS})

  # Link torch libraries
  target_link_libraries(${LIBRARY_NAME} PRIVATE torch)
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${TORCH_LIBRARIES})

  message(
    STATUS
      "Setting library output directory for target '${LIBRARY_NAME}' to '${CMAKE_BINARY_DIR}/'."
  )
  set_target_properties(${LIBRARY_NAME} PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                                   "${CMAKE_BINARY_DIR}/")
  install(TARGETS ${LIBRARY_NAME} LIBRARY DESTINATION ${ARG_DESTINATION}
                                          COMPONENT ${LIBRARY_NAME})

  # Set link options for XE2 devices. The register budget is selected per kernel
  # through the SYCL maximum_registers property, not IGC internal options.
  set(XE2_GPU_LINK_FLAGS ${SYCL_DEVICE_LINK_FLAGS} ${XE2_AOT_LINK_FLAGS})
  target_link_options(${LIBRARY_NAME} PRIVATE ${XE2_GPU_LINK_FLAGS})
endfunction()

#
# Create a shared library for XE3 kernels with common configuration.
#
# Arguments: LIBRARY_NAME: Name of the library to create (e.g.,
# attn_kernels_xe_3) DESTINATION: Installation destination directory (optional,
# defaults to vllm_xpu_kernels) INCLUDE_CMAKE_SOURCE_DIR: Optional flag to
# include ${CMAKE_SOURCE_DIR} in include directories
#
# NOTE: XE3 kernels target the Xe3(p)/CRI architecture and require the CRI
# CUTLASS revision plus the intel_gpu_cri AOT target (see the
# VLLM_XPU_ENABLE_XE3P branches in the top-level CMakeLists.txt). They are OFF
# by default.
#
function(add_xe3_kernel_library LIBRARY_NAME)
  cmake_parse_arguments(
    PARSE_ARGV 1 ARG "INCLUDE_CMAKE_SOURCE_DIR" # Boolean options
    "DESTINATION" # Single value keywords
    "" # Multi-value keywords
  )

  # Set default destination if not provided
  if(NOT ARG_DESTINATION)
    set(ARG_DESTINATION "vllm_xpu_kernels")
  endif()

  # Find all source files
  file(GLOB_RECURSE KERNEL_SOURCES "*.cpp" ${ATTN_KERNEL_SRCS_GEN})

  # Create shared library
  add_library(${LIBRARY_NAME} SHARED ${KERNEL_SOURCES})

  # Set include directories
  target_include_directories(
    ${LIBRARY_NAME}
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/..
           ${CMAKE_CURRENT_BINARY_DIR})

  # Optionally add CMAKE_SOURCE_DIR
  if(ARG_INCLUDE_CMAKE_SOURCE_DIR)
    target_include_directories(${LIBRARY_NAME} PUBLIC ${CMAKE_SOURCE_DIR})
  endif()

  # Set C++ standard
  set_property(TARGET ${LIBRARY_NAME} PROPERTY CXX_STANDARD 20)

  # Resolve XE3-only AOT flags so XE3 kernels never compile for XE2 targets.
  resolve_sycl_aot_flags(
    "${XE3_AOT_DEVICES}" COMPILE_FLAGS_OUT XE3_AOT_COMPILE_FLAGS LINK_FLAGS_OUT
    XE3_AOT_LINK_FLAGS)

  # Set compile options and definitions
  target_compile_options(
    ${LIBRARY_NAME}
    PRIVATE ${SYCL_TLA_KERNELS_COMPILE_FLAGS} ${XE3_AOT_COMPILE_FLAGS} -fPIC
            -Wno-c++20-extensions -Wno-intel-compat
            -Wno-pragma-once-outside-header)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE -DSYCL_INTEL_TARGET=35
                                                     -DVLLM_XPU_ENABLE_XE3P)
  # GRF size: Xe3p prefers 512-GRF per thread, NVL uses 256. The top-level build
  # pins VLLM_XPU_XE3P_GRF_SIZE (256 by default; libraries may override it). The
  # value is applied per kernel through the SYCL maximum_registers property.
  if(BUILD_ON_NVL)
    set(_xe3_grf_size 256)
  elseif(DEFINED VLLM_XPU_XE3P_GRF_SIZE)
    set(_xe3_grf_size ${VLLM_XPU_XE3P_GRF_SIZE})
  else()
    set(_xe3_grf_size 512)
  endif()
  target_compile_definitions(${LIBRARY_NAME}
                             PRIVATE -DVLLM_GRF_SIZE=${_xe3_grf_size})
  target_include_directories(${LIBRARY_NAME} PRIVATE ${SYCL_TLA_INCLUDE_DIRS})

  # Link torch libraries
  target_link_libraries(${LIBRARY_NAME} PRIVATE torch)
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${TORCH_LIBRARIES})

  message(
    STATUS
      "Setting library output directory for target '${LIBRARY_NAME}' to '${CMAKE_BINARY_DIR}/'."
  )
  set_target_properties(${LIBRARY_NAME} PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                                   "${CMAKE_BINARY_DIR}/")
  install(TARGETS ${LIBRARY_NAME} LIBRARY DESTINATION ${ARG_DESTINATION}
                                          COMPONENT ${LIBRARY_NAME})

  # Set link options for XE3 devices
  set(XE3_GPU_LINK_FLAGS ${SYCL_DEVICE_LINK_FLAGS} ${XE3_AOT_LINK_FLAGS})
  target_link_options(${LIBRARY_NAME} PRIVATE ${XE3_GPU_LINK_FLAGS})
endfunction()
