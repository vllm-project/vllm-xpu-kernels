# Keep CMake's compiler probes and PyTorch's FindSYCLToolkit on the same family.
if(NOT DEFINED XPU_SYCL_COMPILER)
  set(XPU_SYCL_COMPILER "icx")
  if(DEFINED ENV{XPU_SYCL_COMPILER})
    set(XPU_SYCL_COMPILER "$ENV{XPU_SYCL_COMPILER}")
  endif()
endif()
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES XPU_SYCL_COMPILER)

if(XPU_SYCL_COMPILER STREQUAL "dpclang")
  set(_sycl_cxx dpclang++)
elseif(XPU_SYCL_COMPILER STREQUAL "icx")
  set(_sycl_cxx icpx)
else()
  message(FATAL_ERROR "XPU_SYCL_COMPILER must be icx or dpclang")
endif()

find_program(
  CMAKE_CXX_COMPILER
  NAMES ${_sycl_cxx}
  HINTS ENV CMPLR_ROOT ENV SYCL_ROOT
  PATH_SUFFIXES bin REQUIRED)
get_filename_component(_sycl_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
get_filename_component(CMPLR_ROOT "${_sycl_bin}" DIRECTORY)
find_program(
  CMAKE_C_COMPILER
  NAMES ${XPU_SYCL_COMPILER}
  PATHS "${_sycl_bin}"
  NO_DEFAULT_PATH REQUIRED)
message(STATUS "CMPLR_ROOT: ${CMPLR_ROOT}")
