# =============================================================================
# Fused gate/up (gemm1 + activation) kernel configuration
# =============================================================================
# Parses a whitelist config file of (dtype, activation, clamp) triples and, for
# each one, generates a single-kernel instantiation TU from
# runner/gate_up_instantiation.cpp.in. Mirrors the attention kernel_configs
# mechanism (csrc/xpu/attn/.../paged_decode_configure.cmake).
#
# Entry point: gate_up_configure(<target>) Generates the TUs, adds them to
# <target>, defines GATE_UP_HAS_<ACT>_<CLAMP> on each dtype's switch TU for the
# triples built for that dtype, and writes a generated header listing the built
# set (consumed by the cutlass_grouped_gemm_gate_up_supported op).
#
# Config selection (first match wins): -DVLLM_GATE_UP_CONFIG=<path|preset>
# explicit file or preset name GATE_UP_ACTS env var                  dev
# override: silu-only style subsets default kernel_configs/gate_up_default.conf
# =============================================================================

# dtype token (as written in the .conf) -> GreedyDtype enum name.
set(_GATE_UP_DTYPE_ENUM_bf16 BF16)
set(_GATE_UP_DTYPE_ENUM_fp16 FP16)
set(_GATE_UP_DTYPE_ENUM_fp8 FP8Tensor)
set(_GATE_UP_DTYPE_ENUM_fp8block FP8Block)
set(_GATE_UP_DTYPE_ENUM_mxfp8 MXFP8)
set(_GATE_UP_DTYPE_ENUM_mxfp4 MXFP4)
set(_GATE_UP_DTYPE_ENUM_mxfp4_fp8 W4A8)

# dtype token -> traits header (under runner/).
set(_GATE_UP_TRAITS_bf16 greedy_traits_w16.hpp)
set(_GATE_UP_TRAITS_fp16 greedy_traits_w16.hpp)
set(_GATE_UP_TRAITS_fp8 greedy_traits_fp8_tensor.hpp)
set(_GATE_UP_TRAITS_fp8block greedy_traits_fp8_block.hpp)
set(_GATE_UP_TRAITS_mxfp8 greedy_traits_mxfp8.hpp)
set(_GATE_UP_TRAITS_mxfp4 greedy_mxfp4_traits.hpp)
set(_GATE_UP_TRAITS_mxfp4_fp8 greedy_traits_w4a8.hpp)

# activation token (as written in the .conf) -> MoEActivationType enum name.
# relu2_no_mul is intentionally unmapped: it is never fused. swigluoai is never
# fused either: swigluoai_and_mul reads interleaved gate/up channels, while the
# fused kernel pairs the first and second halves of w13 and prepacking does not
# de-interleave them. Config lines naming it are skipped with a warning.
set(_GATE_UP_ACT_ENUM_silu SILU)
set(_GATE_UP_ACT_ENUM_gelu GELU)
set(_GATE_UP_ACT_ENUM_gelu_tanh GELU_TANH)
set(_GATE_UP_ACT_ENUM_swiglustep SWIGLUSTEP)
# dtype token -> the switch TU (under runner/) that dispatches its kernels.
set(_GATE_UP_SWITCH_bf16 gate_up_bf16.cpp)
set(_GATE_UP_SWITCH_fp16 gate_up_fp16.cpp)
set(_GATE_UP_SWITCH_fp8 gate_up_fp8_tensor.cpp)
set(_GATE_UP_SWITCH_fp8block gate_up_fp8_block.cpp)
set(_GATE_UP_SWITCH_mxfp8 gate_up_mxfp8.cpp)
set(_GATE_UP_SWITCH_mxfp4 gate_up_mxfp4.cpp)
set(_GATE_UP_SWITCH_mxfp4_fp8 gate_up_w4a8.cpp)

set(_GATE_UP_ALL_DTYPES
    bf16
    fp16
    fp8
    fp8block
    mxfp8
    mxfp4
    mxfp4_fp8)
set(_GATE_UP_ALL_ACTS silu gelu gelu_tanh swiglustep)
set(_GATE_UP_ALL_CLAMPS false true)

# ---------------------------------------------------------------------------
# Resolve the config file path.
# ---------------------------------------------------------------------------
function(_gate_up_resolve_config OUT_PATH)
  set(_configs_dir "${CMAKE_CURRENT_LIST_DIR}/kernel_configs")
  if(DEFINED VLLM_GATE_UP_CONFIG AND NOT "${VLLM_GATE_UP_CONFIG}" STREQUAL "")
    if(EXISTS "${VLLM_GATE_UP_CONFIG}")
      set(${OUT_PATH}
          "${VLLM_GATE_UP_CONFIG}"
          PARENT_SCOPE)
      return()
    endif()
    # Treat as a preset name, with or without the .conf suffix.
    set(_name "${VLLM_GATE_UP_CONFIG}")
    if(NOT _name MATCHES "\\.conf$")
      set(_name "${_name}.conf")
    endif()
    if(EXISTS "${_configs_dir}/${_name}")
      set(${OUT_PATH}
          "${_configs_dir}/${_name}"
          PARENT_SCOPE)
      return()
    endif()
    message(
      FATAL_ERROR
        "VLLM_GATE_UP_CONFIG='${VLLM_GATE_UP_CONFIG}' is neither a file nor a "
        "preset in ${_configs_dir} (gate_up_default.conf, gate_up_full.conf).")
  endif()
  set(${OUT_PATH}
      "${_configs_dir}/gate_up_default.conf"
      PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# Parse the config file into a list of "dtype|act|clamp" triples (pipe-joined to
# survive CMake list flattening). Handles: `all`, comments, blank lines, omitted
# dtype (fan across all dtypes), omitted clamp (both variants). The GATE_UP_ACTS
# env var, when set, filters the activations to that subset (dev override) after
# parsing, so `export GATE_UP_ACTS=silu` builds only silu triples from whichever
# config is active.
# ---------------------------------------------------------------------------
function(_gate_up_parse_config CONFIG_FILE OUT_TRIPLES)
  cmake_policy(SET CMP0057 NEW) # if(... IN_LIST ...)
  if(NOT EXISTS "${CONFIG_FILE}")
    message(FATAL_ERROR "Fused gate/up kernel config not found: ${CONFIG_FILE}")
  endif()

  set(_triples)
  set(_is_full FALSE)
  file(STRINGS "${CONFIG_FILE}" _lines)
  foreach(_line ${_lines})
    string(STRIP "${_line}" _line)
    if("${_line}" STREQUAL "" OR "${_line}" MATCHES "^#")
      continue()
    endif()
    if("${_line}" STREQUAL "all")
      set(_is_full TRUE)
      break()
    endif()

    string(REPLACE "," ";" _parts "${_line}")
    list(LENGTH _parts _nparts)

    # Figure out which fields are present. Valid forms: act                  (1
    # field : all dtypes, both clamps) act,clamp            (2 fields: all
    # dtypes) dtype,act            (2 fields: both clamps)      <--
    # disambiguated below dtype,act,clamp      (3 fields)
    set(_dtypes "${_GATE_UP_ALL_DTYPES}")
    set(_acts "")
    set(_clamps "${_GATE_UP_ALL_CLAMPS}")

    if(_nparts EQUAL 1)
      list(GET _parts 0 _acts)
    elseif(_nparts EQUAL 3)
      list(GET _parts 0 _dtypes)
      list(GET _parts 1 _acts)
      list(GET _parts 2 _clamps)
    elseif(_nparts EQUAL 2)
      list(GET _parts 0 _f0)
      list(GET _parts 1 _f1)
      # Second field is a clamp bool => (act,clamp); else => (dtype,act).
      if("${_f1}" STREQUAL "true" OR "${_f1}" STREQUAL "false")
        set(_acts "${_f0}")
        set(_clamps "${_f1}")
      else()
        set(_dtypes "${_f0}")
        set(_acts "${_f1}")
      endif()
    else()
      message(FATAL_ERROR "Invalid gate/up config line: '${_line}'")
    endif()
    if("${_acts}" STREQUAL "swigluoai")
      message(WARNING "Skipping gate/up config line '${_line}': swigluoai is "
                      "never fused and always takes the non-fused path.")
      continue()
    endif()

    foreach(_dt ${_dtypes})
      if(NOT _dt IN_LIST _GATE_UP_ALL_DTYPES)
        message(FATAL_ERROR "Unknown gate/up dtype '${_dt}' in: '${_line}'")
      endif()
      foreach(_ac ${_acts})
        if(NOT _ac IN_LIST _GATE_UP_ALL_ACTS)
          message(
            FATAL_ERROR
              "Unknown/unfusable gate/up activation '${_ac}' in: '${_line}' "
              "(known: ${_GATE_UP_ALL_ACTS}; relu2_no_mul is never fused).")
        endif()
        foreach(_cl ${_clamps})
          if(NOT _cl IN_LIST _GATE_UP_ALL_CLAMPS)
            message(FATAL_ERROR "gate/up clamp must be true|false: '${_line}'")
          endif()
          list(APPEND _triples "${_dt}|${_ac}|${_cl}")
        endforeach()
      endforeach()
    endforeach()
  endforeach()

  if(_is_full)
    set(_triples)
    foreach(_dt ${_GATE_UP_ALL_DTYPES})
      foreach(_ac ${_GATE_UP_ALL_ACTS})
        foreach(_cl ${_GATE_UP_ALL_CLAMPS})
          list(APPEND _triples "${_dt}|${_ac}|${_cl}")
        endforeach()
      endforeach()
    endforeach()
  endif()

  # Dev override: GATE_UP_ACTS filters activations after parsing.
  if(DEFINED ENV{GATE_UP_ACTS} AND NOT "$ENV{GATE_UP_ACTS}" STREQUAL "")
    set(_want "$ENV{GATE_UP_ACTS}")
    string(TOLOWER "${_want}" _want)
    string(REPLACE "," ";" _want "${_want}")
    string(REPLACE " " ";" _want "${_want}")
    set(_filtered)
    foreach(_t ${_triples})
      string(REPLACE "|" ";" _tp "${_t}")
      list(GET _tp 1 _ac)
      if(_ac IN_LIST _want)
        list(APPEND _filtered "${_t}")
      endif()
    endforeach()
    set(_triples "${_filtered}")
    message(STATUS "GATE_UP_ACTS override active: keeping activations ${_want}")
  endif()

  list(REMOVE_DUPLICATES _triples)
  set(${OUT_TRIPLES}
      "${_triples}"
      PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# Main entry point.
# ---------------------------------------------------------------------------
function(gate_up_configure TARGET)
  cmake_policy(SET CMP0057 NEW) # if(... IN_LIST ...)
  _gate_up_resolve_config(_config_file)
  message(STATUS "Fused gate/up kernel config: ${_config_file}")
  _gate_up_parse_config("${_config_file}" _triples)

  set(_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/gate_up_generated")
  set(GATE_UP_KERNEL_HEADER
      "${CMAKE_CURRENT_SOURCE_DIR}/kernel/xe_moe_gate_up_greedy.hpp")

  set(_gen_srcs)
  set(_heavy_srcs)
  foreach(_dt ${_GATE_UP_ALL_DTYPES})
    set(_has_macros_${_dt})
  endforeach()
  # "dtype_enum act_enum clamp01" lines for the generated header
  set(_supported_rows)
  set(_heavy_dtypes mxfp8 mxfp4 mxfp4_fp8 fp8 fp8block)

  foreach(_t ${_triples})
    string(REPLACE "|" ";" _tp "${_t}")
    list(GET _tp 0 _dt)
    list(GET _tp 1 _ac)
    list(GET _tp 2 _cl)

    set(GATE_UP_DTYPE_ENUM "${_GATE_UP_DTYPE_ENUM_${_dt}}")
    set(GATE_UP_ACT_ENUM "${_GATE_UP_ACT_ENUM_${_ac}}")
    set(GATE_UP_TRAITS_HEADER
        "${CMAKE_CURRENT_SOURCE_DIR}/runner/${_GATE_UP_TRAITS_${_dt}}")
    if("${_cl}" STREQUAL "true")
      set(GATE_UP_CLAMP_BOOL true)
      set(_clamp_tag CLAMP)
      set(_clamp01 1)
    else()
      set(GATE_UP_CLAMP_BOOL false)
      set(_clamp_tag NOCLAMP)
      set(_clamp01 0)
    endif()

    set(_src "${_gen_dir}/gate_up_${_dt}_${_ac}_${_cl}.cpp")
    configure_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/runner/gate_up_instantiation.cpp.in"
      "${_src}" @ONLY)
    list(APPEND _gen_srcs "${_src}")
    if(_dt IN_LIST _heavy_dtypes)
      list(APPEND _heavy_srcs "${_src}")
    endif()

    # GATE_UP_HAS_<ACT>_<CLAMP>, e.g. GATE_UP_HAS_SILU_NOCLAMP, collected per
    # dtype. Its switch TU only references a kernel when the macro is defined,
    # so leaving a triple out of the whitelist cannot create an undefined
    # reference.
    list(APPEND _has_macros_${_dt}
         "GATE_UP_HAS_${GATE_UP_ACT_ENUM}_${_clamp_tag}=1")
    list(
      APPEND
      _supported_rows
      "  GATE_UP_SUPPORTED(${GATE_UP_DTYPE_ENUM}, ${GATE_UP_ACT_ENUM}, ${_clamp01})"
    )
  endforeach()

  list(REMOVE_DUPLICATES _supported_rows)
  list(LENGTH _gen_srcs _ngen)
  message(STATUS "Fused gate/up: generating ${_ngen} kernel TU(s)")

  target_sources(${TARGET} PRIVATE ${_gen_srcs})
  # Define each dtype's macros only on that dtype's switch TU: a target-wide
  # definition would make every switch reference kernels that were built for
  # another dtype only.
  foreach(_dt ${_GATE_UP_ALL_DTYPES})
    if(_has_macros_${_dt})
      list(REMOVE_DUPLICATES _has_macros_${_dt})
      set_property(
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/runner/${_GATE_UP_SWITCH_${_dt}}"
        APPEND
        PROPERTY COMPILE_DEFINITIONS ${_has_macros_${_dt}})
    endif()
  endforeach()

  # Generated header listing the built (dtype, act, clamp) set, consumed by the
  # cutlass_grouped_gemm_gate_up_supported op to tell Python what to dispatch.
  string(REPLACE ";" " \\\n" _rows_text "${_supported_rows}")
  set(GATE_UP_SUPPORTED_ROWS "${_rows_text} \\")
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/runner/gate_up_supported_gen.hpp.in"
    "${_gen_dir}/gate_up_supported_gen.hpp" @ONLY)

  # Route the heavy TUs through the heavy_compile Ninja pool so no more than
  # VLLM_HEAVY_COMPILE_JOBS of them build at once (OOM avoidance). Every greedy
  # runner TU peaks at ~10-90 GB in the device compile, so all are included. The
  # source-level JOB_POOL_COMPILE property requires CMake >= 4.4; older versions
  # silently ignore it.
  file(GLOB _heavy_greedy "${CMAKE_CURRENT_SOURCE_DIR}/runner/greedy_*.cpp")
  if(CMAKE_VERSION VERSION_LESS 4.4)
    message(
      WARNING
        "CMake ${CMAKE_VERSION} does not support the JOB_POOL_COMPILE source "
        "property (needs >= 4.4); heavy grouped-GEMM TUs will not be "
        "throttled. Lower MAX_JOBS if the build is OOM-killed.")
  endif()
  set_source_files_properties(${_heavy_srcs} ${_heavy_greedy}
                              PROPERTIES JOB_POOL_COMPILE heavy_compile)
endfunction()
