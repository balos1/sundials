# SUNDIALS Copyright Start
# Copyright (c) 2025-2026, Lawrence Livermore National Security,
# University of Maryland Baltimore County, and the SUNDIALS contributors.
# See the top-level LICENSE and NOTICE files for details.
# SPDX-License-Identifier: BSD-3-Clause
# SUNDIALS Copyright End

include(CheckCXXSourceCompiles)

function(sundials_check_low_precision)
  # Test whether the compiler accepts the arithmetic without linking or
  # running a program on the target machine.
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  # A single CUDA compile targets all configured architectures, including
  # virtual architectures. Do not reuse a result after the targets change.
  list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES CMAKE_CUDA_ARCHITECTURES)
  foreach(_format IN ITEMS HALF BFLOAT16)
    if(_format STREQUAL "HALF")
      set(_type _Float16)
    else()
      set(_type __bf16)
    endif()
    check_cxx_source_compiles(
      "static_assert(sizeof(${_type}) == 2, \"expected 16-bit narrow float\");
       ${_type} arith(${_type} x, ${_type} y) { return x * y + x; }"
      SUNDIALS_HOST_HAVE_NATIVE_${_format})

    if(SUNDIALS_ENABLE_CUDA)
      set(_result SUNDIALS_CUDA_HAVE_NATIVE_${_format})
      message(CHECK_START "Checking CUDA native ${_format} arithmetic")
      try_compile(
        ${_result} "${CMAKE_CURRENT_BINARY_DIR}"
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/probes/SundialsCudaLowPrecision.cu"
        COMPILE_DEFINITIONS "-DSUNDIALS_PROBE_${_format}")
      if(${_result})
        message(CHECK_PASS "available")
      else()
        message(CHECK_FAIL "unavailable on one or more targets")
      endif()
      set(${_result} "${${_result}}" PARENT_SCOPE)
      unset(${_result} CACHE)
    else()
      set(SUNDIALS_CUDA_HAVE_NATIVE_${_format} FALSE PARENT_SCOPE)
    endif()
  endforeach()
endfunction()

sundials_check_low_precision()

set(SUNDIALS_CONFIGH_PRECISIONS "")
set(SUNDIALS_COMPILED_FORMATS_HPP_BODY "")
foreach(_backend IN LISTS _SUNDIALS_PRECISION_BACKENDS)
  if(_backend STREQUAL "NVECTOR_CUDA" AND NOT SUNDIALS_ENABLE_CUDA)
    set(SUNDIALS_${_backend}_COMPILED_PRECISIONS "")
    continue()
  endif()
  foreach(_format IN LISTS SUNDIALS_${_backend}_REQUESTED_PRECISIONS)
    string(APPEND SUNDIALS_CONFIGH_PRECISIONS
           "#define SUNDIALS_${_backend}_REQUEST_PRECISION_${_format} 1\n")
  endforeach()

  set(_compiled "${_SUNDIALS_WORKING_FORMAT}")
  if(_backend STREQUAL "NVECTOR_SERIAL"
     OR _backend STREQUAL "NVECTOR_CUDA"
     OR _backend STREQUAL "SUNMATRIX_DENSE")
    foreach(_format IN LISTS SUNDIALS_${_backend}_REQUESTED_PRECISIONS)
      if(_format MATCHES "^(COMPLEX_)?(SINGLE|DOUBLE)$"
         AND NOT _format IN_LIST _compiled)
        list(APPEND _compiled "${_format}")
      endif()
    endforeach()
  endif()
  set(SUNDIALS_${_backend}_COMPILED_PRECISIONS "${_compiled}")
  set(_unimplemented)
  foreach(_format IN LISTS SUNDIALS_${_backend}_REQUESTED_PRECISIONS)
    if(NOT _format IN_LIST _compiled)
      list(APPEND _unimplemented "${_format}")
    endif()
  endforeach()
  if(_unimplemented)
    message(
      WARNING
        "${_backend} requested format(s) '${_unimplemented}' that are not yet "
        "implemented for ${_backend}; compiling only: '${_compiled}'.")
  endif()
  foreach(_format IN LISTS _compiled)
    string(APPEND SUNDIALS_CONFIGH_PRECISIONS
           "#define SUNDIALS_${_backend}_HAVE_PRECISION_${_format} 1\n")
  endforeach()
  list(LENGTH _compiled _num_compiled)
  if(_num_compiled GREATER 1)
    string(APPEND SUNDIALS_CONFIGH_PRECISIONS
           "#define SUNDIALS_${_backend}_MULTI_FORMAT 1\n")
  endif()

  string(TOLOWER "${_backend}" _backend_lower)
  set(_format_list_args "SUN_PRECISION_WORKING")
  foreach(_format IN LISTS _compiled)
    if(NOT _format STREQUAL "${_SUNDIALS_WORKING_FORMAT}")
      string(APPEND _format_list_args ",\n  SUN_PRECISION_${_format}")
    endif()
  endforeach()
  string(
    APPEND
    SUNDIALS_COMPILED_FORMATS_HPP_BODY
    "using ${_backend_lower} = format_list<\n  ${_format_list_args}>;\n"
    "inline constexpr bool ${_backend_lower}_multi_format =\n"
    "  !std::is_same_v<${_backend_lower}, format_list<SUN_PRECISION_WORKING>>;\n\n"
  )
endforeach()

configure_file(
  ${PROJECT_SOURCE_DIR}/src/sundials/sundials_compiled_formats.hpp.in
  ${PROJECT_BINARY_DIR}/src/sundials/sundials_compiled_formats.hpp)

set(SUNDIALS_CONFIGH_COMPUTE_PRECISIONS "")
foreach(_backend IN ITEMS HOST CUDA)
  if(_backend STREQUAL "CUDA" AND NOT SUNDIALS_ENABLE_CUDA)
    continue()
  endif()
  foreach(_format IN ITEMS HALF BFLOAT16)
    set(_compute SINGLE)
    if(SUNDIALS_${_backend}_HAVE_NATIVE_${_format}
       AND NOT SUNDIALS_TEST_FORCE_LOW_PRECISION_FALLBACK)
      set(_compute "${_format}")
    endif()
    string(APPEND SUNDIALS_CONFIGH_COMPUTE_PRECISIONS
           "#define SUNDIALS_${_backend}_COMPUTE_PRECISION_${_format} SUN_PRECISION_${_compute}\n")
  endforeach()
  string(APPEND SUNDIALS_CONFIGH_COMPUTE_PRECISIONS
         "#define SUNDIALS_${_backend}_COMPUTE_PRECISION_COMPLEX_HALF SUN_PRECISION_COMPLEX_SINGLE\n")
endforeach()
