# SUNDIALS Copyright Start
# Copyright (c) 2025-2026, Lawrence Livermore National Security,
# University of Maryland Baltimore County, and the SUNDIALS contributors.
# See the top-level LICENSE and NOTICE files for details.
# SPDX-License-Identifier: BSD-3-Clause
# SUNDIALS Copyright End

# Validate before looking for toolkits. The CUDA toolkit can still be used in
# complex builds, but its existing vector (and users of it) cannot.
set(_SUNDIALS_REAL_SCALAR FALSE)
if(SUNDIALS_SCALAR_TYPE STREQUAL "REAL")
  set(_SUNDIALS_REAL_SCALAR TRUE)
elseif(SUNDIALS_SCALAR_TYPE STREQUAL "COMPLEX")
  foreach(_backend IN ITEMS HIP SYCL RAJA KOKKOS)
    if(SUNDIALS_ENABLE_${_backend})
      message(FATAL_ERROR "SUNDIALS_ENABLE_${_backend} is not supported with SUNDIALS_SCALAR_TYPE=COMPLEX.")
    endif()
  endforeach()
else()
  message(FATAL_ERROR "SUNDIALS_SCALAR_TYPE must be REAL or COMPLEX.")
endif()

# Component widths, in order (HALF and BFLOAT16 both use 16 bits).
set(_SUNDIALS_COMPONENTS HALF BFLOAT16 SINGLE DOUBLE EXTENDED QUAD)
set(_SUNDIALS_COMPLEX_COMPONENTS HALF SINGLE DOUBLE EXTENDED)
if(NOT SUNDIALS_PRECISION MATCHES "^(SINGLE|DOUBLE|EXTENDED)$")
  message(FATAL_ERROR "SUNDIALS_PRECISION must be SINGLE, DOUBLE, or EXTENDED.")
endif()
list(FIND _SUNDIALS_COMPONENTS "${SUNDIALS_PRECISION}" _working_width)
set(_SUNDIALS_WORKING_FORMAT "${SUNDIALS_PRECISION}")
if(NOT _SUNDIALS_REAL_SCALAR)
  set(_SUNDIALS_WORKING_FORMAT "COMPLEX_${SUNDIALS_PRECISION}")
endif()

function(_sundials_parse_precision_list _option _raw_value _out_var)
  string(TOUPPER "${_raw_value}" _requested)
  set(_formats "${_SUNDIALS_WORKING_FORMAT}")
  foreach(_format IN LISTS _requested)
    string(STRIP "${_format}" _format)
    if(_format STREQUAL "" OR _format STREQUAL "WORKING")
      continue()
    elseif(_format STREQUAL "ESSENTIAL")
      list(APPEND _formats SINGLE COMPLEX_SINGLE)
      if(NOT SUNDIALS_PRECISION STREQUAL "SINGLE")
        list(APPEND _formats DOUBLE COMPLEX_DOUBLE)
      endif()
      continue()
    endif()

    string(REGEX REPLACE "^COMPLEX_" "" _component "${_format}")
    list(FIND _SUNDIALS_COMPONENTS "${_component}" _width)
    if(_width EQUAL -1 OR (_format MATCHES "^COMPLEX_" AND NOT
                           _component IN_LIST _SUNDIALS_COMPLEX_COMPONENTS))
      message(FATAL_ERROR "${_option}: unknown format '${_format}'.")
    elseif(_width GREATER _working_width)
      if(_component STREQUAL "QUAD")
        message(
          FATAL_ERROR
            "${_option}: '${_format}' is wider than working precision (${SUNDIALS_PRECISION}). Requested formats must be no wider than SUNDIALS_PRECISION, so QUAD is never accepted (QUAD is not a supported working precision)."
        )
      else()
        message(
          FATAL_ERROR
            "${_option}: '${_format}' is wider than working precision (${SUNDIALS_PRECISION}). Requested formats must be no wider than SUNDIALS_PRECISION."
        )
      endif()
    endif()
    list(APPEND _formats "${_format}")
  endforeach()
  list(REMOVE_DUPLICATES _formats)
  set(${_out_var}
      "${_formats}"
      PARENT_SCOPE)
endfunction()

sundials_option(
  SUNDIALS_PRECISIONS STRING
  "Default requested formats for all multi-precision modules (semicolon-separated, WORKING is implicit, ESSENTIAL is a preset)"
  "WORKING")
_sundials_parse_precision_list(SUNDIALS_PRECISIONS "${SUNDIALS_PRECISIONS}"
                               SUNDIALS_DEFAULT_REQUESTED_PRECISIONS)

set(_SUNDIALS_PRECISION_BACKENDS NVECTOR_SERIAL NVECTOR_CUDA SUNMATRIX_DENSE)
foreach(_backend IN LISTS _SUNDIALS_PRECISION_BACKENDS)
  set(_option "SUNDIALS_${_backend}_PRECISIONS")
  sundials_option(
    ${_option} STRING
    "Requested ${_backend} formats (semicolon-separated, WORKING is implicit, ESSENTIAL is a preset, empty inherits SUNDIALS_PRECISIONS)"
    "")

  string(STRIP "${${_option}}" _raw_opt)
  if(_raw_opt STREQUAL "")
    set(SUNDIALS_${_backend}_REQUESTED_PRECISIONS
        "${SUNDIALS_DEFAULT_REQUESTED_PRECISIONS}")
  else()
    _sundials_parse_precision_list(${_option} "${${_option}}"
                                   SUNDIALS_${_backend}_REQUESTED_PRECISIONS)
  endif()
endforeach()

sundials_option(SUNDIALS_TEST_FORCE_LOW_PRECISION_FALLBACK BOOL
                "Force half and bfloat16 compute to use single (testing only)"
                OFF ADVANCED)
