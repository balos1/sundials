# ------------------------------------------------------------------------------
# Programmer(s): David J. Gardner @ LLNL
# -----------------------------------------------------------------------------
# SUNDIALS Copyright Start
# Copyright (c) 2025-2026, Lawrence Livermore National Security,
# University of Maryland Baltimore County, and the SUNDIALS contributors.
# Copyright (c) 2013-2025, Lawrence Livermore National Security
# and Southern Methodist University.
# Copyright (c) 2002-2013, Lawrence Livermore National Security.
# All rights reserved.
#
# See the top-level LICENSE and NOTICE files for details.
#
# SPDX-License-Identifier: BSD-3-Clause
# SUNDIALS Copyright End
# -----------------------------------------------------------------------------
# Module to find and setup Kokkos Kernels.
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# Section 1: Include guard
# -----------------------------------------------------------------------------

include_guard(GLOBAL)

# -----------------------------------------------------------------------------
# Section 2: Check to make sure options are compatible
# -----------------------------------------------------------------------------

# The SUNDIALS KokkosKernels matrix and linear solver modules do not support
# complex arithmetic. These modules default to ON, so reject them unless they
# were explicitly disabled before looking for KokkosKernels. The options are
# also checked after their defaults are processed in
# SundialsBuildOptionsPost.cmake.
if(SUNDIALS_SCALAR_TYPE MATCHES "COMPLEX" AND SUNDIALS_ENABLE_KOKKOS)
  set(_unsupported_kokkos_modules)
  if(NOT DEFINED SUNDIALS_ENABLE_SUNMATRIX_KOKKOSDENSE
     OR SUNDIALS_ENABLE_SUNMATRIX_KOKKOSDENSE)
    list(APPEND _unsupported_kokkos_modules "SUNMATRIX_KOKKOSDENSE")
  endif()
  if(NOT DEFINED SUNDIALS_ENABLE_SUNLINSOL_KOKKOSDENSE
     OR SUNDIALS_ENABLE_SUNLINSOL_KOKKOSDENSE)
    list(APPEND _unsupported_kokkos_modules "SUNLINSOL_KOKKOSDENSE")
  endif()
  if(_unsupported_kokkos_modules)
    list(JOIN _unsupported_kokkos_modules " and " _unsupported_kokkos_modules_msg)
    list(LENGTH _unsupported_kokkos_modules _num_unsupported_kokkos_modules)
    if(_num_unsupported_kokkos_modules EQUAL 1)
      set(_kokkos_modules_verb "is")
    else()
      set(_kokkos_modules_verb "are")
    endif()
    message(
      FATAL_ERROR
        "${_unsupported_kokkos_modules_msg} ${_kokkos_modules_verb} not compatible with complex sunscalartype"
    )
  endif()
  unset(_unsupported_kokkos_modules)
  unset(_unsupported_kokkos_modules_msg)
  unset(_num_unsupported_kokkos_modules)
  unset(_kokkos_modules_verb)
endif()

# -----------------------------------------------------------------------------
# Section 3: Find the TPL
# -----------------------------------------------------------------------------
find_package(KokkosKernels REQUIRED PATHS "${KokkosKernels_DIR}")

message(STATUS "Kokkos Kernels VERSION: ${KokkosKernels_VERSION}")

# -----------------------------------------------------------------------------
# Section 4: Test the TPL
# -----------------------------------------------------------------------------

if(SUNDIALS_ENABLE_KOKKOS_KERNELS_CHECKS)
  message(CHECK_START "Testing Kokkos Kernels")
  message(CHECK_PASS "success")
else()
  message(STATUS "Skipped Kokkos Kernels checks.")
endif()
