# ---------------------------------------------------------------
# SUNDIALS Copyright Start
# Copyright (c) 2025-2026, Lawrence Livermore National Security,
# University of Maryland Baltimore County, and the SUNDIALS contributors.
# All rights reserved.
#
# See the top-level LICENSE and NOTICE files for details.
#
# SPDX-License-Identifier: BSD-3-Clause
# SUNDIALS Copyright End
# ---------------------------------------------------------------
# Standalone build for comparing any two installed SUNDIALS builds
# with identical benchmark source code and compiler flags.
# ---------------------------------------------------------------

cmake_minimum_required(VERSION 3.18)
project(sundials_performance_benchmarks LANGUAGES C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(
  SUNDIALS CONFIG REQUIRED
  COMPONENTS core nvecserial
  OPTIONAL_COMPONENTS
    arkode
    cvode
    cvodes
    ida
    idas
    kinsol
    nvecopenmp
    nvecparallel
    nvecmanyvector
    nvecmpimanyvector
    nvecmpiplusx
    nveccuda
    nvechip
    nvecsycl
    sunmatrixdense
    sunmatrixband
    sunmatrixsparse
    sunlinsoldense
    sunlinsolband
    sunlinsolspgmr
    sunlinsolspfgmr
    sunlinsolspbcgs
    sunlinsolpcg
    sunlinsolsptfqmr
    sunnonlinsolnewton
    sunnonlinsolfixedpoint
    sunnonlinsolauto
    sundomeigestpower
    sundomeigestarnoldi)

set(SUNDIALS_BENCH_STANDALONE TRUE)
include("${CMAKE_CURRENT_SOURCE_DIR}/../common/BenchTargets.cmake")
sundials_bench_add_targets()
