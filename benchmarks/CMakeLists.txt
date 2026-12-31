# ---------------------------------------------------------------
# Programmer(s): Cody J. Balos @ LLNL
# ---------------------------------------------------------------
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
# ---------------------------------------------------------------
# benchmarks level CMakeLists.txt for SUNDIALS
# ---------------------------------------------------------------

if(NOT (CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL
                                               "RelWithDebInfo"))
  message(WARNING "SUNDIALS is not being built in a \"Release\" mode, "
                  "benchmark performance will be affected")
endif()

sundials_option(BENCHMARK_NVECTOR BOOL "NVector benchmarks are on" ON)
sundials_option(SUNDIALS_ENABLE_BENCHMARKS_SUNMATRIX BOOL
                "Enable SUNMatrix microbenchmarks" ON)
sundials_option(SUNDIALS_ENABLE_BENCHMARKS_SUNLINSOL BOOL
                "Enable SUNLinSol microbenchmarks" ON)
sundials_option(SUNDIALS_ENABLE_BENCHMARKS_SUNNONLINSOL BOOL
                "Enable SUNNonlinSol microbenchmarks" ON)
sundials_option(SUNDIALS_ENABLE_BENCHMARKS_SUNDOMEIGEST BOOL
                "Enable SUNDomEigEstimator microbenchmarks" ON)
sundials_option(SUNDIALS_ENABLE_BENCHMARKS_PACKAGES BOOL
                "Enable integrator and solver package example benchmarks" ON)

# Disable some warnings for benchmarks
sundials_disable_warnings(unused-parameter unused-function)

# ----------------------------------------
# Add specific benchmarks
# ----------------------------------------

if(SUNDIALS_ENABLE_MPI)
  add_subdirectory(diffusion_2D)
  add_subdirectory(advection_reaction_3D)
endif()

# Keep legacy nvector performance benchmarks intact.
if(BENCHMARK_NVECTOR)
  add_subdirectory(nvector)
endif()

# Add unified Tier 1 Google Benchmark microbenchmarks + arkstep_benchmark.
set(SUNDIALS_BENCH_STANDALONE FALSE)
include("${CMAKE_CURRENT_SOURCE_DIR}/common/BenchTargets.cmake")
sundials_bench_add_targets()

if(BUILD_TESTING AND Python3_Interpreter_FOUND)
  add_test(
    NAME test_benchmark_performance_tools
    COMMAND "${Python3_EXECUTABLE}" -m unittest discover -s
            "${CMAKE_CURRENT_SOURCE_DIR}/performance" -p "test_*.py"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
endif()
