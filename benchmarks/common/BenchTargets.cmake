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
# Unified target definitions shared by both in-tree builds
# (benchmarks/CMakeLists.txt) and standalone cross-branch builds
# (benchmarks/performance/CMakeLists.txt).
# ---------------------------------------------------------------

include(CheckCSourceCompiles)

set(_SUNDIALS_BENCH_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}")
set(_SUNDIALS_BENCH_ROOT_DIR "${CMAKE_CURRENT_LIST_DIR}/..")

include("${_SUNDIALS_BENCH_COMMON_DIR}/BenchFindGBench.cmake")

function(_sundials_bench_apply_common_flags target)
  target_include_directories(${target} PRIVATE "${_SUNDIALS_BENCH_COMMON_DIR}")
  if(SUNDIALS_BENCH_ALIGN_FLAGS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(
      ${target}
      PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-falign-functions=64;-falign-loops=64>
    )
  endif()
  if(NOT SUNDIALS_BENCH_STANDALONE)
    sundials_add_platform_definitions(${target})
    set_target_properties(${target} PROPERTIES FOLDER "Benchmarks")
  endif()
endfunction()

function(_sundials_bench_configure_gbench target is_cuda)
  _sundials_bench_apply_common_flags(${target})
  set_target_properties(${target} PROPERTIES CXX_STANDARD 17
                                             CXX_STANDARD_REQUIRED ON)
  if(is_cuda)
    set_target_properties(${target} PROPERTIES CUDA_STANDARD 17
                                               CUDA_STANDARD_REQUIRED ON)
  endif()
  target_link_libraries(${target} PRIVATE benchmark::benchmark)
endfunction()

function(_sundials_bench_install target subdir)
  if(NOT SUNDIALS_BENCH_STANDALONE)
    install(TARGETS ${target}
            DESTINATION "${SUNDIALS_BENCHMARKS_INSTALL_PATH}/${subdir}")
  endif()
endfunction()

function(sundials_bench_add_targets)
  option(SUNDIALS_BENCH_ALIGN_FLAGS
         "Add -falign-functions=64 -falign-loops=64 on GCC/Clang" OFF)

  # -------------------------------------------------------------
  # End-to-end C99 ARKStep benchmark
  # -------------------------------------------------------------
  if(TARGET SUNDIALS::arkode AND TARGET SUNDIALS::nvecserial)
    add_executable(arkstep_benchmark
                   "${_SUNDIALS_BENCH_ROOT_DIR}/arkstep/arkstep_benchmark.c")
    _sundials_bench_apply_common_flags(arkstep_benchmark)
    target_link_libraries(arkstep_benchmark PRIVATE SUNDIALS::arkode
                                                    SUNDIALS::nvecserial)
    _sundials_bench_install(arkstep_benchmark arkstep)

    if(NOT SUNDIALS_BENCH_STANDALONE AND BUILD_TESTING)
      add_test(NAME arkstep_benchmark_smoke COMMAND arkstep_benchmark 32 8 2)
    endif()
  endif()
endfunction()
