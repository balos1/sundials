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

  sundials_bench_find_gbench()

  set(_want_nvec ON)
  if(NOT SUNDIALS_BENCH_STANDALONE)
    set(_want_nvec "${BENCHMARK_NVECTOR}")
  endif()

  # Resolve optional toolchain packages in standalone builds only when the
  # corresponding SUNDIALS::* target is present.
  if(SUNDIALS_BENCH_STANDALONE)
    if(TARGET SUNDIALS::nvecopenmp)
      find_package(OpenMP QUIET)
    endif()
    if(TARGET SUNDIALS::nvecparallel
       OR TARGET SUNDIALS::nvecmpimanyvector
       OR TARGET SUNDIALS::nvecmpiplusx)
      find_package(MPI QUIET COMPONENTS C)
    endif()
    if(TARGET SUNDIALS::nveccuda)
      enable_language(CUDA)
      find_package(CUDAToolkit QUIET)
    endif()
    if(TARGET SUNDIALS::nvechip)
      find_package(hip QUIET)
    endif()
  endif()

  # -------------------------------------------------------------
  # N_Vector microbenchmarks (Google Benchmark)
  # -------------------------------------------------------------
  if(_want_nvec AND TARGET SUNDIALS::nvecserial)
    set(_nvec_src "${_SUNDIALS_BENCH_ROOT_DIR}/nvector/nvector_bench.cpp")

    add_executable(nvector_serial_bench "${_nvec_src}")
    _sundials_bench_configure_gbench(nvector_serial_bench FALSE)
    target_link_libraries(nvector_serial_bench PRIVATE SUNDIALS::nvecserial)
    _sundials_bench_install(nvector_serial_bench nvector)

    # sundials_nvector_senswrapper.h is in include/sundials/ in-tree but not
    # installed into prefixes.
    set(_has_senswrapper FALSE)
    if(NOT SUNDIALS_BENCH_STANDALONE
       AND EXISTS
           "${SUNDIALS_SOURCE_DIR}/include/sundials/sundials_nvector_senswrapper.h"
    )
      set(_has_senswrapper TRUE)
    elseif(SUNDIALS_BENCH_STANDALONE)
      set(CMAKE_REQUIRED_LIBRARIES SUNDIALS::core)
      check_c_source_compiles(
        "#include <sundials/sundials_nvector_senswrapper.h>
         int main(void) { return 0; }" _SUNDIALS_BENCH_HAS_SENSWRAPPER_HDR)
      unset(CMAKE_REQUIRED_LIBRARIES)
      set(_has_senswrapper "${_SUNDIALS_BENCH_HAS_SENSWRAPPER_HDR}")
    endif()

    if(_has_senswrapper)
      add_executable(nvector_senswrapper_bench "${_nvec_src}")
      _sundials_bench_configure_gbench(nvector_senswrapper_bench FALSE)
      target_compile_definitions(nvector_senswrapper_bench
                                 PRIVATE NVECTOR_BENCH_SENSWRAPPER=1)
      target_link_libraries(nvector_senswrapper_bench
                            PRIVATE SUNDIALS::nvecserial)
      _sundials_bench_install(nvector_senswrapper_bench nvector)
    endif()

    if(TARGET SUNDIALS::nvecmanyvector)
      add_executable(nvector_manyvector_bench "${_nvec_src}")
      _sundials_bench_configure_gbench(nvector_manyvector_bench FALSE)
      target_compile_definitions(nvector_manyvector_bench
                                 PRIVATE NVECTOR_BENCH_MANYVECTOR=1)
      target_link_libraries(
        nvector_manyvector_bench PRIVATE SUNDIALS::nvecmanyvector
                                         SUNDIALS::nvecserial)
      _sundials_bench_install(nvector_manyvector_bench nvector)
    endif()

    if(TARGET SUNDIALS::nvecopenmp AND TARGET OpenMP::OpenMP_CXX)
      add_executable(nvector_openmp_bench "${_nvec_src}")
      _sundials_bench_configure_gbench(nvector_openmp_bench FALSE)
      target_compile_definitions(nvector_openmp_bench
                                 PRIVATE NVECTOR_BENCH_OPENMP=1)
      target_link_libraries(nvector_openmp_bench PRIVATE SUNDIALS::nvecopenmp
                                                         OpenMP::OpenMP_CXX)
      _sundials_bench_install(nvector_openmp_bench nvector)
    elseif(TARGET SUNDIALS::nvecopenmp AND TARGET OpenMP::OpenMP_C)
      add_executable(nvector_openmp_bench "${_nvec_src}")
      _sundials_bench_configure_gbench(nvector_openmp_bench FALSE)
      target_compile_definitions(nvector_openmp_bench
                                 PRIVATE NVECTOR_BENCH_OPENMP=1)
      target_link_libraries(nvector_openmp_bench PRIVATE SUNDIALS::nvecopenmp
                                                         OpenMP::OpenMP_C)
      _sundials_bench_install(nvector_openmp_bench nvector)
    endif()

    if(TARGET MPI::MPI_C)
      if(TARGET SUNDIALS::nvecparallel)
        add_executable(nvector_parallel_bench "${_nvec_src}")
        _sundials_bench_configure_gbench(nvector_parallel_bench FALSE)
        target_compile_definitions(nvector_parallel_bench
                                   PRIVATE NVECTOR_BENCH_PARALLEL=1)
        target_link_libraries(nvector_parallel_bench
                              PRIVATE SUNDIALS::nvecparallel MPI::MPI_C)
        _sundials_bench_install(nvector_parallel_bench nvector)
      endif()

      if(TARGET SUNDIALS::nvecmpimanyvector)
        add_executable(nvector_mpimanyvector_bench "${_nvec_src}")
        _sundials_bench_configure_gbench(nvector_mpimanyvector_bench FALSE)
        target_compile_definitions(nvector_mpimanyvector_bench
                                   PRIVATE NVECTOR_BENCH_MPIMANYVECTOR=1)
        target_link_libraries(
          nvector_mpimanyvector_bench PRIVATE SUNDIALS::nvecmpimanyvector
                                              SUNDIALS::nvecserial MPI::MPI_C)
        _sundials_bench_install(nvector_mpimanyvector_bench nvector)
      endif()

      if(TARGET SUNDIALS::nvecmpiplusx)
        add_executable(nvector_mpiplusx_bench "${_nvec_src}")
        _sundials_bench_configure_gbench(nvector_mpiplusx_bench FALSE)
        target_compile_definitions(nvector_mpiplusx_bench
                                   PRIVATE NVECTOR_BENCH_MPIPLUSX=1)
        target_link_libraries(
          nvector_mpiplusx_bench PRIVATE SUNDIALS::nvecmpiplusx
                                         SUNDIALS::nvecserial MPI::MPI_C)
        _sundials_bench_install(nvector_mpiplusx_bench nvector)
      endif()
    endif()

    if(TARGET SUNDIALS::nveccuda AND TARGET CUDA::cudart)
      add_executable(
        nvector_cuda_bench
        "${_SUNDIALS_BENCH_ROOT_DIR}/nvector/cuda/nvector_bench_cuda.cu")
      _sundials_bench_configure_gbench(nvector_cuda_bench TRUE)
      target_include_directories(nvector_cuda_bench
                                 PRIVATE "${_SUNDIALS_BENCH_ROOT_DIR}/nvector")
      target_compile_definitions(nvector_cuda_bench
                                 PRIVATE NVECTOR_BENCH_CUDA=1)
      target_link_libraries(nvector_cuda_bench PRIVATE SUNDIALS::nveccuda
                                                       CUDA::cudart)
      _sundials_bench_install(nvector_cuda_bench nvector)
    endif()

    if(TARGET SUNDIALS::nvechip AND TARGET hip::device)
      add_executable(
        nvector_hip_bench
        "${_SUNDIALS_BENCH_ROOT_DIR}/nvector/hip/nvector_bench_hip.cpp")
      _sundials_bench_configure_gbench(nvector_hip_bench FALSE)
      target_include_directories(nvector_hip_bench
                                 PRIVATE "${_SUNDIALS_BENCH_ROOT_DIR}/nvector")
      target_compile_definitions(nvector_hip_bench PRIVATE NVECTOR_BENCH_HIP=1)
      target_link_libraries(nvector_hip_bench PRIVATE SUNDIALS::nvechip
                                                      hip::device)
      _sundials_bench_install(nvector_hip_bench nvector)
    endif()

    if(TARGET SUNDIALS::nvecsycl)
      add_executable(
        nvector_sycl_bench
        "${_SUNDIALS_BENCH_ROOT_DIR}/nvector/sycl/nvector_bench_sycl.cpp")
      _sundials_bench_configure_gbench(nvector_sycl_bench FALSE)
      target_include_directories(nvector_sycl_bench
                                 PRIVATE "${_SUNDIALS_BENCH_ROOT_DIR}/nvector")
      target_compile_definitions(nvector_sycl_bench
                                 PRIVATE NVECTOR_BENCH_SYCL=1)
      target_link_libraries(nvector_sycl_bench PRIVATE SUNDIALS::nvecsycl)
      _sundials_bench_install(nvector_sycl_bench nvector)
    endif()

    if(NOT SUNDIALS_BENCH_STANDALONE AND BUILD_TESTING)
      add_test(
        NAME nvector_serial_bench_smoke
        COMMAND nvector_serial_bench --benchmark_filter=^BM_LinearSum/64$
                --benchmark_min_time=1x)
    endif()
  endif()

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
