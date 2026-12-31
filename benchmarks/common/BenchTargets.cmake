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
include("${_SUNDIALS_BENCH_COMMON_DIR}/BenchExampleTargets.cmake")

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
  set(_want_mat ON)
  set(_want_ls ON)
  set(_want_nls ON)
  set(_want_dee ON)
  set(_want_pkgs ON)
  if(NOT SUNDIALS_BENCH_STANDALONE)
    set(_want_nvec "${BENCHMARK_NVECTOR}")
    set(_want_mat "${SUNDIALS_ENABLE_BENCHMARKS_SUNMATRIX}")
    set(_want_ls "${SUNDIALS_ENABLE_BENCHMARKS_SUNLINSOL}")
    set(_want_nls "${SUNDIALS_ENABLE_BENCHMARKS_SUNNONLINSOL}")
    set(_want_dee "${SUNDIALS_ENABLE_BENCHMARKS_SUNDOMEIGEST}")
    set(_want_pkgs "${SUNDIALS_ENABLE_BENCHMARKS_PACKAGES}")
  endif()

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
    check_c_source_compiles("#include <sundials/sundials_nvector_senswrapper.h>
       int main(void) { return 0; }" _SUNDIALS_BENCH_HAS_SENSWRAPPER_HDR)
    unset(CMAKE_REQUIRED_LIBRARIES)
    set(_has_senswrapper "${_SUNDIALS_BENCH_HAS_SENSWRAPPER_HDR}")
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
  # SUNMatrix microbenchmark (Google Benchmark)
  # -------------------------------------------------------------
  if(_want_mat
     AND TARGET SUNDIALS::nvecserial
     AND (TARGET SUNDIALS::sunmatrixdense
          OR TARGET SUNDIALS::sunmatrixband
          OR TARGET SUNDIALS::sunmatrixsparse))
    add_executable(sunmatrix_bench
                   "${_SUNDIALS_BENCH_ROOT_DIR}/sunmatrix/sunmatrix_bench.cpp")
    _sundials_bench_configure_gbench(sunmatrix_bench FALSE)
    target_link_libraries(sunmatrix_bench PRIVATE SUNDIALS::nvecserial)
    foreach(_mat dense band sparse)
      string(TOUPPER "${_mat}" _MAT)
      if(TARGET SUNDIALS::sunmatrix${_mat})
        target_link_libraries(sunmatrix_bench
                              PRIVATE SUNDIALS::sunmatrix${_mat})
        target_compile_definitions(sunmatrix_bench
                                   PRIVATE BENCH_HAS_SUNMATRIX_${_MAT}=1)
      endif()
    endforeach()
    _sundials_bench_install(sunmatrix_bench sunmatrix)

    if(NOT SUNDIALS_BENCH_STANDALONE AND BUILD_TESTING)
      if(TARGET SUNDIALS::sunmatrixdense)
        add_test(NAME sunmatrix_bench_dense_smoke
                 COMMAND sunmatrix_bench --benchmark_filter=^BM_DenseMatvec/16$
                         --benchmark_min_time=1x)
      endif()
      if(TARGET SUNDIALS::sunmatrixband)
        add_test(
          NAME sunmatrix_bench_band_smoke
          COMMAND sunmatrix_bench --benchmark_filter=^BM_BandMatvec/64/5$
                  --benchmark_min_time=1x)
      endif()
      if(TARGET SUNDIALS::sunmatrixsparse)
        add_test(NAME sunmatrix_bench_csr_smoke
                 COMMAND sunmatrix_bench --benchmark_filter=^BM_CSRMatvec/64/2$
                         --benchmark_min_time=1x)
      endif()
      if(TARGET SUNDIALS::sunmatrixdense)
        add_test(
          NAME sunmatrix_bench_htv_smoke
          COMMAND
            sunmatrix_bench
            --benchmark_filter=^BM_DenseHermitianTransposeVec/16$
            --benchmark_min_time=1x)
      endif()
    endif()
  endif()

  # -------------------------------------------------------------
  # SUNLinearSolver microbenchmarks (CPU + GPU Krylov)
  # -------------------------------------------------------------
  set(_has_ls FALSE)
  set(_has_krylov FALSE)
  foreach(
    _ls
    dense
    band
    spgmr
    spfgmr
    spbcgs
    pcg
    sptfqmr)
    if(TARGET SUNDIALS::sunlinsol${_ls})
      set(_has_ls TRUE)
      if(NOT (_ls STREQUAL "dense" OR _ls STREQUAL "band"))
        set(_has_krylov TRUE)
      endif()
    endif()
  endforeach()

  if(_want_ls
     AND TARGET SUNDIALS::nvecserial
     AND _has_ls)
    add_executable(sunlinsol_bench
                   "${_SUNDIALS_BENCH_ROOT_DIR}/sunlinsol/sunlinsol_bench.cpp")
    _sundials_bench_configure_gbench(sunlinsol_bench FALSE)
    target_link_libraries(sunlinsol_bench PRIVATE SUNDIALS::nvecserial)
    foreach(_mat dense band)
      string(TOUPPER "${_mat}" _MAT)
      if(TARGET SUNDIALS::sunmatrix${_mat})
        target_link_libraries(sunlinsol_bench
                              PRIVATE SUNDIALS::sunmatrix${_mat})
        target_compile_definitions(sunlinsol_bench
                                   PRIVATE BENCH_HAS_SUNMATRIX_${_MAT}=1)
      endif()
    endforeach()
    foreach(
      _ls
      dense
      band
      spgmr
      spfgmr
      spbcgs
      pcg
      sptfqmr)
      string(TOUPPER "${_ls}" _LS)
      if(TARGET SUNDIALS::sunlinsol${_ls})
        target_link_libraries(sunlinsol_bench PRIVATE SUNDIALS::sunlinsol${_ls})
        target_compile_definitions(sunlinsol_bench
                                   PRIVATE BENCH_HAS_SUNLINSOL_${_LS}=1)
      endif()
    endforeach()
    _sundials_bench_install(sunlinsol_bench sunlinsol)

    if(NOT SUNDIALS_BENCH_STANDALONE AND BUILD_TESTING)
      if(TARGET SUNDIALS::sunlinsoldense AND TARGET SUNDIALS::sunmatrixdense)
        add_test(
          NAME sunlinsol_bench_dense_smoke
          COMMAND
            sunlinsol_bench
            --benchmark_filter=^BM_DenseSetupSolve/16/manual_time$
            --benchmark_min_time=1x)
      endif()
      if(TARGET SUNDIALS::sunlinsolband AND TARGET SUNDIALS::sunmatrixband)
        add_test(
          NAME sunlinsol_bench_band_smoke
          COMMAND
            sunlinsol_bench
            --benchmark_filter=^BM_BandSetupSolve/64/5/manual_time$
            --benchmark_min_time=1x)
      endif()
      if(TARGET SUNDIALS::sunlinsolspgmr)
        add_test(
          NAME sunlinsol_bench_spgmr_cgs_smoke
          COMMAND
            sunlinsol_bench
            --benchmark_filter=^BM_Krylov_SpgmrCgs/64/manual_time$
            --benchmark_min_time=1x)
        add_test(
          NAME sunlinsol_bench_prec_smoke
          COMMAND
            sunlinsol_bench
            --benchmark_filter=^BM_Krylov_SpgmrCgs_Prec/64/manual_time$
            --benchmark_min_time=1x)
        add_test(
          NAME sunlinsol_bench_restart_smoke
          COMMAND
            sunlinsol_bench
            --benchmark_filter=^BM_Krylov_Spgmr_Restart/64/manual_time$
            --benchmark_min_time=1x)
      endif()
    endif()

    if(_has_krylov
       AND TARGET MPI::MPI_C
       AND TARGET SUNDIALS::nvecparallel)
      add_executable(
        sunlinsol_krylov_mpi_bench
        "${_SUNDIALS_BENCH_ROOT_DIR}/sunlinsol/sunlinsol_krylov_mpi_bench.cpp")
      _sundials_bench_configure_gbench(sunlinsol_krylov_mpi_bench FALSE)
      target_include_directories(
        sunlinsol_krylov_mpi_bench
        PRIVATE "${_SUNDIALS_BENCH_ROOT_DIR}/sunlinsol")
      target_link_libraries(sunlinsol_krylov_mpi_bench
                            PRIVATE SUNDIALS::nvecparallel MPI::MPI_C)
      foreach(_ls spgmr spfgmr spbcgs pcg sptfqmr)
        string(TOUPPER "${_ls}" _LS)
        if(TARGET SUNDIALS::sunlinsol${_ls})
          target_link_libraries(sunlinsol_krylov_mpi_bench
                                PRIVATE SUNDIALS::sunlinsol${_ls})
          target_compile_definitions(sunlinsol_krylov_mpi_bench
                                     PRIVATE BENCH_HAS_SUNLINSOL_${_LS}=1)
        endif()
      endforeach()
      _sundials_bench_install(sunlinsol_krylov_mpi_bench sunlinsol)
    endif()

    if(_has_krylov
       AND TARGET SUNDIALS::nveccuda
       AND TARGET CUDA::cudart)
      add_executable(
        sunlinsol_krylov_cuda_bench
        "${_SUNDIALS_BENCH_ROOT_DIR}/sunlinsol/cuda/sunlinsol_krylov_cuda_bench.cu"
      )
      _sundials_bench_configure_gbench(sunlinsol_krylov_cuda_bench TRUE)
      target_include_directories(
        sunlinsol_krylov_cuda_bench
        PRIVATE "${_SUNDIALS_BENCH_ROOT_DIR}/sunlinsol")
      target_link_libraries(sunlinsol_krylov_cuda_bench
                            PRIVATE SUNDIALS::nveccuda CUDA::cudart)
      foreach(_ls spgmr spfgmr spbcgs pcg sptfqmr)
        string(TOUPPER "${_ls}" _LS)
        if(TARGET SUNDIALS::sunlinsol${_ls})
          target_link_libraries(sunlinsol_krylov_cuda_bench
                                PRIVATE SUNDIALS::sunlinsol${_ls})
          target_compile_definitions(sunlinsol_krylov_cuda_bench
                                     PRIVATE BENCH_HAS_SUNLINSOL_${_LS}=1)
        endif()
      endforeach()
      _sundials_bench_install(sunlinsol_krylov_cuda_bench sunlinsol)
    endif()

    if(_has_krylov
       AND TARGET SUNDIALS::nvechip
       AND TARGET hip::device)
      add_executable(
        sunlinsol_krylov_hip_bench
        "${_SUNDIALS_BENCH_ROOT_DIR}/sunlinsol/hip/sunlinsol_krylov_hip_bench.cpp"
      )
      _sundials_bench_configure_gbench(sunlinsol_krylov_hip_bench FALSE)
      target_include_directories(
        sunlinsol_krylov_hip_bench
        PRIVATE "${_SUNDIALS_BENCH_ROOT_DIR}/sunlinsol")
      target_link_libraries(sunlinsol_krylov_hip_bench PRIVATE SUNDIALS::nvechip
                                                               hip::device)
      foreach(_ls spgmr spfgmr spbcgs pcg sptfqmr)
        string(TOUPPER "${_ls}" _LS)
        if(TARGET SUNDIALS::sunlinsol${_ls})
          target_link_libraries(sunlinsol_krylov_hip_bench
                                PRIVATE SUNDIALS::sunlinsol${_ls})
          target_compile_definitions(sunlinsol_krylov_hip_bench
                                     PRIVATE BENCH_HAS_SUNLINSOL_${_LS}=1)
        endif()
      endforeach()
      _sundials_bench_install(sunlinsol_krylov_hip_bench sunlinsol)
    endif()

    if(_has_krylov AND TARGET SUNDIALS::nvecsycl)
      add_executable(
        sunlinsol_krylov_sycl_bench
        "${_SUNDIALS_BENCH_ROOT_DIR}/sunlinsol/sycl/sunlinsol_krylov_sycl_bench.cpp"
      )
      _sundials_bench_configure_gbench(sunlinsol_krylov_sycl_bench FALSE)
      target_include_directories(
        sunlinsol_krylov_sycl_bench
        PRIVATE "${_SUNDIALS_BENCH_ROOT_DIR}/sunlinsol")
      target_link_libraries(sunlinsol_krylov_sycl_bench
                            PRIVATE SUNDIALS::nvecsycl)
      foreach(_ls spgmr spfgmr spbcgs pcg sptfqmr)
        string(TOUPPER "${_ls}" _LS)
        if(TARGET SUNDIALS::sunlinsol${_ls})
          target_link_libraries(sunlinsol_krylov_sycl_bench
                                PRIVATE SUNDIALS::sunlinsol${_ls})
          target_compile_definitions(sunlinsol_krylov_sycl_bench
                                     PRIVATE BENCH_HAS_SUNLINSOL_${_LS}=1)
        endif()
      endforeach()
      _sundials_bench_install(sunlinsol_krylov_sycl_bench sunlinsol)
    endif()
  endif()

  # -------------------------------------------------------------
  # SUNNonlinearSolver microbenchmark (Google Benchmark)
  # -------------------------------------------------------------
  if(_want_nls
     AND TARGET SUNDIALS::nvecserial
     AND (TARGET SUNDIALS::sunnonlinsolnewton
          OR TARGET SUNDIALS::sunnonlinsolfixedpoint
          OR TARGET SUNDIALS::sunnonlinsolauto))
    add_executable(
      sunnonlinsol_bench
      "${_SUNDIALS_BENCH_ROOT_DIR}/sunnonlinsol/sunnonlinsol_bench.cpp")
    _sundials_bench_configure_gbench(sunnonlinsol_bench FALSE)
    target_link_libraries(sunnonlinsol_bench PRIVATE SUNDIALS::nvecserial)
    if(TARGET SUNDIALS::sunnonlinsolnewton)
      target_link_libraries(sunnonlinsol_bench
                            PRIVATE SUNDIALS::sunnonlinsolnewton)
      target_compile_definitions(sunnonlinsol_bench
                                 PRIVATE BENCH_HAS_SUNNONLINSOL_NEWTON=1)
    endif()
    if(TARGET SUNDIALS::sunnonlinsolfixedpoint)
      target_link_libraries(sunnonlinsol_bench
                            PRIVATE SUNDIALS::sunnonlinsolfixedpoint)
      target_compile_definitions(sunnonlinsol_bench
                                 PRIVATE BENCH_HAS_SUNNONLINSOL_FIXEDPOINT=1)
    endif()
    if(TARGET SUNDIALS::sunnonlinsolauto)
      target_link_libraries(sunnonlinsol_bench
                            PRIVATE SUNDIALS::sunnonlinsolauto)
      target_compile_definitions(sunnonlinsol_bench
                                 PRIVATE BENCH_HAS_SUNNONLINSOL_AUTO=1)
    endif()
    if(_has_senswrapper)
      target_compile_definitions(sunnonlinsol_bench
                                 PRIVATE BENCH_HAS_SENSWRAPPER_HDR=1)
    endif()
    _sundials_bench_install(sunnonlinsol_bench sunnonlinsol)

    if(NOT SUNDIALS_BENCH_STANDALONE AND BUILD_TESTING)
      if(TARGET SUNDIALS::sunnonlinsolnewton)
        add_test(
          NAME sunnonlinsol_bench_newton_smoke
          COMMAND
            sunnonlinsol_bench --benchmark_filter=^BM_Newton/64/manual_time$
            --benchmark_min_time=1x)
      endif()
      if(TARGET SUNDIALS::sunnonlinsolfixedpoint)
        add_test(
          NAME sunnonlinsol_bench_fixedpoint_smoke
          COMMAND
            sunnonlinsol_bench
            --benchmark_filter=^BM_FixedPoint/64/3/manual_time$
            --benchmark_min_time=1x)
      endif()
      if(TARGET SUNDIALS::sunnonlinsolauto)
        add_test(
          NAME sunnonlinsol_bench_auto_smoke
          COMMAND
            sunnonlinsol_bench --benchmark_filter=^BM_Auto/64/manual_time$
            --benchmark_min_time=1x)
      endif()
    endif()
  endif()

  # -------------------------------------------------------------
  # SUNDomEigEstimator microbenchmark (Google Benchmark)
  # -------------------------------------------------------------
  if(_want_dee
     AND TARGET SUNDIALS::nvecserial
     AND (TARGET SUNDIALS::sundomeigestpower OR TARGET
                                                SUNDIALS::sundomeigestarnoldi))
    add_executable(
      sundomeigest_bench
      "${_SUNDIALS_BENCH_ROOT_DIR}/sundomeigest/sundomeigest_bench.cpp")
    _sundials_bench_configure_gbench(sundomeigest_bench FALSE)
    target_include_directories(sundomeigest_bench
                               PRIVATE "${_SUNDIALS_BENCH_ROOT_DIR}/sunlinsol")
    target_link_libraries(sundomeigest_bench PRIVATE SUNDIALS::nvecserial)
    if(TARGET SUNDIALS::sundomeigestpower)
      target_link_libraries(sundomeigest_bench
                            PRIVATE SUNDIALS::sundomeigestpower)
      target_compile_definitions(sundomeigest_bench
                                 PRIVATE BENCH_HAS_SUNDOMEIGEST_POWER=1)
    endif()
    if(TARGET SUNDIALS::sundomeigestarnoldi)
      target_link_libraries(sundomeigest_bench
                            PRIVATE SUNDIALS::sundomeigestarnoldi)
      target_compile_definitions(sundomeigest_bench
                                 PRIVATE BENCH_HAS_SUNDOMEIGEST_ARNOLDI=1)
    endif()
    _sundials_bench_install(sundomeigest_bench sundomeigest)

    if(NOT SUNDIALS_BENCH_STANDALONE AND BUILD_TESTING)
      if(TARGET SUNDIALS::sundomeigestpower)
        add_test(
          NAME sundomeigest_bench_power_smoke
          COMMAND
            sundomeigest_bench
            --benchmark_filter=^BM_DomEig_Power/64/manual_time$
            --benchmark_min_time=1x)
      endif()
      if(TARGET SUNDIALS::sundomeigestarnoldi)
        add_test(
          NAME sundomeigest_bench_arnoldi_smoke
          COMMAND
            sundomeigest_bench
            --benchmark_filter=^BM_DomEig_Arnoldi/64/manual_time$
            --benchmark_min_time=1x)
      endif()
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

  # -------------------------------------------------------------
  # Repurposed package examples (ARKODE, CVODE, CVODES, IDA, IDAS, KINSOL)
  # -------------------------------------------------------------
  if(_want_pkgs)
    sundials_bench_add_example_targets()
  endif()
endfunction()
