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
# Locate or build Google Benchmark (google/benchmark) in an isolated
# sub-build so its `benchmark` library target never collides with
# SUNDIALS' existing `add_custom_target(benchmark ...)` target.
# ---------------------------------------------------------------

function(sundials_bench_find_gbench)
  if(TARGET benchmark::benchmark)
    return()
  endif()

  find_package(benchmark CONFIG QUIET)
  if(TARGET benchmark::benchmark)
    return()
  endif()

  set(_gbench_install "${CMAKE_BINARY_DIR}/_gbench-install")
  if(EXISTS "${_gbench_install}/lib/cmake/benchmark/benchmarkConfig.cmake")
    find_package(benchmark CONFIG REQUIRED PATHS "${_gbench_install}"
                 NO_DEFAULT_PATH)
    return()
  endif()

  set(_default_url
      "https://github.com/google/benchmark/archive/refs/tags/v1.9.4.tar.gz")
  set(_default_sha256
      "b334658edd35efcf06a99d9be21e4e93e092bd5f95074c1673d5c8705d95c104")

  set(SUNDIALS_BENCHMARKS_GBENCH_SOURCE_DIR
      ""
      CACHE
        PATH
        "Optional local extracted google/benchmark source tree (skips download)"
  )
  set(SUNDIALS_BENCHMARKS_GBENCH_URL
      "${_default_url}"
      CACHE STRING
            "URL or local archive path for google/benchmark fallback download")

  set(_gbench_src "${SUNDIALS_BENCHMARKS_GBENCH_SOURCE_DIR}")
  if(NOT _gbench_src)
    set(_dl_dir "${CMAKE_BINARY_DIR}/_gbench-download")
    set(_extract_dir "${CMAKE_BINARY_DIR}/_gbench-src")
    set(_archive "${_dl_dir}/gbench.tar.gz")
    file(MAKE_DIRECTORY "${_dl_dir}")
    file(MAKE_DIRECTORY "${_extract_dir}")

    if(NOT EXISTS "${_archive}")
      if(SUNDIALS_BENCHMARKS_GBENCH_URL STREQUAL "${_default_url}")
        file(
          DOWNLOAD "${SUNDIALS_BENCHMARKS_GBENCH_URL}" "${_archive}"
          EXPECTED_HASH "SHA256=${_default_sha256}"
          STATUS _dl_status)
      else()
        file(DOWNLOAD "${SUNDIALS_BENCHMARKS_GBENCH_URL}" "${_archive}"
             STATUS _dl_status)
      endif()
      list(GET _dl_status 0 _dl_code)
      list(GET _dl_status 1 _dl_msg)
      if(NOT _dl_code EQUAL 0)
        file(REMOVE "${_archive}")
        message(FATAL_ERROR "Failed to download google/benchmark: ${_dl_msg}")
      endif()
    endif()

    file(ARCHIVE_EXTRACT INPUT "${_archive}" DESTINATION "${_extract_dir}")
    file(GLOB _candidates "${_extract_dir}/*/CMakeLists.txt")
    if(EXISTS "${_extract_dir}/CMakeLists.txt")
      set(_gbench_src "${_extract_dir}")
    elseif(_candidates)
      list(GET _candidates 0 _first_cmakelists)
      get_filename_component(_gbench_src "${_first_cmakelists}" DIRECTORY)
    else()
      message(
        FATAL_ERROR
          "Extracted google/benchmark archive in ${_extract_dir} has no CMakeLists.txt"
      )
    endif()
  endif()

  if(NOT EXISTS "${_gbench_src}/CMakeLists.txt")
    message(
      FATAL_ERROR
        "SUNDIALS_BENCHMARKS_GBENCH_SOURCE_DIR (${_gbench_src}) has no CMakeLists.txt"
    )
  endif()

  set(_gbench_build "${CMAKE_BINARY_DIR}/_gbench-build")
  set(_cfg_args
      -S
      "${_gbench_src}"
      -B
      "${_gbench_build}"
      -G
      "${CMAKE_GENERATOR}"
      "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
      "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
      -DCMAKE_BUILD_TYPE=Release
      -DCMAKE_CXX_STANDARD=17
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON
      "-DCMAKE_INSTALL_PREFIX=${_gbench_install}"
      -DCMAKE_INSTALL_LIBDIR=lib
      -DBENCHMARK_ENABLE_TESTING=OFF
      -DBENCHMARK_ENABLE_GTEST_TESTS=OFF
      -DBENCHMARK_ENABLE_WERROR=OFF
      -DBENCHMARK_ENABLE_INSTALL=ON
      -DBENCHMARK_USE_BUNDLED_GTEST=OFF)
  if(CMAKE_MAKE_PROGRAM)
    list(APPEND _cfg_args "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}")
  endif()

  execute_process(COMMAND "${CMAKE_COMMAND}" ${_cfg_args}
                  RESULT_VARIABLE _cfg_rc)
  if(NOT _cfg_rc EQUAL 0)
    message(FATAL_ERROR "Configuring isolated google/benchmark build failed")
  endif()

  execute_process(COMMAND "${CMAKE_COMMAND}" --build "${_gbench_build}" --config
                          Release --parallel RESULT_VARIABLE _bld_rc)
  if(NOT _bld_rc EQUAL 0)
    message(FATAL_ERROR "Building isolated google/benchmark failed")
  endif()

  execute_process(COMMAND "${CMAKE_COMMAND}" --install "${_gbench_build}"
                          --config Release RESULT_VARIABLE _inst_rc)
  if(NOT _inst_rc EQUAL 0)
    message(FATAL_ERROR "Installing isolated google/benchmark failed")
  endif()

  find_package(benchmark CONFIG REQUIRED PATHS "${_gbench_install}"
               NO_DEFAULT_PATH)
endfunction()
