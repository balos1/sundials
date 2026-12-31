..
   Author(s): David J. Gardner @ LLNL
   -----------------------------------------------------------------------------
   SUNDIALS Copyright Start
   Copyright (c) 2025-2026, Lawrence Livermore National Security,
   University of Maryland Baltimore County, and the SUNDIALS contributors.
   Copyright (c) 2013-2025, Lawrence Livermore National Security
   and Southern Methodist University.
   Copyright (c) 2002-2013, Lawrence Livermore National Security.
   All rights reserved.

   See the top-level LICENSE and NOTICE files for details.

   SPDX-License-Identifier: BSD-3-Clause
   SUNDIALS Copyright End
   -----------------------------------------------------------------------------

.. _Benchmarks:

Benchmarks
==========

In this chapter we describe performance benchmark programs distributed with
SUNDIALS. To enable the benchmark programs and set the installation location use
the following CMake options.

.. cmakeoption:: SUNDIALS_ENABLE_BENCHMARKS

   Enable the benchmark problems

   Default: ``OFF``

   .. versionadded:: x.y.z

      Replaces the deprecated option ``BUILD_BENCHMARKS``

.. cmakeoption:: SUNDIALS_BENCHMARKS_INSTALL_PATH

   Full path to where to install the benchmark problems

   Default: ``CMAKE_INSTALL_PREFIX/benchmarks``

   .. versionadded:: x.y.z

      Replaces the deprecated option ``BENCHMARKS_INSTALL_PATH``

.. cmakeoption:: SUNDIALS_BENCHMARKS_OUTPUT_DIR

   Location to write benchmark output files

   Default: ``PROJECT_BINARY_DIR/Benchmarking/output``

   .. versionadded:: x.y.z

      Replaces the deprecated option ``SUNDIALS_BENCHMARK_OUTPUT_DIR``

.. cmakeoption:: SUNDIALS_BENCHMARKS_CALIPER_OUTPUT_DIR

   Location to write benchmark caliper files

   Default: ``PROJECT_BINARY_DIR/Benchmarking/caliper``

   .. versionadded:: x.y.z

      Replaces the deprecated option ``SUNDIALS_BENCHMARK_CALIPER_OUTPUT_DIR``

.. cmakeoption:: SUNDIALS_BENCHMARKS_NUM_CPUS

   Number of CPU cores to run benchmarks with

   Default: 40

   .. versionadded:: x.y.z

      Replaces the deprecated option ``SUNDIALS_BENCHMARK_NUM_CPUS``

.. cmakeoption:: SUNDIALS_BENCHMARKS_NUM_GPUS

   Number of GPUs to run benchmarks with

   Default: 4

   .. versionadded:: x.y.z

      Replaces the deprecated option ``SUNDIALS_BENCHMARK_NUM_GPUS``

.. cmakeoption:: SUNDIALS_ENABLE_BENCHMARKS_SUNMATRIX

   Enable the Tier 1 ``SUNMatrix`` microbenchmarks

   Default: ``ON``

   .. versionadded:: x.y.z

.. cmakeoption:: SUNDIALS_ENABLE_BENCHMARKS_SUNLINSOL

   Enable the Tier 1 ``SUNLinearSolver`` microbenchmarks (CPU and GPU Krylov)

   Default: ``ON``

   .. versionadded:: x.y.z

.. cmakeoption:: SUNDIALS_ENABLE_BENCHMARKS_SUNNONLINSOL

   Enable the Tier 1 ``SUNNonlinearSolver`` microbenchmarks

   Default: ``ON``

   .. versionadded:: x.y.z

.. cmakeoption:: SUNDIALS_ENABLE_BENCHMARKS_SUNDOMEIGEST

   Enable the Tier 1 ``SUNDomEigEstimator`` microbenchmarks

   Default: ``ON``

   .. versionadded:: x.y.z

.. cmakeoption:: SUNDIALS_ENABLE_BENCHMARKS_PACKAGES

   Build the 32 repurposed package example benchmarks (``bench_ex_*``) covering
   all 6 native integrator/nonlinear solver packages and all 7 ARKODE steppers

   Default: ``ON``

   .. versionadded:: x.y.z

.. cmakeoption:: SUNDIALS_BENCHMARKS_GBENCH_URL

   Optional URL or local archive path overriding the ``google/benchmark``
   isolated sub-build fallback used when ``find_package(benchmark CONFIG)`` is
   not available (``SUNDIALS_BENCHMARKS_GBENCH_SOURCE_DIR`` overrides with an
   extracted source tree)

   Default: ``google/benchmark`` v1.9.4 release tarball

   .. versionadded:: x.y.z

The following sections describe the SUNDIALS performance benchmark problems.

.. toctree::
   :maxdepth: 1

   advection_reaction.rst
   diffusion.rst
   microbenchmarks.rst
   arkstep.rst
   performance_gate.rst
