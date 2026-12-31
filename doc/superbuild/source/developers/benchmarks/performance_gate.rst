..
   -----------------------------------------------------------------------------
   SUNDIALS Copyright Start
   Copyright (c) 2025-2026, Lawrence Livermore National Security,
   University of Maryland Baltimore County, and the SUNDIALS contributors.
   All rights reserved.

   See the top-level LICENSE and NOTICE files for details.

   SPDX-License-Identifier: BSD-3-Clause
   SUNDIALS Copyright End
   -----------------------------------------------------------------------------

.. _Benchmarks.PerformanceGate:

Performance Regression Gate and Tooling
---------------------------------------

The Python 3.9+ standard-library tools under ``benchmarks/performance/`` sit on
top of :ref:`Benchmarks.Microbenchmarks` (``google/benchmark``) and
:ref:`Benchmarks.ARKStep`, complementing Caliper/Adiak + Spot/Thicket and
future cluster runners such as Ramble or ReFrame. Unit tests run under CTest
as ``test_benchmark_performance_tools`` when ``BUILD_TESTING=ON`` and Python 3
is available.

.. versionadded:: x.y.z

Paired Bootstrap Gate (``compare.py``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``compare.py`` consumes Google Benchmark JSON
(``--benchmark_format=json`` with one benchmark entry and ``time_unit`` in
``ns``/``us``/``ms``/``s``), legacy ``seconds=<value> [check=<token>]``
output, or arbitrary example stdout with ``--example-mode`` (wall-clock timing
plus optional ``--time-regex`` and ``--check-regex``). It runs interleaved
``AB``/``BA`` pairs, enforces matching ``check=`` labels/tokens across both
builds, and tests the 95% paired bootstrap confidence interval of the median
slowdown against ``1.01``.

.. code-block:: bash

   python3 benchmarks/performance/compare.py \
     --baseline "./base/nvector_serial_bench --benchmark_filter=^BM_DotProd/1000$ --benchmark_format=json" \
     --candidate "./cand/nvector_serial_bench --benchmark_filter=^BM_DotProd/1000$ --benchmark_format=json" \
     --pairs 30 --seed 0 --reps 10000

Exit codes are ``0`` (pass: upper bound <= ``1.01``), ``1`` (fail: lower bound
> ``1.01``), ``2`` (invalid input or check mismatch), and ``3`` (inconclusive).

Screening Signals (``signals.py``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``isa``: compares ``cuobjdump --dump-sass`` (``cuda``) or
  ``llvm-objdump -d -z -r`` (``amdgpu``) output (or pre-dumped text with
  ``--prepared``).
- ``cpu``: compares Linux ``perf stat`` user-space retired instructions
  (``instructions:u`` and hybrid PMU event names) and triggers full timing when
  candidate instructions grow by more than 1%.
- ``ptxas``: parses ``nvcc --ptxas-options=-v`` build logs and enforces
  ``--max-lmem``, ``--max-spill``, or baseline spill comparisons.

Build Metrics (``build_metrics.py``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``build_metrics.py`` times clean CMake target rebuilds in an isolated child
process, normalizes ``ru_maxrss`` to MiB on macOS and Linux, records artifact
sizes (including versioned macOS ``.dylib`` files), and compares JSON reports
with optional ratio thresholds and Markdown output.

Suite Runner (``run_suite.py`` and ``suites.json``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``suites.json`` lists executable metadata once in ``executables`` and defines
compact profiles (``smoke``, ``micro-cpu``, ``micro-gpu``, ``micro-mpi``,
``e2e-cpu``, ``e2e-mpi``, ``e2e-gpu``, ``pr-signals``, and ``full``), covering
Tier 1 microbenchmarks, ``arkstep_benchmark``, the 32 ``bench_ex_*`` package
examples, and ``diffusion_2D`` MPI/GPU PDE benchmarks. ``"kind": "example"``
cases run in an isolated temporary working directory and support per-case
``mpi_ranks``, ``time_regex``, and ``check_regex``. Google Benchmark handles
iteration calibration natively; ``smoke`` passes ``--benchmark_min_time=1x`` to
non-MPI targets, and ``--min-time`` overrides ``--benchmark_min_time`` in
``compare`` mode.

.. code-block:: bash

   python3 benchmarks/performance/run_suite.py \
     --mode compare \
     --profile micro-cpu \
     --baseline-dir harness-base \
     --candidate-dir harness-cand \
     --pairs 30 \
     --output-json cmp.json \
     --output-md cmp.md

Standalone Cross-Branch Harness
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Configure ``benchmarks/performance/CMakeLists.txt`` against two installed
SUNDIALS prefixes to compile identical benchmark sources and flags against both
branches. Pass ``-DSUNDIALS_BENCH_ALIGN_FLAGS=ON`` on GCC/Clang to apply
``-falign-functions=64 -falign-loops=64`` to C/C++ translation units, and use
``-Dbenchmark_DIR=<path>``, ``-DSUNDIALS_BENCHMARKS_GBENCH_SOURCE_DIR=<path>``,
or ``-DSUNDIALS_BENCHMARKS_GBENCH_URL=<url-or-archive>`` for offline builds.
