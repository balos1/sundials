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

.. _Benchmarks.ARKStep:

ARKStep End-to-End Benchmark
----------------------------

``benchmarks/arkstep/arkstep_benchmark.c`` provides a lightweight, pure C99
serial end-to-end ``ARKStep`` timing benchmark on a 1D advection-diffusion
problem. It uses ``benchmarks/common/bench_common.h`` and emits the
``seconds=<mean-per-call-seconds> check=<token>`` format accepted directly
by :ref:`Benchmarks.PerformanceGate`.

.. code-block:: text

   arkstep_benchmark <n> <nsteps> <repeats>

.. versionadded:: x.y.z

In-Tree Build and Smoke Test
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``benchmarks/common/BenchTargets.cmake`` builds ``arkstep_benchmark`` directly
under ``<build>/benchmarks/`` whenever ``SUNDIALS_ENABLE_BENCHMARKS=ON``,
``SUNDIALS::arkode``, and ``SUNDIALS::nvecserial`` are available, and
registers CTest smoke test ``arkstep_benchmark_smoke``
(``arkstep_benchmark 32 8 2``) when ``BUILD_TESTING=ON``.

Suite Profiles
^^^^^^^^^^^^^^

The ``e2e-cpu`` profile in ``benchmarks/performance/suites.json`` runs grid
sizes ``32``, ``4096``, and ``262144`` for end-to-end regression tracking.
