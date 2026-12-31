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

.. _Benchmarks.Microbenchmarks:

Tier 1 Microbenchmarks
----------------------

The Tier 1 microbenchmarks use `google/benchmark
<https://github.com/google/benchmark>`__ to measure warm-cache performance
across SUNDIALS' core ``N_Vector``, ``SUNMatrix``, ``SUNLinearSolver``, and
``SUNNonlinearSolver`` modules without Caliper inner-loop overhead. All targets
are defined once in ``benchmarks/common/BenchTargets.cmake``, which powers both
in-tree builds (``<build>/benchmarks/``) and standalone cross-branch builds
(``benchmarks/performance/CMakeLists.txt``).

Every benchmark records a finite ``check=`` label outside the timed region so
:ref:`Benchmarks.PerformanceGate` catches numerical divergence across builds.

.. versionadded:: x.y.z

``N_Vector`` Microbenchmarks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``benchmarks/nvector/nvector_bench.cpp`` builds ``nvector_<backend>_bench`` for
``serial``, ``senswrapper``, ``manyvector``, ``openmp``, ``parallel``,
``mpimanyvector``, ``mpiplusx``, ``cuda``, ``hip``, and ``sycl``. It covers
all 29 standard, fused, and vector-array operations (including 2D
``ScaleAddMultiVectorArray`` and ``LinearCombinationVectorArray``), MPI split
reductions (``DotProdLocal``, ``DotProdMultiLocal``,
``DotProdMultiAllReduce``), and XBraid buffer packing/unpacking (``BufPack``,
``BufUnpack``).

- GPU targets time batches on a non-blocking stream/in-order queue via
  CUDA/HIP events or bracketed host timing for SYCL (``UseManualTime()``).
  CUDA and HIP register ``_Block`` and ``_Atomic`` reduction policy variants
  (plus ``_Thrust`` when enabled); SYCL registers ``_Block`` only (no Atomic
  or Thrust reduction policy).
- ``NVECTOR_SYCL`` leaves ``nvdotprodmulti``, ``nvwrmsnormvectorarray``, and
  ``nvwrmsnormmaskvectorarray`` ``NULL``, so those benchmarks exercise the
  generic fallback loops in ``sundials_nvector.c``.
- MPI targets fix iteration counts (``->Iterations(50)``) and synchronize with
  ``MPI_Barrier`` + ``MPI_Allreduce(MPI_MAX)`` so all ranks stay deadlock-free
  and rank 0 prints the report.

.. note::

   On ``develop``, ``SUNDIALS_ENABLE_THRUST_REDUCTIONS`` exposes
   ``SUNHipThrustExecPolicy`` for HIP only; CUDA targets therefore register
   ``_Block`` and ``_Atomic`` policy variants.

``SUNMatrix`` Microbenchmark
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``sunmatrix_bench`` benchmarks ``Dense``, ``Band``, ``CSR``, and ``CSC``
formats across all 7 native matrix math operations (``Matvec``,
``HermitianTransposeVec``, ``MatvecSetup``, ``ScaleAdd``, ``ScaleAddI``,
``Copy``, and ``Zero``), including wider 9-point sparse stencils
(``bw = 4``, ``N = 10000, 100000``). ``ScaleAdd`` and ``ScaleAddI`` use a
bounded factor (``0.5``) with 60 warmup iterations so checksums hit their
IEEE-754 fixed point independently of Google Benchmark's chosen iteration
count.

``SUNLinearSolver`` Microbenchmarks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``sunlinsol_bench`` covers direct solvers (``Dense``, ``Band`` across
``Setup``, ``Solve``, and ``SetupSolve``), CPU Krylov solvers (``Spgmr``,
``SpgmrCgs``, ``Spfgmr``, ``Spbcgs``, ``Pcg``, ``Sptfqmr``), Jacobi left
preconditioning (``*_Prec``), and restarted GMRES (``BM_Krylov_Spgmr_Restart``).
``sunlinsol_krylov_mpi_bench`` runs the 6 Krylov configurations on
``NVECTOR_PARALLEL`` with a 1D halo-exchange ``ATimes``. Matrix restoration
(``SUNMatCopy`` before ``Setup``) and zeroing ``x`` before each Krylov solve
run outside the ``UseManualTime()`` interval.

``sunlinsol_krylov_cuda_bench``, ``sunlinsol_krylov_hip_bench``, and
``sunlinsol_krylov_sycl_bench`` share
``benchmarks/sunlinsol/sunlinsol_krylov_gpu_bench.hpp`` and launch an SPD
tridiagonal ``ATimes`` kernel on a non-blocking stream/in-order queue.
Both CPU and GPU Krylov suites share ``bench_krylov_common.hpp`` (default
``maxl = 40``) and record ``check=<iters>:<l1_norm>``.

``SUNNonlinearSolver`` Microbenchmark
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``sunnonlinsol_bench`` benchmarks CPU ``Newton`` (with an exact diagonal
Jacobian), Anderson-accelerated ``FixedPoint`` (``m = 0, 1, 3``), ``Auto``
hybrid switching, and ``NewtonSens`` with ``N_Vector_SensWrapper``
(``ns = 4``) using ``SUNNonlinSolSetMaxIters(nls, 50)``. Vector reset runs
outside the timed solve and the label records ``check=<niters>:<l1_norm>``.

``SUNDomEigEstimator`` Microbenchmark
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``sundomeigest_bench`` benchmarks ``SUNDomEigEstimator_Power`` and, when
LAPACK is enabled, ``SUNDomEigEstimator_Arnoldi`` (``kry_dim = 10``) using the
shared CPU tridiagonal ``ATimes`` operator and records
``check=<niters>:<lambda_r>``.

Repurposed Package Example Benchmarks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``benchmarks/common/BenchExampleTargets.cmake`` compiles 32 standalone
``bench_ex_*`` executables (26 non-MPI and 6 MPI) directly from ``examples/``
without requiring ``SUNDIALS_ENABLE_*_EXAMPLES=ON``. They cover all 6 native
packages (``ARKODE``, ``CVODE``, ``CVODES``, ``IDA``, ``IDAS``, ``KINSOL``) and
all 7 ``ARKODE`` steppers (``ARKStep``, ``ERKStep``, ``MRIStep``, ``LSRKStep``,
``SPRKStep``, ``SplittingStep``, ``ForcingStep``), along with time-dependent
mass matrices, ``SUNAdaptController``, and standalone ``ERKStep`` relaxation.
Twenty fixed-size C examples accept optional CLI sizing flags whose defaults
preserve the original problem dimensions.
