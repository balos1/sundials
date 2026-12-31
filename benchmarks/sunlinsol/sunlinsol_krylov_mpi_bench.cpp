/* -----------------------------------------------------------------
 * SUNDIALS Copyright Start
 * Copyright (c) 2025-2026, Lawrence Livermore National Security,
 * University of Maryland Baltimore County, and the SUNDIALS contributors.
 * All rights reserved.
 *
 * See the top-level LICENSE and NOTICE files for details.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * SUNDIALS Copyright End
 * -----------------------------------------------------------------
 * MPI-distributed Krylov SUNLinearSolver Google Benchmark suite
 * using NVECTOR_PARALLEL and a 1D halo-exchange tridiagonal ATimes.
 * -----------------------------------------------------------------*/

#define BENCH_MPI 1

#include <nvector/nvector_parallel.h>

#include "bench_gbench.hpp"
#include "bench_krylov_common.hpp"

namespace {

using sundials_bench::bench_create_krylov_solver;
using sundials_bench::bench_default_krylov_tol;
using sundials_bench::bench_mpi_max_seconds;
using sundials_bench::bench_set_token_check;
using sundials_bench::BenchContext;
using sundials_bench::BenchKrylovKind;

struct MpiAtimesData
{
  MPI_Comm comm        = MPI_COMM_WORLD;
  int rank             = 0;
  int ranks            = 1;
  sunindextype n_local = 0;
};

int bench_mpi_atimes(void* a_data, N_Vector v, N_Vector z)
{
  const auto* data     = static_cast<const MpiAtimesData*>(a_data);
  const auto* vd       = static_cast<const sunrealtype*>(N_VGetArrayPointer(v));
  auto* zd             = static_cast<sunrealtype*>(N_VGetArrayPointer(z));
  const sunindextype n = data->n_local;
  if (vd == nullptr || zd == nullptr || n <= 0) { return -1; }

  sunrealtype left_halo  = SUN_RCONST(0.0);
  sunrealtype right_halo = SUN_RCONST(0.0);
  const int left_peer    = (data->rank > 0) ? (data->rank - 1) : MPI_PROC_NULL;
  const int right_peer   = (data->rank + 1 < data->ranks) ? (data->rank + 1)
                                                          : MPI_PROC_NULL;
  const MPI_Datatype mpi_real =
    (sizeof(sunrealtype) == sizeof(float))
      ? MPI_FLOAT
      : ((sizeof(sunrealtype) == sizeof(double)) ? MPI_DOUBLE : MPI_LONG_DOUBLE);

  if (MPI_Sendrecv(&vd[0], 1, mpi_real, left_peer, 0, &right_halo, 1, mpi_real,
                   right_peer, 0, data->comm, MPI_STATUS_IGNORE) != MPI_SUCCESS)
  {
    return -1;
  }
  if (MPI_Sendrecv(&vd[n - 1], 1, mpi_real, right_peer, 1, &left_halo, 1, mpi_real,
                   left_peer, 1, data->comm, MPI_STATUS_IGNORE) != MPI_SUCCESS)
  {
    return -1;
  }

  for (sunindextype i = 0; i < n; ++i)
  {
    const sunrealtype lv = (i > 0) ? vd[i - 1] : left_halo;
    const sunrealtype rv = (i + 1 < n) ? vd[i + 1] : right_halo;
    zd[i]                = SUN_RCONST(2.5) * vd[i] - lv - rv;
  }
  return 0;
}

template<BenchKrylovKind Kind>
void run_mpi_krylov(benchmark::State& state)
{
  const auto n_local = static_cast<sunindextype>(state.range(0));
  int rank           = 0;
  int ranks          = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);

  const sunindextype n_global = n_local * static_cast<sunindextype>(ranks);
  BenchContext ctx(MPI_COMM_WORLD);
  N_Vector x = ctx.ok() ? N_VNew_Parallel(MPI_COMM_WORLD, n_local, n_global, ctx)
                        : nullptr;
  N_Vector b = (x != nullptr) ? N_VClone(x) : nullptr;
  MpiAtimesData atimes{MPI_COMM_WORLD, rank, ranks, n_local};
  SUNLinearSolver ls = nullptr;

  auto cleanup = [&]()
  {
    SUNLinSolFree(ls);
    N_VDestroy(b);
    N_VDestroy(x);
  };

  if (x == nullptr || b == nullptr ||
      N_VEnableFusedOps_Parallel(x, SUNTRUE) != SUN_SUCCESS ||
      N_VEnableFusedOps_Parallel(b, SUNTRUE) != SUN_SUCCESS)
  {
    cleanup();
    state.SkipWithError("MPI vector allocation failed");
    return;
  }
  auto* bd                  = static_cast<sunrealtype*>(N_VGetArrayPointer(b));
  const sunindextype offset = static_cast<sunindextype>(rank) * n_local;
  for (sunindextype i = 0; i < n_local; ++i)
  {
    bd[i] = SUN_RCONST(1.0) +
            SUN_RCONST(0.01) * static_cast<sunrealtype>((offset + i) % 13);
  }

  ls = bench_create_krylov_solver(Kind, x, 40, bench_mpi_atimes, &atimes, ctx);
  if (ls == nullptr)
  {
    cleanup();
    state.SkipWithError("MPI Krylov solver creation failed");
    return;
  }

  const sunrealtype tol = bench_default_krylov_tol();
  for (int w = 0; w < 3; ++w)
  {
    N_VConst(SUN_RCONST(0.0), x);
    if (SUNLinSolSolve(ls, nullptr, x, b, tol) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("MPI Krylov warmup failed");
      return;
    }
  }

  for (auto _ : state)
  {
    N_VConst(SUN_RCONST(0.0), x);
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = bench_wall_time();
    const int flag  = SUNLinSolSolve(ls, nullptr, x, b, tol);
    const double t1 = bench_wall_time();
    if (flag != SUN_SUCCESS || t0 < 0.0 || t1 < t0)
    {
      cleanup();
      state.SkipWithError("MPI Krylov solve failed");
      return;
    }
    state.SetIterationTime(bench_mpi_max_seconds(MPI_COMM_WORLD, t1 - t0));
  }

  if (!ctx.last_ok())
  {
    cleanup();
    state.SkipWithError("SUNContext error after benchmark");
    return;
  }
  (void)bench_set_token_check(state, SUNLinSolNumIters(ls), N_VL1Norm(x));
  cleanup();
}

} // namespace

#if defined(BENCH_HAS_SUNLINSOL_SPGMR)
BENCHMARK_TEMPLATE(run_mpi_krylov, BenchKrylovKind::Spgmr)
  ->Name("BM_MpiKrylov_Spgmr")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime()
  ->Iterations(30);
BENCHMARK_TEMPLATE(run_mpi_krylov, BenchKrylovKind::SpgmrCgs)
  ->Name("BM_MpiKrylov_SpgmrCgs")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime()
  ->Iterations(30);
#endif
#if defined(BENCH_HAS_SUNLINSOL_SPFGMR)
BENCHMARK_TEMPLATE(run_mpi_krylov, BenchKrylovKind::Spfgmr)
  ->Name("BM_MpiKrylov_Spfgmr")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime()
  ->Iterations(30);
#endif
#if defined(BENCH_HAS_SUNLINSOL_SPBCGS)
BENCHMARK_TEMPLATE(run_mpi_krylov, BenchKrylovKind::Spbcgs)
  ->Name("BM_MpiKrylov_Spbcgs")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime()
  ->Iterations(30);
#endif
#if defined(BENCH_HAS_SUNLINSOL_PCG)
BENCHMARK_TEMPLATE(run_mpi_krylov, BenchKrylovKind::Pcg)
  ->Name("BM_MpiKrylov_Pcg")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime()
  ->Iterations(30);
#endif
#if defined(BENCH_HAS_SUNLINSOL_SPTFQMR)
BENCHMARK_TEMPLATE(run_mpi_krylov, BenchKrylovKind::Sptfqmr)
  ->Name("BM_MpiKrylov_Sptfqmr")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime()
  ->Iterations(30);
#endif

BENCH_MAIN()
