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
 * Google Benchmark Tier 1 CPU SUNLinearSolver microbenchmark covering
 * direct (dense, band) and Krylov (spgmr, spgmr_cgs, spfgmr, spbcgs,
 * pcg, sptfqmr) solvers.
 * -----------------------------------------------------------------*/

#include <nvector/nvector_serial.h>

#if defined(BENCH_HAS_SUNMATRIX_DENSE)
#include <sunmatrix/sunmatrix_dense.h>
#endif
#if defined(BENCH_HAS_SUNMATRIX_BAND)
#include <sunmatrix/sunmatrix_band.h>
#endif
#if defined(BENCH_HAS_SUNLINSOL_DENSE)
#include <sunlinsol/sunlinsol_dense.h>
#endif
#if defined(BENCH_HAS_SUNLINSOL_BAND)
#include <sunlinsol/sunlinsol_band.h>
#endif

#include "bench_gbench.hpp"
#include "bench_krylov_common.hpp"

namespace {

using sundials_bench::bench_cpu_atimes;
using sundials_bench::bench_create_krylov_solver;
using sundials_bench::bench_default_krylov_tol;
using sundials_bench::bench_set_token_check;
using sundials_bench::BenchContext;
using sundials_bench::BenchCpuAtimesData;
using sundials_bench::BenchKrylovKind;

enum class DirectMode
{
  Setup,
  Solve,
  SetupSolve
};

int bench_jacobi_psolve(void* p_data, N_Vector r, N_Vector z,
                        sunrealtype /*tol*/, int /*lr*/)
{
  const auto* data = static_cast<const BenchCpuAtimesData*>(p_data);
  const auto* rd   = static_cast<const sunscalartype*>(N_VGetArrayPointer(r));
  auto* zd         = static_cast<sunscalartype*>(N_VGetArrayPointer(z));
  if (rd == nullptr || zd == nullptr) { return -1; }
  const sunrealtype inv_diag = SUN_RCONST(1.0) / data->diag;
  for (sunindextype i = 0; i < data->n; ++i) { zd[i] = rd[i] * inv_diag; }
  return 0;
}

int bench_ls_pset(void* /*p_data*/) { return 0; }

#if (defined(BENCH_HAS_SUNLINSOL_DENSE) && defined(BENCH_HAS_SUNMATRIX_DENSE)) || \
  (defined(BENCH_HAS_SUNLINSOL_BAND) && defined(BENCH_HAS_SUNMATRIX_BAND))
sunscalartype entry_value(sunindextype i, sunindextype j)
{
  if (i == j) { return SUN_RCONST(4.0); }
  const sunindextype diff = (i > j) ? (i - j) : (j - i);
  return SUN_RCONST(0.1) / static_cast<sunrealtype>(1 + diff);
}

template<bool IsDense, DirectMode Mode>
void run_direct_bench(benchmark::State& state)
{
  const auto n  = static_cast<sunindextype>(state.range(0));
  const auto bw = IsDense ? 0 : static_cast<sunindextype>(state.range(1));
  if (!IsDense && bw >= n)
  {
    state.SkipWithError("bandwidth must be < n");
    return;
  }

  BenchContext ctx;
  N_Vector x         = ctx.ok() ? N_VNew_Serial(n, ctx) : nullptr;
  N_Vector b         = ctx.ok() ? N_VNew_Serial(n, ctx) : nullptr;
  SUNMatrix A_orig   = nullptr;
  SUNMatrix A        = nullptr;
  SUNLinearSolver ls = nullptr;

  auto cleanup = [&]()
  {
    SUNLinSolFree(ls);
    SUNMatDestroy(A);
    SUNMatDestroy(A_orig);
    N_VDestroy(b);
    N_VDestroy(x);
  };

  if (x == nullptr || b == nullptr)
  {
    cleanup();
    state.SkipWithError("vector allocation failed");
    return;
  }
  auto* bd = static_cast<sunscalartype*>(N_VGetArrayPointer(b));
  for (sunindextype i = 0; i < n; ++i)
  {
    bd[i] = SUN_RCONST(1.0) + SUN_RCONST(0.01) * static_cast<sunrealtype>(i % 13);
  }
  N_VConst(SUN_RCONST(0.0), x);

  if (IsDense)
  {
#if defined(BENCH_HAS_SUNMATRIX_DENSE) && defined(BENCH_HAS_SUNLINSOL_DENSE)
    A_orig = SUNDenseMatrix(n, n, ctx);
    if (A_orig != nullptr)
    {
      for (sunindextype j = 0; j < n; ++j)
      {
        auto* col = static_cast<sunscalartype*>(SUNDenseMatrix_Column(A_orig, j));
        for (sunindextype i = 0; i < n; ++i) { col[i] = entry_value(i, j); }
      }
      A  = SUNMatClone(A_orig);
      ls = (A != nullptr) ? SUNLinSol_Dense(x, A, ctx) : nullptr;
    }
#endif
  }
  else
  {
#if defined(BENCH_HAS_SUNMATRIX_BAND) && defined(BENCH_HAS_SUNLINSOL_BAND)
    A_orig = SUNBandMatrix(n, bw, bw, ctx);
    if (A_orig != nullptr)
    {
      for (sunindextype j = 0; j < n; ++j)
      {
        auto* col = static_cast<sunscalartype*>(SUNBandMatrix_Column(A_orig, j));
        const sunindextype imin = (j > bw) ? (j - bw) : 0;
        const sunindextype imax = (j + bw < n) ? (j + bw) : (n - 1);
        for (sunindextype i = imin; i <= imax; ++i)
        {
          col[i - j] = entry_value(i, j);
        }
      }
      A  = SUNMatClone(A_orig);
      ls = (A != nullptr) ? SUNLinSol_Band(x, A, ctx) : nullptr;
    }
#endif
  }

  if (A_orig == nullptr || A == nullptr || ls == nullptr ||
      SUNMatCopy(A_orig, A) != SUN_SUCCESS ||
      SUNLinSolInitialize(ls) != SUN_SUCCESS)
  {
    cleanup();
    state.SkipWithError("linear solver initialization failed");
    return;
  }

  const sunrealtype tol = bench_default_krylov_tol();
  int flag              = SUN_SUCCESS;
  if (Mode == DirectMode::Solve)
  {
    flag = SUNLinSolSetup(ls, A);
    if (flag != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("initial SUNLinSolSetup failed");
      return;
    }
  }

  // Warmup
  for (int w = 0; w < 3; ++w)
  {
    if (Mode != DirectMode::Solve && SUNMatCopy(A_orig, A) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("SUNMatCopy failed");
      return;
    }
    if (Mode == DirectMode::Setup) { flag = SUNLinSolSetup(ls, A); }
    else if (Mode == DirectMode::Solve)
    {
      flag = SUNLinSolSolve(ls, A, x, b, tol);
    }
    else
    {
      flag = SUNLinSolSetup(ls, A);
      if (flag == SUN_SUCCESS) { flag = SUNLinSolSolve(ls, A, x, b, tol); }
    }
    if (flag != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("direct warmup failed");
      return;
    }
  }

  for (auto _ : state)
  {
    if (Mode == DirectMode::Solve)
    {
      flag = SUNLinSolSolve(ls, A, x, b, tol);
      if (flag != SUN_SUCCESS)
      {
        cleanup();
        state.SkipWithError("SUNLinSolSolve failed");
        return;
      }
      continue;
    }
    if (SUNMatCopy(A_orig, A) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("SUNMatCopy failed");
      return;
    }
    const double t0 = bench_wall_time();
    if (Mode == DirectMode::Setup) { flag = SUNLinSolSetup(ls, A); }
    else
    {
      flag = SUNLinSolSetup(ls, A);
      if (flag == SUN_SUCCESS) { flag = SUNLinSolSolve(ls, A, x, b, tol); }
    }
    const double t1 = bench_wall_time();
    if (flag != SUN_SUCCESS || t0 < 0.0 || t1 < t0)
    {
      cleanup();
      state.SkipWithError("direct timed call failed");
      return;
    }
    state.SetIterationTime(t1 - t0);
  }

  if (Mode == DirectMode::Setup) { flag = SUNLinSolSolve(ls, A, x, b, tol); }
  if (flag != SUN_SUCCESS || !ctx.last_ok())
  {
    cleanup();
    state.SkipWithError("direct checksum solve failed");
    return;
  }
  (void)bench_set_token_check(state, flag, N_VL1Norm(x));
  cleanup();
}
#endif

template<BenchKrylovKind Kind, bool UsePrec = false, bool UseRestart = false>
void run_krylov_bench(benchmark::State& state)
{
  const auto n = static_cast<sunindextype>(state.range(0));
  BenchContext ctx;
  N_Vector x             = ctx.ok() ? N_VNew_Serial(n, ctx) : nullptr;
  N_Vector b             = ctx.ok() ? N_VNew_Serial(n, ctx) : nullptr;
  const sunrealtype diag = SUN_RCONST(2.5);
  BenchCpuAtimesData atimes{n, diag};
  SUNLinearSolver ls = nullptr;

  auto cleanup = [&]()
  {
    SUNLinSolFree(ls);
    N_VDestroy(b);
    N_VDestroy(x);
  };

  if (x == nullptr || b == nullptr ||
      N_VEnableFusedOps_Serial(x, SUNTRUE) != SUN_SUCCESS ||
      N_VEnableFusedOps_Serial(b, SUNTRUE) != SUN_SUCCESS)
  {
    cleanup();
    state.SkipWithError("vector allocation failed");
    return;
  }
  auto* bd = static_cast<sunscalartype*>(N_VGetArrayPointer(b));
  for (sunindextype i = 0; i < n; ++i)
  {
    bd[i] = SUN_RCONST(1.0) + SUN_RCONST(0.01) * static_cast<sunrealtype>(i % 13);
  }

  const int maxl         = UseRestart ? 10 : 40;
  const int max_restarts = UseRestart ? 10 : 0;
  const int pretype      = UsePrec ? SUN_PREC_LEFT : SUN_PREC_NONE;
  ls = bench_create_krylov_solver(Kind, x, maxl, bench_cpu_atimes, &atimes, ctx,
                                  pretype, UsePrec ? bench_ls_pset : nullptr,
                                  UsePrec ? bench_jacobi_psolve : nullptr,
                                  UsePrec ? &atimes : nullptr, max_restarts);
  if (ls == nullptr)
  {
    cleanup();
    state.SkipWithError("Krylov solver creation failed");
    return;
  }

  const sunrealtype tol = bench_default_krylov_tol();
  int flag              = SUN_SUCCESS;
  for (int w = 0; w < 3; ++w)
  {
    N_VConst(SUN_RCONST(0.0), x);
    flag = SUNLinSolSolve(ls, nullptr, x, b, tol);
    if (flag != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("Krylov warmup failed");
      return;
    }
  }

  for (auto _ : state)
  {
    N_VConst(SUN_RCONST(0.0), x);
    const double t0 = bench_wall_time();
    flag            = SUNLinSolSolve(ls, nullptr, x, b, tol);
    const double t1 = bench_wall_time();
    if (flag != SUN_SUCCESS || t0 < 0.0 || t1 < t0)
    {
      cleanup();
      state.SkipWithError("Krylov solve failed");
      return;
    }
    state.SetIterationTime(t1 - t0);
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

#if defined(BENCH_HAS_SUNLINSOL_DENSE) && defined(BENCH_HAS_SUNMATRIX_DENSE)
BENCHMARK_TEMPLATE(run_direct_bench, true, DirectMode::Setup)
  ->Name("BM_DenseSetup")
  ->Arg(50)
  ->Arg(200)
  ->UseManualTime();
BENCHMARK_TEMPLATE(run_direct_bench, true, DirectMode::Solve)
  ->Name("BM_DenseSolve")
  ->Arg(50)
  ->Arg(200);
BENCHMARK_TEMPLATE(run_direct_bench, true, DirectMode::SetupSolve)
  ->Name("BM_DenseSetupSolve")
  ->Arg(16)
  ->Arg(50)
  ->Arg(200)
  ->UseManualTime();
#endif

#if defined(BENCH_HAS_SUNLINSOL_BAND) && defined(BENCH_HAS_SUNMATRIX_BAND)
BENCHMARK_TEMPLATE(run_direct_bench, false, DirectMode::Setup)
  ->Name("BM_BandSetup")
  ->Args({1000, 5})
  ->UseManualTime();
BENCHMARK_TEMPLATE(run_direct_bench, false, DirectMode::Solve)
  ->Name("BM_BandSolve")
  ->Args({1000, 5});
BENCHMARK_TEMPLATE(run_direct_bench, false, DirectMode::SetupSolve)
  ->Name("BM_BandSetupSolve")
  ->Args({64, 5})
  ->Args({1000, 5})
  ->UseManualTime();
#endif

#if defined(BENCH_HAS_SUNLINSOL_SPGMR)
BENCHMARK_TEMPLATE(run_krylov_bench, BenchKrylovKind::Spgmr)
  ->Name("BM_Krylov_Spgmr")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
BENCHMARK_TEMPLATE(run_krylov_bench, BenchKrylovKind::SpgmrCgs)
  ->Name("BM_Krylov_SpgmrCgs")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
BENCHMARK_TEMPLATE(run_krylov_bench, BenchKrylovKind::SpgmrCgs, true, false)
  ->Name("BM_Krylov_SpgmrCgs_Prec")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
BENCHMARK_TEMPLATE(run_krylov_bench, BenchKrylovKind::Spgmr, false, true)
  ->Name("BM_Krylov_Spgmr_Restart")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
#endif
#if defined(BENCH_HAS_SUNLINSOL_SPFGMR)
BENCHMARK_TEMPLATE(run_krylov_bench, BenchKrylovKind::Spfgmr)
  ->Name("BM_Krylov_Spfgmr")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
#endif
#if defined(BENCH_HAS_SUNLINSOL_SPBCGS)
BENCHMARK_TEMPLATE(run_krylov_bench, BenchKrylovKind::Spbcgs)
  ->Name("BM_Krylov_Spbcgs")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
BENCHMARK_TEMPLATE(run_krylov_bench, BenchKrylovKind::Spbcgs, true, false)
  ->Name("BM_Krylov_Spbcgs_Prec")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
#endif
#if defined(BENCH_HAS_SUNLINSOL_PCG)
BENCHMARK_TEMPLATE(run_krylov_bench, BenchKrylovKind::Pcg)
  ->Name("BM_Krylov_Pcg")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
BENCHMARK_TEMPLATE(run_krylov_bench, BenchKrylovKind::Pcg, true, false)
  ->Name("BM_Krylov_Pcg_Prec")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
#endif
#if defined(BENCH_HAS_SUNLINSOL_SPTFQMR)
BENCHMARK_TEMPLATE(run_krylov_bench, BenchKrylovKind::Sptfqmr)
  ->Name("BM_Krylov_Sptfqmr")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
#endif

BENCH_MAIN()
