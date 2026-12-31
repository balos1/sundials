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
 * Google Benchmark Tier 1 SUNDomEigEstimator microbenchmark covering
 * Power Iteration and Arnoldi Iteration (when LAPACK is enabled).
 * -----------------------------------------------------------------*/

#include <nvector/nvector_serial.h>

#if defined(BENCH_HAS_SUNDOMEIGEST_POWER)
#include <sundomeigest/sundomeigest_power.h>
#endif
#if defined(BENCH_HAS_SUNDOMEIGEST_ARNOLDI)
#include <sundomeigest/sundomeigest_arnoldi.h>
#endif

#include "bench_gbench.hpp"
#include "bench_krylov_common.hpp"

namespace {

using sundials_bench::bench_cpu_atimes;
using sundials_bench::bench_set_token_check;
using sundials_bench::BenchContext;
using sundials_bench::BenchCpuAtimesData;

enum class DomEigKind
{
  Power,
  Arnoldi
};

template<DomEigKind Kind>
void run_domeigest_bench(benchmark::State& state)
{
  const auto n = static_cast<sunindextype>(state.range(0));
  BenchContext ctx;
  N_Vector q             = ctx.ok() ? N_VNew_Serial(n, ctx) : nullptr;
  SUNDomEigEstimator dee = nullptr;
  BenchCpuAtimesData atimes{n, SUN_RCONST(2.5)};

  auto cleanup = [&]()
  {
    if (dee != nullptr) { (void)SUNDomEigEstimator_Destroy(&dee); }
    N_VDestroy(q);
  };

  if (q == nullptr || N_VEnableFusedOps_Serial(q, SUNTRUE) != SUN_SUCCESS)
  {
    cleanup();
    state.SkipWithError("vector allocation failed");
    return;
  }
  auto* qd = static_cast<sunscalartype*>(N_VGetArrayPointer(q));
  for (sunindextype i = 0; i < n; ++i)
  {
    qd[i] = SUN_RCONST(1.0) + SUN_RCONST(0.05) * static_cast<sunrealtype>(i % 11);
  }

  const sunrealtype rel_tol = (sizeof(sunrealtype) == sizeof(float))
                                ? SUN_RCONST(1e-4)
                                : SUN_RCONST(1e-6);

  if (Kind == DomEigKind::Power)
  {
#if defined(BENCH_HAS_SUNDOMEIGEST_POWER)
    dee = SUNDomEigEstimator_Power(q, 200, rel_tol, ctx);
#endif
  }
  else
  {
#if defined(BENCH_HAS_SUNDOMEIGEST_ARNOLDI)
    dee = SUNDomEigEstimator_Arnoldi(q, 10, ctx);
#endif
  }

  if (dee == nullptr ||
      SUNDomEigEstimator_SetATimes(dee, &atimes, bench_cpu_atimes) != SUN_SUCCESS ||
      SUNDomEigEstimator_SetRelTol(dee, rel_tol) != SUN_SUCCESS ||
      SUNDomEigEstimator_SetInitialGuess(dee, q) != SUN_SUCCESS ||
      SUNDomEigEstimator_Initialize(dee) != SUN_SUCCESS)
  {
    cleanup();
    state.SkipWithError("SUNDomEigEstimator init failed");
    return;
  }

  sunrealtype lam_r = SUN_RCONST(0.0);
  sunrealtype lam_i = SUN_RCONST(0.0);
  for (int w = 0; w < 3; ++w)
  {
    if (SUNDomEigEstimator_SetInitialGuess(dee, q) != SUN_SUCCESS ||
        SUNDomEigEstimator_Estimate(dee, &lam_r, &lam_i) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("SUNDomEigEstimator warmup failed");
      return;
    }
  }

  for (auto _ : state)
  {
    if (SUNDomEigEstimator_SetInitialGuess(dee, q) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("SUNDomEigEstimator_SetInitialGuess failed");
      return;
    }
    const double t0     = bench_wall_time();
    const SUNErrCode rc = SUNDomEigEstimator_Estimate(dee, &lam_r, &lam_i);
    const double t1     = bench_wall_time();
    if (rc != SUN_SUCCESS || t0 < 0.0 || t1 < t0)
    {
      cleanup();
      state.SkipWithError("SUNDomEigEstimator_Estimate failed");
      return;
    }
    state.SetIterationTime(t1 - t0);
  }

  long int niters = 0;
  if (SUNDomEigEstimator_GetNumIters(dee, &niters) != SUN_SUCCESS ||
      !ctx.last_ok())
  {
    cleanup();
    state.SkipWithError("failed reading SUNDomEigEstimator iteration count");
    return;
  }
  (void)bench_set_token_check(state, static_cast<int>(niters), lam_r);
  cleanup();
}

} // namespace

#if defined(BENCH_HAS_SUNDOMEIGEST_POWER)
BENCHMARK_TEMPLATE(run_domeigest_bench, DomEigKind::Power)
  ->Name("BM_DomEig_Power")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
#endif

#if defined(BENCH_HAS_SUNDOMEIGEST_ARNOLDI)
BENCHMARK_TEMPLATE(run_domeigest_bench, DomEigKind::Arnoldi)
  ->Name("BM_DomEig_Arnoldi")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
#endif

BENCH_MAIN()
