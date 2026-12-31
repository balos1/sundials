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
 * Shared Krylov SUNLinearSolver creation helper for CPU and GPU
 * Google Benchmark suites.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_BENCH_KRYLOV_COMMON_HPP
#define SUNDIALS_BENCH_KRYLOV_COMMON_HPP

#include <sundials/sundials_linearsolver.h>

#if defined(BENCH_HAS_SUNLINSOL_SPGMR)
#include <sunlinsol/sunlinsol_spgmr.h>
#endif

#if defined(BENCH_HAS_SUNLINSOL_SPFGMR)
#include <sunlinsol/sunlinsol_spfgmr.h>
#endif

#if defined(BENCH_HAS_SUNLINSOL_SPBCGS)
#include <sunlinsol/sunlinsol_spbcgs.h>
#endif

#if defined(BENCH_HAS_SUNLINSOL_PCG)
#include <sunlinsol/sunlinsol_pcg.h>
#endif

#if defined(BENCH_HAS_SUNLINSOL_SPTFQMR)
#include <sunlinsol/sunlinsol_sptfqmr.h>
#endif

namespace sundials_bench {

enum class BenchKrylovKind
{
  Spgmr,
  SpgmrCgs,
  Spfgmr,
  Spbcgs,
  Pcg,
  Sptfqmr
};

inline sunrealtype bench_default_krylov_tol()
{
#if defined(SUNDIALS_SINGLE_PRECISION)
  return SUN_RCONST(1e-5);
#else
  return SUN_RCONST(1e-8);
#endif
}

struct BenchCpuAtimesData
{
  sunindextype n   = 0;
  sunrealtype diag = SUN_RCONST(2.5);
};

inline int bench_cpu_atimes(void* a_data, N_Vector v, N_Vector z)
{
  const auto* data = static_cast<const BenchCpuAtimesData*>(a_data);
  const auto* vd   = static_cast<const sunscalartype*>(N_VGetArrayPointer(v));
  auto* zd         = static_cast<sunscalartype*>(N_VGetArrayPointer(z));
  if (vd == nullptr || zd == nullptr) { return -1; }
  for (sunindextype i = 0; i < data->n; ++i)
  {
    sunscalartype val = data->diag * vd[i];
    if (i > 0) { val -= vd[i - 1]; }
    if (i + 1 < data->n) { val -= vd[i + 1]; }
    zd[i] = val;
  }
  return 0;
}

inline SUNLinearSolver bench_create_krylov_solver(
  BenchKrylovKind kind, N_Vector x, int maxl, SUNATimesFn atimes_fn,
  void* atimes_data, SUNContext ctx, int pretype = SUN_PREC_NONE,
  SUNPSetupFn pset_fn = nullptr, SUNPSolveFn psolve_fn = nullptr,
  void* pdata = nullptr, int max_restarts = 0)
{
  SUNLinearSolver ls = nullptr;

  (void)x;
  (void)maxl;
  (void)ctx;
  (void)pretype;
  (void)max_restarts;

  switch (kind)
  {
  case BenchKrylovKind::Spgmr:
  case BenchKrylovKind::SpgmrCgs:
#if defined(BENCH_HAS_SUNLINSOL_SPGMR)
    ls = SUNLinSol_SPGMR(x, pretype, maxl, ctx);
    if (ls != nullptr &&
        (SUNLinSol_SPGMRSetGSType(ls, (kind == BenchKrylovKind::SpgmrCgs)
                                        ? SUN_CLASSICAL_GS
                                        : SUN_MODIFIED_GS) != SUN_SUCCESS ||
         (max_restarts > 0 &&
          SUNLinSol_SPGMRSetMaxRestarts(ls, max_restarts) != SUN_SUCCESS)))
    {
      SUNLinSolFree(ls);
      return nullptr;
    }
    break;
#else
    return nullptr;
#endif
  case BenchKrylovKind::Spfgmr:
#if defined(BENCH_HAS_SUNLINSOL_SPFGMR)
    ls = SUNLinSol_SPFGMR(x, pretype, maxl, ctx);
    if (ls != nullptr &&
        (SUNLinSol_SPFGMRSetGSType(ls, SUN_MODIFIED_GS) != SUN_SUCCESS ||
         (max_restarts > 0 &&
          SUNLinSol_SPFGMRSetMaxRestarts(ls, max_restarts) != SUN_SUCCESS)))
    {
      SUNLinSolFree(ls);
      return nullptr;
    }
    break;
#else
    return nullptr;
#endif
  case BenchKrylovKind::Spbcgs:
#if defined(BENCH_HAS_SUNLINSOL_SPBCGS)
    ls = SUNLinSol_SPBCGS(x, pretype, maxl, ctx);
    break;
#else
    return nullptr;
#endif
  case BenchKrylovKind::Pcg:
#if defined(BENCH_HAS_SUNLINSOL_PCG)
    ls = SUNLinSol_PCG(x, pretype, maxl, ctx);
    break;
#else
    return nullptr;
#endif
  case BenchKrylovKind::Sptfqmr:
#if defined(BENCH_HAS_SUNLINSOL_SPTFQMR)
    ls = SUNLinSol_SPTFQMR(x, pretype, maxl, ctx);
    break;
#else
    return nullptr;
#endif
  }

  if (ls == nullptr) { return nullptr; }
  if (SUNLinSolSetATimes(ls, atimes_data, atimes_fn) != SUN_SUCCESS ||
      ((pretype != SUN_PREC_NONE) &&
       SUNLinSolSetPreconditioner(ls, pdata, pset_fn, psolve_fn) != SUN_SUCCESS) ||
      SUNLinSolInitialize(ls) != SUN_SUCCESS)
  {
    SUNLinSolFree(ls);
    return nullptr;
  }
  return ls;
}

} // namespace sundials_bench

#endif /* SUNDIALS_BENCH_KRYLOV_COMMON_HPP */
