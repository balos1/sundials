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
 * Google Benchmark Tier 1 CPU SUNNonlinearSolver microbenchmark
 * covering Newton, Anderson-accelerated fixed-point, Auto hybrid
 * switching, and NewtonSens with N_Vector_SensWrapper.
 * -----------------------------------------------------------------*/

#include <nvector/nvector_serial.h>

#if defined(BENCH_HAS_SUNNONLINSOL_NEWTON)
#include <sunnonlinsol/sunnonlinsol_newton.h>
#endif
#if defined(BENCH_HAS_SUNNONLINSOL_FIXEDPOINT)
#include <sunnonlinsol/sunnonlinsol_fixedpoint.h>
#endif
#if defined(BENCH_HAS_SUNNONLINSOL_AUTO)
#include <sunnonlinsol/sunnonlinsol_auto.h>
#endif
#if defined(BENCH_HAS_SENSWRAPPER_HDR)
#include <sundials/sundials_nvector_senswrapper.h>
#endif

#include "bench_gbench.hpp"

namespace {

using sundials_bench::bench_set_token_check;
using sundials_bench::BenchContext;

enum class NlsKind
{
  Newton,
  FixedPoint,
  Auto,
  NewtonSensWrapper
};

struct NlsData
{
  sunindextype n    = 0;
  N_Vector b        = nullptr;
  N_Vector jac_diag = nullptr;
};

#if defined(BENCH_HAS_SUNNONLINSOL_NEWTON) || \
  defined(BENCH_HAS_SUNNONLINSOL_AUTO)
int bench_sys_newton(N_Vector y, N_Vector f, void* mem)
{
  auto* data     = static_cast<NlsData*>(mem);
  const auto* yd = static_cast<const sunscalartype*>(N_VGetArrayPointer(y));
  const auto* bd = static_cast<const sunscalartype*>(N_VGetArrayPointer(data->b));
  auto* fd = static_cast<sunscalartype*>(N_VGetArrayPointer(f));
  auto* jd = static_cast<sunscalartype*>(N_VGetArrayPointer(data->jac_diag));
  if (yd == nullptr || bd == nullptr || fd == nullptr || jd == nullptr)
  {
    return -1;
  }
  for (sunindextype i = 0; i < data->n; ++i)
  {
    fd[i] = yd[i] + SUN_RCONST(0.1) * yd[i] * yd[i] - bd[i];
    jd[i] = SUN_RCONST(1.0) + SUN_RCONST(0.2) * yd[i];
  }
  return 0;
}

int bench_lsetup(sunbooleantype /*jbad*/, sunbooleantype* jcur, void* /*mem*/)
{
  *jcur = SUNTRUE;
  return 0;
}

int bench_lsolve(N_Vector b, void* mem)
{
  auto* data = static_cast<NlsData*>(mem);
  const auto* jd =
    static_cast<const sunscalartype*>(N_VGetArrayPointer(data->jac_diag));
  auto* bd = static_cast<sunscalartype*>(N_VGetArrayPointer(b));
  if (jd == nullptr || bd == nullptr) { return -1; }
  for (sunindextype i = 0; i < data->n; ++i) { bd[i] /= jd[i]; }
  return 0;
}
#endif

#if defined(BENCH_HAS_SUNNONLINSOL_FIXEDPOINT) || \
  defined(BENCH_HAS_SUNNONLINSOL_AUTO)
int bench_sys_fixedpoint(N_Vector y, N_Vector g, void* mem)
{
  auto* data     = static_cast<NlsData*>(mem);
  const auto* yd = static_cast<const sunscalartype*>(N_VGetArrayPointer(y));
  const auto* bd = static_cast<const sunscalartype*>(N_VGetArrayPointer(data->b));
  auto* gd = static_cast<sunscalartype*>(N_VGetArrayPointer(g));
  if (yd == nullptr || bd == nullptr || gd == nullptr) { return -1; }
  for (sunindextype i = 0; i < data->n; ++i)
  {
    gd[i] = bd[i] - SUN_RCONST(0.1) * yd[i] * yd[i];
  }
  return 0;
}
#endif

#if defined(BENCH_HAS_SUNNONLINSOL_AUTO)
SUNErrCode bench_auto_conv_rate(sunrealtype* crate, void* /*mem*/)
{
  *crate = SUN_RCONST(0.25);
  return SUN_SUCCESS;
}
#endif

#if defined(BENCH_HAS_SUNNONLINSOL_NEWTON) && defined(BENCH_HAS_SENSWRAPPER_HDR)
int bench_sys_newton_sens(N_Vector y, N_Vector f, void* mem)
{
  auto* data      = static_cast<NlsData*>(mem);
  const int nvecs = NV_NVECS_SW(y);
  const auto* bd = static_cast<const sunscalartype*>(N_VGetArrayPointer(data->b));
  auto* jd_base = static_cast<sunscalartype*>(N_VGetArrayPointer(data->jac_diag));
  if (bd == nullptr || jd_base == nullptr) { return -1; }
  for (int s = 0; s < nvecs; ++s)
  {
    const auto* yd =
      static_cast<const sunscalartype*>(N_VGetArrayPointer(NV_VEC_SW(y, s)));
    auto* fd = static_cast<sunscalartype*>(N_VGetArrayPointer(NV_VEC_SW(f, s)));
    if (yd == nullptr || fd == nullptr) { return -1; }
    for (sunindextype i = 0; i < data->n; ++i)
    {
      const sunrealtype scale = SUN_RCONST(1.0) +
                                SUN_RCONST(0.05) * static_cast<sunrealtype>(s);
      fd[i] = yd[i] + SUN_RCONST(0.1) * yd[i] * yd[i] - scale * bd[i];
      if (s == 0) { jd_base[i] = SUN_RCONST(1.0) + SUN_RCONST(0.2) * yd[i]; }
    }
  }
  return 0;
}

int bench_lsolve_sens(N_Vector b, void* mem)
{
  auto* data      = static_cast<NlsData*>(mem);
  const int nvecs = NV_NVECS_SW(b);
  const auto* jd =
    static_cast<const sunscalartype*>(N_VGetArrayPointer(data->jac_diag));
  if (jd == nullptr) { return -1; }
  for (int s = 0; s < nvecs; ++s)
  {
    auto* bd = static_cast<sunscalartype*>(N_VGetArrayPointer(NV_VEC_SW(b, s)));
    if (bd == nullptr) { return -1; }
    for (sunindextype i = 0; i < data->n; ++i) { bd[i] /= jd[i]; }
  }
  return 0;
}
#endif

int bench_ctest(SUNNonlinearSolver /*nls*/, N_Vector /*y*/, N_Vector del,
                sunrealtype tol, N_Vector ewt, void* /*mem*/)
{ return (N_VWrmsNorm(del, ewt) < tol) ? SUN_SUCCESS : SUN_NLS_CONTINUE; }

template<NlsKind Kind>
void run_nls_bench(benchmark::State& state)
{
  const auto n = static_cast<sunindextype>(state.range(0));
  const int m  = (Kind == NlsKind::FixedPoint)
                   ? static_cast<int>(state.range(1))
                   : ((Kind == NlsKind::Auto) ? 3 : 0);
  (void)m;

  BenchContext ctx;
  N_Vector base_y = ctx.ok() ? N_VNew_Serial(n, ctx) : nullptr;
  N_Vector y0     = nullptr;
  N_Vector y      = nullptr;
  N_Vector w      = nullptr;
  NlsData data{n, ctx.ok() ? N_VNew_Serial(n, ctx) : nullptr,
               ctx.ok() ? N_VNew_Serial(n, ctx) : nullptr};
  SUNNonlinearSolver nls = nullptr;

  auto cleanup = [&]()
  {
    SUNNonlinSolFree(nls);
    N_VDestroy(data.jac_diag);
    N_VDestroy(data.b);
    N_VDestroy(w);
    N_VDestroy(y);
    N_VDestroy(y0);
    N_VDestroy(base_y);
  };

  if (base_y == nullptr || data.b == nullptr || data.jac_diag == nullptr ||
      N_VEnableFusedOps_Serial(base_y, SUNTRUE) != SUN_SUCCESS)
  {
    cleanup();
    state.SkipWithError("base vector allocation failed");
    return;
  }

  if (Kind == NlsKind::NewtonSensWrapper)
  {
#if defined(BENCH_HAS_SENSWRAPPER_HDR)
    y0 = N_VNew_SensWrapper(4, base_y);
#endif
  }
  else
  {
    y0 = N_VClone(base_y);
  }
  y = (y0 != nullptr) ? N_VClone(y0) : nullptr;
  w = (y0 != nullptr) ? N_VClone(y0) : nullptr;

  if (y0 == nullptr || y == nullptr || w == nullptr)
  {
    cleanup();
    state.SkipWithError("vector allocation failed");
    return;
  }

  N_VConst(SUN_RCONST(0.0), y0);
  N_VConst(SUN_RCONST(1.0), w);
  N_VConst(SUN_RCONST(1.0), data.jac_diag);
  auto* bd = static_cast<sunscalartype*>(N_VGetArrayPointer(data.b));
  for (sunindextype i = 0; i < n; ++i)
  {
    bd[i] = SUN_RCONST(0.5) +
            SUN_RCONST(0.25) *
              (static_cast<sunrealtype>(i % 7) / SUN_RCONST(6.0));
  }

  if (Kind == NlsKind::Newton)
  {
#if defined(BENCH_HAS_SUNNONLINSOL_NEWTON)
    nls = SUNNonlinSol_Newton(y, ctx);
    if (nls == nullptr ||
        SUNNonlinSolSetSysFn(nls, bench_sys_newton) != SUN_SUCCESS ||
        SUNNonlinSolSetLSetupFn(nls, bench_lsetup) != SUN_SUCCESS ||
        SUNNonlinSolSetLSolveFn(nls, bench_lsolve) != SUN_SUCCESS ||
        SUNNonlinSolSetConvTestFn(nls, bench_ctest, &data) != SUN_SUCCESS ||
        SUNNonlinSolSetMaxIters(nls, 50) != SUN_SUCCESS ||
        SUNNonlinSolInitialize(nls) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("Newton solver init failed");
      return;
    }
#endif
  }
  else if (Kind == NlsKind::FixedPoint)
  {
#if defined(BENCH_HAS_SUNNONLINSOL_FIXEDPOINT)
    nls = SUNNonlinSol_FixedPoint(y, m, ctx);
    if (nls == nullptr ||
        SUNNonlinSolSetSysFn(nls, bench_sys_fixedpoint) != SUN_SUCCESS ||
        SUNNonlinSolSetConvTestFn(nls, bench_ctest, &data) != SUN_SUCCESS ||
        SUNNonlinSolSetMaxIters(nls, 50) != SUN_SUCCESS ||
        SUNNonlinSolInitialize(nls) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("FixedPoint solver init failed");
      return;
    }
#endif
  }
  else if (Kind == NlsKind::Auto)
  {
#if defined(BENCH_HAS_SUNNONLINSOL_AUTO)
    nls = SUNNonlinSol_Auto(y, m, SUNNONLINSOL_AUTO_FIXEDPOINT, ctx);
    if (nls == nullptr ||
        SUNNonlinSolSetSysFns(nls, bench_sys_newton, bench_sys_fixedpoint) !=
          SUN_SUCCESS ||
        SUNNonlinSolSetLSetupFn(nls, bench_lsetup) != SUN_SUCCESS ||
        SUNNonlinSolSetLSolveFn(nls, bench_lsolve) != SUN_SUCCESS ||
        SUNNonlinSolSetConvTestFn(nls, bench_ctest, &data) != SUN_SUCCESS ||
        SUNNonlinSolSetGetConvRateFn(nls, bench_auto_conv_rate, &data) !=
          SUN_SUCCESS ||
        SUNNonlinSolSetMaxIters(nls, 50) != SUN_SUCCESS ||
        SUNNonlinSolInitialize(nls) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("Auto solver init failed");
      return;
    }
#endif
  }
  else
  {
#if defined(BENCH_HAS_SUNNONLINSOL_NEWTON) && defined(BENCH_HAS_SENSWRAPPER_HDR)
    nls = SUNNonlinSol_NewtonSens(4, base_y, ctx);
    if (nls == nullptr ||
        SUNNonlinSolSetSysFn(nls, bench_sys_newton_sens) != SUN_SUCCESS ||
        SUNNonlinSolSetLSetupFn(nls, bench_lsetup) != SUN_SUCCESS ||
        SUNNonlinSolSetLSolveFn(nls, bench_lsolve_sens) != SUN_SUCCESS ||
        SUNNonlinSolSetConvTestFn(nls, bench_ctest, &data) != SUN_SUCCESS ||
        SUNNonlinSolSetMaxIters(nls, 50) != SUN_SUCCESS ||
        SUNNonlinSolInitialize(nls) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("NewtonSens solver init failed");
      return;
    }
#endif
  }

  constexpr sunrealtype kTol = SUN_RCONST(1e-8);
  for (int warm = 0; warm < 3; ++warm)
  {
    N_VScale(SUN_RCONST(1.0), y0, y);
    if (SUNNonlinSolSolve(nls, y0, y, w, kTol, SUNTRUE, &data) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("nonlinear warmup solve failed");
      return;
    }
  }

  for (auto _ : state)
  {
    N_VScale(SUN_RCONST(1.0), y0, y);
    const double t0 = bench_wall_time();
    const int flag  = SUNNonlinSolSolve(nls, y0, y, w, kTol, SUNTRUE, &data);
    const double t1 = bench_wall_time();
    if (flag != SUN_SUCCESS || t0 < 0.0 || t1 < t0)
    {
      cleanup();
      state.SkipWithError("nonlinear solve failed");
      return;
    }
    state.SetIterationTime(t1 - t0);
  }

  long int niters = 0;
  if (SUNNonlinSolGetNumIters(nls, &niters) != SUN_SUCCESS || !ctx.last_ok())
  {
    cleanup();
    state.SkipWithError("failed reading nonlinear iteration count");
    return;
  }
  (void)bench_set_token_check(state, static_cast<int>(niters), N_VL1Norm(y));
  cleanup();
}

} // namespace

#if defined(BENCH_HAS_SUNNONLINSOL_NEWTON)
BENCHMARK_TEMPLATE(run_nls_bench, NlsKind::Newton)
  ->Name("BM_Newton")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
#endif

#if defined(BENCH_HAS_SUNNONLINSOL_FIXEDPOINT)
BENCHMARK_TEMPLATE(run_nls_bench, NlsKind::FixedPoint)
  ->Name("BM_FixedPoint")
  ->Args({64, 0})
  ->Args({64, 1})
  ->Args({64, 3})
  ->Args({4096, 3})
  ->UseManualTime();
#endif

#if defined(BENCH_HAS_SUNNONLINSOL_AUTO)
BENCHMARK_TEMPLATE(run_nls_bench, NlsKind::Auto)
  ->Name("BM_Auto")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
#endif

#if defined(BENCH_HAS_SUNNONLINSOL_NEWTON) && defined(BENCH_HAS_SENSWRAPPER_HDR)
BENCHMARK_TEMPLATE(run_nls_bench, NlsKind::NewtonSensWrapper)
  ->Name("BM_NewtonSensWrapper")
  ->Arg(64)
  ->Arg(4096)
  ->UseManualTime();
#endif

BENCH_MAIN()
