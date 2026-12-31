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
 * Shared GPU Krylov SUNLinearSolver Google Benchmark suite for
 * CUDA, HIP, and SYCL.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_SUNLINSOL_KRYLOV_GPU_BENCH_HPP
#define SUNDIALS_SUNLINSOL_KRYLOV_GPU_BENCH_HPP

#include "bench_gbench.hpp"
#include "bench_gpu.hpp"
#include "bench_krylov_common.hpp"

namespace {

using sundials_bench::bench_create_krylov_solver;
using sundials_bench::bench_default_krylov_tol;
using sundials_bench::bench_gpu_create_vector;
using sundials_bench::bench_set_token_check;
using sundials_bench::bench_stream_t;
using sundials_bench::BenchContext;
using sundials_bench::BenchGpuPolicy;
using sundials_bench::BenchGpuStream;
using sundials_bench::BenchKrylovKind;

struct GpuAtimesData
{
  sunindextype n        = 0;
  bench_stream_t stream = nullptr;
};

#if !defined(BENCH_GPU_SYCL)
__global__ void bench_atimes_kernel(const sunscalartype* x, sunscalartype* y,
                                    sunindextype n)
{
  const sunindextype i = static_cast<sunindextype>(blockIdx.x) *
                           static_cast<sunindextype>(blockDim.x) +
                         static_cast<sunindextype>(threadIdx.x);
  if (i < n)
  {
    sunscalartype val = SUN_RCONST(2.5) * x[i];
    if (i > 0) { val -= x[i - 1]; }
    if (i + 1 < n) { val -= x[i + 1]; }
    y[i] = val;
  }
}
#endif

int bench_gpu_atimes(void* a_data, N_Vector v, N_Vector z)
{
  const auto* data = static_cast<const GpuAtimesData*>(a_data);
  const auto* x = static_cast<const sunscalartype*>(N_VGetDeviceArrayPointer(v));
  auto* y = static_cast<sunscalartype*>(N_VGetDeviceArrayPointer(z));
  if (x == nullptr || y == nullptr) { return -1; }
#if defined(BENCH_GPU_SYCL)
  if (data->stream == nullptr) { return -1; }
  const sunindextype n = data->n;
  try
  {
    data->stream->submit(
      [&](::sycl::handler& h)
      {
        h.parallel_for(::sycl::range<1>(static_cast<size_t>(n)),
                       [=](::sycl::id<1> idx)
                       {
                         const sunindextype i = static_cast<sunindextype>(idx[0]);
                         sunscalartype val = SUN_RCONST(2.5) * x[i];
                         if (i > 0) { val -= x[i - 1]; }
                         if (i + 1 < n) { val -= x[i + 1]; }
                         y[i] = val;
                       });
      });
    return 0;
  }
  catch (const ::sycl::exception& e)
  {
    std::fprintf(stderr, "SYCL atimes kernel failed: %s\n", e.what());
    return -1;
  }
#else
  constexpr unsigned int kBlock = 256u;
  const unsigned int grid       = static_cast<unsigned int>(
    (static_cast<uint64_t>(data->n) + kBlock - 1u) / kBlock);

#if defined(BENCH_GPU_CUDA)
  bench_atimes_kernel<<<grid, kBlock, 0, data->stream>>>(x, y, data->n);
#else
  hipLaunchKernelGGL(bench_atimes_kernel, dim3(grid), dim3(kBlock), 0,
                     data->stream, x, y, data->n);
#endif
  return BENCH_GPU_OK(BENCH_GET_LAST_ERROR()) ? 0 : -1;
#endif
}

template<BenchKrylovKind Kind, BenchGpuPolicy Policy>
void run_gpu_krylov(benchmark::State& state)
{
  const auto n = static_cast<sunindextype>(state.range(0));
  BenchContext ctx;
  BenchGpuStream gpu;
  N_Vector x = (ctx.ok() && gpu.valid)
                 ? bench_gpu_create_vector(n, Policy, SUNTRUE, gpu.stream, ctx)
                 : nullptr;
  N_Vector b = (x != nullptr) ? N_VClone(x) : nullptr;
  GpuAtimesData atimes{n, gpu.stream};
  SUNLinearSolver ls = nullptr;

  auto cleanup = [&]()
  {
    SUNLinSolFree(ls);
    N_VDestroy(b);
    N_VDestroy(x);
  };

  if (x == nullptr || b == nullptr)
  {
    cleanup();
    state.SkipWithError("GPU vector initialization failed");
    return;
  }
  N_VConst(SUN_RCONST(1.0), b);
  N_VConst(SUN_RCONST(0.0), x);

  ls = bench_create_krylov_solver(Kind, x, 40, bench_gpu_atimes, &atimes, ctx);
  if (ls == nullptr)
  {
    cleanup();
    state.SkipWithError("GPU Krylov solver creation failed");
    return;
  }

  const sunrealtype tol = bench_default_krylov_tol();
  for (int w = 0; w < 3; ++w)
  {
    N_VConst(SUN_RCONST(0.0), x);
    if (SUNLinSolSolve(ls, nullptr, x, b, tol) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("GPU Krylov warmup failed");
      return;
    }
  }
  if (!gpu.sync())
  {
    cleanup();
    state.SkipWithError("GPU sync failed");
    return;
  }

  for (auto _ : state)
  {
    double dt = 0.0;
    N_VConst(SUN_RCONST(0.0), x);
    if (!gpu.sync() || !gpu.record_start() ||
        SUNLinSolSolve(ls, nullptr, x, b, tol) != SUN_SUCCESS ||
        !gpu.elapsed_seconds(&dt))
    {
      cleanup();
      state.SkipWithError("GPU Krylov timed solve failed");
      return;
    }
    state.SetIterationTime(dt);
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

#if defined(BENCH_GPU_SYCL)
#define REGISTER_GPU_KRYLOV(KIND, NAME)                           \
  BENCHMARK_TEMPLATE(run_gpu_krylov, KIND, BenchGpuPolicy::Block) \
    ->Name("BM_GpuKrylov_" NAME "_Block")                         \
    ->Arg(1024)                                                   \
    ->Arg(100000)                                                 \
    ->UseManualTime()
#else
#define REGISTER_GPU_KRYLOV(KIND, NAME)                            \
  BENCHMARK_TEMPLATE(run_gpu_krylov, KIND, BenchGpuPolicy::Block)  \
    ->Name("BM_GpuKrylov_" NAME "_Block")                          \
    ->Arg(1024)                                                    \
    ->Arg(100000)                                                  \
    ->UseManualTime();                                             \
  BENCHMARK_TEMPLATE(run_gpu_krylov, KIND, BenchGpuPolicy::Atomic) \
    ->Name("BM_GpuKrylov_" NAME "_Atomic")                         \
    ->Arg(1024)                                                    \
    ->Arg(100000)                                                  \
    ->UseManualTime()
#endif

#if defined(BENCH_HAS_SUNLINSOL_SPGMR)
REGISTER_GPU_KRYLOV(BenchKrylovKind::Spgmr, "Spgmr");
REGISTER_GPU_KRYLOV(BenchKrylovKind::SpgmrCgs, "SpgmrCgs");
#endif
#if defined(BENCH_HAS_SUNLINSOL_SPFGMR)
REGISTER_GPU_KRYLOV(BenchKrylovKind::Spfgmr, "Spfgmr");
#endif
#if defined(BENCH_HAS_SUNLINSOL_SPBCGS)
REGISTER_GPU_KRYLOV(BenchKrylovKind::Spbcgs, "Spbcgs");
#endif
#if defined(BENCH_HAS_SUNLINSOL_PCG)
REGISTER_GPU_KRYLOV(BenchKrylovKind::Pcg, "Pcg");
#endif
#if defined(BENCH_HAS_SUNLINSOL_SPTFQMR)
REGISTER_GPU_KRYLOV(BenchKrylovKind::Sptfqmr, "Sptfqmr");
#endif

#if defined(BENCH_GPU_HIP) && defined(SUNDIALS_ENABLE_THRUST_REDUCTIONS)
#if defined(BENCH_HAS_SUNLINSOL_SPGMR)
BENCHMARK_TEMPLATE(run_gpu_krylov, BenchKrylovKind::SpgmrCgs,
                   BenchGpuPolicy::Thrust)
  ->Name("BM_GpuKrylov_SpgmrCgs_Thrust")
  ->Arg(1024)
  ->Arg(100000)
  ->UseManualTime();
#endif
#endif

BENCH_MAIN()

#endif /* SUNDIALS_SUNLINSOL_KRYLOV_GPU_BENCH_HPP */
