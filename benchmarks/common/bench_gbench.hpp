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
 * Shared Google Benchmark helpers (RAII SUNContext, checksum labels,
 * and MPI rank-0 reporting / max-rank manual timing).
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_BENCH_GBENCH_HPP
#define SUNDIALS_BENCH_GBENCH_HPP

#include <benchmark/benchmark.h>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "bench_common.h"

#if defined(BENCH_MPI)
#include <mpi.h>
#endif

namespace sundials_bench {

struct BenchContext
{
  SUNContext ctx = nullptr;

  explicit BenchContext(SUNComm comm = SUN_COMM_NULL)
  {
    if (SUNContext_Create(comm, &ctx) != SUN_SUCCESS) { ctx = nullptr; }
  }

  ~BenchContext()
  {
    if (ctx != nullptr) { SUNContext_Free(&ctx); }
  }

  BenchContext(const BenchContext&)            = delete;
  BenchContext& operator=(const BenchContext&) = delete;

  bool ok() const { return ctx != nullptr; }

  bool last_ok() const
  { return ctx != nullptr && SUNContext_GetLastError(ctx) == SUN_SUCCESS; }

  operator SUNContext() const { return ctx; }
};

inline bool bench_set_scalar_check(benchmark::State& state, sunscalartype val)
{
  const long double re = static_cast<long double>(SUN_REAL(val));
  const long double im = static_cast<long double>(SUN_IMAG(val));
  if (!bench_is_finite_ld(re) || !bench_is_finite_ld(im))
  {
    state.SkipWithError("non-finite checksum");
    return false;
  }
  char buf[128];
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  std::snprintf(buf, sizeof(buf), "check=%.21Lg%+.21Lgi", re, im);
#else
  std::snprintf(buf, sizeof(buf), "check=%.21Lg", re);
#endif
  state.SetLabel(buf);
  return true;
}

inline bool bench_set_token_check(benchmark::State& state, int code,
                                  sunrealtype l1)
{
  const double d = static_cast<double>(l1);
  if (!bench_is_finite_d(d))
  {
    state.SkipWithError("non-finite l1 norm");
    return false;
  }
  char buf[96];
  std::snprintf(buf, sizeof(buf), "check=%d:%.9g", code, d);
  state.SetLabel(buf);
  return true;
}

#if defined(BENCH_MPI)
class BenchNullReporter : public benchmark::BenchmarkReporter
{
public:
  bool ReportContext(const Context& /*context*/) override { return true; }

  void ReportRuns(const std::vector<Run>& /*report*/) override {}
};

inline double bench_mpi_max_seconds(MPI_Comm comm, double local_s)
{
  double slowest = local_s;
  MPI_Allreduce(&local_s, &slowest, 1, MPI_DOUBLE, MPI_MAX, comm);
  return slowest;
}
#endif

} // namespace sundials_bench

#if defined(BENCH_MPI)
#define BENCH_MAIN()                                         \
  int main(int argc, char** argv)                            \
  {                                                          \
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) { return 1; } \
    int rank = 0;                                            \
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);                    \
    benchmark::Initialize(&argc, argv);                      \
    if (benchmark::ReportUnrecognizedArguments(argc, argv))  \
    {                                                        \
      MPI_Finalize();                                        \
      return 1;                                              \
    }                                                        \
    if (rank == 0) { benchmark::RunSpecifiedBenchmarks(); }  \
    else                                                     \
    {                                                        \
      sundials_bench::BenchNullReporter null_reporter;       \
      benchmark::RunSpecifiedBenchmarks(&null_reporter);     \
    }                                                        \
    benchmark::Shutdown();                                   \
    return (MPI_Finalize() == MPI_SUCCESS) ? 0 : 1;          \
  }
#else
#define BENCH_MAIN() BENCHMARK_MAIN();
#endif

#endif /* SUNDIALS_BENCH_GBENCH_HPP */
