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
 * Google Benchmark Tier 1 SUNMatrix microbenchmark covering dense,
 * band, CSR, and CSC formats.
 * -----------------------------------------------------------------*/

#include <nvector/nvector_serial.h>

#if defined(BENCH_HAS_SUNMATRIX_DENSE)
#include <sunmatrix/sunmatrix_dense.h>
#endif
#if defined(BENCH_HAS_SUNMATRIX_BAND)
#include <sunmatrix/sunmatrix_band.h>
#endif
#if defined(BENCH_HAS_SUNMATRIX_SPARSE)
#include <sunmatrix/sunmatrix_sparse.h>
#endif

#include "bench_gbench.hpp"

namespace {

using sundials_bench::bench_set_scalar_check;
using sundials_bench::BenchContext;

enum class MatFmt
{
  Dense,
  Band,
  CSR,
  CSC
};

enum class MatOp
{
  Matvec,
  HermitianTransposeVec,
  MatvecSetup,
  ScaleAdd,
  ScaleAddI,
  Copy,
  Zero
};

sunscalartype entry_value(sunindextype i, sunindextype j)
{
  if (i == j) { return SUN_RCONST(4.0); }
  const sunindextype diff = (i > j) ? (i - j) : (j - i);
  return SUN_RCONST(0.1) / static_cast<sunrealtype>(1 + diff);
}

SUNMatrix create_matrix(MatFmt fmt, sunindextype n, sunindextype bw,
                        SUNContext ctx)
{
  (void)n;
  (void)bw;
  (void)ctx;
  switch (fmt)
  {
  case MatFmt::Dense:
#if defined(BENCH_HAS_SUNMATRIX_DENSE)
  {
    SUNMatrix A = SUNDenseMatrix(n, n, ctx);
    if (A == nullptr) { return nullptr; }
    for (sunindextype j = 0; j < n; ++j)
    {
      auto* col = static_cast<sunscalartype*>(SUNDenseMatrix_Column(A, j));
      for (sunindextype i = 0; i < n; ++i) { col[i] = entry_value(i, j); }
    }
    return A;
  }
#else
    return nullptr;
#endif
  case MatFmt::Band:
#if defined(BENCH_HAS_SUNMATRIX_BAND)
  {
    SUNMatrix A = SUNBandMatrix(n, bw, bw, ctx);
    if (A == nullptr) { return nullptr; }
    for (sunindextype j = 0; j < n; ++j)
    {
      auto* col = static_cast<sunscalartype*>(SUNBandMatrix_Column(A, j));
      const sunindextype imin = (j > bw) ? (j - bw) : 0;
      const sunindextype imax = (j + bw < n) ? (j + bw) : (n - 1);
      for (sunindextype i = imin; i <= imax; ++i)
      {
        col[i - j] = entry_value(i, j);
      }
    }
    return A;
  }
#else
    return nullptr;
#endif
  case MatFmt::CSR:
  case MatFmt::CSC:
#if defined(BENCH_HAS_SUNMATRIX_SPARSE)
  {
    const int stype  = (fmt == MatFmt::CSR) ? SUN_CSR_MAT : SUN_CSC_MAT;
    sunindextype nnz = 0;
    for (sunindextype i = 0; i < n; ++i)
    {
      const sunindextype lo = (i > bw) ? (i - bw) : 0;
      const sunindextype hi = (i + bw < n) ? (i + bw) : (n - 1);
      nnz += (hi - lo + 1);
    }
    SUNMatrix A = SUNSparseMatrix(n, n, nnz, stype, ctx);
    if (A == nullptr) { return nullptr; }
    sunindextype* ptrs = SUNSparseMatrix_IndexPointers(A);
    sunindextype* vals = SUNSparseMatrix_IndexValues(A);
    auto* data         = static_cast<sunscalartype*>(SUNSparseMatrix_Data(A));
    sunindextype pos   = 0;
    for (sunindextype i = 0; i < n; ++i)
    {
      const sunindextype lo = (i > bw) ? (i - bw) : 0;
      const sunindextype hi = (i + bw < n) ? (i + bw) : (n - 1);
      ptrs[i]               = pos;
      for (sunindextype j = lo; j <= hi; ++j)
      {
        vals[pos] = j;
        data[pos] = (fmt == MatFmt::CSR) ? entry_value(i, j) : entry_value(j, i);
        ++pos;
      }
    }
    ptrs[n] = pos;
    return A;
  }
#else
    return nullptr;
#endif
  }
  return nullptr;
}

bool read_first_entry(MatFmt fmt, SUNMatrix A, sunscalartype* out)
{
  (void)A;
  (void)out;
  switch (fmt)
  {
  case MatFmt::Dense:
#if defined(BENCH_HAS_SUNMATRIX_DENSE)
    *out = static_cast<sunscalartype*>(SUNDenseMatrix_Data(A))[0];
    return true;
#else
    return false;
#endif
  case MatFmt::Band:
#if defined(BENCH_HAS_SUNMATRIX_BAND)
    *out = static_cast<sunscalartype*>(SUNBandMatrix_Column(A, 0))[0];
    return true;
#else
    return false;
#endif
  case MatFmt::CSR:
  case MatFmt::CSC:
#if defined(BENCH_HAS_SUNMATRIX_SPARSE)
    *out = static_cast<sunscalartype*>(SUNSparseMatrix_Data(A))[0];
    return true;
#else
    return false;
#endif
  }
  return false;
}

template<MatFmt Fmt, MatOp Op>
void run_matrix_bench(benchmark::State& state)
{
  const auto n = static_cast<sunindextype>(state.range(0));
  const sunindextype bw =
    (Fmt == MatFmt::Dense) ? 0 : static_cast<sunindextype>(state.range(1));
  if (Fmt != MatFmt::Dense && bw >= n)
  {
    state.SkipWithError("bandwidth must be < n");
    return;
  }

  BenchContext ctx;
  if (!ctx.ok())
  {
    state.SkipWithError("SUNContext_Create failed");
    return;
  }

  SUNMatrix A  = create_matrix(Fmt, n, bw, ctx);
  SUNMatrix B  = nullptr;
  N_Vector x   = N_VNew_Serial(n, ctx);
  N_Vector y   = N_VNew_Serial(n, ctx);
  auto cleanup = [&]()
  {
    N_VDestroy(y);
    N_VDestroy(x);
    SUNMatDestroy(B);
    SUNMatDestroy(A);
  };
  if (A == nullptr || x == nullptr || y == nullptr)
  {
    cleanup();
    state.SkipWithError("matrix/vector allocation failed");
    return;
  }
  if (Op == MatOp::ScaleAdd || Op == MatOp::Copy)
  {
    B = SUNMatClone(A);
    if (B == nullptr || SUNMatCopy(A, B) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("reference matrix clone failed");
      return;
    }
  }

  auto* xd = static_cast<sunscalartype*>(N_VGetArrayPointer(x));
  auto* yd = static_cast<sunscalartype*>(N_VGetArrayPointer(y));
  for (sunindextype i = 0; i < n; ++i)
  {
    xd[i] = SUN_RCONST(1.0) + SUN_RCONST(0.01) * static_cast<sunrealtype>(i % 17);
    yd[i] = SUN_RCONST(0.0);
  }

  const sunscalartype kHalf = SUN_RCONST(0.5);
  auto exec                 = [&]() -> SUNErrCode
  {
    switch (Op)
    {
    case MatOp::Matvec: return SUNMatMatvec(A, x, y);
    case MatOp::HermitianTransposeVec:
      return SUNMatHermitianTransposeVec(A, x, y);
    case MatOp::MatvecSetup: return SUNMatMatvecSetup(A);
    case MatOp::ScaleAdd: return SUNMatScaleAdd(kHalf, A, B);
    case MatOp::ScaleAddI: return SUNMatScaleAddI(kHalf, A);
    case MatOp::Copy: return SUNMatCopy(B, A);
    case MatOp::Zero: return SUNMatZero(A);
    }
    return SUN_ERR_GENERIC;
  };

  // Drive ScaleAdd / ScaleAddI to their IEEE-754 fixed point (0.5^60 < 1e-18)
  // so checksums stay independent of Google Benchmark's iteration count.
  const int warmups = (Op == MatOp::ScaleAdd || Op == MatOp::ScaleAddI) ? 60 : 3;
  for (int w = 0; w < warmups; ++w)
  {
    if (exec() != SUN_SUCCESS || !ctx.last_ok())
    {
      cleanup();
      state.SkipWithError("matrix warmup failed");
      return;
    }
  }

  for (auto _ : state)
  {
    if (exec() != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("matrix operation failed");
      return;
    }
    benchmark::ClobberMemory();
  }

  sunscalartype check = SUN_RCONST(0.0);
  if (Op == MatOp::Matvec || Op == MatOp::HermitianTransposeVec)
  {
    check = N_VL1Norm(y);
  }
  else if (Op == MatOp::MatvecSetup)
  {
    if (SUNMatMatvec(A, x, y) != SUN_SUCCESS)
    {
      cleanup();
      state.SkipWithError("post-setup SUNMatMatvec failed");
      return;
    }
    check = N_VL1Norm(y);
  }
  else if (!read_first_entry(Fmt, A, &check))
  {
    cleanup();
    state.SkipWithError("failed reading matrix check entry");
    return;
  }

  if (ctx.last_ok()) { (void)bench_set_scalar_check(state, check); }
  else
  {
    state.SkipWithError("SUNContext error after benchmark");
  }
  cleanup();
}

} // namespace

#if defined(BENCH_HAS_SUNMATRIX_DENSE)
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Dense, MatOp::Matvec)
  ->Name("BM_DenseMatvec")
  ->Arg(16)
  ->Arg(50)
  ->Arg(200);
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Dense, MatOp::HermitianTransposeVec)
  ->Name("BM_DenseHermitianTransposeVec")
  ->Arg(16)
  ->Arg(50)
  ->Arg(200);
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Dense, MatOp::MatvecSetup)
  ->Name("BM_DenseMatvecSetup")
  ->Arg(16)
  ->Arg(50);
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Dense, MatOp::ScaleAdd)
  ->Name("BM_DenseScaleAdd")
  ->Arg(16)
  ->Arg(50);
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Dense, MatOp::ScaleAddI)
  ->Name("BM_DenseScaleAddI")
  ->Arg(16)
  ->Arg(50);
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Dense, MatOp::Copy)
  ->Name("BM_DenseCopy")
  ->Arg(16)
  ->Arg(50);
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Dense, MatOp::Zero)
  ->Name("BM_DenseZero")
  ->Arg(16)
  ->Arg(50);
#endif

#if defined(BENCH_HAS_SUNMATRIX_BAND)
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Band, MatOp::Matvec)
  ->Name("BM_BandMatvec")
  ->Args({64, 5})
  ->Args({1000, 5});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Band, MatOp::HermitianTransposeVec)
  ->Name("BM_BandHermitianTransposeVec")
  ->Args({64, 5})
  ->Args({1000, 5});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Band, MatOp::MatvecSetup)
  ->Name("BM_BandMatvecSetup")
  ->Args({64, 5});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Band, MatOp::ScaleAdd)
  ->Name("BM_BandScaleAdd")
  ->Args({64, 5});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Band, MatOp::ScaleAddI)
  ->Name("BM_BandScaleAddI")
  ->Args({64, 5});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Band, MatOp::Copy)
  ->Name("BM_BandCopy")
  ->Args({64, 5});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::Band, MatOp::Zero)
  ->Name("BM_BandZero")
  ->Args({64, 5});
#endif

#if defined(BENCH_HAS_SUNMATRIX_SPARSE)
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSR, MatOp::Matvec)
  ->Name("BM_CSRMatvec")
  ->Args({64, 2})
  ->Args({10000, 2})
  ->Args({10000, 4})
  ->Args({100000, 4});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSR, MatOp::HermitianTransposeVec)
  ->Name("BM_CSRHermitianTransposeVec")
  ->Args({64, 2})
  ->Args({10000, 2});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSR, MatOp::MatvecSetup)
  ->Name("BM_CSRMatvecSetup")
  ->Args({64, 2});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSR, MatOp::ScaleAdd)
  ->Name("BM_CSRScaleAdd")
  ->Args({64, 2});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSR, MatOp::ScaleAddI)
  ->Name("BM_CSRScaleAddI")
  ->Args({64, 2});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSR, MatOp::Copy)
  ->Name("BM_CSRCopy")
  ->Args({64, 2});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSR, MatOp::Zero)
  ->Name("BM_CSRZero")
  ->Args({64, 2});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSC, MatOp::Matvec)
  ->Name("BM_CSCMatvec")
  ->Args({64, 2})
  ->Args({10000, 2})
  ->Args({10000, 4})
  ->Args({100000, 4});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSC, MatOp::HermitianTransposeVec)
  ->Name("BM_CSCHermitianTransposeVec")
  ->Args({64, 2})
  ->Args({10000, 2});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSC, MatOp::MatvecSetup)
  ->Name("BM_CSCMatvecSetup")
  ->Args({64, 2});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSC, MatOp::ScaleAdd)
  ->Name("BM_CSCScaleAdd")
  ->Args({64, 2});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSC, MatOp::ScaleAddI)
  ->Name("BM_CSCScaleAddI")
  ->Args({64, 2});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSC, MatOp::Copy)
  ->Name("BM_CSCCopy")
  ->Args({64, 2});
BENCHMARK_TEMPLATE(run_matrix_bench, MatFmt::CSC, MatOp::Zero)
  ->Name("BM_CSCZero")
  ->Args({64, 2});
#endif

BENCH_MAIN()
