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
 * Multi-precision unit tests for SUNLINSOL_DENSE:
 *   - Uniform and mixed-precision LU factorization + triangular solve
 *     across all compiled SUNMATRIX_DENSE / NVECTOR_SERIAL formats
 *   - Real matrix + complex RHS/solution solves
 *   - In-place solves (x == b) and N == 1 edge case
 *   - Singular matrix SUNLS_LUFACT_FAIL in non-working precision
 *   - Complex-to-real and uncompiled-format rejections without
 *     modifying destination vectors
 * -----------------------------------------------------------------*/

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include <nvector/nvector_serial.h>
#include <sundials/sundials_config.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_precision.hpp>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>

#include "sundials_precision_impl.h"

namespace sp = sundials::precision;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond))                                                             \
    {                                                                        \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__,  \
                   #cond);                                                   \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  }                                                                          \
  while (0)

namespace {

bool isComplex(SUNPrecision p)
{
  return p == SUN_PRECISION_COMPLEX_SINGLE ||
         p == SUN_PRECISION_COMPLEX_DOUBLE ||
         p == SUN_PRECISION_COMPLEX_EXTENDED ||
         p == SUN_PRECISION_COMPLEX_HALF;
}

bool isSingleWidth(SUNPrecision p)
{
  return p == SUN_PRECISION_SINGLE || p == SUN_PRECISION_COMPLEX_SINGLE;
}

void writeElem(void* buf, SUNPrecision prec, sunindextype idx,
               std::complex<double> val)
{
  switch (prec)
  {
  case SUN_PRECISION_SINGLE:
    static_cast<float*>(buf)[idx] = static_cast<float>(val.real());
    break;
  case SUN_PRECISION_DOUBLE:
    static_cast<double*>(buf)[idx] = val.real();
    break;
  case SUN_PRECISION_EXTENDED:
    static_cast<long double*>(buf)[idx] = static_cast<long double>(val.real());
    break;
  case SUN_PRECISION_COMPLEX_SINGLE:
    static_cast<std::complex<float>*>(buf)[idx] =
      std::complex<float>(static_cast<float>(val.real()),
                          static_cast<float>(val.imag()));
    break;
  case SUN_PRECISION_COMPLEX_DOUBLE:
    static_cast<std::complex<double>*>(buf)[idx] = val;
    break;
  case SUN_PRECISION_COMPLEX_EXTENDED:
    static_cast<std::complex<long double>*>(buf)[idx] =
      std::complex<long double>(static_cast<long double>(val.real()),
                                static_cast<long double>(val.imag()));
    break;
  default: CHECK(false);
  }
}

std::complex<double> readElem(const void* buf, SUNPrecision prec,
                              sunindextype idx)
{
  switch (prec)
  {
  case SUN_PRECISION_SINGLE:
    return {static_cast<const float*>(buf)[idx], 0.0};
  case SUN_PRECISION_DOUBLE:
    return {static_cast<const double*>(buf)[idx], 0.0};
  case SUN_PRECISION_EXTENDED:
    return {static_cast<double>(static_cast<const long double*>(buf)[idx]),
            0.0};
  case SUN_PRECISION_COMPLEX_SINGLE:
  {
    const auto v = static_cast<const std::complex<float>*>(buf)[idx];
    return {v.real(), v.imag()};
  }
  case SUN_PRECISION_COMPLEX_DOUBLE:
    return static_cast<const std::complex<double>*>(buf)[idx];
  case SUN_PRECISION_COMPLEX_EXTENDED:
  {
    const auto v = static_cast<const std::complex<long double>*>(buf)[idx];
    return {static_cast<double>(v.real()), static_cast<double>(v.imag())};
  }
  default: CHECK(false); return {0.0, 0.0};
  }
}

std::vector<SUNPrecision> compiledDenseFormats()
{
  std::vector<SUNPrecision> fmts = {SUN_PRECISION_WORKING};
  auto add                       = [&](SUNPrecision p)
  {
    for (auto existing : fmts)
    {
      if (existing == p) { return; }
    }
    fmts.push_back(p);
  };
#ifdef SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_SINGLE
  add(SUN_PRECISION_SINGLE);
#endif
#ifdef SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_DOUBLE
  add(SUN_PRECISION_DOUBLE);
#endif
#ifdef SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_COMPLEX_SINGLE
  add(SUN_PRECISION_COMPLEX_SINGLE);
#endif
#ifdef SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_COMPLEX_DOUBLE
  add(SUN_PRECISION_COMPLEX_DOUBLE);
#endif
  return fmts;
}

std::vector<SUNPrecision> compiledVectorFormats()
{
  std::vector<SUNPrecision> fmts = {SUN_PRECISION_WORKING};
  auto add                       = [&](SUNPrecision p)
  {
    for (auto existing : fmts)
    {
      if (existing == p) { return; }
    }
    fmts.push_back(p);
  };
#ifdef SUNDIALS_NVECTOR_SERIAL_HAVE_PRECISION_SINGLE
  add(SUN_PRECISION_SINGLE);
#endif
#ifdef SUNDIALS_NVECTOR_SERIAL_HAVE_PRECISION_DOUBLE
  add(SUN_PRECISION_DOUBLE);
#endif
#ifdef SUNDIALS_NVECTOR_SERIAL_HAVE_PRECISION_COMPLEX_SINGLE
  add(SUN_PRECISION_COMPLEX_SINGLE);
#endif
#ifdef SUNDIALS_NVECTOR_SERIAL_HAVE_PRECISION_COMPLEX_DOUBLE
  add(SUN_PRECISION_COMPLEX_DOUBLE);
#endif
  return fmts;
}

void testSolveCombo(SUNContext ctx, SUNPrecision pA, SUNPrecision px,
                    SUNPrecision pb, sunindextype N, bool in_place)
{
  /* Build a matrix that requires non-trivial partial pivoting (zeros/small
     entries on the leading diagonal, dominant off-diagonals). */
  std::vector<std::complex<double>> A_ref(static_cast<size_t>(N * N));
  std::vector<std::complex<double>> x_true(static_cast<size_t>(N));
  std::vector<std::complex<double>> b_ref(static_cast<size_t>(N), {0.0, 0.0});

  const bool a_c = isComplex(pA);
  const bool b_c = isComplex(pb);
  const bool x_c = isComplex(px);
  const bool expect_ok = x_c || (!a_c && !b_c);

  for (sunindextype j = 0; j < N; ++j)
  {
    x_true[static_cast<size_t>(j)] = {
      1.0 + 0.25 * static_cast<double>(j),
      (x_c && b_c) ? (-0.5 + 0.1 * static_cast<double>(j)) : 0.0};
    for (sunindextype i = 0; i < N; ++i)
    {
      double re = 0.0;
      double im = 0.0;
      if (N == 1)
      {
        re = 3.5;
        im = a_c ? -1.25 : 0.0;
      }
      else
      {
        /* Shifted cyclic dominant entries force row swaps at every step */
        const sunindextype pivot_row = (j + 1) % N;
        re = (i == pivot_row)
               ? (4.0 + 0.5 * static_cast<double>(j))
               : (0.25 * static_cast<double>((i + j) % 3) - 0.1);
        im = a_c ? ((i == pivot_row) ? 0.75 : -0.15 * static_cast<double>(i - j))
                 : 0.0;
      }
      A_ref[static_cast<size_t>(j * N + i)] = {re, im};
    }
  }

  const bool real_b_complex_A = a_c && !b_c;
  if (real_b_complex_A)
  {
    for (sunindextype i = 0; i < N; ++i)
    {
      b_ref[static_cast<size_t>(i)] = {1.0 + 0.3 * static_cast<double>(i), 0.0};
    }
  }
  else
  {
    for (sunindextype j = 0; j < N; ++j)
    {
      for (sunindextype i = 0; i < N; ++i)
      {
        b_ref[static_cast<size_t>(i)] +=
          A_ref[static_cast<size_t>(j * N + i)] *
          x_true[static_cast<size_t>(j)];
      }
    }
  }

  SUNMatrix A = SUNDenseMatrixWithPrecision(N, N, pA, ctx);
  N_Vector x  = N_VNewWithPrecision_Serial(N, px, ctx);
  N_Vector b  = in_place ? x : N_VNewWithPrecision_Serial(N, pb, ctx);
  CHECK(A && x && b);

  void* a_raw = SUNMatGetDataRaw(A);
  void* x_raw = N_VGetArrayPointerRaw(x);
  void* b_raw = N_VGetArrayPointerRaw(b);
  CHECK(a_raw && x_raw && b_raw);

  for (sunindextype idx = 0; idx < N * N; ++idx)
  {
    writeElem(a_raw, pA, idx, A_ref[static_cast<size_t>(idx)]);
  }
  for (sunindextype i = 0; i < N; ++i)
  {
    if (in_place)
    {
      writeElem(x_raw, px, i, b_ref[static_cast<size_t>(i)]);
    }
    else
    {
      writeElem(x_raw, px, i, {42.0, x_c ? -7.0 : 0.0});
      writeElem(b_raw, pb, i, b_ref[static_cast<size_t>(i)]);
    }
  }

  /* Create solver using x as template (must fail if A is complex & x is real) */
  SUNLinearSolver LS = SUNLinSol_Dense(x, A, ctx);
  if (a_c && !x_c)
  {
    CHECK(LS == NULL);
    CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
    if (!in_place) { N_VDestroy(b); }
    N_VDestroy(x);
    SUNMatDestroy(A);
    return;
  }
  CHECK(LS != NULL);
  CHECK(SUNLinSolInitialize(LS) == SUN_SUCCESS);
  CHECK(SUNLinSolSetup(LS, A) == SUN_SUCCESS);

  const int solve_err = SUNLinSolSolve(LS, A, x, b, SUN_RCONST(0.0));
  if (!expect_ok)
  {
    CHECK(solve_err == SUN_ERR_ARG_INCOMPATIBLE);
    CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
    /* Destination x must remain untouched on rejection */
    for (sunindextype i = 0; i < N; ++i)
    {
      const auto got = readElem(x_raw, px, i);
      CHECK(std::abs(got.real() - 42.0) == 0.0);
    }
  }
  else
  {
    CHECK(solve_err == SUN_SUCCESS);
    const double tol =
      (isSingleWidth(pA) || isSingleWidth(px) || isSingleWidth(pb)) ? 5e-5
                                                                    : 1e-11;
    std::vector<std::complex<double>> x_got(static_cast<size_t>(N));
    for (sunindextype i = 0; i < N; ++i)
    {
      x_got[static_cast<size_t>(i)] = readElem(x_raw, px, i);
      if (!real_b_complex_A)
      {
        const auto want = x_true[static_cast<size_t>(i)];
        CHECK(std::abs(x_got[static_cast<size_t>(i)] - want) <=
              tol * (1.0 + std::abs(want)));
      }
    }
    /* Always verify residual ||A_ref * x_got - b_ref|| */
    for (sunindextype i = 0; i < N; ++i)
    {
      std::complex<double> ax{0.0, 0.0};
      for (sunindextype j = 0; j < N; ++j)
      {
        ax += A_ref[static_cast<size_t>(j * N + i)] *
              x_got[static_cast<size_t>(j)];
      }
      const auto bi = b_ref[static_cast<size_t>(i)];
      CHECK(std::abs(ax - bi) <= tol * (1.0 + std::abs(bi) + std::abs(ax)));
    }
  }

  CHECK(SUNLinSolFree(LS) == SUN_SUCCESS);
  if (!in_place) { N_VDestroy(b); }
  N_VDestroy(x);
  SUNMatDestroy(A);
}

void testSingularMatrix(SUNContext ctx, SUNPrecision pA)
{
  const sunindextype N = 3;
  SUNMatrix A          = SUNDenseMatrixWithPrecision(N, N, pA, ctx);
  N_Vector y           = N_VNewWithPrecision_Serial(N, pA, ctx);
  CHECK(A && y);

  /* Column 2 == 2 * Column 0 with exact powers of two -> exact zero pivot */
  void* a_raw = SUNMatGetDataRaw(A);
  const double c0[3] = {1.0, 2.0, 4.0};
  const double c1[3] = {3.0, 5.0, 7.0};
  for (sunindextype i = 0; i < N; ++i)
  {
    writeElem(a_raw, pA, 0 * N + i, {c0[i], 0.0});
    writeElem(a_raw, pA, 1 * N + i, {c1[i], 0.0});
    writeElem(a_raw, pA, 2 * N + i, {2.0 * c0[i], 0.0});
  }

  SUNLinearSolver LS = SUNLinSol_Dense(y, A, ctx);
  CHECK(LS != NULL);
  CHECK(SUNLinSolSetup(LS, A) == SUNLS_LUFACT_FAIL);
  CHECK(SUNLinSolLastFlag(LS) > 0);

  /* Solve must be rejected after a failed/singular Setup (H1). */
  CHECK(SUNLinSolSolve(LS, A, y, y, SUN_RCONST(0.0)) == SUN_ERR_OP_FAIL);
  (void)SUNContext_GetLastError(ctx);

  CHECK(SUNLinSolFree(LS) == SUN_SUCCESS);
  N_VDestroy(y);
  SUNMatDestroy(A);
}

SUNMatrix_ID customMatGetID(SUNMatrix) { return SUNMATRIX_CUSTOM; }

sunindextype halfLocalLength(N_Vector v) { return N_VGetLength(v) / 2; }

void testSecurityGuards(SUNContext ctx, SUNPrecision pA)
{
  const sunindextype N = 4;
  SUNMatrix A          = SUNDenseMatrixWithPrecision(N, N, pA, ctx);
  N_Vector x           = N_VNewWithPrecision_Serial(N, pA, ctx);
  N_Vector b           = N_VNewWithPrecision_Serial(N, pA, ctx);
  CHECK(A && x && b);

  void* a_raw = SUNMatGetDataRaw(A);
  void* x_raw = N_VGetArrayPointerRaw(x);
  void* b_raw = N_VGetArrayPointerRaw(b);
  CHECK(a_raw && x_raw && b_raw);
  for (sunindextype i = 0; i < N; ++i)
  {
    writeElem(a_raw, pA, i * N + i, {2.0, 0.0});
    writeElem(x_raw, pA, i, {99.0, 0.0});
    writeElem(b_raw, pA, i, {4.0, 0.0});
  }

  /* 1. Reject Solve before Setup (H1). */
  SUNLinearSolver LS = SUNLinSol_Dense(x, A, ctx);
  CHECK(LS != NULL);
  CHECK(SUNLinSolSolve(LS, A, x, b, SUN_RCONST(0.0)) == SUN_ERR_OP_FAIL);

  /* 2. Reject rectangular matrix in Create/Setup/Solve (H1, Release-safe). */
  SUNMatrix rect = SUNDenseMatrixWithPrecision(N - 1, N, pA, ctx);
  CHECK(rect != NULL);
  CHECK(SUNLinSol_Dense(x, rect, ctx) == NULL);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_DIMSMISMATCH);
  CHECK(SUNLinSolSetup(LS, rect) == SUN_ERR_ARG_DIMSMISMATCH);

  /* 3. Reject non-dense matrix in Create/Setup/Solve (H1, Release-safe). */
  SUNMatrix non_dense = SUNMatNewEmpty(ctx);
  CHECK(non_dense != NULL);
  non_dense->ops->getid = customMatGetID;
  CHECK(SUNLinSol_Dense(x, non_dense, ctx) == NULL);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_WRONGTYPE);
  CHECK(SUNLinSolSetup(LS, non_dense) == SUN_ERR_ARG_WRONGTYPE);

  /* 4. Reject mismatched local length (distributed host vector) in Create/Solve. */
  N_Vector dist = N_VNewWithPrecision_Serial(N, pA, ctx);
  CHECK(dist != NULL);
  auto orig_local_len          = dist->ops->nvgetlocallength;
  dist->ops->nvgetlocallength  = halfLocalLength;
  CHECK(SUNLinSol_Dense(dist, A, ctx) == NULL);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_DIMSMISMATCH);

  /* Setup succeeds, then verify Solve guards. */
  CHECK(SUNLinSolSetup(LS, A) == SUN_SUCCESS);
  CHECK(SUNLinSolSolve(LS, non_dense, x, b, SUN_RCONST(0.0)) ==
        SUN_ERR_ARG_WRONGTYPE);
  CHECK(SUNLinSolSolve(LS, rect, x, b, SUN_RCONST(0.0)) ==
        SUN_ERR_ARG_DIMSMISMATCH);
  CHECK(SUNLinSolSolve(LS, A, dist, b, SUN_RCONST(0.0)) ==
        SUN_ERR_ARG_DIMSMISMATCH);
  CHECK(SUNLinSolSolve(LS, A, x, dist, SUN_RCONST(0.0)) ==
        SUN_ERR_ARG_DIMSMISMATCH);
  dist->ops->nvgetlocallength = orig_local_len;

  /* 5. Reject out-of-range pivot indices without OOB access or mutating x. */
  auto* content = static_cast<SUNLinearSolverContent_Dense>(LS->content);
  const sunindextype saved_piv = content->pivots[0];
  content->pivots[0]           = N + 10;
  CHECK(SUNLinSolSolve(LS, A, x, b, SUN_RCONST(0.0)) == SUN_ERR_ARG_CORRUPT);
  CHECK(std::abs(readElem(x_raw, pA, 0).real() - 99.0) == 0.0);
  content->pivots[0] = -1;
  CHECK(SUNLinSolSolve(LS, A, x, b, SUN_RCONST(0.0)) == SUN_ERR_ARG_CORRUPT);
  content->pivots[0] = saved_piv;

  /* Valid solve still succeeds after rejected calls. */
  CHECK(SUNLinSolSolve(LS, A, x, b, SUN_RCONST(0.0)) == SUN_SUCCESS);
  CHECK(std::abs(readElem(x_raw, pA, 0).real() - 2.0) < 1e-5);

  /* 6. SUNDenseDQCol guards (H1 & H2). */
  N_Vector tmpl = N_VNew_Serial(N, ctx);
  N_Vector small_tmpl = N_VNew_Serial(N - 1, ctx);
  CHECK(tmpl && small_tmpl);
  SUNDenseDQCol dq_col;
  CHECK(sunDenseDQColInit(NULL, tmpl, NULL, N, N, &dq_col) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(sunDenseDQColInit(A, NULL, NULL, N, N, &dq_col) == SUN_ERR_ARG_CORRUPT);
  CHECK(sunDenseDQColInit(A, tmpl, NULL, N, N, NULL) == SUN_ERR_ARG_CORRUPT);
  CHECK(sunDenseDQColInit(non_dense, tmpl, NULL, N, N, &dq_col) ==
        SUN_ERR_ARG_WRONGTYPE);
  CHECK(sunDenseDQColInit(rect, tmpl, NULL, N - 1, N, &dq_col) ==
        SUN_ERR_ARG_DIMSMISMATCH);
  CHECK(sunDenseDQColInit(rect, tmpl, NULL, N, N, &dq_col) ==
        SUN_ERR_ARG_DIMSMISMATCH);
  CHECK(sunDenseDQColInit(A, small_tmpl, NULL, N, N, &dq_col) ==
        SUN_ERR_ARG_DIMSMISMATCH);

  const SUNErrCode init_err = sunDenseDQColInit(A, tmpl, NULL, N, N, &dq_col);
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  if (!isComplex(pA))
  {
    /* H2: Real Jac must be rejected with complex working vectors. */
    CHECK(init_err == SUN_ERR_ARG_INCOMPATIBLE);
  }
  else
  {
    CHECK(init_err == SUN_SUCCESS);
    CHECK(sunDenseDQColBegin(&dq_col, A, -1) == SUN_ERR_ARG_OUTOFRANGE);
    CHECK(sunDenseDQColBegin(&dq_col, A, N) == SUN_ERR_ARG_OUTOFRANGE);
    CHECK(sunDenseDQColCommit(&dq_col, A, -1) == SUN_ERR_ARG_OUTOFRANGE);
    CHECK(sunDenseDQColCommit(&dq_col, A, N) == SUN_ERR_ARG_OUTOFRANGE);
    CHECK(sunDenseDQColBegin(&dq_col, A, 0) == SUN_SUCCESS);
    CHECK(sunDenseDQColCommit(&dq_col, A, 0) == SUN_SUCCESS);
    sunDenseDQColFinish(&dq_col, NULL);
  }
#else
  CHECK(init_err == SUN_SUCCESS);
  CHECK(sunDenseDQColBegin(&dq_col, A, -1) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(sunDenseDQColBegin(&dq_col, A, N) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(sunDenseDQColCommit(&dq_col, A, -1) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(sunDenseDQColCommit(&dq_col, A, N) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(sunDenseDQColBegin(&dq_col, A, 0) == SUN_SUCCESS);
  CHECK(sunDenseDQColCommit(&dq_col, A, 0) == SUN_SUCCESS);
  sunDenseDQColFinish(&dq_col, NULL);
#endif

  (void)SUNContext_GetLastError(ctx);
  N_VDestroy(small_tmpl);
  N_VDestroy(tmpl);
  N_VDestroy(dist);
  SUNMatFreeEmpty(non_dense);
  SUNMatDestroy(rect);
  CHECK(SUNLinSolFree(LS) == SUN_SUCCESS);
  N_VDestroy(b);
  N_VDestroy(x);
  SUNMatDestroy(A);
}

void testNonFiniteMatrix(SUNContext ctx, SUNPrecision pA)
{
  const sunindextype N = 4;
  SUNMatrix A          = SUNDenseMatrixWithPrecision(N, N, pA, ctx);
  N_Vector y           = N_VNewWithPrecision_Serial(N, pA, ctx);
  CHECK(A && y);
  SUNLinearSolver LS = SUNLinSol_Dense(y, A, ctx);
  CHECK(LS);
  CHECK(SUNLinSolInitialize(LS) == SUN_SUCCESS);

  void* raw        = SUNMatGetDataRaw(A);
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double bad_vals[] = {inf, -inf, nan};

  /* Place Inf, -Inf, and NaN in every matrix position and confirm Setup fails
     with SUNLS_LUFACT_FAIL (> 0) rather than silently succeeding. */
  for (double bad : bad_vals)
  {
    for (sunindextype row = 0; row < N; ++row)
    {
      for (sunindextype col = 0; col < N; ++col)
      {
        for (sunindextype j = 0; j < N; ++j)
        {
          for (sunindextype i = 0; i < N; ++i)
          {
            writeElem(raw, pA, j * N + i, {i == j ? 4.0 : 0.25, 0.0});
          }
        }
        writeElem(raw, pA, col * N + row, {bad, 0.0});
        const int flag = SUNLinSolSetup(LS, A);
        CHECK(flag > 0);
      }
    }
  }

#if defined(SUNDIALS_DOUBLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_REAL)
  /* Overflowed double entry (1e39) stored into a SINGLE matrix via
     SUNDenseMatrix_SetColumn becomes Inf and must fail LU setup. */
  if (pA == SUN_PRECISION_SINGLE)
  {
    for (sunindextype j = 0; j < N; ++j)
    {
      sunscalartype col_vals[4] = {0.25, 0.25, 0.25, 0.25};
      col_vals[j]               = (j == N - 1) ? 1e39 : 4.0;
      CHECK(SUNDenseMatrix_SetColumn(A, j, col_vals) == SUN_SUCCESS);
    }
    CHECK(SUNLinSolSetup(LS, A) > 0);
  }
#endif

  (void)SUNContext_GetLastError(ctx);
  CHECK(SUNLinSolFree(LS) == SUN_SUCCESS);
  N_VDestroy(y);
  SUNMatDestroy(A);
}

void testSetColumnAndDQWithoutVectorSupport(SUNContext ctx, SUNPrecision pA)
{
  const sunindextype N = 3;
  SUNMatrix A          = SUNDenseMatrixWithPrecision(N, N, pA, ctx);
  CHECK(A);

  /* Test SUNDenseMatrix_SetColumn error guards. */
  sunscalartype col_in[3] = {SUN_RCONST(1.5), SUN_RCONST(-2.25),
                             SUN_RCONST(3.75)};
  CHECK(SUNDenseMatrix_SetColumn(NULL, 0, col_in) == SUN_ERR_ARG_CORRUPT);
  CHECK(SUNDenseMatrix_SetColumn(A, 0, NULL) == SUN_ERR_ARG_CORRUPT);
  CHECK(SUNDenseMatrix_SetColumn(A, -1, col_in) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(SUNDenseMatrix_SetColumn(A, N, col_in) == SUN_ERR_ARG_OUTOFRANGE);

#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  if (!isComplex(pA))
  {
    CHECK(SUNDenseMatrix_SetColumn(A, 0, col_in) == SUN_ERR_ARG_INCOMPATIBLE);
    (void)SUNContext_GetLastError(ctx);
    SUNMatDestroy(A);
    return;
  }
#endif

  CHECK(SUNDenseMatrix_SetColumn(A, 1, col_in) == SUN_SUCCESS);
  void* raw = SUNMatGetDataRaw(A);
  for (sunindextype i = 0; i < N; ++i)
  {
    const auto got = readElem(raw, pA, 1 * N + i);
    CHECK(std::abs(got.real() - static_cast<double>(std::real(col_in[i]))) <
          1e-5);
  }

  /* Verify SUNDenseDQCol works even when the template vector backend has no
     multi-precision cloning support (nvclonewithprecision == NULL). */
  N_Vector tmpl = N_VNew_Serial(N, ctx);
  N_Vector f1   = N_VNew_Serial(N, ctx);
  N_Vector f0   = N_VNew_Serial(N, ctx);
  CHECK(tmpl && f1 && f0);
  auto saved_clone_prec           = tmpl->ops->nvclonewithprecision;
  auto saved_supports_prec        = tmpl->ops->nvsupportsprecision;
  tmpl->ops->nvclonewithprecision = nullptr;
  tmpl->ops->nvsupportsprecision  = nullptr;

  SUNDenseDQCol dq_col;
  CHECK(sunDenseDQColInit(A, tmpl, NULL, N, N, &dq_col) == SUN_SUCCESS);
  for (sunindextype j = 0; j < N; ++j)
  {
    CHECK(sunDenseDQColBegin(&dq_col, A, j) == SUN_SUCCESS);
    sunscalartype* p1 = N_VGetArrayPointer(f1);
    sunscalartype* p0 = N_VGetArrayPointer(f0);
    for (sunindextype i = 0; i < N; ++i)
    {
      p0[i] = SUN_RCONST(1.0);
      p1[i] = SUN_RCONST(1.0) +
              SUN_RCONST(0.5) * static_cast<sunrealtype>(i + 2 * j + 1);
    }
    CHECK(sunDenseDQColLinearSum(&dq_col, SUN_RCONST(2.0), f1,
                                 SUN_RCONST(-2.0), f0) == SUN_SUCCESS);
    CHECK(sunDenseDQColCommit(&dq_col, A, j) == SUN_SUCCESS);
  }
  sunDenseDQColFinish(&dq_col, NULL);

  for (sunindextype j = 0; j < N; ++j)
  {
    for (sunindextype i = 0; i < N; ++i)
    {
      const double expected = static_cast<double>(i + 2 * j + 1);
      CHECK(std::abs(readElem(raw, pA, j * N + i).real() - expected) < 1e-5);
    }
  }

  tmpl->ops->nvclonewithprecision = saved_clone_prec;
  tmpl->ops->nvsupportsprecision  = saved_supports_prec;
  (void)SUNContext_GetLastError(ctx);
  N_VDestroy(f0);
  N_VDestroy(f1);
  N_VDestroy(tmpl);
  SUNMatDestroy(A);
}

} // namespace

int main()
{
  SUNContext ctx = NULL;
  CHECK(SUNContext_Create(SUN_COMM_NULL, &ctx) == SUN_SUCCESS);
  CHECK(SUNContext_ClearErrHandlers(ctx) == SUN_SUCCESS);

  const auto mat_fmts = compiledDenseFormats();
  const auto vec_fmts = compiledVectorFormats();

  for (SUNPrecision pA : mat_fmts)
  {
    for (SUNPrecision px : vec_fmts)
    {
      /* In-place solve (x == b) */
      testSolveCombo(ctx, pA, px, px, 4, true);
      testSolveCombo(ctx, pA, px, px, 1, true);

      /* Out-of-place solve across all pb formats */
      for (SUNPrecision pb : vec_fmts)
      {
        testSolveCombo(ctx, pA, px, pb, 5, false);
      }
    }
    testSingularMatrix(ctx, pA);
    testNonFiniteMatrix(ctx, pA);
    testSetColumnAndDQWithoutVectorSupport(ctx, pA);
    testSecurityGuards(ctx, pA);
  }

  CHECK(SUNContext_Free(&ctx) == SUN_SUCCESS);
  std::printf("SUCCESS: test_sunlinsol_dense_formats passed (%zu mat x %zu vec "
              "formats)\n",
              mat_fmts.size(), vec_fmts.size());
  return EXIT_SUCCESS;
}
