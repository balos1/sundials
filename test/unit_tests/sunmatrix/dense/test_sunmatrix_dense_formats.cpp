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
 * Unit tests for mixed-precision SUNMATRIX_DENSE storage, conversion,
 * complex coefficients, and matvec / Hermitian transpose matvec.
 * -----------------------------------------------------------------*/

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <nvector/nvector_serial.h>
#include <sundials/sundials_config.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_matrix.h>
#include <sundials/sundials_matrix.hpp>
#include <sundials/sundials_precision.h>
#include <sunmatrix/sunmatrix_dense.h>
#include <sunmatrix/sunmatrix_dense.hpp>
#include <sunmatrix/sunmatrix_sparse.h>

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

using MatrixPtr = std::unique_ptr<SUNMatrix_, void (*)(SUNMatrix)>;
using VectorPtr = std::unique_ptr<N_Vector_, void (*)(N_Vector)>;

MatrixPtr makeMat(sunindextype M, sunindextype N, SUNPrecision p, SUNContext ctx)
{
  return MatrixPtr(SUNDenseMatrixWithPrecision(M, N, p, ctx), SUNMatDestroy);
}

VectorPtr makeVec(sunindextype N, SUNPrecision p, SUNContext ctx)
{
  return VectorPtr(N_VNewWithPrecision_Serial(N, p, ctx), N_VDestroy);
}

bool closeReal(double a, double b, double tol = 1e-5)
{
  return std::abs(a - b) <= tol * (1.0 + std::abs(b));
}

bool closeComplex(std::complex<double> a, std::complex<double> b,
                  double tol = 1e-5)
{
  return std::abs(a - b) <= tol * (1.0 + std::abs(b));
}

void testWorkingAndAccessors(SUNContext ctx)
{
  auto A = makeMat(3, 4, SUN_PRECISION_WORKING, ctx);
  CHECK(A);
  CHECK(SUNMatGetPrecision(A.get()) == SUN_PRECISION_WORKING);
  CHECK(SUNDenseMatrix_Rows(A.get()) == 3);
  CHECK(SUNDenseMatrix_Columns(A.get()) == 4);
  CHECK(SUNDenseMatrix_LData(A.get()) == 12);
  CHECK(SUNDenseMatrix_Data(A.get()) != nullptr);
  CHECK(SUNDenseMatrix_Cols(A.get()) != nullptr);
  CHECK(SUNDenseMatrix_Column(A.get(), 2) == SUNDenseMatrix_Data(A.get()) + 6);
  CHECK(SUNMatGetDataRaw(A.get()) == SUNDenseMatrix_Data(A.get()));
  CHECK(SUNMatSupportsPrecision(A.get(), SUN_PRECISION_WORKING) == SUNTRUE);
  CHECK(SUNMatSupportsPrecision(A.get(), SUN_PRECISION_HALF) == SUNFALSE);
  CHECK(SUNMatSupportsPrecision(A.get(), SUN_PRECISION_COMPOSITE) == SUNFALSE);

  // Checked typed data and column accessors in working precision
  CHECK(sundials::GetData<sunscalartype>(A.get()) == SUNDenseMatrix_Data(A.get()));
  CHECK(sundials::GetDenseColumn<sunscalartype>(A.get(), 0) ==
        SUNDenseMatrix_Column(A.get(), 0));
  CHECK(sundials::GetDenseColumn<sunscalartype>(A.get(), 2) ==
        SUNDenseMatrix_Column(A.get(), 2));
  CHECK(sundials::GetDenseColumn<sunscalartype>(A.get(), -1) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(sundials::GetDenseColumn<sunscalartype>(A.get(), 4) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  void* col_raw = nullptr;
  CHECK(SUNDenseMatrix_ColumnForPrecision(A.get(), 1, SUN_PRECISION_HALF,
                                          &col_raw) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(col_raw == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);

  // Invalid dimensions and uncompiled precision
  CHECK(!SUNDenseMatrixWithPrecision(0, 2, SUN_PRECISION_WORKING, ctx));
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(!SUNDenseMatrixWithPrecision(2, -1, SUN_PRECISION_WORKING, ctx));
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(!SUNDenseMatrixWithPrecision(2, 2, SUN_PRECISION_HALF, ctx));
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);

  // Same-ldata different-shape rejection (2x6 vs 3x4)
  auto B = makeMat(2, 6, SUN_PRECISION_WORKING, ctx);
  CHECK(B);
  CHECK(SUNMatConvert(A.get(), B.get()) == SUN_ERR_ARG_DIMSMISMATCH);
  CHECK(SUNMatCopy(A.get(), B.get()) == SUN_ERR_ARG_DIMSMISMATCH);
  CHECK(SUNMatScaleAdd(SUN_RCONST(2.0), A.get(), B.get()) ==
        SUN_ERR_ARG_DIMSMISMATCH);
}

#ifdef SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT

void testNonWorkingAccessAndConvert(SUNContext ctx)
{
#if defined(SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_SINGLE) && \
    defined(SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_DOUBLE)
  auto As = makeMat(2, 3, SUN_PRECISION_SINGLE, ctx);
  auto Ad = makeMat(2, 3, SUN_PRECISION_DOUBLE, ctx);
  CHECK(As && Ad);
  CHECK(SUNMatGetPrecision(As.get()) == SUN_PRECISION_SINGLE);
  CHECK(SUNMatGetPrecision(Ad.get()) == SUN_PRECISION_DOUBLE);

  auto* sdata = static_cast<float*>(SUNMatGetDataRaw(As.get()));
  auto* ddata = static_cast<double*>(SUNMatGetDataRaw(Ad.get()));
  CHECK(sdata != nullptr && ddata != nullptr);

#if defined(SUNDIALS_DOUBLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_REAL)
  CHECK(SUNDenseMatrix_Data(As.get()) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(SUNDenseMatrix_Cols(As.get()) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(SUNDenseMatrix_Column(As.get(), 0) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(SUNSparseFromDenseMatrix(As.get(), 0.0, SUN_CSC_MAT) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
#endif

  for (int i = 0; i < 6; ++i) { sdata[i] = static_cast<float>(i + 1.5f); }
  CHECK(SUNMatConvert(As.get(), Ad.get()) == SUN_SUCCESS);
  for (int i = 0; i < 6; ++i) { CHECK(closeReal(ddata[i], i + 1.5)); }

  // Print non-working matrix to tmpfile
  FILE* tmp = std::tmpfile();
  CHECK(tmp != nullptr);
  SUNDenseMatrix_Print(As.get(), tmp);
  std::fclose(tmp);

  // Clone preserves precision
  MatrixPtr clone(SUNMatClone(As.get()), SUNMatDestroy);
  CHECK(clone && SUNMatGetPrecision(clone.get()) == SUN_PRECISION_SINGLE);

  // Mixed-format Copy and ScaleAdd: Ad = 2 * Ad + As
  CHECK(SUNMatScaleAdd(SUN_RCONST(2.0), Ad.get(), As.get()) == SUN_SUCCESS);
  for (int i = 0; i < 6; ++i)
  {
    CHECK(closeReal(ddata[i], 3.0 * (i + 1.5)));
  }

  // Zero + ScaleAddI on single storage: As = 2*As + I
  CHECK(SUNMatZero(As.get()) == SUN_SUCCESS);
  for (int i = 0; i < 6; ++i) { CHECK(sdata[i] == 0.0f); }
  for (int i = 0; i < 6; ++i) { sdata[i] = 2.0f; }
  CHECK(SUNMatScaleAddI(SUN_RCONST(3.0), As.get()) == SUN_SUCCESS);
  for (int j = 0; j < 3; ++j)
  {
    for (int i = 0; i < 2; ++i)
    {
      const float expected = (i == j) ? 7.0f : 6.0f;
      CHECK(closeReal(sdata[j * 2 + i], expected));
    }
  }
#endif
}

void testComplexPromotionAndStrictRejection(SUNContext ctx)
{
#if defined(SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_SINGLE) && \
    defined(SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_COMPLEX_SINGLE)
  auto Ar = makeMat(2, 2, SUN_PRECISION_SINGLE, ctx);
  auto Ac = makeMat(2, 2, SUN_PRECISION_COMPLEX_SINGLE, ctx);
  CHECK(Ar && Ac);
  auto* rdata = static_cast<float*>(SUNMatGetDataRaw(Ar.get()));
  auto* cdata = static_cast<suncomplexfloat*>(SUNMatGetDataRaw(Ac.get()));
  for (int i = 0; i < 4; ++i) { rdata[i] = static_cast<float>(i + 1); }

  // Real -> Complex conversion succeeds; Complex -> Real rejected
  CHECK(SUNMatConvert(Ar.get(), Ac.get()) == SUN_SUCCESS);
  for (int i = 0; i < 4; ++i)
  {
    CHECK(closeComplex(cdata[i], std::complex<double>(i + 1, 0.0)));
  }
  CHECK(SUNMatConvert(Ac.get(), Ar.get()) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(SUNMatCopy(Ac.get(), Ar.get()) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);

  // Strict imaginary rejection on real matrix (both ScaleAddComplex and ScaleAddIComplex)
  const float before0 = rdata[0];
  CHECK(SUNMatScaleAddComplex(SUNComplexCoeff(2.0, 3.0), Ar.get(), Ar.get()) ==
        SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(rdata[0] == before0);

  CHECK(SUNMatScaleAddIComplex(SUNComplexCoeff(2.0, -1.0), Ar.get()) ==
        SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(rdata[0] == before0);

  // Zero-imag complex coeff on real matrix succeeds
  CHECK(SUNMatScaleAddIComplex(SUNComplexCoeff(2.0, 0.0), Ar.get()) ==
        SUN_SUCCESS);
  CHECK(closeReal(rdata[0], 2.0 * before0 + 1.0));

  // Complex coeff on complex matrix succeeds: Ac = (1 + 2i)*Ac + Ar
  for (int i = 0; i < 4; ++i)
  {
    rdata[i] = static_cast<float>(i + 1);
    cdata[i] = suncomplexfloat(static_cast<float>(i + 2), -1.0f);
  }
  CHECK(SUNMatScaleAddComplex(SUNComplexCoeff(1.0, 2.0), Ac.get(), Ar.get()) ==
        SUN_SUCCESS);
  for (int i = 0; i < 4; ++i)
  {
    const std::complex<double> a_orig(i + 2, -1.0);
    const std::complex<double> expected =
      std::complex<double>(1.0, 2.0) * a_orig + static_cast<double>(i + 1);
    CHECK(closeComplex(cdata[i], expected));
  }

  // ScaleAddIComplex on complex matrix: Ac = (0 + 1i)*Ac + I
  for (int i = 0; i < 4; ++i) { cdata[i] = suncomplexfloat(2.0f, 3.0f); }
  CHECK(SUNMatScaleAddIComplex(SUNComplexCoeff(0.0, 1.0), Ac.get()) ==
        SUN_SUCCESS);
  for (int j = 0; j < 2; ++j)
  {
    for (int i = 0; i < 2; ++i)
    {
      const std::complex<double> expected =
        std::complex<double>(0.0, 1.0) * std::complex<double>(2.0, 3.0) +
        (i == j ? 1.0 : 0.0);
      CHECK(closeComplex(cdata[j * 2 + i], expected));
    }
  }
#endif
}

void testMixedMatvecAndHermitian(SUNContext ctx)
{
#if defined(SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_SINGLE) && \
    defined(SUNDIALS_NVECTOR_SERIAL_HAVE_PRECISION_SINGLE) && \
    defined(SUNDIALS_NVECTOR_SERIAL_HAVE_PRECISION_DOUBLE)
  // Exercise multi-tile boundaries (> 256)
  const sunindextype M = 270;
  const sunindextype N = 265;
  auto As              = makeMat(M, N, SUN_PRECISION_SINGLE, ctx);
  auto xd              = makeVec(N, SUN_PRECISION_DOUBLE, ctx);
  auto yd              = makeVec(M, SUN_PRECISION_DOUBLE, ctx);
  CHECK(As && xd && yd);

  auto* ap = static_cast<float*>(SUNMatGetDataRaw(As.get()));
  auto* xp = static_cast<double*>(N_VGetArrayPointerRaw(xd.get()));
  auto* yp = static_cast<double*>(N_VGetArrayPointerRaw(yd.get()));
  for (sunindextype j = 0; j < N; ++j)
  {
    xp[j] = 1.0 / static_cast<double>(j + 1);
    for (sunindextype i = 0; i < M; ++i)
    {
      ap[j * M + i] = static_cast<float>(((i + 3 * j) % 7) - 3) * 0.25f;
    }
  }

  CHECK(SUNMatMatvec(As.get(), xd.get(), yd.get()) == SUN_SUCCESS);
  for (sunindextype i = 0; i < M; ++i)
  {
    double ref = 0.0;
    for (sunindextype j = 0; j < N; ++j)
    {
      ref += static_cast<double>(ap[j * M + i]) * xp[j];
    }
    CHECK(closeReal(yp[i], ref, 1e-12));
  }

  // Hermitian transpose matvec: y_N = A^H x_M (single A, double x, single y)
  auto xm = makeVec(M, SUN_PRECISION_DOUBLE, ctx);
  auto yn = makeVec(N, SUN_PRECISION_SINGLE, ctx);
  CHECK(xm && yn);
  auto* xmp = static_cast<double*>(N_VGetArrayPointerRaw(xm.get()));
  auto* ynp = static_cast<float*>(N_VGetArrayPointerRaw(yn.get()));
  for (sunindextype i = 0; i < M; ++i) { xmp[i] = 0.5 * ((i % 5) - 2); }
  CHECK(SUNMatHermitianTransposeVec(As.get(), xm.get(), yn.get()) ==
        SUN_SUCCESS);
  for (sunindextype j = 0; j < N; ++j)
  {
    double ref = 0.0;
    for (sunindextype i = 0; i < M; ++i)
    {
      ref += static_cast<double>(ap[j * M + i]) * xmp[i];
    }
    CHECK(closeReal(ynp[j], ref, 1e-5));
  }
#endif

#if defined(SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_COMPLEX_SINGLE) && \
    defined(SUNDIALS_NVECTOR_SERIAL_HAVE_PRECISION_SINGLE) && \
    defined(SUNDIALS_NVECTOR_SERIAL_HAVE_PRECISION_COMPLEX_SINGLE)
  const sunindextype CM = 4;
  const sunindextype CN = 3;
  auto Ac               = makeMat(CM, CN, SUN_PRECISION_COMPLEX_SINGLE, ctx);
  auto xr               = makeVec(CN, SUN_PRECISION_SINGLE, ctx);
  auto yr               = makeVec(CM, SUN_PRECISION_SINGLE, ctx);
  auto yc               = makeVec(CM, SUN_PRECISION_COMPLEX_SINGLE, ctx);
  CHECK(Ac && xr && yr && yc);

  auto* acp = static_cast<suncomplexfloat*>(SUNMatGetDataRaw(Ac.get()));
  auto* xrp = static_cast<float*>(N_VGetArrayPointerRaw(xr.get()));
  auto* ycp = static_cast<suncomplexfloat*>(N_VGetArrayPointerRaw(yc.get()));
  for (sunindextype j = 0; j < CN; ++j)
  {
    xrp[j] = static_cast<float>(j + 1);
    for (sunindextype i = 0; i < CM; ++i)
    {
      acp[j * CM + i] =
        suncomplexfloat(static_cast<float>(i + 1), static_cast<float>(j - 1));
    }
  }

  // Complex matrix * real vector -> real destination must be rejected
  CHECK(SUNMatMatvec(Ac.get(), xr.get(), yr.get()) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);

  // Complex matrix * real vector -> complex destination succeeds
  CHECK(SUNMatMatvec(Ac.get(), xr.get(), yc.get()) == SUN_SUCCESS);
  for (sunindextype i = 0; i < CM; ++i)
  {
    std::complex<double> ref(0.0, 0.0);
    for (sunindextype j = 0; j < CN; ++j)
    {
      ref += std::complex<double>(acp[j * CM + i]) *
             static_cast<double>(xrp[j]);
    }
    CHECK(closeComplex(ycp[i], ref));
  }

  // Hermitian transpose conjugates A: y = A^H x
  auto xcm = makeVec(CM, SUN_PRECISION_COMPLEX_SINGLE, ctx);
  auto ycn = makeVec(CN, SUN_PRECISION_COMPLEX_SINGLE, ctx);
  CHECK(xcm && ycn);
  auto* xcmp = static_cast<suncomplexfloat*>(N_VGetArrayPointerRaw(xcm.get()));
  auto* ycnp = static_cast<suncomplexfloat*>(N_VGetArrayPointerRaw(ycn.get()));
  for (sunindextype i = 0; i < CM; ++i)
  {
    xcmp[i] = suncomplexfloat(static_cast<float>(i + 2), -0.5f);
  }
  CHECK(SUNMatHermitianTransposeVec(Ac.get(), xcm.get(), ycn.get()) ==
        SUN_SUCCESS);
  for (sunindextype j = 0; j < CN; ++j)
  {
    std::complex<double> ref(0.0, 0.0);
    for (sunindextype i = 0; i < CM; ++i)
    {
      ref += std::conj(std::complex<double>(acp[j * CM + i])) *
             std::complex<double>(xcmp[i]);
    }
    CHECK(closeComplex(ycnp[j], ref));
  }
#endif
}

#endif // SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT

SUNPrecision parseFormatArg(const char* name)
{
  if (std::strcmp(name, "SINGLE") == 0) { return SUN_PRECISION_SINGLE; }
  if (std::strcmp(name, "DOUBLE") == 0) { return SUN_PRECISION_DOUBLE; }
  if (std::strcmp(name, "COMPLEX_SINGLE") == 0)
  {
    return SUN_PRECISION_COMPLEX_SINGLE;
  }
  if (std::strcmp(name, "COMPLEX_DOUBLE") == 0)
  {
    return SUN_PRECISION_COMPLEX_DOUBLE;
  }
  return SUN_PRECISION_NONE;
}

} // namespace

int main(int argc, char** argv)
{
  SUNContext ctx = nullptr;
  CHECK(SUNContext_Create(SUN_COMM_NULL, &ctx) == SUN_SUCCESS);
  CHECK(SUNContext_ClearErrHandlers(ctx) == SUN_SUCCESS);

  // Verify every CLI-requested format actually constructs and reports its ID.
  auto probe = makeMat(2, 2, SUN_PRECISION_WORKING, ctx);
  CHECK(probe);
  for (int i = 1; i < argc; ++i)
  {
    const SUNPrecision req = parseFormatArg(argv[i]);
    CHECK(req != SUN_PRECISION_NONE);
    CHECK(SUNMatSupportsPrecision(probe.get(), req) == SUNTRUE);
    auto M = makeMat(2, 2, req, ctx);
    CHECK(M && SUNMatGetPrecision(M.get()) == req);
    CHECK(SUNMatGetDataRaw(M.get()) != nullptr);
    void* raw_data = nullptr;
    void* raw_col1 = nullptr;
    CHECK(SUNMatGetDataForPrecision(M.get(), req, &raw_data) == SUN_SUCCESS);
    CHECK(raw_data == SUNMatGetDataRaw(M.get()));
    CHECK(SUNDenseMatrix_ColumnForPrecision(M.get(), 1, req, &raw_col1) ==
          SUN_SUCCESS);
    CHECK(raw_col1 != nullptr && raw_col1 != raw_data);
    if (req == SUN_PRECISION_SINGLE)
    {
      CHECK(sundials::GetData<float>(M.get()) == raw_data);
      CHECK(sundials::GetDenseColumn<float>(M.get(), 1) ==
            static_cast<float*>(raw_data) + 2);
      CHECK(sundials::GetDenseColumn<double>(M.get(), 0) == nullptr);
      CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
    }
  }

  testWorkingAndAccessors(ctx);
#ifdef SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT
  testNonWorkingAccessAndConvert(ctx);
  testComplexPromotionAndStrictRejection(ctx);
  testMixedMatvecAndHermitian(ctx);
#endif

  CHECK(SUNContext_Free(&ctx) == SUN_SUCCESS);
  std::printf("SUCCESS: test_sunmatrix_dense_formats passed\n");
  return 0;
}
