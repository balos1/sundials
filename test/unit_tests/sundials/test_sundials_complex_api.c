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
 * ----------------------------------------------------------------- */

#include <stdio.h>
#include <stdlib.h>

#include <nvector/nvector_serial.h>
#include <sundials/priv/sundials_errors_impl.h>
#include <sundials/sundials_math.h>
#include <sunmatrix/sunmatrix_dense.h>

#define CHECK(condition)                                              \
  do {                                                                \
    if (!(condition))                                                 \
    {                                                                 \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
      return 1;                                                       \
    }                                                                 \
  }                                                                   \
  while (0)

int test_complex_api_cpp(N_Vector x, N_Vector y, N_Vector z, SUNMatrix A,
                         SUNMatrix B);

static sunscalartype working(suncomplextype value)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  return value;
#else
  return SUN_REAL(value);
#endif
}

static int test_arithmetic(N_Vector x, N_Vector y, N_Vector* z, SUNMatrix A,
                           SUNMatrix B)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  suncomplextype c[] = {SUN_CCONST(2.0, -1.0), SUN_CCONST(-3.0, 2.0)};
#else
  suncomplextype c[] = {SUN_CCONST(2.0, 0.0), SUN_CCONST(-3.0, 0.0)};
#endif
  SUNComplexCoefficient ca = SUNComplexToCoeff(c[0]);
  SUNComplexCoefficient cb = SUNComplexToCoeff(c[1]);
  sunscalartype a = working(c[0]), b = working(c[1]);
  sunscalartype u = working(SUN_CCONST(2.0, 3.0));
  sunscalartype v = working(SUN_CCONST(-1.0, 2.0));
  N_Vector X[] = {x, y}, Y[] = {y, x};
  N_Vector* XX[] = {X, Y};
  N_Vector* YY[] = {Y, X};
  N_Vector* ZZ[] = {z, z + 2};
  sunscalartype* z_data[] = {N_VGetArrayPointer(z[0]), N_VGetArrayPointer(z[1]),
                             N_VGetArrayPointer(z[2]), N_VGetArrayPointer(z[3])};
  N_VGetArrayPointer(x)[0] = u;
  N_VGetArrayPointer(y)[0] = v;

  CHECK(N_VConstComplex(ca, z[0]) == SUN_SUCCESS);
  CHECK(z_data[0][0] == a);
  CHECK(N_VAddConstComplex(x, cb, z[0]) == SUN_SUCCESS);
  CHECK(z_data[0][0] == u + b);
  CHECK(N_VScaleComplex(ca, x, z[0]) == SUN_SUCCESS);
  CHECK(z_data[0][0] == a * u);
  CHECK(N_VLinearSumComplex(ca, x, cb, y, z[0]) == SUN_SUCCESS);
  CHECK(z_data[0][0] == a * u + b * v);

  z_data[0][0] = 42;
  CHECK(N_VLinearCombinationComplex(2, c, X, z[0]) == SUN_SUCCESS);
  CHECK(z_data[0][0] == a * u + b * v);
  CHECK(N_VScaleAddMultiComplex(2, c, x, Y, z) == SUN_SUCCESS);
  CHECK(z_data[0][0] == a * u + v && z_data[1][0] == b * u + u);
  CHECK(N_VLinearSumVectorArrayComplex(2, ca, X, cb, Y, z) == SUN_SUCCESS);
  CHECK(z_data[0][0] == a * u + b * v && z_data[1][0] == a * v + b * u);
  CHECK(N_VScaleVectorArrayComplex(2, c, X, z) == SUN_SUCCESS);
  CHECK(z_data[0][0] == a * u && z_data[1][0] == b * v);
  CHECK(N_VConstVectorArrayComplex(2, cb, z) == SUN_SUCCESS);
  CHECK(z_data[0][0] == b && z_data[1][0] == b);

  CHECK(N_VScaleAddMultiVectorArrayComplex(2, 2, c, X, YY, ZZ) == SUN_SUCCESS);
  CHECK(z_data[0][0] == a * u + v && z_data[1][0] == a * v + u);
  CHECK(z_data[2][0] == b * u + u && z_data[3][0] == b * v + v);
  CHECK(N_VLinearCombinationVectorArrayComplex(2, 2, c, XX, z) == SUN_SUCCESS);
  CHECK(z_data[0][0] == a * u + b * v && z_data[1][0] == a * v + b * u);

  sunscalartype* A_data = SUNDenseMatrix_Data(A);
  sunscalartype* B_data = SUNDenseMatrix_Data(B);
  A_data[0]             = u;
  B_data[0]             = v;
  CHECK(SUNMatScaleAddComplex(ca, A, B) == SUN_SUCCESS);
  CHECK(A_data[0] == a * u + v && B_data[0] == v);
  CHECK(SUNMatScaleAddIComplex(cb, A) == SUN_SUCCESS);
  CHECK(A_data[0] == b * (a * u + v) + 1);

  /* NULL array checks must return SUN_ERR_ARG_CORRUPT in both REAL and COMPLEX builds. */
  CHECK(N_VLinearSumVectorArrayComplex(2, ca, NULL, cb, Y, z) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VLinearSumVectorArrayComplex(2, ca, X, cb, NULL, z) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VLinearCombinationComplex(2, c, NULL, z[0]) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VScaleVectorArrayComplex(2, c, NULL, z) == SUN_ERR_ARG_CORRUPT);

#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  /* Nonzero imaginary coefficients must be rejected on real storage without
     modifying the destination. */
  SUNComplexCoefficient imag_c = SUNComplexCoeff(2.0, -1.0);
  suncomplextype imag_arr[]    = {SUN_CCONST(2.0, 0.0), SUN_CCONST(-3.0, 1.0)};
  z_data[0][0]                 = 17;
  CHECK(N_VConstComplex(imag_c, z[0]) == SUN_ERR_ARG_INCOMPATIBLE &&
        z_data[0][0] == 17);
  CHECK(N_VScaleComplex(imag_c, x, z[0]) == SUN_ERR_ARG_INCOMPATIBLE &&
        z_data[0][0] == 17);
  CHECK(N_VLinearSumComplex(imag_c, x, cb, y, z[0]) ==
          SUN_ERR_ARG_INCOMPATIBLE &&
        z_data[0][0] == 17);
  CHECK(N_VLinearCombinationComplex(2, imag_arr, X, z[0]) ==
          SUN_ERR_ARG_INCOMPATIBLE &&
        z_data[0][0] == 17);
  sunrealtype a_orig = A_data[0];
  CHECK(SUNMatScaleAddComplex(imag_c, A, B) == SUN_ERR_ARG_INCOMPATIBLE &&
        A_data[0] == a_orig);
  CHECK(SUNMatScaleAddIComplex(imag_c, A) == SUN_ERR_ARG_INCOMPATIBLE &&
        A_data[0] == a_orig);
#endif
  return 0;
}

static int test_dot_products(N_Vector x, N_Vector y)
{
  const sunscalartype u = N_VGetArrayPointer(x)[0], v = N_VGetArrayPointer(y)[0];
  const suncomplextype dot      = SUNCONJ(u) * v;
  const suncomplextype multidot = SUNCONJ(v) * u;
  N_Vector Y[]                  = {y, x};
  const suncomplextype sentinel = SUN_CCONST(70.0, -80.0);
  suncomplextype result         = sentinel;
  suncomplextype results[2]     = {sentinel, sentinel};
  sunrealtype real_result       = -100;

  CHECK(N_VDotProdComplex(x, y, &result) == SUN_SUCCESS && result == dot);
  result = sentinel;
  CHECK(N_VDotProdLocalComplex(x, y, &result) == SUN_SUCCESS && result == dot);
  CHECK(N_VDotProdMultiComplex(2, x, Y, results) == SUN_SUCCESS);
  CHECK(results[0] == multidot && results[1] == SUNCONJ(u) * u);
  results[0] = results[1] = sentinel;
  CHECK(N_VDotProdMultiLocalComplex(2, x, Y, results) == SUN_SUCCESS);
  CHECK(results[0] == multidot && results[1] == SUNCONJ(u) * u);

  CHECK(N_VDotProdReal(x, y, &real_result) == SUN_SUCCESS);
  CHECK(real_result == SUN_REAL(dot));
  real_result = -100;
  CHECK(N_VDotProdLocalReal(x, y, &real_result) == SUN_SUCCESS);
  CHECK(real_result == SUN_REAL(dot));
  return 0;
}

#if defined(SUNDIALS_SCALAR_TYPE_REAL)
static SUNPrecision complex_vector_precision(N_Vector v)
{
  (void)v;
  return SUN_PRECISION_COMPLEX_SINGLE;
}

static SUNPrecision complex_matrix_precision(SUNMatrix A)
{
  (void)A;
  return SUN_PRECISION_COMPLEX_SINGLE;
}

static int test_rejection(N_Vector x, N_Vector y, N_Vector* z, SUNMatrix A,
                          SUNMatrix B)
{
  /* Keep legacy kernels installed so an accidental fallback is observable. */
  N_Vector tagged = N_VClone(x);
  CHECK(tagged);
  /* The generic getter rejects vectors tagged with a non-working format. */
  sunscalartype* tagged_data = N_VGetArrayPointer(tagged);
  CHECK(tagged_data);
  /* Exercise the generic fallback, even when built-in complex slots exist. */
  struct N_Vector_Ops_ xops = *x->ops, zops = *z[0]->ops;
  x->ops->nvdotprodmulticomplex = NULL;
  x->ops->nvdotprodmultilocalcomplex = NULL;
  x->ops->nvscaleaddmultivectorarraycomplex = NULL;
  z[0]->ops->nvscalecomplex = NULL;
  z[0]->ops->nvlinearcombinationvectorarraycomplex = NULL;
  tagged->ops->nvconstcomplex = NULL;
  tagged->ops->nvdotprodcomplex = NULL;
  tagged->ops->nvgetprecision = complex_vector_precision;
  tagged_data[0]              = 5;
  suncomplextype c[]          = {SUN_CCONST(2.0, 3.0), SUN_CCONST(-4.0, 5.0)};
  N_Vector X[] = {x, y}, Y[] = {y, tagged};
  N_Vector* XY[]          = {X, Y};
  N_Vector* ZZ[]          = {z, z + 2};
  suncomplextype result[] = {SUN_CCONST(7.0, 8.0), SUN_CCONST(9.0, 10.0)};
  sunscalartype* z_data[] = {N_VGetArrayPointer(z[0]), N_VGetArrayPointer(z[1]),
                             N_VGetArrayPointer(z[2]), N_VGetArrayPointer(z[3])};
  for (int i = 0; i < 4; ++i) { z_data[i][0] = 40 + i; }

  CHECK(N_VScaleComplex(SUNComplexToCoeff(c[0]), tagged, z[0]) ==
        SUN_ERR_NOT_IMPLEMENTED);
  CHECK(z_data[0][0] == 40);
  CHECK(N_VConstComplex(SUNComplexToCoeff(c[0]), tagged) ==
        SUN_ERR_NOT_IMPLEMENTED);
  CHECK(tagged_data[0] == 5);
  CHECK(N_VDotProdComplex(x, tagged, result) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(result[0] == SUN_CCONST(7.0, 8.0));
  CHECK(N_VDotProdMultiComplex(2, x, Y, result) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(result[0] == SUN_CCONST(7.0, 8.0) && result[1] == SUN_CCONST(9.0, 10.0));
  CHECK(N_VDotProdMultiLocalComplex(2, x, Y, result) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(result[0] == SUN_CCONST(7.0, 8.0) && result[1] == SUN_CCONST(9.0, 10.0));

  /* The first row and column are valid; neither may be written before the
     last nested operand has been checked. */
  CHECK(N_VScaleAddMultiVectorArrayComplex(2, 2, c, X, XY, ZZ) ==
        SUN_ERR_NOT_IMPLEMENTED);
  for (int i = 0; i < 4; ++i) { CHECK(z_data[i][0] == 40 + i); }
  CHECK(N_VLinearCombinationVectorArrayComplex(2, 2, c, XY, z) ==
        SUN_ERR_NOT_IMPLEMENTED);
  CHECK(z_data[0][0] == 40 && z_data[1][0] == 41);

  N_Vector late_outputs[] = {z[2], tagged};
  N_Vector* XX[]          = {X, X};
  ZZ[1]                   = late_outputs;
  CHECK(N_VScaleAddMultiVectorArrayComplex(2, 2, c, X, XX, ZZ) ==
        SUN_ERR_NOT_IMPLEMENTED);
  for (int i = 0; i < 4; ++i) { CHECK(z_data[i][0] == 40 + i); }
  CHECK(tagged_data[0] == 5);

  sunscalartype* A_data  = SUNDenseMatrix_Data(A);
  sunscalartype* B_data  = SUNDenseMatrix_Data(B);
  sunscalartype original = A_data[0];
  struct SUNMatrix_Ops_ aops = *A->ops, bops = *B->ops;
  A->ops->scaleaddcomplex  = NULL;
  B->ops->scaleaddicomplex = NULL;
  B->ops->getprecision     = complex_matrix_precision;
  CHECK(SUNMatScaleAddComplex(SUNComplexToCoeff(c[0]), A, B) ==
        SUN_ERR_NOT_IMPLEMENTED);
  CHECK(A_data[0] == original);
  original = B_data[0];
  CHECK(SUNMatScaleAddIComplex(SUNComplexToCoeff(c[0]), B) ==
        SUN_ERR_NOT_IMPLEMENTED);
  CHECK(B_data[0] == original);
  *A->ops = aops;
  *B->ops = bops;
  *x->ops = xops;
  *z[0]->ops = zops;
  N_VDestroy(tagged);
  return 0;
}

/* The generic local complex dot of a REAL build falls back to N_VDotProdLocal,
   which accepts a vector with only the real local slot (same format). With
   neither local slot, it records the error and returns NOT_IMPLEMENTED. */
static int test_local_dot_fallback(SUNContext ctx, N_Vector x, N_Vector y)
{
  N_Vector u = N_VClone(x), v = N_VClone(y);
  CHECK(u && v);
  N_VConst(2, u);
  N_VConst(3, v);
  v->ops->nvdotprodlocalcomplex = NULL;
  v->ops->nvdotprodlocalscalar  = NULL;
  const suncomplextype sentinel = SUN_CCONST(70.0, -80.0);
  suncomplextype result         = sentinel;

  CHECK(N_VDotProdLocalComplex(u, v, &result) == SUN_SUCCESS);
  CHECK(result == SUN_CCONST(6.0, 0.0));

  v->ops->nvdotprodlocalreal = NULL;
  result                     = sentinel;
  (void)SUNContext_GetLastError(ctx);
  CHECK(N_VDotProdLocalComplex(u, v, &result) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(result == sentinel);

  N_VDestroy(v);
  N_VDestroy(u);
  return 0;
}
#endif

static SUNErrCode custom_scale(SUNComplexCoefficient c, N_Vector x, N_Vector z)
{
  (void)x;
  (void)z;
  return c.re == SUN_RCONST(2.0) && c.im == SUN_RCONST(-5.0)
           ? SUN_ERR_OP_FAIL
           : SUN_ERR_ARG_CORRUPT;
}

static SUNErrCode custom_scale_add_i(SUNComplexCoefficient c, SUNMatrix A)
{
  (void)A;
  return c.re == SUN_RCONST(-3.0) && c.im == SUN_RCONST(4.0)
           ? SUN_ERR_OP_FAIL
           : SUN_ERR_ARG_CORRUPT;
}

static SUNErrCode custom_combination(int n, suncomplextype* c, N_Vector* X,
                                     N_Vector z)
{
  (void)z;
  return n == 2 && X[0] == X[1] && c[0] == SUN_CCONST(3.0, -4.0) &&
             c[1] == SUN_CCONST(-2.0, 5.0)
           ? SUN_ERR_OP_FAIL
           : SUN_ERR_ARG_CORRUPT;
}

static SUNErrCode custom_dot_failure(N_Vector x, N_Vector y, suncomplextype* dot)
{
  (void)x;
  (void)y;
  *dot = SUN_CCONST(1.0, 2.0);
  return SUN_ERR_OP_FAIL;
}

static SUNErrCode custom_allreduce(int n, N_Vector x, suncomplextype* values)
{
  if (n != 2 || values[0] != SUN_CCONST(3.0, -4.0) ||
      values[1] != SUN_CCONST(-2.0, 5.0))
  {
    return SUN_ERR_ARG_CORRUPT;
  }
  values[0] *= 2;
  values[1] *= 2;
  if (x->content) { return SUN_ERR_OP_FAIL; }
  return SUN_SUCCESS;
}

static int test_custom_ops(SUNContext ctx, N_Vector x)
{
  N_Vector v = N_VNewEmpty(ctx), w = N_VNewEmpty(ctx);
  SUNMatrix A = SUNMatNewEmpty(ctx), B = SUNMatNewEmpty(ctx);
  CHECK(v && w && A && B);
  CHECK(!v->ops->nvscalecomplex && !v->ops->nvdotprodcomplex &&
        !v->ops->nvlinearcombinationcomplex &&
        !v->ops->nvdotprodmultiallreducecomplex);
  CHECK(!A->ops->scaleaddicomplex);

  v->ops->nvscalecomplex                 = custom_scale;
  v->ops->nvdotprodcomplex               = custom_dot_failure;
  v->ops->nvlinearcombinationcomplex     = custom_combination;
  v->ops->nvdotprodmultiallreducecomplex = custom_allreduce;
  A->ops->scaleaddicomplex               = custom_scale_add_i;
  CHECK(N_VCopyOps(v, w) == SUN_SUCCESS);
  CHECK(SUNMatCopyOps(A, B) == SUN_SUCCESS);
  CHECK(w->ops->nvscalecomplex == custom_scale);
  CHECK(w->ops->nvdotprodcomplex == custom_dot_failure);
  CHECK(w->ops->nvlinearcombinationcomplex == custom_combination);
  CHECK(w->ops->nvdotprodmultiallreducecomplex == custom_allreduce);
  CHECK(B->ops->scaleaddicomplex == custom_scale_add_i);
  CHECK(N_VScaleComplex(SUNComplexCoeff(2.0, -5.0), x, w) == SUN_ERR_OP_FAIL);
  CHECK(SUNMatScaleAddIComplex(SUNComplexCoeff(-3.0, 4.0), B) == SUN_ERR_OP_FAIL);
  suncomplextype values[] = {SUN_CCONST(3.0, -4.0), SUN_CCONST(-2.0, 5.0)};
  N_Vector X[]            = {x, x};
  CHECK(N_VLinearCombinationComplex(2, values, X, w) == SUN_ERR_OP_FAIL);
  CHECK(N_VDotProdComplex(x, w, values) == SUN_ERR_OP_FAIL);
  CHECK(values[0] == SUN_CCONST(3.0, -4.0) && values[1] == SUN_CCONST(-2.0, 5.0));
  w->content = values;
  CHECK(N_VDotProdMultiAllReduceComplex(2, w, values) == SUN_ERR_OP_FAIL);
  CHECK(values[0] == SUN_CCONST(3.0, -4.0) && values[1] == SUN_CCONST(-2.0, 5.0));
  w->content = NULL;
  CHECK(N_VDotProdMultiAllReduceComplex(2, w, values) == SUN_SUCCESS);
  CHECK(values[0] == SUN_CCONST(6.0, -8.0) && values[1] == SUN_CCONST(-4.0, 10.0));

  SUNMatFreeEmpty(B);
  SUNMatFreeEmpty(A);
  N_VFreeEmpty(w);
  N_VFreeEmpty(v);
  return 0;
}

static void complex_failing_linearsum(sunscalartype a, N_Vector x,
                                      sunscalartype b, N_Vector y, N_Vector z)
{
  (void)a;
  (void)x;
  (void)b;
  (void)y;
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "injected failure",
                      SUN_ERR_ARG_INCOMPATIBLE, z->sunctx);
}

static void complex_failing_scale(sunscalartype c, N_Vector x, N_Vector z)
{
  (void)c;
  (void)x;
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "injected failure",
                      SUN_ERR_ARG_INCOMPATIBLE, z->sunctx);
}

static void complex_failing_const(sunscalartype c, N_Vector z)
{
  (void)c;
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "injected failure",
                      SUN_ERR_ARG_INCOMPATIBLE, z->sunctx);
}

static void complex_failing_addconst(N_Vector x, sunscalartype b, N_Vector z)
{
  (void)x;
  (void)b;
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "injected failure",
                      SUN_ERR_ARG_INCOMPATIBLE, z->sunctx);
}

static void silent_err_handler(int line, const char* func, const char* file,
                               const char* msg, SUNErrCode err_code,
                               void* err_user_data, SUNContext sunctx)
{
  (void)line;
  (void)func;
  (void)file;
  (void)msg;
  (void)err_code;
  (void)err_user_data;
  (void)sunctx;
}

static int test_security_guards(SUNContext ctx, N_Vector x, N_Vector y,
                                N_Vector* z)
{
  /* M9: Void fallback calls in sundials_nvector_complex.c must propagate
     last_err rather than silently returning SUN_SUCCESS. */
  CHECK(SUNContext_PushErrHandler(ctx, silent_err_handler, NULL) == SUN_SUCCESS);
  N_Vector fv = N_VNewEmpty(ctx);
  CHECK(fv);
  fv->ops->nvlinearsum = complex_failing_linearsum;
  fv->ops->nvscale     = complex_failing_scale;
  fv->ops->nvconst     = complex_failing_const;
  fv->ops->nvaddconst  = complex_failing_addconst;

  SUNComplexCoefficient one = SUNComplexCoeff(1.0, 0.0);
  CHECK(N_VLinearSumComplex(one, x, one, y, fv) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VScaleComplex(one, x, fv) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VConstComplex(one, fv) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VAddConstComplex(x, one, fv) == SUN_ERR_ARG_INCOMPATIBLE);
  (void)SUNContext_GetLastError(ctx);

  /* M10: Corrupt ops == NULL vectors must be rejected cleanly. */
  struct N_Vector_ no_ops = {.content = NULL, .ops = NULL, .sunctx = ctx};
  suncomplextype dot      = SUN_CCONST(0.0, 0.0);
  CHECK(N_VLinearSumComplex(one, &no_ops, one, y, z[0]) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VLinearSumComplex(one, x, one, &no_ops, z[0]) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VScaleComplex(one, &no_ops, z[0]) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VConstComplex(one, &no_ops) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VAddConstComplex(&no_ops, one, z[0]) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdComplex(&no_ops, y, &dot) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdLocalComplex(&no_ops, y, &dot) == SUN_ERR_ARG_CORRUPT);

  /* M10: Inner NULL sub-arrays and elements must be rejected in BOTH REAL and
     COMPLEX builds. Exercise the fallback path by clearing complex slots. */
  struct N_Vector_Ops_ xops = *x->ops, zops = *z[0]->ops;
  x->ops->nvdotprodmulticomplex             = NULL;
  x->ops->nvdotprodmultilocalcomplex        = NULL;
  x->ops->nvscaleaddmulticomplex            = NULL;
  x->ops->nvscaleaddmultivectorarraycomplex = NULL;
  z[0]->ops->nvlinearcombinationcomplex            = NULL;
  z[0]->ops->nvlinearsumvectorarraycomplex         = NULL;
  z[0]->ops->nvscalevectorarraycomplex             = NULL;
  z[0]->ops->nvconstvectorarraycomplex             = NULL;
  z[0]->ops->nvlinearcombinationvectorarraycomplex = NULL;

  suncomplextype c[2]  = {SUN_CCONST(1.0, 0.0), SUN_CCONST(2.0, 0.0)};
  suncomplextype out[2] = {SUN_CCONST(0.0, 0.0), SUN_CCONST(0.0, 0.0)};
  N_Vector good_row[2] = {x, y};
  N_Vector bad_row[2]  = {x, NULL};
  N_Vector bad_zrow[2] = {z[0], NULL};
  N_Vector* good_2d[2] = {good_row, good_row};
  N_Vector* null_row_2d[2]  = {good_row, NULL};
  N_Vector* null_elem_2d[2] = {good_row, bad_row};

  CHECK(N_VDotProdMultiComplex(2, x, bad_row, out) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdMultiLocalComplex(2, x, bad_row, out) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VLinearCombinationComplex(2, c, bad_row, z[0]) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VScaleAddMultiComplex(2, c, x, bad_row, good_row) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VScaleAddMultiComplex(2, c, x, good_row, bad_zrow) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VLinearSumVectorArrayComplex(2, one, bad_row, one, good_row, z) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VLinearSumVectorArrayComplex(2, one, good_row, one, bad_row, z) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VLinearSumVectorArrayComplex(2, one, good_row, one, good_row,
                                       bad_zrow) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VScaleVectorArrayComplex(2, c, bad_row, z) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VScaleVectorArrayComplex(2, c, good_row, bad_zrow) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VConstVectorArrayComplex(2, one, bad_zrow) == SUN_ERR_ARG_CORRUPT);

  CHECK(N_VScaleAddMultiVectorArrayComplex(2, 2, c, good_row, null_row_2d,
                                           good_2d) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VScaleAddMultiVectorArrayComplex(2, 2, c, good_row, good_2d,
                                           null_row_2d) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VScaleAddMultiVectorArrayComplex(2, 2, c, good_row, null_elem_2d,
                                           good_2d) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VScaleAddMultiVectorArrayComplex(2, 2, c, good_row, good_2d,
                                           null_elem_2d) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VScaleAddMultiVectorArrayComplex(2, 0, c, bad_row, NULL, NULL) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VLinearCombinationVectorArrayComplex(2, 2, c, null_row_2d, z) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VLinearCombinationVectorArrayComplex(2, 2, c, null_elem_2d, z) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VLinearCombinationVectorArrayComplex(2, 2, c, good_2d, bad_zrow) ==
        SUN_ERR_ARG_CORRUPT);

  *x->ops    = xops;
  *z[0]->ops = zops;
  N_VFreeEmpty(fv);
  CHECK(SUNContext_PopErrHandler(ctx) == SUN_SUCCESS);
  return 0;
}

int main(void)
{
  SUNContext ctx;
  CHECK(SUNContext_Create(SUN_COMM_NULL, &ctx) == SUN_SUCCESS);
  N_Vector x = N_VNew_Serial(1, ctx), y = N_VNew_Serial(1, ctx);
  N_Vector z[4];
  for (int i = 0; i < 4; ++i) { z[i] = N_VNew_Serial(1, ctx); }
  SUNMatrix A = SUNDenseMatrix(1, 1, ctx), B = SUNDenseMatrix(1, 1, ctx);
  CHECK(x && y && z[0] && z[1] && z[2] && z[3] && A && B);
  CHECK(test_arithmetic(x, y, z, A, B) == 0);
  (void)SUNContext_GetLastError(ctx);
  CHECK(test_dot_products(x, y) == 0);
  CHECK(N_VEnableScaleAddMulti_Serial(x, SUNTRUE) == SUN_SUCCESS);
  CHECK(N_VEnableLinearCombination_Serial(z[0], SUNTRUE) == SUN_SUCCESS);
  CHECK(test_arithmetic(x, y, z, A, B) == 0);
  (void)SUNContext_GetLastError(ctx);
  CHECK(N_VEnableFusedOps_Serial(x, SUNTRUE) == SUN_SUCCESS);
  CHECK(N_VEnableFusedOps_Serial(z[0], SUNTRUE) == SUN_SUCCESS);
  CHECK(test_arithmetic(x, y, z, A, B) == 0);
  (void)SUNContext_GetLastError(ctx);
  CHECK(test_dot_products(x, y) == 0);
  CHECK(test_custom_ops(ctx, x) == 0);
  CHECK(test_security_guards(ctx, x, y, z) == 0);
  (void)SUNContext_GetLastError(ctx);
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  CHECK(test_rejection(x, y, z, A, B) == 0);
  (void)SUNContext_GetLastError(ctx);
  CHECK(test_local_dot_fallback(ctx, x, y) == 0);
  (void)SUNContext_GetLastError(ctx);
#endif
  CHECK(test_complex_api_cpp(x, y, z[0], A, B) == 0);

  SUNMatDestroy(B);
  SUNMatDestroy(A);
  for (int i = 0; i < 4; ++i) { N_VDestroy(z[i]); }
  N_VDestroy(y);
  N_VDestroy(x);
  CHECK(SUNContext_Free(&ctx) == SUN_SUCCESS);
  return EXIT_SUCCESS;
}
