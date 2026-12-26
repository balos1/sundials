/* -----------------------------------------------------------------
 * SUNDIALS Copyright Start
 * Copyright (c) 2025-2026, Lawrence Livermore National Security,
 * University of Maryland Baltimore County, and the SUNDIALS contributors.
 * Copyright (c) 2013-2025, Lawrence Livermore National Security
 * and Southern Methodist University.
 * Copyright (c) 2002-2013, Lawrence Livermore National Security.
 * All rights reserved.
 *
 * See the top-level LICENSE and NOTICE files for details.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * SUNDIALS Copyright End
 * -----------------------------------------------------------------*/

#include <complex.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sundials/priv/sundials_context_impl.h>
#include <sundials/priv/sundials_errors_impl.h>
#include <sundials/sundials_math.h>
#include <sundials/sundials_nvector.h>

#include "sundials_precision_impl.h"

#define NV_COMPLEX_STACK_CAP 32

static SUNErrCode nvSaveClearErr(SUNContext sunctx)
{
  if (!sunctx) { return SUN_SUCCESS; }
  SUNErrCode saved = sunctx->last_err;
  sunctx->last_err = SUN_SUCCESS;
  return saved;
}

static SUNErrCode nvFinishVoidErr(SUNContext sunctx, SUNErrCode saved)
{
  if (!sunctx) { return SUN_SUCCESS; }
  SUNErrCode err = sunctx->last_err;
  if (err == SUN_SUCCESS) { sunctx->last_err = saved; }
  return err < 0 ? err : SUN_SUCCESS;
}

static int nvValidVec(N_Vector v) { return v && v->ops; }

static int nvValidArray(int nvec, N_Vector* X)
{
  if (nvec && !X) { return 0; }
  for (int i = 0; i < nvec; i++)
  {
    if (!nvValidVec(X[i])) { return 0; }
  }
  return 1;
}

static int nvValidArray2D(int nvec, int nsum, N_Vector** X)
{
  if (nsum && !X) { return 0; }
  for (int j = 0; j < nsum; j++)
  {
    if (!nvValidArray(nvec, X[j])) { return 0; }
  }
  return 1;
}

static SUNErrCode nvComplexErr(N_Vector owner, int line, const char* func,
                               const char* msg, SUNErrCode err)
{
  if (owner && owner->sunctx)
  {
    SUNHandleErrWithMsg(line, func, __FILE__, msg, err, owner->sunctx);
  }
  return err;
}

#define NV_COMPLEX_ERR(owner, msg, err) \
  nvComplexErr((owner), __LINE__, __func__, (msg), (err))

static SUNErrCode nvCheckCount(int count, size_t size)
{
  return count < 0 || (uintmax_t)count > SIZE_MAX / size ? SUN_ERR_ARG_OUTOFRANGE
                                                         : SUN_SUCCESS;
}

#if defined(SUNDIALS_SCALAR_TYPE_REAL)
/* Same rule as the solver checks: composites answer through
   nvhascomplexdata, so real composites of mixed formats are accepted and
   composites holding complex children are rejected. */
static int nvIsReal(N_Vector v)
{
  return v && v->ops && v->sunctx && !sunVectorHasComplexData(v);
}

static int nvRealArray(int nvec, N_Vector* X)
{
  if (nvec && !X) { return 0; }
  for (int i = 0; i < nvec; i++)
  {
    if (!nvIsReal(X[i])) { return 0; }
  }
  return 1;
}

static int nvRealArray2D(int nvec, int nsum, N_Vector** X)
{
  if (nsum && !X) { return 0; }
  for (int j = 0; j < nsum; j++)
  {
    if (!nvRealArray(nvec, X[j])) { return 0; }
  }
  return 1;
}

#define NV_REQUIRE_REAL(owner, condition)                                \
  do {                                                                   \
    if (!(condition))                                                    \
    {                                                                    \
      return NV_COMPLEX_ERR(                                             \
        (owner),                                                         \
        "Complex vector operation requires dedicated complex slot or "   \
        "registered real vector formats",                                \
        SUN_ERR_NOT_IMPLEMENTED);                                        \
    }                                                                    \
  }                                                                      \
  while (0)

static SUNErrCode nvCoefficient(SUNComplexCoefficient c, N_Vector owner,
                                const char* func, sunscalartype* out)
{
  if (c.im != SUN_RCONST(0.0))
  {
    return nvComplexErr(owner, __LINE__, func,
                        "Nonzero imaginary coefficient cannot be applied to "
                        "real vector storage",
                        SUN_ERR_ARG_INCOMPATIBLE);
  }
  *out = c.re;
  return SUN_SUCCESS;
}

static SUNErrCode nvCoefficients(int n, suncomplextype* c, N_Vector owner,
                                 const char* func, sunscalartype* stack_buf,
                                 int stack_cap, sunscalartype** coeffs)
{
  if (!n)
  {
    *coeffs = NULL;
    return SUN_SUCCESS;
  }
  for (int i = 0; i < n; i++)
  {
    if (SUN_CIMAG(c[i]) != SUN_RCONST(0.0))
    {
      return nvComplexErr(owner, __LINE__, func,
                          "Nonzero imaginary coefficient cannot be applied to "
                          "real vector storage",
                          SUN_ERR_ARG_INCOMPATIBLE);
    }
  }
  *coeffs = n <= stack_cap ? stack_buf : malloc((size_t)n * sizeof(**coeffs));
  if (!*coeffs) { return SUN_ERR_MALLOC_FAIL; }
  for (int i = 0; i < n; i++) { (*coeffs)[i] = SUN_CREAL(c[i]); }
  return SUN_SUCCESS;
}

static void nvFreeCoefficients(sunscalartype* coeffs, sunscalartype* stack_buf)
{
  if (coeffs && coeffs != stack_buf) { free(coeffs); }
}

/* C complex values have the representation of a two-element real array. */
static void nvStoreRealDot(suncomplextype* result, sunrealtype real)
{
  const sunrealtype parts[2] = {real, SUN_RCONST(0.0)};
  memcpy(result, parts, sizeof(parts));
}
#else
#define NV_REQUIRE_REAL(owner, condition) ((void)0)

static SUNErrCode nvCoefficient(SUNComplexCoefficient c, N_Vector owner,
                                const char* func, sunscalartype* out)
{
  (void)owner;
  (void)func;
  *out = SUNComplexFromCoeff(c);
  return SUN_SUCCESS;
}

static SUNErrCode nvCoefficients(int n, suncomplextype* c, N_Vector owner,
                                 const char* func, sunscalartype* stack_buf,
                                 int stack_cap, sunscalartype** coeffs)
{
  (void)n;
  (void)owner;
  (void)func;
  (void)stack_buf;
  (void)stack_cap;
  *coeffs = c;
  return SUN_SUCCESS;
}

static void nvFreeCoefficients(sunscalartype* coeffs, sunscalartype* stack_buf)
{
  (void)coeffs;
  (void)stack_buf;
}
#endif

SUNErrCode N_VLinearSumComplex(SUNComplexCoefficient a, N_Vector x,
                               SUNComplexCoefficient b, N_Vector y, N_Vector z)
{
  if (!nvValidVec(x) || !nvValidVec(y) || !nvValidVec(z))
  {
    return SUN_ERR_ARG_CORRUPT;
  }
  if (z->ops->nvlinearsumcomplex)
  {
    return z->ops->nvlinearsumcomplex(a, x, b, y, z);
  }
  NV_REQUIRE_REAL(z, nvIsReal(x) && nvIsReal(y) && nvIsReal(z));
  if (!z->ops->nvlinearsum)
  {
    return NV_COMPLEX_ERR(z, "N_VLinearSum is not implemented",
                          SUN_ERR_NOT_IMPLEMENTED);
  }
  sunscalartype sa, sb;
  SUNErrCode err = nvCoefficient(a, z, __func__, &sa);
  if (err != SUN_SUCCESS) { return err; }
  err = nvCoefficient(b, z, __func__, &sb);
  if (err != SUN_SUCCESS) { return err; }
  SUNErrCode saved = nvSaveClearErr(z->sunctx);
  N_VLinearSum(sa, x, sb, y, z);
  return nvFinishVoidErr(z->sunctx, saved);
}

SUNErrCode N_VScaleComplex(SUNComplexCoefficient c, N_Vector x, N_Vector z)
{
  if (!nvValidVec(x) || !nvValidVec(z)) { return SUN_ERR_ARG_CORRUPT; }
  if (z->ops->nvscalecomplex) { return z->ops->nvscalecomplex(c, x, z); }
  NV_REQUIRE_REAL(z, nvIsReal(x) && nvIsReal(z));
  if (!z->ops->nvscale)
  {
    return NV_COMPLEX_ERR(z, "N_VScale is not implemented",
                          SUN_ERR_NOT_IMPLEMENTED);
  }
  sunscalartype sc;
  SUNErrCode err = nvCoefficient(c, z, __func__, &sc);
  if (err != SUN_SUCCESS) { return err; }
  SUNErrCode saved = nvSaveClearErr(z->sunctx);
  N_VScale(sc, x, z);
  return nvFinishVoidErr(z->sunctx, saved);
}

SUNErrCode N_VConstComplex(SUNComplexCoefficient c, N_Vector z)
{
  if (!nvValidVec(z)) { return SUN_ERR_ARG_CORRUPT; }
  if (z->ops->nvconstcomplex) { return z->ops->nvconstcomplex(c, z); }
  NV_REQUIRE_REAL(z, nvIsReal(z));
  if (!z->ops->nvconst)
  {
    return NV_COMPLEX_ERR(z, "N_VConst is not implemented",
                          SUN_ERR_NOT_IMPLEMENTED);
  }
  sunscalartype sc;
  SUNErrCode err = nvCoefficient(c, z, __func__, &sc);
  if (err != SUN_SUCCESS) { return err; }
  SUNErrCode saved = nvSaveClearErr(z->sunctx);
  N_VConst(sc, z);
  return nvFinishVoidErr(z->sunctx, saved);
}

SUNErrCode N_VAddConstComplex(N_Vector x, SUNComplexCoefficient b, N_Vector z)
{
  if (!nvValidVec(x) || !nvValidVec(z)) { return SUN_ERR_ARG_CORRUPT; }
  if (z->ops->nvaddconstcomplex) { return z->ops->nvaddconstcomplex(x, b, z); }
  NV_REQUIRE_REAL(z, nvIsReal(x) && nvIsReal(z));
  if (!z->ops->nvaddconst)
  {
    return NV_COMPLEX_ERR(z, "N_VAddConst is not implemented",
                          SUN_ERR_NOT_IMPLEMENTED);
  }
  sunscalartype sb;
  SUNErrCode err = nvCoefficient(b, z, __func__, &sb);
  if (err != SUN_SUCCESS) { return err; }
  SUNErrCode saved = nvSaveClearErr(z->sunctx);
  N_VAddConst(x, sb, z);
  return nvFinishVoidErr(z->sunctx, saved);
}

static SUNErrCode nvDotComplex(N_Vector x, N_Vector y, suncomplextype* result,
                               int local)
{
  if (!nvValidVec(x) || !nvValidVec(y) || !result)
  {
    return SUN_ERR_ARG_CORRUPT;
  }
  SUNErrCode (*op)(N_Vector, N_Vector, suncomplextype*) =
    local ? y->ops->nvdotprodlocalcomplex : y->ops->nvdotprodcomplex;
  if (op)
  {
    suncomplextype value;
    SUNErrCode err = op(x, y, &value);
    if (err == SUN_SUCCESS) { *result = value; }
    return err;
  }

  NV_REQUIRE_REAL(y, nvIsReal(x) && nvIsReal(y));
  sunscalartype value;
  SUNErrCode err = local ? N_VDotProdLocal(x, y, &value)
                         : N_VDotProd(x, y, &value);
  if (err == SUN_SUCCESS)
  {
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
    nvStoreRealDot(result, value);
#else
    *result = value;
#endif
  }
  return err;
}

SUNErrCode N_VDotProdComplex(N_Vector x, N_Vector y, suncomplextype* result)
{
  return nvDotComplex(x, y, result, 0);
}

SUNErrCode N_VDotProdLocalComplex(N_Vector x, N_Vector y, suncomplextype* result)
{
  return nvDotComplex(x, y, result, 1);
}

static SUNErrCode nvDotMultiComplex(int nvec, N_Vector x, N_Vector* Y,
                                    suncomplextype* result, int local)
{
  SUNErrCode err = nvCheckCount(nvec, sizeof(*result));
  if (err != SUN_SUCCESS) { return err; }
  if (!nvValidVec(x) || (nvec && (!nvValidArray(nvec, Y) || !result)))
  {
    return SUN_ERR_ARG_CORRUPT;
  }

  SUNErrCode (*op)(int, N_Vector, N_Vector*, suncomplextype*) =
    local ? x->ops->nvdotprodmultilocalcomplex : x->ops->nvdotprodmulticomplex;
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  if (!op)
  {
    NV_REQUIRE_REAL(x, nvIsReal(x) && nvRealArray(nvec, Y));
    sunscalartype stack_buf[NV_COMPLEX_STACK_CAP];
    sunscalartype* scratch = nvec <= NV_COMPLEX_STACK_CAP
                               ? stack_buf
                               : malloc((size_t)nvec * sizeof(*scratch));
    if (!scratch) { return SUN_ERR_MALLOC_FAIL; }
    err = local ? N_VDotProdMultiLocal(nvec, x, Y, scratch)
                : N_VDotProdMulti(nvec, x, Y, scratch);
    if (err == SUN_SUCCESS)
    {
      for (int i = 0; i < nvec; i++) { nvStoreRealDot(&result[i], scratch[i]); }
    }
    if (scratch != stack_buf) { free(scratch); }
    return err;
  }
#else
  if (!op) { op = local ? N_VDotProdMultiLocal : N_VDotProdMulti; }
#endif

  suncomplextype stack_buf[NV_COMPLEX_STACK_CAP];
  suncomplextype* scratch = nvec <= NV_COMPLEX_STACK_CAP
                              ? stack_buf
                              : malloc((size_t)nvec * sizeof(*scratch));
  if (!scratch) { return SUN_ERR_MALLOC_FAIL; }
  err = op(nvec, x, Y, scratch);
  if (nvec && err == SUN_SUCCESS)
  {
    memcpy(result, scratch, (size_t)nvec * sizeof(*result));
  }
  if (scratch != stack_buf) { free(scratch); }
  return err;
}

SUNErrCode N_VDotProdMultiComplex(int nvec, N_Vector x, N_Vector* Y,
                                  suncomplextype* result)
{
  return nvDotMultiComplex(nvec, x, Y, result, 0);
}

SUNErrCode N_VDotProdMultiLocalComplex(int nvec, N_Vector x, N_Vector* Y,
                                       suncomplextype* result)
{
  return nvDotMultiComplex(nvec, x, Y, result, 1);
}

SUNErrCode N_VDotProdMultiAllReduceComplex(int nvec, N_Vector x,
                                           suncomplextype* sum)
{
  SUNErrCode err = nvCheckCount(nvec, sizeof(*sum));
  if (err != SUN_SUCCESS) { return err; }
  if (!x || !x->ops || (nvec && !sum)) { return SUN_ERR_ARG_CORRUPT; }

  size_t size = (size_t)nvec * sizeof(*sum);
  SUNErrCode (*op)(int, N_Vector,
                   suncomplextype*) = x->ops->nvdotprodmultiallreducecomplex;
  if (!op)
  {
    NV_REQUIRE_REAL(x, nvIsReal(x));
    if (!x->ops->nvdotprodmultiallreduce)
    {
      return NV_COMPLEX_ERR(x, "N_VDotProdMultiAllReduce is not implemented",
                            SUN_ERR_NOT_IMPLEMENTED);
    }
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
    /* Another rank may contribute an imaginary part even if this rank has
       none. All ranks must reduce two real values per complex entry. */
    if (nvec > INT_MAX / 2) { return SUN_ERR_ARG_OUTOFRANGE; }
    sunscalartype stack_buf[2 * NV_COMPLEX_STACK_CAP];
    sunscalartype* scratch = nvec <= NV_COMPLEX_STACK_CAP ? stack_buf
                                                          : malloc(size);
    if (!scratch) { return SUN_ERR_MALLOC_FAIL; }
    if (nvec) { memcpy(scratch, sum, size); }
    err = N_VDotProdMultiAllReduce(2 * nvec, x, scratch);
    if (nvec && err == SUN_SUCCESS) { memcpy(sum, scratch, size); }
    if (scratch != stack_buf) { free(scratch); }
    return err;
#else
    op = N_VDotProdMultiAllReduce;
#endif
  }

  suncomplextype stack_buf[NV_COMPLEX_STACK_CAP];
  suncomplextype* scratch = nvec <= NV_COMPLEX_STACK_CAP ? stack_buf
                                                         : malloc(size);
  if (!scratch) { return SUN_ERR_MALLOC_FAIL; }
  if (nvec) { memcpy(scratch, sum, size); }
  err = op(nvec, x, scratch);
  if (nvec && err == SUN_SUCCESS) { memcpy(sum, scratch, size); }
  if (scratch != stack_buf) { free(scratch); }
  return err;
}

SUNErrCode N_VLinearCombinationComplex(int nvec, suncomplextype* c, N_Vector* X,
                                       N_Vector z)
{
  SUNErrCode err = nvCheckCount(nvec, sizeof(*c));
  if (err != SUN_SUCCESS) { return err; }
  if (!z || !z->ops) { return SUN_ERR_ARG_CORRUPT; }
  if (z->ops->nvlinearcombinationcomplex)
  {
    return z->ops->nvlinearcombinationcomplex(nvec, c, X, z);
  }
  if (!nvec) { return SUN_ERR_ARG_OUTOFRANGE; }
  if (!c || !nvValidArray(nvec, X)) { return SUN_ERR_ARG_CORRUPT; }
  NV_REQUIRE_REAL(z, nvIsReal(z) && nvRealArray(nvec, X));
  if (!z->ops->nvlinearcombination &&
      (!z->ops->nvscale || (nvec > 1 && !z->ops->nvlinearsum)))
  {
    return NV_COMPLEX_ERR(z, "N_VLinearCombination is not implemented",
                          SUN_ERR_NOT_IMPLEMENTED);
  }
  sunscalartype stack_buf[NV_COMPLEX_STACK_CAP];
  sunscalartype* coeffs = NULL;
  err = nvCoefficients(nvec, c, z, __func__, stack_buf, NV_COMPLEX_STACK_CAP,
                       &coeffs);
  if (err != SUN_SUCCESS) { return err; }
  err = N_VLinearCombination(nvec, coeffs, X, z);
  nvFreeCoefficients(coeffs, stack_buf);
  return err;
}

SUNErrCode N_VScaleAddMultiComplex(int nvec, suncomplextype* a, N_Vector x,
                                   N_Vector* Y, N_Vector* Z)
{
  SUNErrCode err = nvCheckCount(nvec, sizeof(*a));
  if (err != SUN_SUCCESS) { return err; }
  if (!x || !x->ops) { return SUN_ERR_ARG_CORRUPT; }
  if (x->ops->nvscaleaddmulticomplex)
  {
    return x->ops->nvscaleaddmulticomplex(nvec, a, x, Y, Z);
  }
  if (nvec && (!a || !nvValidArray(nvec, Y) || !nvValidArray(nvec, Z)))
  {
    return SUN_ERR_ARG_CORRUPT;
  }
  NV_REQUIRE_REAL(x,
                  nvIsReal(x) && nvRealArray(nvec, Y) && nvRealArray(nvec, Z));
  if (nvec && !x->ops->nvscaleaddmulti && !x->ops->nvlinearsum)
  {
    return NV_COMPLEX_ERR(x, "N_VScaleAddMulti is not implemented",
                          SUN_ERR_NOT_IMPLEMENTED);
  }
  sunscalartype stack_buf[NV_COMPLEX_STACK_CAP];
  sunscalartype* coeffs = NULL;
  err = nvCoefficients(nvec, a, x, __func__, stack_buf, NV_COMPLEX_STACK_CAP,
                       &coeffs);
  if (err != SUN_SUCCESS) { return err; }
  err = N_VScaleAddMulti(nvec, coeffs, x, Y, Z);
  nvFreeCoefficients(coeffs, stack_buf);
  return err;
}

SUNErrCode N_VLinearSumVectorArrayComplex(int nvec, SUNComplexCoefficient a,
                                          N_Vector* X, SUNComplexCoefficient b,
                                          N_Vector* Y, N_Vector* Z)
{
  SUNErrCode err = nvCheckCount(nvec, sizeof(*Z));
  if (err != SUN_SUCCESS || !nvec) { return err; }
  if (!X || !Y || !Z || !Z[0] || !Z[0]->ops) { return SUN_ERR_ARG_CORRUPT; }
  N_Vector z = Z[0];
  if (z->ops->nvlinearsumvectorarraycomplex)
  {
    return z->ops->nvlinearsumvectorarraycomplex(nvec, a, X, b, Y, Z);
  }
  if (!nvValidArray(nvec, X) || !nvValidArray(nvec, Y) ||
      !nvValidArray(nvec, Z))
  {
    return SUN_ERR_ARG_CORRUPT;
  }
  NV_REQUIRE_REAL(z, nvRealArray(nvec, X) && nvRealArray(nvec, Y) &&
                       nvRealArray(nvec, Z));
  if (!z->ops->nvlinearsumvectorarray && !z->ops->nvlinearsum)
  {
    return NV_COMPLEX_ERR(z, "N_VLinearSumVectorArray is not implemented",
                          SUN_ERR_NOT_IMPLEMENTED);
  }
  sunscalartype sa, sb;
  err = nvCoefficient(a, z, __func__, &sa);
  if (err != SUN_SUCCESS) { return err; }
  err = nvCoefficient(b, z, __func__, &sb);
  if (err != SUN_SUCCESS) { return err; }
  return N_VLinearSumVectorArray(nvec, sa, X, sb, Y, Z);
}

SUNErrCode N_VScaleVectorArrayComplex(int nvec, suncomplextype* c, N_Vector* X,
                                      N_Vector* Z)
{
  SUNErrCode err = nvCheckCount(nvec, sizeof(*c));
  if (err != SUN_SUCCESS || !nvec) { return err; }
  if (!Z || !Z[0] || !Z[0]->ops) { return SUN_ERR_ARG_CORRUPT; }
  N_Vector z = Z[0];
  if (z->ops->nvscalevectorarraycomplex)
  {
    return z->ops->nvscalevectorarraycomplex(nvec, c, X, Z);
  }
  if (!c || !nvValidArray(nvec, X) || !nvValidArray(nvec, Z))
  {
    return SUN_ERR_ARG_CORRUPT;
  }
  NV_REQUIRE_REAL(z, nvRealArray(nvec, X) && nvRealArray(nvec, Z));
  if (!z->ops->nvscalevectorarray && !z->ops->nvscale)
  {
    return NV_COMPLEX_ERR(z, "N_VScaleVectorArray is not implemented",
                          SUN_ERR_NOT_IMPLEMENTED);
  }
  sunscalartype stack_buf[NV_COMPLEX_STACK_CAP];
  sunscalartype* coeffs = NULL;
  err = nvCoefficients(nvec, c, z, __func__, stack_buf, NV_COMPLEX_STACK_CAP,
                       &coeffs);
  if (err != SUN_SUCCESS) { return err; }
  err = N_VScaleVectorArray(nvec, coeffs, X, Z);
  nvFreeCoefficients(coeffs, stack_buf);
  return err;
}

SUNErrCode N_VConstVectorArrayComplex(int nvec, SUNComplexCoefficient c,
                                      N_Vector* Z)
{
  SUNErrCode err = nvCheckCount(nvec, sizeof(*Z));
  if (err != SUN_SUCCESS || !nvec) { return err; }
  if (!Z || !Z[0] || !Z[0]->ops) { return SUN_ERR_ARG_CORRUPT; }
  N_Vector z = Z[0];
  if (z->ops->nvconstvectorarraycomplex)
  {
    return z->ops->nvconstvectorarraycomplex(nvec, c, Z);
  }
  if (!nvValidArray(nvec, Z)) { return SUN_ERR_ARG_CORRUPT; }
  NV_REQUIRE_REAL(z, nvRealArray(nvec, Z));
  if (!z->ops->nvconstvectorarray && !z->ops->nvconst)
  {
    return NV_COMPLEX_ERR(z, "N_VConstVectorArray is not implemented",
                          SUN_ERR_NOT_IMPLEMENTED);
  }
  sunscalartype sc;
  err = nvCoefficient(c, z, __func__, &sc);
  if (err != SUN_SUCCESS) { return err; }
  return N_VConstVectorArray(nvec, sc, Z);
}

SUNErrCode N_VScaleAddMultiVectorArrayComplex(int nvec, int nsum,
                                              suncomplextype* a, N_Vector* X,
                                              N_Vector** Y, N_Vector** Z)
{
  SUNErrCode err = nvCheckCount(nvec, sizeof(*X));
  if (err != SUN_SUCCESS) { return err; }
  err = nvCheckCount(nsum, sizeof(*a));
  if (err != SUN_SUCCESS || !nvec) { return err; }
  if (!X || !X[0] || !X[0]->ops) { return SUN_ERR_ARG_CORRUPT; }
  N_Vector x = X[0];
  if (x->ops->nvscaleaddmultivectorarraycomplex)
  {
    return x->ops->nvscaleaddmultivectorarraycomplex(nvec, nsum, a, X, Y, Z);
  }
  if (!nsum)
  {
    if (!nvValidArray(nvec, X)) { return SUN_ERR_ARG_CORRUPT; }
    NV_REQUIRE_REAL(x, nvRealArray(nvec, X));
    return SUN_SUCCESS;
  }
  if (!a || !nvValidArray(nvec, X) || !nvValidArray2D(nvec, nsum, Y) ||
      !nvValidArray2D(nvec, nsum, Z))
  {
    return SUN_ERR_ARG_CORRUPT;
  }
  NV_REQUIRE_REAL(x, nvRealArray(nvec, X) && nvRealArray2D(nvec, nsum, Y) &&
                       nvRealArray2D(nvec, nsum, Z));
  if (!x->ops->nvscaleaddmultivectorarray && !x->ops->nvscaleaddmulti &&
      !x->ops->nvlinearsum)
  {
    return NV_COMPLEX_ERR(x, "N_VScaleAddMultiVectorArray is not implemented",
                          SUN_ERR_NOT_IMPLEMENTED);
  }

  /* The regular wrapper does not check its column scratch allocations. */
  N_Vector* columns = NULL;
  if (!x->ops->nvscaleaddmultivectorarray && x->ops->nvscaleaddmulti)
  {
    err = nvCheckCount(nsum, 2 * sizeof(*columns));
    if (err != SUN_SUCCESS) { return err; }
    columns = malloc((size_t)nsum * 2 * sizeof(*columns));
    if (!columns) { return SUN_ERR_MALLOC_FAIL; }
  }
  sunscalartype stack_buf[NV_COMPLEX_STACK_CAP];
  sunscalartype* coeffs = NULL;
  err = nvCoefficients(nsum, a, x, __func__, stack_buf, NV_COMPLEX_STACK_CAP,
                       &coeffs);
  if (err == SUN_SUCCESS)
  {
    if (columns)
    {
      N_Vector* outputs = columns + nsum;
      for (int i = 0; i < nvec && err == SUN_SUCCESS; i++)
      {
        for (int j = 0; j < nsum; j++)
        {
          columns[j] = Y[j][i];
          outputs[j] = Z[j][i];
        }
        err = x->ops->nvscaleaddmulti(nsum, coeffs, X[i], columns, outputs);
      }
    }
    else { err = N_VScaleAddMultiVectorArray(nvec, nsum, coeffs, X, Y, Z); }
    nvFreeCoefficients(coeffs, stack_buf);
  }
  free(columns);
  return err;
}

SUNErrCode N_VLinearCombinationVectorArrayComplex(int nvec, int nsum,
                                                  suncomplextype* c,
                                                  N_Vector** X, N_Vector* Z)
{
  SUNErrCode err = nvCheckCount(nvec, sizeof(*Z));
  if (err != SUN_SUCCESS) { return err; }
  err = nvCheckCount(nsum, sizeof(*c));
  if (err != SUN_SUCCESS || !nvec) { return err; }
  if (!Z || !Z[0] || !Z[0]->ops) { return SUN_ERR_ARG_CORRUPT; }
  N_Vector z = Z[0];
  if (z->ops->nvlinearcombinationvectorarraycomplex)
  {
    return z->ops->nvlinearcombinationvectorarraycomplex(nvec, nsum, c, X, Z);
  }
  if (!nsum) { return SUN_ERR_ARG_OUTOFRANGE; }
  if (!c || !nvValidArray2D(nvec, nsum, X) || !nvValidArray(nvec, Z))
  {
    return SUN_ERR_ARG_CORRUPT;
  }
  NV_REQUIRE_REAL(z, nvRealArray2D(nvec, nsum, X) && nvRealArray(nvec, Z));
  if (!z->ops->nvlinearcombinationvectorarray && !z->ops->nvlinearcombination &&
      (!z->ops->nvscale || (nsum > 1 && !z->ops->nvlinearsum)))
  {
    return NV_COMPLEX_ERR(z,
                          "N_VLinearCombinationVectorArray is not implemented",
                          SUN_ERR_NOT_IMPLEMENTED);
  }

  N_Vector* column = NULL;
  if (!z->ops->nvlinearcombinationvectorarray && z->ops->nvlinearcombination)
  {
    err = nvCheckCount(nsum, sizeof(*column));
    if (err != SUN_SUCCESS) { return err; }
    column = malloc((size_t)nsum * sizeof(*column));
    if (!column) { return SUN_ERR_MALLOC_FAIL; }
  }
  sunscalartype stack_buf[NV_COMPLEX_STACK_CAP];
  sunscalartype* coeffs = NULL;
  err = nvCoefficients(nsum, c, z, __func__, stack_buf, NV_COMPLEX_STACK_CAP,
                       &coeffs);
  if (err == SUN_SUCCESS)
  {
    if (column)
    {
      for (int i = 0; i < nvec && err == SUN_SUCCESS; i++)
      {
        for (int j = 0; j < nsum; j++) { column[j] = X[j][i]; }
        err = z->ops->nvlinearcombination(nsum, coeffs, column, Z[i]);
      }
    }
    else { err = N_VLinearCombinationVectorArray(nvec, nsum, coeffs, X, Z); }
    nvFreeCoefficients(coeffs, stack_buf);
  }
  free(column);
  return err;
}
