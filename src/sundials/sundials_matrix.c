/* -----------------------------------------------------------------
 * Programmer(s): Daniel Reynolds @ UMBC
 *                David J. Gardner, Carol S. Woodward, and
 *                Slaven Peles @ LLNL
 * -----------------------------------------------------------------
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
 * -----------------------------------------------------------------
 * This is the implementation file for a generic SUNMATRIX package.
 * It contains the implementation of the SUNMatrix operations listed
 * in sundials_matrix.h
 * -----------------------------------------------------------------*/

#include "sundials/sundials_matrix.h"

#include <stdio.h>
#include <stdlib.h>
#include <sundials/priv/sundials_errors_impl.h>
#include <sundials/sundials_core.h>
#include <sundials/sundials_math.h>

#include "sundials/sundials_errors.h"
#include "sundials/sundials_types.h"
#include "sundials_precision_impl.h"

#if defined(SUNDIALS_ENABLE_PROFILING) && !defined(SUNDIALS_CALIPER_ENABLED)
static SUNProfiler getSUNProfiler(SUNMatrix A) { return (A->sunctx->profiler); }
#endif

/* -----------------------------------------------------------------
 * Create a new empty SUNMatrix object
 * ----------------------------------------------------------------- */

SUNMatrix SUNMatNewEmpty(SUNContext sunctx)
{
  if (sunctx == NULL) { return NULL; }

  SUNFunctionBegin(sunctx);
  SUNMatrix A;
  SUNMatrix_Ops ops;

  /* create matrix object */
  A = (SUNMatrix)malloc(sizeof *A);
  if (A == NULL)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Memory allocation failed", SUN_ERR_MALLOC_FAIL,
                        SUNCTX_);
    return NULL;
  }

  /* create matrix ops structure, zero-initializing all operation slots */
  ops = (SUNMatrix_Ops)calloc(1, sizeof *ops);
  if (ops == NULL)
  {
    free(A);
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Memory allocation failed", SUN_ERR_MALLOC_FAIL,
                        SUNCTX_);
    return NULL;
  }

  /* initialize operations to NULL */
  ops->getid                    = NULL;
  ops->clone                    = NULL;
  ops->destroy                  = NULL;
  ops->zero                     = NULL;
  ops->copy                     = NULL;
  ops->scaleadd                 = NULL;
  ops->scaleaddi                = NULL;
  ops->matvecsetup              = NULL;
  ops->matvec                   = NULL;
  ops->mathermitiantransposevec = NULL;
  ops->getprecision             = NULL;
  ops->clonewithprecision       = NULL;
  ops->convert                  = NULL;
  ops->getdataraw               = NULL;
  ops->scaleaddcomplex          = NULL;
  ops->scaleaddicomplex         = NULL;
  ops->supportsprecision        = NULL;

  /* attach ops and initialize content to NULL */
  A->ops     = ops;
  A->content = NULL;
  A->sunctx  = sunctx;

  return (A);
}

/* -----------------------------------------------------------------
 * Free a generic SUNMatrix (assumes content is already empty)
 * ----------------------------------------------------------------- */

void SUNMatFreeEmpty(SUNMatrix A)
{
  if (A == NULL) { return; }

  /* free non-NULL ops structure */
  if (A->ops) { free(A->ops); }
  A->ops = NULL;

  /* free overall SUNMatrix object and return */
  free(A);
  return;
}

/* -----------------------------------------------------------------
 * Copy a matrix 'ops' structure
 * -----------------------------------------------------------------*/

SUNErrCode SUNMatCopyOps(SUNMatrix A, SUNMatrix B)
{
  SUNFunctionBegin(A->sunctx);
  /* Check that ops structures exist */
  SUNAssert(A && A->ops, SUN_ERR_ARG_CORRUPT);
  SUNAssert(B && B->ops, SUN_ERR_ARG_CORRUPT);

  /* Copy ops from A to B */
  *B->ops = *A->ops;
  return (0);
}

/* -----------------------------------------------------------------
 * Functions in the 'ops' structure
 * ----------------------------------------------------------------- */

SUNMatrix_ID SUNMatGetID(SUNMatrix A)
{
  SUNMatrix_ID id;
  id = A->ops->getid(A);
  return (id);
}

SUNMatrix SUNMatClone(SUNMatrix A)
{
  SUNMatrix B = NULL;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(A));
  B = A->ops->clone(A);
  if (B) { B->sunctx = A->sunctx; }
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(A));
  return (B);
}

void SUNMatDestroy(SUNMatrix A)
{
  if (A == NULL) { return; }

  /* if the destroy operation exists use it */
  if (A->ops)
  {
    if (A->ops->destroy)
    {
      A->ops->destroy(A);
      return;
    }
  }

  /* if we reach this point, either ops == NULL or destroy == NULL,
     try to cleanup by freeing the content, ops, and matrix */
  if (A->content)
  {
    free(A->content);
    A->content = NULL;
  }
  if (A->ops)
  {
    free(A->ops);
    A->ops = NULL;
  }
  free(A);
  A = NULL;

  return;
}

SUNErrCode SUNMatZero(SUNMatrix A)
{
  SUNErrCode ier;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(A));
  ier = A->ops->zero(A);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(A));
  return (ier);
}

SUNErrCode SUNMatCopy(SUNMatrix A, SUNMatrix B)
{
  SUNErrCode ier;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(A));
  ier = A->ops->copy(A, B);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(A));
  return (ier);
}

SUNErrCode SUNMatScaleAdd(sunscalartype c, SUNMatrix A, SUNMatrix B)
{
  SUNErrCode ier;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(A));
  ier = A->ops->scaleadd(c, A, B);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(A));
  return (ier);
}

SUNErrCode SUNMatScaleAddI(sunscalartype c, SUNMatrix A)
{
  SUNErrCode ier;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(A));
  ier = A->ops->scaleaddi(c, A);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(A));
  return (ier);
}

#if defined(SUNDIALS_SCALAR_TYPE_REAL)
static sunbooleantype sunMatHasRealPrecision(SUNMatrix A)
{
  const SUNPrecisionDescriptor* desc =
    SUNPrecision_GetDescriptor(A->sunctx, SUNMatGetPrecision(A));
  return desc && desc->domain == SUN_PRECISION_DOMAIN_REAL;
}
#endif

SUNErrCode SUNMatScaleAddComplex(SUNComplexCoefficient c, SUNMatrix A, SUNMatrix B)
{
  if (!A || !A->ops || !A->sunctx || !B || !B->ops || !B->sunctx)
  {
    return SUN_ERR_ARG_CORRUPT;
  }
  if (A->ops->scaleaddcomplex) { return A->ops->scaleaddcomplex(c, A, B); }
  if (!A->ops->scaleadd)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "SUNMatScaleAdd is not implemented",
                        SUN_ERR_NOT_IMPLEMENTED, A->sunctx);
    return SUN_ERR_NOT_IMPLEMENTED;
  }
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  if (!sunMatHasRealPrecision(A) || !sunMatHasRealPrecision(B))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Complex matrix operation requires dedicated complex "
                        "slot or registered real matrix formats",
                        SUN_ERR_NOT_IMPLEMENTED, A->sunctx);
    return SUN_ERR_NOT_IMPLEMENTED;
  }
  if (c.im != SUN_RCONST(0.0))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Nonzero imaginary coefficient cannot be applied to "
                        "real matrix storage",
                        SUN_ERR_ARG_INCOMPATIBLE, A->sunctx);
    return SUN_ERR_ARG_INCOMPATIBLE;
  }
  return SUNMatScaleAdd(c.re, A, B);
#else
  return SUNMatScaleAdd(SUNComplexFromCoeff(c), A, B);
#endif
}

SUNErrCode SUNMatScaleAddIComplex(SUNComplexCoefficient c, SUNMatrix A)
{
  if (!A || !A->ops || !A->sunctx) { return SUN_ERR_ARG_CORRUPT; }
  if (A->ops->scaleaddicomplex) { return A->ops->scaleaddicomplex(c, A); }
  if (!A->ops->scaleaddi)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "SUNMatScaleAddI is not implemented",
                        SUN_ERR_NOT_IMPLEMENTED, A->sunctx);
    return SUN_ERR_NOT_IMPLEMENTED;
  }
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  if (!sunMatHasRealPrecision(A))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Complex matrix operation requires dedicated complex "
                        "slot or registered real matrix formats",
                        SUN_ERR_NOT_IMPLEMENTED, A->sunctx);
    return SUN_ERR_NOT_IMPLEMENTED;
  }
  if (c.im != SUN_RCONST(0.0))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Nonzero imaginary coefficient cannot be applied to "
                        "real matrix storage",
                        SUN_ERR_ARG_INCOMPATIBLE, A->sunctx);
    return SUN_ERR_ARG_INCOMPATIBLE;
  }
  return SUNMatScaleAddI(c.re, A);
#else
  return SUNMatScaleAddI(SUNComplexFromCoeff(c), A);
#endif
}

SUNErrCode SUNMatMatvecSetup(SUNMatrix A)
{
  SUNErrCode ier = SUN_SUCCESS;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(A));
  if (A->ops->matvecsetup) { ier = A->ops->matvecsetup(A); }
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(A));
  return (ier);
}

SUNErrCode SUNMatMatvec(SUNMatrix A, N_Vector x, N_Vector y)
{
  SUNErrCode ier;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(A));
  ier = A->ops->matvec(A, x, y);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(A));
  return (ier);
}

SUNErrCode SUNMatHermitianTransposeVec(SUNMatrix A, N_Vector x, N_Vector y)
{
  SUNErrCode ier;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(A));
  if (A->ops->mathermitiantransposevec)
  {
    ier = A->ops->mathermitiantransposevec(A, x, y);
  }
  else { ier = SUN_ERR_NOT_IMPLEMENTED; }
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(A));
  return (ier);
}

SUNPrecision SUNMatGetPrecision(SUNMatrix A)
{
  if (!A || !A->ops || !A->sunctx) { return SUN_PRECISION_NONE; }
  if (A->ops->getprecision) { return A->ops->getprecision(A); }
  return SUN_PRECISION_WORKING;
}

sunbooleantype SUNMatSupportsPrecision(SUNMatrix A, SUNPrecision precision)
{
  if (!A || !A->ops || !A->sunctx) { return SUNFALSE; }
  if (precision == SUN_PRECISION_NONE ||
      precision == SUN_PRECISION_COMPOSITE ||
      !SUNPrecision_GetDescriptor(A->sunctx, precision))
  {
    return SUNFALSE;
  }
  if (A->ops->supportsprecision)
  {
    return A->ops->supportsprecision(A, precision);
  }
  return (precision == SUNMatGetPrecision(A)) ? SUNTRUE : SUNFALSE;
}

SUNMatrix SUNMatCloneWithPrecision(SUNMatrix A, SUNPrecision precision)
{
  if (!A || !A->sunctx) { return NULL; }
  if (!A->ops)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "Invalid matrix operations",
                        SUN_ERR_ARG_CORRUPT, A->sunctx);
    return NULL;
  }

  if (SUNPrecision_GetDescriptor(A->sunctx, precision))
  {
    if (A->ops->clonewithprecision)
    {
      SUNMatrix B = A->ops->clonewithprecision(A, precision);
      if (B) { B->sunctx = A->sunctx; }
      return B;
    }
    if (A->ops->clone && precision == SUNMatGetPrecision(A))
    {
      return SUNMatClone(A);
    }
    char req_buf[32], cur_buf[32], msg[224];
    snprintf(msg, sizeof(msg),
             "SUNMatCloneWithPrecision: matrix backend does not support "
             "cloning to %s storage (current storage is %s)",
             sunPrecisionName(A->sunctx, precision, req_buf, sizeof(req_buf)),
             sunPrecisionName(A->sunctx, SUNMatGetPrecision(A), cur_buf,
                              sizeof(cur_buf)));
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, msg,
                        SUN_ERR_ARG_INCOMPATIBLE, A->sunctx);
    return NULL;
  }

  char req_buf[32], msg[192];
  snprintf(msg, sizeof(msg),
           "SUNMatCloneWithPrecision: target precision %s is not registered in "
           "SUNContext",
           sunPrecisionName(A->sunctx, precision, req_buf, sizeof(req_buf)));
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, msg,
                      SUN_ERR_ARG_INCOMPATIBLE, A->sunctx);
  return NULL;
}

SUNErrCode SUNMatConvert(SUNMatrix source, SUNMatrix destination)
{
  SUNContext ctx = destination && destination->sunctx
                     ? destination->sunctx
                     : (source ? source->sunctx : NULL);
  SUNFunctionBegin(ctx);
  SUNRequireMsg(source && source->ops && source->sunctx && destination &&
                  destination->ops && destination->sunctx,
                SUN_ERR_ARG_CORRUPT, "Invalid matrix or operations table",
                SUN_ERR_ARG_CORRUPT);
  SUNPrecision src_precision = SUNMatGetPrecision(source);
  SUNPrecision dst_precision = SUNMatGetPrecision(destination);
  if (!SUNPrecision_GetDescriptor(source->sunctx, src_precision) ||
      !SUNPrecision_GetDescriptor(destination->sunctx, dst_precision))
  {
    char src_buf[32], dst_buf[32], msg[224];
    snprintf(msg, sizeof(msg),
             "SUNMatConvert: unregistered storage precision (source=%s, "
             "destination=%s)",
             sunPrecisionName(source->sunctx, src_precision, src_buf,
                              sizeof(src_buf)),
             sunPrecisionName(destination->sunctx, dst_precision, dst_buf,
                              sizeof(dst_buf)));
    SUNRequireMsg(SUNFALSE, SUN_ERR_ARG_INCOMPATIBLE, msg,
                  SUN_ERR_ARG_INCOMPATIBLE);
  }
  if (source == destination) { return SUN_SUCCESS; }
  if (destination->ops->convert)
  {
    return destination->ops->convert(source, destination);
  }
  /* A shared copy function does not guarantee compatible dimensions. */
  char src_buf[32], dst_buf[32], msg[224];
  snprintf(msg, sizeof(msg),
           "SUNMatConvert: no compatible conversion from %s to %s storage",
           sunPrecisionName(source->sunctx, src_precision, src_buf,
                            sizeof(src_buf)),
           sunPrecisionName(destination->sunctx, dst_precision, dst_buf,
                            sizeof(dst_buf)));
  SUNRequireMsg(SUNFALSE, SUN_ERR_ARG_INCOMPATIBLE, msg,
                SUN_ERR_ARG_INCOMPATIBLE);
}

void* SUNMatGetDataRaw(SUNMatrix A)
{
  if (!A || !A->ops || !A->ops->getdataraw) { return NULL; }
  return A->ops->getdataraw(A);
}

SUNErrCode SUNMatGetDataForPrecision(SUNMatrix A, SUNPrecision precision,
                                     void** data_out)
{
  SUNFunctionBegin(A ? A->sunctx : NULL);
  SUNRequireMsg(data_out != NULL, SUN_ERR_ARG_CORRUPT,
                "Output data pointer is NULL", SUN_ERR_ARG_CORRUPT);
  *data_out = NULL;
  SUNRequireMsg(A && A->ops && A->sunctx, SUN_ERR_ARG_CORRUPT,
                "Invalid matrix, operations table, or context",
                SUN_ERR_ARG_CORRUPT);
  if (precision == SUN_PRECISION_NONE ||
      precision == SUN_PRECISION_COMPOSITE ||
      !SUNPrecision_GetDescriptor(A->sunctx, precision))
  {
    char req_buf[32], msg[224];
    snprintf(msg, sizeof(msg),
             "SUNMatGetDataForPrecision requested invalid or unregistered "
             "storage precision %s",
             sunPrecisionName(A->sunctx, precision, req_buf, sizeof(req_buf)));
    SUNRequireMsg(SUNFALSE, SUN_ERR_ARG_INCOMPATIBLE, msg,
                  SUN_ERR_ARG_INCOMPATIBLE);
  }
  SUNPrecision actual = SUNMatGetPrecision(A);
  if (actual != precision)
  {
    char req_buf[32], act_buf[32], msg[224];
    snprintf(msg, sizeof(msg),
             "SUNMatGetDataForPrecision requested %s storage, "
             "but the matrix stores %s",
             sunPrecisionName(A->sunctx, precision, req_buf, sizeof(req_buf)),
             sunPrecisionName(A->sunctx, actual, act_buf, sizeof(act_buf)));
    SUNRequireMsg(SUNFALSE, SUN_ERR_ARG_INCOMPATIBLE, msg,
                  SUN_ERR_ARG_INCOMPATIBLE);
  }
  *data_out = SUNMatGetDataRaw(A);
  return SUN_SUCCESS;
}
