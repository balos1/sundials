/* -----------------------------------------------------------------------------
 * SUNDIALS Copyright Start
 * Copyright (c) 2025-2026, Lawrence Livermore National Security,
 * University of Maryland Baltimore County, and the SUNDIALS contributors.
 * All rights reserved.
 *
 * See the top-level LICENSE and NOTICE files for details.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * SUNDIALS Copyright End
 * ---------------------------------------------------------------------------*/

#ifndef SUNDIALS_PRECISION_IMPL_H
#define SUNDIALS_PRECISION_IMPL_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <sundials/priv/sundials_context_impl.h>
#include <sundials/priv/sundials_errors_impl.h>
#include <sundials/sundials_matrix.h>
#include <sundials/sundials_nvector_senswrapper.h>

/* Return a human-readable storage precision name for diagnostics. Uses the
   context's precision registry when available, falling back to "NONE" or
   "UNKNOWN(<id>)". */
static inline const char* sunPrecisionName(SUNContext sunctx,
                                           SUNPrecision precision,
                                           char* fallback_buf,
                                           size_t fallback_size)
{
  if (precision == SUN_PRECISION_NONE) { return "NONE"; }
  const SUNPrecisionDescriptor* desc =
    sunctx ? SUNPrecision_GetDescriptor(sunctx, precision) : NULL;
  if (desc && desc->name) { return desc->name; }
  if (fallback_buf && fallback_size > 0)
  {
    snprintf(fallback_buf, fallback_size, "UNKNOWN(%d)", (int)precision);
    return fallback_buf;
  }
  return "UNKNOWN";
}

/* Local, non-collective query: may v hold complex values? Composite vectors
   answer through nvhascomplexdata. A composite without it cannot tell us
   whether all of its children are real, so it counts as complex. */
static inline sunbooleantype sunVectorHasComplexData(N_Vector v)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  const sunbooleantype working_is_complex = SUNTRUE;
#else
  const sunbooleantype working_is_complex = SUNFALSE;
#endif
  if (!v) { return SUNFALSE; }
  if (!v->ops) { return SUNTRUE; }
  if (v->ops->nvhascomplexdata) { return v->ops->nvhascomplexdata(v); }
  if (!v->ops->nvgetprecision) { return working_is_complex; }

  SUNPrecision precision = v->ops->nvgetprecision(v);
  if (precision == SUN_PRECISION_WORKING) { return working_is_complex; }
  if (precision == SUN_PRECISION_COMPOSITE) { return SUNTRUE; }
  /* An unregistered precision may be complex, so count it as complex. */
  const SUNPrecisionDescriptor* desc = SUNPrecision_GetDescriptor(v->sunctx,
                                                                  precision);
  return !desc || desc->domain == SUN_PRECISION_DOMAIN_COMPLEX;
}

/* This checks scalar-domain compatibility, not the presence of an operand. */
static inline sunbooleantype sunVectorSupportsScalar(N_Vector v)
{
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  return !v || !sunVectorHasComplexData(v);
#else
  (void)v;
  return SUNTRUE;
#endif
}

/* Direct solvers use working-storage kernels until Phase 5. */
static inline sunbooleantype sunVectorHasWorkingStorage(N_Vector v)
{
  return v && v->ops && (!v->ops->nvgetprecision ||
                         v->ops->nvgetprecision(v) == SUN_PRECISION_WORKING);
}

static inline sunbooleantype sunMatrixHasWorkingStorage(SUNMatrix A)
{
  return A && A->ops && (!A->ops->getprecision ||
                         A->ops->getprecision(A) == SUN_PRECISION_WORKING);
}

/* Packages work in the working format, so every vector a package clones (a
   template), or stores and later combines with its working vectors (tolerance
   vectors, constraints, id vectors, user output vectors), must use working
   storage. This returns SUN_ERR_ARG_CORRUPT for NULL and
   SUN_ERR_ARG_INCOMPATIBLE for a non-working format. It does not report an
   error itself: packages map the code to their own error message, which names
   the argument. It is O(1) and non-collective. */
static inline SUNErrCode sunCheckWorkingVector(N_Vector v)
{
  if (!v) { return SUN_ERR_ARG_CORRUPT; }
  if (!v->ops || !v->sunctx) { return SUN_ERR_ARG_INCOMPATIBLE; }
  if (!sunVectorHasWorkingStorage(v)) { return SUN_ERR_ARG_INCOMPATIBLE; }
  return SUN_SUCCESS;
}

/* Format checks protect the kernel even when optional checks are disabled. */
#define SUNRequireFormat(condition, message, result) \
  SUNRequireMsg((condition), SUN_ERR_ARG_INCOMPATIBLE, (message), (result))

static inline sunbooleantype sunPrecisionIsComplex(SUNContext sunctx,
                                                   SUNPrecision precision)
{
  const SUNPrecisionDescriptor* desc =
    sunctx ? SUNPrecision_GetDescriptor(sunctx, precision) : NULL;
  return (desc && desc->domain == SUN_PRECISION_DOMAIN_COMPLEX) ? SUNTRUE
                                                                : SUNFALSE;
}

/* Column workspace for dense finite-difference Jacobians. Working-precision
   matrices keep the zero-copy column-aliasing path; non-working dense matrices
   (e.g., SINGLE Jacobian in a DOUBLE solve) compute each column in working
   precision and convert into the matrix via SUNDenseMatrix_SetColumn, removing
   any requirement for the vector backend to support the matrix format. */
typedef struct
{
  N_Vector col;
  sunindextype ncols;
  sunbooleantype aliases;
  sunbooleantype owns_col;
} SUNDenseDQCol;

static inline SUNErrCode sunDenseDQColInit(SUNMatrix Jac, N_Vector tmpl,
                                           N_Vector working_col,
                                           sunindextype nrows,
                                           sunindextype ncols,
                                           SUNDenseDQCol* state)
{
  if (!state) { return SUN_ERR_ARG_CORRUPT; }
  state->col      = NULL;
  state->ncols    = 0;
  state->aliases  = SUNFALSE;
  state->owns_col = SUNFALSE;

  if (!Jac || !Jac->ops || !Jac->sunctx || !tmpl || !tmpl->ops)
  {
    return SUN_ERR_ARG_CORRUPT;
  }
  if (SUNMatGetID(Jac) != SUNMATRIX_DENSE) { return SUN_ERR_ARG_WRONGTYPE; }
  if (nrows <= 0 || ncols <= 0 || nrows != ncols)
  {
    return SUN_ERR_ARG_DIMSMISMATCH;
  }
#ifdef SUNDIALS_SUNMATRIX_DENSE_H
  if (SUNDenseMatrix_Rows(Jac) != nrows || SUNDenseMatrix_Columns(Jac) != ncols)
  {
    return SUN_ERR_ARG_DIMSMISMATCH;
  }
#endif
  if (!tmpl->ops->nvgetlocallength || N_VGetLocalLength(tmpl) != nrows)
  {
    return SUN_ERR_ARG_DIMSMISMATCH;
  }

  if (sunMatrixHasWorkingStorage(Jac))
  {
    if (working_col)
    {
      if (!working_col->ops || !working_col->ops->nvgetlocallength ||
          N_VGetLocalLength(working_col) != nrows)
      {
        return SUN_ERR_ARG_DIMSMISMATCH;
      }
      state->col = working_col;
    }
    else
    {
      state->col      = N_VCloneEmpty(tmpl);
      state->owns_col = SUNTRUE;
      if (!state->col) { return SUN_ERR_MEM_FAIL; }
      if (!state->col->ops || !state->col->ops->nvgetlocallength ||
          N_VGetLocalLength(state->col) != nrows)
      {
        N_VDestroy(state->col);
        state->col      = NULL;
        state->owns_col = SUNFALSE;
        return SUN_ERR_ARG_DIMSMISMATCH;
      }
    }
    state->ncols   = ncols;
    state->aliases = SUNTRUE;
    return SUN_SUCCESS;
  }

  SUNPrecision jac_prec = SUNMatGetPrecision(Jac);
  if (!SUNMatSupportsPrecision(Jac, jac_prec) || !SUNMatGetDataRaw(Jac))
  {
    return SUN_ERR_ARG_INCOMPATIBLE;
  }
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  if (!sunPrecisionIsComplex(Jac->sunctx, jac_prec))
  {
    return SUN_ERR_ARG_INCOMPATIBLE;
  }
#endif

  /* Compute DQ columns in working precision regardless of vector backend
     multi-precision support, then convert into Jac on commit. */
  state->col = N_VClone(tmpl);
  if (!state->col) { return SUN_ERR_MEM_FAIL; }
  if (!state->col->ops || !state->col->ops->nvgetlocallength ||
      N_VGetLocalLength(state->col) != nrows)
  {
    N_VDestroy(state->col);
    state->col = NULL;
    return SUN_ERR_ARG_DIMSMISMATCH;
  }
  if (!N_VGetArrayPointer(state->col))
  {
    N_VDestroy(state->col);
    state->col = NULL;
    return SUN_ERR_ARG_INCOMPATIBLE;
  }
  state->ncols    = ncols;
  state->aliases  = SUNFALSE;
  state->owns_col = SUNTRUE;
  return SUN_SUCCESS;
}

#ifdef SUNDIALS_SUNMATRIX_DENSE_H
/* Prepare the column workspace for column j: alias the matrix column directly
   in working precision, or leave the working-precision buffer ready for a
   subsequent sunDenseDQColCommit call in non-working precision. */
static inline SUNErrCode sunDenseDQColBegin(SUNDenseDQCol* state, SUNMatrix Jac,
                                            sunindextype j)
{
  if (!state || !state->col || !Jac) { return SUN_ERR_ARG_CORRUPT; }
  if (j < 0 || j >= state->ncols) { return SUN_ERR_ARG_OUTOFRANGE; }
  if (state->aliases)
  {
    sunscalartype* col_ptr = SUNDenseMatrix_Column(Jac, j);
    if (!col_ptr) { return SUN_ERR_ARG_CORRUPT; }
    N_VSetArrayPointer(col_ptr, state->col);
  }
  return SUN_SUCCESS;
}

/* Compute state->col = a * x + b * y while capturing any context error from
   N_VLinearSum and preserving any prior context error on success. */
static inline SUNErrCode sunDenseDQColLinearSum(SUNDenseDQCol* state,
                                                sunscalartype a, N_Vector x,
                                                sunscalartype b, N_Vector y)
{
  if (!state || !state->col) { return SUN_ERR_ARG_CORRUPT; }
  SUNContext col_ctx   = state->col->sunctx;
  SUNErrCode saved_err = col_ctx ? col_ctx->last_err : SUN_SUCCESS;
  SUNErrCode lin_err   = SUN_SUCCESS;
  if (col_ctx) { col_ctx->last_err = SUN_SUCCESS; }
  N_VLinearSum(a, x, b, y, state->col);
  if (col_ctx)
  {
    lin_err = col_ctx->last_err;
    if (lin_err == SUN_SUCCESS) { col_ctx->last_err = saved_err; }
  }
  return lin_err;
}

/* Convert the finished working-precision column into the matrix. */
static inline SUNErrCode sunDenseDQColCommit(SUNDenseDQCol* state,
                                             SUNMatrix Jac, sunindextype j)
{
  if (!state || !state->col || !Jac) { return SUN_ERR_ARG_CORRUPT; }
  if (j < 0 || j >= state->ncols) { return SUN_ERR_ARG_OUTOFRANGE; }
  if (state->aliases) { return SUN_SUCCESS; }
  return SUNDenseMatrix_SetColumn(Jac, j, N_VGetArrayPointer(state->col));
}
#endif

static inline void sunDenseDQColFinish(SUNDenseDQCol* state,
                                       sunscalartype* saved_working_ptr)
{
  if (!state->col) { return; }
  if (!state->aliases) { N_VDestroy(state->col); }
  else if (state->owns_col)
  {
    N_VSetArrayPointer(NULL, state->col);
    N_VDestroy(state->col);
  }
  else { N_VSetArrayPointer(saved_working_ptr, state->col); }
  state->col = NULL;
}

#endif
