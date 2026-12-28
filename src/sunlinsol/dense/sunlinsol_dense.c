/* -----------------------------------------------------------------
 * Programmer(s): Daniel Reynolds, Ashley Crawford @ UMBC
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
 * This is the implementation file for the dense implementation of
 * the SUNLINSOL package.
 * -----------------------------------------------------------------*/

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <sundials/priv/sundials_errors_impl.h>
#include <sundials/sundials_errors.h>
#include <sundials/sundials_math.h>
#include <sunlinsol/sunlinsol_dense_deprecated.h>

#include "sundials_logger_impl.h"
#include "sundials_macros.h"
#include "sundials_precision_impl.h"

#define ONE SUN_RCONST(1.0)

/*
 * -----------------------------------------------------------------
 * Dense solver structure accessibility macros:
 * -----------------------------------------------------------------
 */

#define DENSE_CONTENT(S) ((SUNLinearSolverContent_Dense)(S->content))
#define PIVOTS(S)        (DENSE_CONTENT(S)->pivots)
#define LASTFLAG(S)      (DENSE_CONTENT(S)->last_flag)

/*
 * ----------------------------------------------------------------------------
 * Un-exported implementation specific routines
 * ----------------------------------------------------------------------------
 */

static SUNErrCode sunLinSolFree_Dense(SUNLinearSolver S);

static SUNLinearSolver_ID sunLinSolGetID_Dense(SUNLinearSolver S);

static SUNLinearSolver_Type sunLinSolGetType_Dense(SUNLinearSolver S);

static SUNErrCode sunLinSolInitialize_Dense(SUNLinearSolver S);

static sunindextype sunLinSolLastFlag_Dense(SUNLinearSolver S);

static int sunLinSolSetup_Dense(SUNLinearSolver S, SUNMatrix A);

static int sunLinSolSolve_Dense(SUNLinearSolver S, SUNMatrix A, N_Vector x,
                                N_Vector b, sunrealtype tol);

#ifdef SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT
SUNErrCode sunLinSolDenseCheckCreateFormats(SUNContext sunctx, N_Vector y,
                                            SUNMatrix A);
int sunLinSolDenseSetupMP(SUNLinearSolver S, SUNMatrix A, sunindextype* pivots,
                          sunindextype* last_flag);
int sunLinSolDenseSolveMP(SUNLinearSolver S, SUNMatrix A, N_Vector x,
                          N_Vector b, const sunindextype* pivots);
#endif

static sunbooleantype denseVectorMatchesLength(N_Vector v, sunindextype N)
{
  if (!v || !v->ops || !v->ops->nvgetlength || !v->ops->nvgetlocallength)
  {
    return SUNFALSE;
  }
  return (N_VGetLength(v) == N) && (N_VGetLocalLength(v) == N);
}

/*
 * -----------------------------------------------------------------
 * exported functions
 * -----------------------------------------------------------------
 */

/* ----------------------------------------------------------------------------
 * Function to create a new dense linear solver
 */

SUNLinearSolver SUNLinSol_Dense(N_Vector y, SUNMatrix A, SUNContext sunctx)
{
  SUNFunctionBegin(sunctx);
  SUNLinearSolver S;
  SUNLinearSolverContent_Dense content;
  sunindextype MatrixRows, MatrixCols;

  SUNRequireMsg(A && y && A->ops && y->ops, SUN_ERR_ARG_CORRUPT,
                "Dense solver received NULL matrix or vector", NULL);
  SUNRequireMsg(SUNMatGetID(A) == SUNMATRIX_DENSE, SUN_ERR_ARG_WRONGTYPE,
                "Dense solver requires a SUNMATRIX_DENSE matrix", NULL);

  MatrixRows = SUNDenseMatrix_Rows(A);
  MatrixCols = SUNDenseMatrix_Columns(A);
  SUNRequireMsg(MatrixRows >= 0 && MatrixRows == MatrixCols,
                SUN_ERR_ARG_DIMSMISMATCH,
                "Dense solver requires a square matrix", NULL);
  SUNRequireMsg((size_t)MatrixRows <= SIZE_MAX / sizeof(sunindextype),
                SUN_ERR_ARG_OUTOFRANGE,
                "Dense solver pivot array size overflows", NULL);

#ifdef SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT
  SUNRequireMsg(y->ops->nvgetarraypointerraw || y->ops->nvgetarraypointer,
                SUN_ERR_ARG_INCOMPATIBLE,
                "Dense solver requires a host array pointer vector", NULL);
  if (sunLinSolDenseCheckCreateFormats(sunctx, y, A) != SUN_SUCCESS)
  {
    return NULL;
  }
#else
  SUNRequireFormat(sunMatrixHasWorkingStorage(A) && sunVectorHasWorkingStorage(y),
                   "Dense solver requires working matrix and vector storage",
                   NULL);
  SUNRequireMsg(y->ops->nvgetarraypointer != NULL, SUN_ERR_ARG_INCOMPATIBLE,
                "Dense solver requires a host array pointer vector", NULL);
#endif

  SUNRequireMsg(denseVectorMatchesLength(y, MatrixRows),
                SUN_ERR_ARG_DIMSMISMATCH,
                "Dense solver requires vector global and local lengths to "
                "match matrix dimension",
                NULL);

  /* Create an empty linear solver */
  S = SUNLinSolNewEmpty(sunctx);
  if (!S) { return NULL; }

  /* Attach operations */
  S->ops->gettype    = sunLinSolGetType_Dense;
  S->ops->getid      = sunLinSolGetID_Dense;
  S->ops->initialize = sunLinSolInitialize_Dense;
  S->ops->setup      = sunLinSolSetup_Dense;
  S->ops->solve      = sunLinSolSolve_Dense;
  S->ops->lastflag   = sunLinSolLastFlag_Dense;
  S->ops->free       = sunLinSolFree_Dense;

  /* Create content */
  content = (SUNLinearSolverContent_Dense)malloc(sizeof *content);
  if (!content)
  {
    SUNLinSolFreeEmpty(S);
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL, SUN_ERR_MALLOC_FAIL,
                        sunctx);
    return NULL;
  }

  /* Attach content */
  S->content = content;

  /* Fill content */
  content->N         = MatrixRows;
  content->last_flag = 0;
  content->pivots    = NULL;
  content->factored  = SUNFALSE;

  /* Allocate zero-initialized pivot array */
  if (MatrixRows > 0)
  {
    content->pivots = (sunindextype*)calloc((size_t)MatrixRows,
                                            sizeof(sunindextype));
    if (!content->pivots)
    {
      sunLinSolFree_Dense(S);
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL,
                          SUN_ERR_MALLOC_FAIL, sunctx);
      return NULL;
    }
  }

  return (S);
}

/*
 * -----------------------------------------------------------------
 * implementation of linear solver operations
 * -----------------------------------------------------------------
 */

SUNLinearSolver_Type sunLinSolGetType_Dense(SUNDIALS_MAYBE_UNUSED SUNLinearSolver S)
{
  return (SUNLINEARSOLVER_DIRECT);
}

SUNLinearSolver_ID sunLinSolGetID_Dense(SUNDIALS_MAYBE_UNUSED SUNLinearSolver S)
{
  return (SUNLINEARSOLVER_DENSE);
}

SUNErrCode sunLinSolInitialize_Dense(SUNLinearSolver S)
{
  if (!S || !S->content) { return SUN_ERR_ARG_CORRUPT; }
  /* all solver-specific memory has already been allocated */
  LASTFLAG(S)                = SUN_SUCCESS;
  DENSE_CONTENT(S)->factored = SUNFALSE;
  return SUN_SUCCESS;
}

int sunLinSolSetup_Dense(SUNLinearSolver S, SUNMatrix A)
{
  sunscalartype** A_cols;
  sunindextype* pivots;

  if (!S || !S->content) { return SUN_ERR_ARG_CORRUPT; }
  SUNFunctionBegin(S->sunctx);

  DENSE_CONTENT(S)->factored = SUNFALSE;

  SUNRequireMsg(A && A->ops, SUN_ERR_ARG_CORRUPT,
                "Dense setup received NULL matrix", SUN_ERR_ARG_CORRUPT);
  SUNRequireMsg(SUNMatGetID(A) == SUNMATRIX_DENSE, SUN_ERR_ARG_WRONGTYPE,
                "Dense setup requires a SUNMATRIX_DENSE matrix",
                SUN_ERR_ARG_WRONGTYPE);
  SUNRequireMsg(SUNDenseMatrix_Rows(A) == DENSE_CONTENT(S)->N &&
                  SUNDenseMatrix_Columns(A) == DENSE_CONTENT(S)->N,
                SUN_ERR_ARG_DIMSMISMATCH,
                "Dense setup matrix dimensions do not match solver",
                SUN_ERR_ARG_DIMSMISMATCH);

  pivots = PIVOTS(S);
  SUNRequireMsg(DENSE_CONTENT(S)->N == 0 || pivots != NULL, SUN_ERR_ARG_CORRUPT,
                "Dense setup has NULL pivot array", SUN_ERR_ARG_CORRUPT);

#ifdef SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT
  if (SUNMatGetPrecision(A) != SUN_PRECISION_WORKING)
  {
    int retval = sunLinSolDenseSetupMP(S, A, pivots, &LASTFLAG(S));
    if (retval == SUN_SUCCESS) { DENSE_CONTENT(S)->factored = SUNTRUE; }
    return retval;
  }
#else
  SUNRequireFormat(sunMatrixHasWorkingStorage(A),
                   "Dense setup requires working matrix storage",
                   SUN_ERR_ARG_INCOMPATIBLE);
#endif

  if (DENSE_CONTENT(S)->N == 0)
  {
    LASTFLAG(S)                = SUN_SUCCESS;
    DENSE_CONTENT(S)->factored = SUNTRUE;
    return SUN_SUCCESS;
  }

  /* access data pointers (return with failure on NULL) */
  A_cols = SUNDenseMatrix_Cols(A);
  SUNRequireMsg(A_cols != NULL, SUN_ERR_ARG_CORRUPT,
                "Dense setup matrix has NULL column pointers",
                SUN_ERR_ARG_CORRUPT);

  /* perform LU factorization of input matrix */
  LASTFLAG(S) = SUNDlsMat_denseGETRF(A_cols, SUNDenseMatrix_Rows(A),
                                     SUNDenseMatrix_Columns(A), pivots);

  /* store error flag (if nonzero, this row encountered zero-valued pivot) */
  if (LASTFLAG(S) > 0) { return (SUNLS_LUFACT_FAIL); }
  DENSE_CONTENT(S)->factored = SUNTRUE;
  return SUN_SUCCESS;
}

int sunLinSolSolve_Dense(SUNLinearSolver S, SUNMatrix A, N_Vector x, N_Vector b,
                         SUNDIALS_MAYBE_UNUSED sunrealtype tol)
{
  sunscalartype **A_cols, *xdata;
  sunindextype *pivots, N, k;

  if (!S || !S->content) { return SUN_ERR_ARG_CORRUPT; }
  SUNFunctionBegin(S->sunctx);

  SUNRequireMsg(DENSE_CONTENT(S)->factored == SUNTRUE, SUN_ERR_OP_FAIL,
                "Dense solve requires a successful SUNLinSolSetup call",
                SUN_ERR_OP_FAIL);
  SUNRequireMsg(A && x && b && A->ops && x->ops && b->ops, SUN_ERR_ARG_CORRUPT,
                "Dense solve received NULL matrix or vector",
                SUN_ERR_ARG_CORRUPT);
  SUNRequireMsg(SUNMatGetID(A) == SUNMATRIX_DENSE, SUN_ERR_ARG_WRONGTYPE,
                "Dense solve requires a SUNMATRIX_DENSE matrix",
                SUN_ERR_ARG_WRONGTYPE);

  N = DENSE_CONTENT(S)->N;
  SUNRequireMsg(SUNDenseMatrix_Rows(A) == N && SUNDenseMatrix_Columns(A) == N &&
                  denseVectorMatchesLength(x, N) &&
                  denseVectorMatchesLength(b, N),
                SUN_ERR_ARG_DIMSMISMATCH,
                "Dense solve matrix or vector dimensions do not match solver",
                SUN_ERR_ARG_DIMSMISMATCH);

  pivots = PIVOTS(S);
  SUNRequireMsg(N == 0 || pivots != NULL, SUN_ERR_ARG_CORRUPT,
                "Dense solve has NULL pivot array", SUN_ERR_ARG_CORRUPT);

#ifdef SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT
  if (SUNMatGetPrecision(A) != SUN_PRECISION_WORKING ||
      N_VGetPrecision(x) != SUN_PRECISION_WORKING ||
      N_VGetPrecision(b) != SUN_PRECISION_WORKING)
  {
    int retval = sunLinSolDenseSolveMP(S, A, x, b, pivots);
    if (retval == SUN_SUCCESS) { LASTFLAG(S) = SUN_SUCCESS; }
    return retval;
  }
#else
  SUNRequireFormat(sunMatrixHasWorkingStorage(A) &&
                     sunVectorHasWorkingStorage(x) &&
                     sunVectorHasWorkingStorage(b),
                   "Dense solve requires working matrix and vector storage",
                   SUN_ERR_ARG_INCOMPATIBLE);
#endif

  if (N == 0)
  {
    LASTFLAG(S) = SUN_SUCCESS;
    return SUN_SUCCESS;
  }

  for (k = 0; k < N; k++)
  {
    SUNRequireMsg(pivots[k] >= 0 && pivots[k] < N, SUN_ERR_ARG_CORRUPT,
                  "Dense solve pivot index is out of range",
                  SUN_ERR_ARG_CORRUPT);
  }

  /* access data pointers (return with failure on NULL) */
  A_cols = SUNDenseMatrix_Cols(A);
  SUNCheckLastErr();
  SUNRequireMsg(A_cols != NULL, SUN_ERR_ARG_CORRUPT,
                "Dense solve matrix has NULL column pointers",
                SUN_ERR_ARG_CORRUPT);

  xdata = N_VGetArrayPointer(x);
  SUNCheckLastErr();
  SUNRequireMsg(xdata != NULL, SUN_ERR_ARG_CORRUPT,
                "Dense solve solution vector has NULL data pointer",
                SUN_ERR_ARG_CORRUPT);

  /* copy b into x */
  if (x != b)
  {
    SUNRequireMsg(N_VGetArrayPointer(b) != NULL, SUN_ERR_ARG_CORRUPT,
                  "Dense solve RHS vector has NULL data pointer",
                  SUN_ERR_ARG_CORRUPT);
    N_VScale(ONE, b, x);
    SUNCheckLastErr();
    xdata = N_VGetArrayPointer(x);
    SUNCheckLastErr();
    SUNRequireMsg(xdata != NULL, SUN_ERR_ARG_CORRUPT,
                  "Dense solve solution vector has NULL data pointer",
                  SUN_ERR_ARG_CORRUPT);
  }

  /* solve using LU factors */
  SUNDlsMat_denseGETRS(A_cols, N, pivots, xdata);
  LASTFLAG(S) = SUN_SUCCESS;
  return SUN_SUCCESS;
}

sunindextype sunLinSolLastFlag_Dense(SUNLinearSolver S)
{
  /* return the stored 'last_flag' value */
  return (LASTFLAG(S));
}

SUNErrCode sunLinSolFree_Dense(SUNLinearSolver S)
{
  /* return if S is already free */
  if (S == NULL) { return SUN_SUCCESS; }

  /* delete items from contents, then delete generic structure */
  if (S->content)
  {
    if (PIVOTS(S))
    {
      free(PIVOTS(S));
      PIVOTS(S) = NULL;
    }
    free(S->content);
    S->content = NULL;
  }
  if (S->ops)
  {
    free(S->ops);
    S->ops = NULL;
  }
  free(S);
  S = NULL;
  return SUN_SUCCESS;
}

/* Deprecated concrete operation wrappers */

SUNErrCode SUNLinSolFree_Dense(SUNLinearSolver S)
{
  return sunLinSolFree_Dense(S);
}

SUNLinearSolver_ID SUNLinSolGetID_Dense(SUNLinearSolver S)
{
  return sunLinSolGetID_Dense(S);
}

SUNLinearSolver_Type SUNLinSolGetType_Dense(SUNLinearSolver S)
{
  return sunLinSolGetType_Dense(S);
}

SUNErrCode SUNLinSolInitialize_Dense(SUNLinearSolver S)
{
  return sunLinSolInitialize_Dense(S);
}

sunindextype SUNLinSolLastFlag_Dense(SUNLinearSolver S)
{
  return sunLinSolLastFlag_Dense(S);
}

int SUNLinSolSetup_Dense(SUNLinearSolver S, SUNMatrix A)
{
  return sunLinSolSetup_Dense(S, A);
}

int SUNLinSolSolve_Dense(SUNLinearSolver S, SUNMatrix A, N_Vector x, N_Vector b,
                         sunrealtype tol)
{
  return sunLinSolSolve_Dense(S, A, x, b, tol);
}
