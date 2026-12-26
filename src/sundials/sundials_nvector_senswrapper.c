/* -----------------------------------------------------------------------------
 * Programmer(s): David J. Gardner @ LLNL
 * -----------------------------------------------------------------------------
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
 * -----------------------------------------------------------------------------
 * This is the implementation file for a vector wrapper for an array of NVECTORS
 * ---------------------------------------------------------------------------*/

#include <complex.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sundials/priv/sundials_errors_impl.h>
#include <sundials/sundials_nvector.h>
#include <sundials/sundials_nvector_senswrapper.h>

#include "sundials_precision_impl.h"

#define ZERO SUN_RCONST(0.0)

static SUNComm nvGetCommunicator_SensWrapper(N_Vector v);
static SUNPrecision nvGetPrecision_SensWrapper(N_Vector v);
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
static sunbooleantype nvHasComplexData_SensWrapper(N_Vector v);
#endif

/*==============================================================================
  Constructors
  ============================================================================*/

/*------------------------------------------------------------------------------
  create a new empty vector wrapper with space for <nvecs> vectors
  ----------------------------------------------------------------------------*/
N_Vector N_VNewEmpty_SensWrapper(int nvecs, SUNContext sunctx)
{
  int i;
  N_Vector v;
  N_VectorContent_SensWrapper content;

  /* return if wrapper is empty */
  if (nvecs < 1) { return (NULL); }

  /* Create an empty vector object */
  v = NULL;
  v = N_VNewEmpty(sunctx);
  if (v == NULL) { return (NULL); }

  /* Attach operations */

  v->ops->nvclone           = N_VClone_SensWrapper;
  v->ops->nvcloneempty      = N_VCloneEmpty_SensWrapper;
  v->ops->nvdestroy         = N_VDestroy_SensWrapper;
  v->ops->nvgetcommunicator = nvGetCommunicator_SensWrapper;
  v->ops->nvgetprecision    = nvGetPrecision_SensWrapper;
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  v->ops->nvhascomplexdata = nvHasComplexData_SensWrapper;
#endif

  /* standard vector operations */
  v->ops->nvlinearsum      = N_VLinearSum_SensWrapper;
  v->ops->nvconst          = N_VConst_SensWrapper;
  v->ops->nvprod           = N_VProd_SensWrapper;
  v->ops->nvdiv            = N_VDiv_SensWrapper;
  v->ops->nvscale          = N_VScale_SensWrapper;
  v->ops->nvabs            = N_VAbs_SensWrapper;
  v->ops->nvinv            = N_VInv_SensWrapper;
  v->ops->nvaddconst       = N_VAddConst_SensWrapper;
  v->ops->nvdotprodreal   = N_VDotProdReal_SensWrapper;
  v->ops->nvdotprodscalar = N_VDotProd_SensWrapper;
  v->ops->nvmaxnorm        = N_VMaxNorm_SensWrapper;
  v->ops->nvwrmsnormmask   = N_VWrmsNormMask_SensWrapper;
  v->ops->nvwrmsnorm       = N_VWrmsNorm_SensWrapper;
  v->ops->nvmin            = N_VMin_SensWrapper;
  v->ops->nvwl2norm        = N_VWL2Norm_SensWrapper;
  v->ops->nvl1norm         = N_VL1Norm_SensWrapper;
  v->ops->nvcompare        = N_VCompare_SensWrapper;
  v->ops->nvinvtest        = N_VInvTest_SensWrapper;
  v->ops->nvconstrmask     = N_VConstrMask_SensWrapper;
  v->ops->nvminquotient    = N_VMinQuotient_SensWrapper;

  /* create content */
  content = NULL;
  content = (N_VectorContent_SensWrapper)malloc(sizeof *content);
  if (content == NULL)
  {
    N_VFreeEmpty(v);
    return (NULL);
  }

  content->nvecs    = nvecs;
  content->own_vecs = SUNFALSE;
  content->vecs     = NULL;
  content->vecs     = (N_Vector*)malloc(nvecs * sizeof(N_Vector));
  if (content->vecs == NULL)
  {
    free(content);
    N_VFreeEmpty(v);
    return (NULL);
  }

  /* initialize vector array to null */
  for (i = 0; i < nvecs; i++) { content->vecs[i] = NULL; }

  /* attach content */
  v->content = content;

  return (v);
}

N_Vector N_VNew_SensWrapper(int count, N_Vector w)
{
  N_Vector v;
  int i;

  if (w == NULL) { return (NULL); }

  v = NULL;
  v = N_VNewEmpty_SensWrapper(count, w->sunctx);
  if (v == NULL) { return (NULL); }

  /* update own vectors status before cloning so partial OOM destroys 0..i-1 */
  NV_OWN_VECS_SW(v) = SUNTRUE;

  for (i = 0; i < NV_NVECS_SW(v); i++)
  {
    NV_VEC_SW(v, i) = N_VClone(w);
    if (NV_VEC_SW(v, i) == NULL)
    {
      N_VDestroy(v);
      return (NULL);
    }
  }

  /* set context */
  v->sunctx = w->sunctx;

  return (v);
}

/* Return the communicator of the first wrapped vector that has one. Sensitivity
   wrappers clone one template, so their children share a communicator. */
static SUNComm nvGetCommunicator_SensWrapper(N_Vector v)
{
  for (int i = 0; i < NV_NVECS_SW(v); i++)
  {
    N_Vector child = NV_VEC_SW(v, i);
    if (child)
    {
      SUNComm comm = N_VGetCommunicator(child);
      if (comm != SUN_COMM_NULL) { return comm; }
    }
  }
  return SUN_COMM_NULL;
}

static SUNPrecision nvGetPrecision_SensWrapper(N_Vector v)
{
  SUNPrecision common = SUN_PRECISION_NONE;
  for (int i = 0; i < NV_NVECS_SW(v); i++)
  {
    N_Vector child = NV_VEC_SW(v, i);
    if (!child) { continue; }
    SUNPrecision p = N_VGetPrecision(child);
    if (p == SUN_PRECISION_NONE) { return SUN_PRECISION_NONE; }
    if (common == SUN_PRECISION_NONE) { common = p; }
    else if (common != p) { return SUN_PRECISION_COMPOSITE; }
  }
  return common == SUN_PRECISION_NONE ? SUN_PRECISION_WORKING : common;
}

#if defined(SUNDIALS_SCALAR_TYPE_REAL)
/* This is a local query. It must not enter a collective. */
static sunbooleantype nvHasComplexData_SensWrapper(N_Vector v)
{
  for (int i = 0; i < NV_NVECS_SW(v); i++)
  {
    if (!sunVectorSupportsScalar(NV_VEC_SW(v, i))) { return SUNTRUE; }
  }
  return SUNFALSE;
}
#endif

/*==============================================================================
  Clone operations
  ============================================================================*/

/*------------------------------------------------------------------------------
  create an empty clone of the vector wrapper w
  ----------------------------------------------------------------------------*/
N_Vector N_VCloneEmpty_SensWrapper(N_Vector w)
{
  int i;
  N_Vector v;
  N_Vector_Ops ops;
  N_VectorContent_SensWrapper content;

  if (w == NULL) { return (NULL); }

  if (NV_NVECS_SW(w) < 1) { return (NULL); }

  /* create vector */
  v = NULL;
  v = (N_Vector)malloc(sizeof *v);
  if (v == NULL) { return (NULL); }

  /* create vector operation structure */
  ops = NULL;
  ops = (N_Vector_Ops)malloc(sizeof *ops);
  if (ops == NULL)
  {
    free(v);
    return (NULL);
  }

  /* Copy all operation slots from w to v */
  *ops = *(w->ops);

  /* Create content */
  content = NULL;
  content = (N_VectorContent_SensWrapper)malloc(sizeof *content);
  if (content == NULL)
  {
    free(ops);
    free(v);
    return (NULL);
  }

  content->nvecs    = NV_NVECS_SW(w);
  content->own_vecs = SUNFALSE;
  content->vecs     = NULL;
  content->vecs     = (N_Vector*)malloc(NV_NVECS_SW(w) * sizeof(N_Vector));
  if (content->vecs == NULL)
  {
    free(ops);
    free(v);
    free(content);
    return (NULL);
  }

  /* initialize vector array to null */
  for (i = 0; i < NV_NVECS_SW(w); i++) { content->vecs[i] = NULL; }

  /* Attach content and ops. The clone shares the wrapper's context. Generic
     functions read it, and malloc does not initialize it. */
  v->content = content;
  v->ops     = ops;
  v->sunctx  = w->sunctx;

  return (v);
}

/*------------------------------------------------------------------------------
  create a clone of the vector wrapper w
  ----------------------------------------------------------------------------*/
N_Vector N_VClone_SensWrapper(N_Vector w)
{
  N_Vector v;
  int i;

  /* create empty wrapper */
  v = NULL;
  v = N_VCloneEmpty_SensWrapper(w);
  if (v == NULL) { return (NULL); }

  /* update own vectors status */
  NV_OWN_VECS_SW(v) = SUNTRUE;

  /* allocate arrays */
  for (i = 0; i < NV_NVECS_SW(v); i++)
  {
    NV_VEC_SW(v, i) = N_VClone(NV_VEC_SW(w, i));
    if (NV_VEC_SW(v, i) == NULL)
    {
      N_VDestroy(v);
      return (NULL);
    }
  }

  return (v);
}

/*==============================================================================
  Destructor
  ============================================================================*/

void N_VDestroy_SensWrapper(N_Vector v)
{
  int i;

  if (NV_OWN_VECS_SW(v) == SUNTRUE)
  {
    for (i = 0; i < NV_NVECS_SW(v); i++)
    {
      if (NV_VEC_SW(v, i)) { N_VDestroy(NV_VEC_SW(v, i)); }
      NV_VEC_SW(v, i) = NULL;
    }
  }

  free(NV_VECS_SW(v));
  NV_VECS_SW(v) = NULL;
  free(v->content);
  v->content = NULL;
  free(v->ops);
  v->ops = NULL;
  free(v);
  v = NULL;

  return;
}

/*==============================================================================
  Wrapped vector access
  ============================================================================*/

N_Vector N_VGetSubvector_SensWrapper(N_Vector v, int i)
{
  if (!v || !v->content || i < 0 || i >= NV_NVECS_SW(v))
  {
    if (v && v->sunctx)
    {
      const sunbooleantype corrupt = !v->content;
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                          corrupt ? "Invalid wrapper" : "Invalid subvector index",
                          corrupt ? SUN_ERR_ARG_CORRUPT : SUN_ERR_ARG_OUTOFRANGE,
                          v->sunctx);
    }
    return NULL;
  }
  return NV_VEC_SW(v, i);
}

N_Vector* N_VGetSubvectors_SensWrapper(N_Vector v)
{
  if (!v || !v->content)
  {
    if (v && v->sunctx)
    {
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL,
                          SUN_ERR_ARG_CORRUPT, v->sunctx);
    }
    return NULL;
  }
  return NV_VECS_SW(v);
}

SUNErrCode N_VSetSubvector_SensWrapper(N_Vector v, int i, N_Vector subvector)
{
  SUNFunctionBegin(v ? v->sunctx : NULL);
  SUNRequireMsg(v && v->content, SUN_ERR_ARG_CORRUPT,
                "SensWrapper vector is NULL or has no content",
                SUN_ERR_ARG_CORRUPT);
  SUNRequireMsg(i >= 0 && i < NV_NVECS_SW(v), SUN_ERR_ARG_OUTOFRANGE,
                "subvector index out of range", SUN_ERR_ARG_OUTOFRANGE);
  /* An owning wrapper would lose its current vector and later destroy the
     borrowed replacement. */
  if (NV_OWN_VECS_SW(v))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "cannot replace subvector in an owning SensWrapper",
                        SUN_ERR_ARG_INCOMPATIBLE, SUNCTX_);
    return SUN_ERR_ARG_INCOMPATIBLE;
  }
  NV_VEC_SW(v, i) = subvector;
  return SUN_SUCCESS;
}

/*==============================================================================
  Standard vector operations
  ============================================================================*/

void N_VLinearSum_SensWrapper(sunscalartype a, N_Vector x, sunscalartype b,
                              N_Vector y, N_Vector z)
{
  int i;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    N_VLinearSum(a, NV_VEC_SW(x, i), b, NV_VEC_SW(y, i), NV_VEC_SW(z, i));
  }

  return;
}

void N_VConst_SensWrapper(sunscalartype c, N_Vector z)
{
  int i;

  for (i = 0; i < NV_NVECS_SW(z); i++) { N_VConst(c, NV_VEC_SW(z, i)); }

  return;
}

void N_VProd_SensWrapper(N_Vector x, N_Vector y, N_Vector z)
{
  int i;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    N_VProd(NV_VEC_SW(x, i), NV_VEC_SW(y, i), NV_VEC_SW(z, i));
  }

  return;
}

void N_VDiv_SensWrapper(N_Vector x, N_Vector y, N_Vector z)
{
  int i;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    N_VDiv(NV_VEC_SW(x, i), NV_VEC_SW(y, i), NV_VEC_SW(z, i));
  }

  return;
}

void N_VScale_SensWrapper(sunscalartype c, N_Vector x, N_Vector z)
{
  int i;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    N_VScale(c, NV_VEC_SW(x, i), NV_VEC_SW(z, i));
  }

  return;
}

void N_VAbs_SensWrapper(N_Vector x, N_Vector z)
{
  int i;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    N_VAbs(NV_VEC_SW(x, i), NV_VEC_SW(z, i));
  }

  return;
}

void N_VInv_SensWrapper(N_Vector x, N_Vector z)
{
  int i;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    N_VInv(NV_VEC_SW(x, i), NV_VEC_SW(z, i));
  }

  return;
}

void N_VAddConst_SensWrapper(N_Vector x, sunscalartype b, N_Vector z)
{
  int i;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    N_VAddConst(NV_VEC_SW(x, i), b, NV_VEC_SW(z, i));
  }

  return;
}

SUNErrCode N_VDotProdReal_SensWrapper(N_Vector x, N_Vector y,
                                      sunrealtype* result)
{
  SUNErrCode retval;
  int i;
  sunrealtype sum, contrib;

  sum = ZERO;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    retval = N_VDotProdReal(NV_VEC_SW(x, i), NV_VEC_SW(y, i), &contrib);
    if (retval != SUN_SUCCESS) { return retval; }
    sum += contrib;
  }

  *result = sum;
  return SUN_SUCCESS;
}

SUNErrCode N_VDotProd_SensWrapper(N_Vector x, N_Vector y, sunscalartype* sum)
{
  SUNErrCode retval;
  int i;
  sunscalartype local_sum;
  sunscalartype contrib;

  if (!x || !y || !sum) { return (SUN_ERR_ARG_CORRUPT); }

#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  local_sum = SUN_CCONST(0.0, 0.0);
#else
  local_sum = ZERO;
#endif

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    retval = N_VDotProd(NV_VEC_SW(x, i), NV_VEC_SW(y, i), &contrib);
    if (retval != SUN_SUCCESS) { return (retval); }
    local_sum += contrib;
  }

  *sum = local_sum;
  return (SUN_SUCCESS);
}

sunrealtype N_VMaxNorm_SensWrapper(N_Vector x)
{
  int i;
  sunrealtype max, tmp;

  max = ZERO;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    tmp = N_VMaxNorm(NV_VEC_SW(x, i));
    if (tmp > max) { max = tmp; }
  }

  return (max);
}

sunrealtype N_VWrmsNorm_SensWrapper(N_Vector x, N_Vector w)
{
  int i;
  sunrealtype nrm, tmp;

  nrm = ZERO;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    tmp = N_VWrmsNorm(NV_VEC_SW(x, i), NV_VEC_SW(w, i));
    if (tmp > nrm) { nrm = tmp; }
  }

  return (nrm);
}

sunrealtype N_VWrmsNormMask_SensWrapper(N_Vector x, N_Vector w, N_Vector id)
{
  int i;
  sunrealtype nrm, tmp;

  nrm = ZERO;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    tmp = N_VWrmsNormMask(NV_VEC_SW(x, i), NV_VEC_SW(w, i), NV_VEC_SW(id, i));
    if (tmp > nrm) { nrm = tmp; }
  }

  return (nrm);
}

sunrealtype N_VMin_SensWrapper(N_Vector x)
{
  int i;
  sunrealtype min, tmp;

  min = N_VMin(NV_VEC_SW(x, 0));

  for (i = 1; i < NV_NVECS_SW(x); i++)
  {
    tmp = N_VMin(NV_VEC_SW(x, i));
    if (tmp < min) { min = tmp; }
  }

  return (min);
}

sunrealtype N_VWL2Norm_SensWrapper(N_Vector x, N_Vector w)
{
  int i;
  sunrealtype nrm, tmp;

  nrm = ZERO;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    tmp = N_VWL2Norm(NV_VEC_SW(x, i), NV_VEC_SW(w, i));
    if (tmp > nrm) { nrm = tmp; }
  }

  return (nrm);
}

sunrealtype N_VL1Norm_SensWrapper(N_Vector x)
{
  int i;
  sunrealtype nrm, tmp;

  nrm = ZERO;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    tmp = N_VL1Norm(NV_VEC_SW(x, i));
    if (tmp > nrm) { nrm = tmp; }
  }

  return (nrm);
}

void N_VCompare_SensWrapper(sunrealtype c, N_Vector x, N_Vector z)
{
  int i;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    N_VCompare(c, NV_VEC_SW(x, i), NV_VEC_SW(z, i));
  }

  return;
}

sunbooleantype N_VInvTest_SensWrapper(N_Vector x, N_Vector z)
{
  int i;
  sunbooleantype no_zero_found, tmp;

  no_zero_found = SUNTRUE;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    tmp = N_VInvTest(NV_VEC_SW(x, i), NV_VEC_SW(z, i));
    if (tmp != SUNTRUE) { no_zero_found = SUNFALSE; }
  }

  return (no_zero_found);
}

sunbooleantype N_VConstrMask_SensWrapper(N_Vector c, N_Vector x, N_Vector m)
{
  int i;
  sunbooleantype test, tmp;

  test = SUNTRUE;

  for (i = 0; i < NV_NVECS_SW(x); i++)
  {
    tmp = N_VConstrMask(c, NV_VEC_SW(x, i), NV_VEC_SW(m, i));
    if (tmp != SUNTRUE) { test = SUNFALSE; }
  }

  return (test);
}

sunrealtype N_VMinQuotient_SensWrapper(N_Vector num, N_Vector denom)
{
  int i;
  sunrealtype min, tmp;

  min = N_VMinQuotient(NV_VEC_SW(num, 0), NV_VEC_SW(denom, 0));

  for (i = 1; i < NV_NVECS_SW(num); i++)
  {
    tmp = N_VMinQuotient(NV_VEC_SW(num, i), NV_VEC_SW(denom, i));
    if (tmp < min) { min = tmp; }
  }

  return (min);
}
