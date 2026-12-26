/* -----------------------------------------------------------------
 * Programmer(s): Radu Serban, Aaron Collier, and
 *                David J. Gardner @ LLNL
 *                Daniel R. Reynolds @ UMBC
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
 * This is the implementation file for a generic NVECTOR package.
 * It contains the implementation of the N_Vector operations listed
 * in nvector.h.
 * -----------------------------------------------------------------*/

#include <stdio.h>
#include <stdlib.h>
#include <sundials/priv/sundials_context_impl.h>
#include <sundials/sundials_core.h>
#include <sundials/sundials_nvector.h>

#include "sundials/priv/sundials_errors_impl.h"
#include "sundials/sundials_errors.h"
#include "sundials/sundials_types.h"
#include "sundials_precision_impl.h"

#if defined(SUNDIALS_ENABLE_PROFILING) && !defined(SUNDIALS_CALIPER_ENABLED)
static inline SUNProfiler getSUNProfiler(N_Vector v)
{
  return (v->sunctx->profiler);
}
#endif

/* -----------------------------------------------------------------
 * Methods that are not ops (i.e., non-virtual and not overridable).
 * -----------------------------------------------------------------*/

/* Create an empty NVector object */
N_Vector N_VNewEmpty(SUNContext sunctx)
{
  if (sunctx == NULL) { return NULL; }

  SUNFunctionBegin(sunctx);
  N_Vector v;
  N_Vector_Ops ops;

  /* create vector object */
  v = (N_Vector)malloc(sizeof *v);
  if (v == NULL)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Memory allocation failed", SUN_ERR_MALLOC_FAIL,
                        SUNCTX_);
    return NULL;
  }

  /* create vector ops structure, zero-initializing all operation slots */
  ops = (N_Vector_Ops)calloc(1, sizeof *ops);
  if (ops == NULL)
  {
    free(v);
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Memory allocation failed", SUN_ERR_MALLOC_FAIL,
                        SUNCTX_);
    return NULL;
  }

  /* attach ops */
  v->ops = ops;

  /* initialize content and sunctx */
  v->content = NULL;
  v->sunctx  = sunctx;

  return v;
}

/* Free a generic N_Vector (assumes content is already empty) */
void N_VFreeEmpty(N_Vector v)
{
  if (v == NULL) { return; }

  /* free non-NULL ops structure */
  if (v->ops) { free(v->ops); }
  v->ops = NULL;

  /* free overall N_Vector object and return */
  free(v);

  return;
}

/* Copy a vector 'ops' structure */
SUNErrCode N_VCopyOps(N_Vector w, N_Vector v)
{
  SUNFunctionBegin(w->sunctx);
  /* Check that ops structures exist */
  SUNAssert(w && w->ops && v && v->ops, SUN_ERR_ARG_CORRUPT);

  /* Copy ops from w to v */
  *v->ops = *w->ops;

  return SUN_SUCCESS;
}

/* -----------------------------------------------------------------
 * Functions in the 'ops' structure
 * -----------------------------------------------------------------*/

N_Vector_ID N_VGetVectorID(N_Vector w) { return (w->ops->nvgetvectorid(w)); }

N_Vector N_VClone(N_Vector w)
{
  N_Vector result = NULL;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(w));
  result = w->ops->nvclone(w);
  if (result) { result->sunctx = w->sunctx; }
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(w));
  return result;
}

N_Vector N_VCloneEmpty(N_Vector w)
{
  N_Vector result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(w));
  result = w->ops->nvcloneempty(w);
  if (result) { result->sunctx = w->sunctx; }
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(w));
  return result;
}

void N_VDestroy(N_Vector v)
{
  if (v == NULL) { return; }

  /* if the destroy operation exists use it */
  if (v->ops && v->ops->nvdestroy) { v->ops->nvdestroy(v); }
  else
  {
    /* if we reach this point, either ops == NULL or nvdestroy == NULL,
      try to cleanup by freeing the content, ops, and vector */
    if (v->content)
    {
      free(v->content);
      v->content = NULL;
    }
    if (v->ops)
    {
      free(v->ops);
      v->ops = NULL;
    }
    free(v);
    v = NULL;
  }

  return;
}

SUNPrecision N_VGetPrecision(N_Vector v)
{
  if (!v || !v->ops || !v->sunctx) { return SUN_PRECISION_NONE; }
  if (v->ops->nvgetprecision) { return v->ops->nvgetprecision(v); }
  return SUN_PRECISION_WORKING;
}

sunbooleantype N_VSupportsPrecision(N_Vector v, SUNPrecision precision)
{
  if (!v || !v->ops || !v->sunctx) { return SUNFALSE; }
  if (precision == SUN_PRECISION_NONE ||
      precision == SUN_PRECISION_COMPOSITE ||
      !SUNPrecision_GetDescriptor(v->sunctx, precision))
  {
    return SUNFALSE;
  }
  if (v->ops->nvsupportsprecision)
  {
    return v->ops->nvsupportsprecision(v, precision);
  }
  return (precision == N_VGetPrecision(v)) ? SUNTRUE : SUNFALSE;
}

N_Vector N_VCloneWithPrecision(N_Vector v, SUNPrecision precision)
{
  if (!v || !v->sunctx) { return NULL; }
  if (!v->ops)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "Invalid vector operations",
                        SUN_ERR_ARG_CORRUPT, v->sunctx);
    return NULL;
  }
  if (SUNPrecision_GetDescriptor(v->sunctx, precision))
  {
    if (v->ops->nvclonewithprecision)
    {
      SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(v));
      N_Vector result = v->ops->nvclonewithprecision(v, precision);
      SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(v));
      if (result) { result->sunctx = v->sunctx; }
      return result;
    }
    if (v->ops->nvclone && precision == N_VGetPrecision(v))
    {
      return N_VClone(v);
    }
    char req_buf[32], cur_buf[32], msg[224];
    snprintf(msg, sizeof(msg),
             "N_VCloneWithPrecision: vector backend does not support cloning "
             "to %s storage (current storage is %s)",
             sunPrecisionName(v->sunctx, precision, req_buf, sizeof(req_buf)),
             sunPrecisionName(v->sunctx, N_VGetPrecision(v), cur_buf,
                              sizeof(cur_buf)));
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, msg,
                        SUN_ERR_ARG_INCOMPATIBLE, v->sunctx);
    return NULL;
  }

  char req_buf[32], msg[192];
  snprintf(msg, sizeof(msg),
           "N_VCloneWithPrecision: target precision %s is not registered in "
           "SUNContext",
           sunPrecisionName(v->sunctx, precision, req_buf, sizeof(req_buf)));
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, msg,
                      SUN_ERR_ARG_INCOMPATIBLE, v->sunctx);
  return NULL;
}

SUNErrCode N_VConvert(N_Vector source, N_Vector destination)
{
  SUNContext ctx = destination && destination->sunctx
                     ? destination->sunctx
                     : (source ? source->sunctx : NULL);
  SUNFunctionBegin(ctx);
  SUNRequireMsg(source && source->ops && source->sunctx && destination &&
                  destination->ops && destination->sunctx,
                SUN_ERR_ARG_CORRUPT, "Invalid vector or operations table",
                SUN_ERR_ARG_CORRUPT);
  SUNPrecision src_precision = N_VGetPrecision(source);
  SUNPrecision dst_precision = N_VGetPrecision(destination);
  if (!SUNPrecision_GetDescriptor(source->sunctx, src_precision) ||
      !SUNPrecision_GetDescriptor(destination->sunctx, dst_precision))
  {
    char src_buf[32], dst_buf[32], msg[224];
    snprintf(msg, sizeof(msg),
             "N_VConvert: unregistered storage precision (source=%s, "
             "destination=%s)",
             sunPrecisionName(source->sunctx, src_precision, src_buf,
                              sizeof(src_buf)),
             sunPrecisionName(destination->sunctx, dst_precision, dst_buf,
                              sizeof(dst_buf)));
    SUNRequireMsg(SUNFALSE, SUN_ERR_ARG_INCOMPATIBLE, msg,
                  SUN_ERR_ARG_INCOMPATIBLE);
  }
  if (source == destination) { return SUN_SUCCESS; }
  SUNRequireMsg(source->ops->nvgetlength && destination->ops->nvgetlength &&
                  source->ops->nvgetlocallength &&
                  destination->ops->nvgetlocallength,
                SUN_ERR_NOT_IMPLEMENTED,
                "Vector length operations are not implemented",
                SUN_ERR_NOT_IMPLEMENTED);
  SUNRequireMsg(N_VGetLength(source) == N_VGetLength(destination) &&
                  N_VGetLocalLength(source) == N_VGetLocalLength(destination),
                SUN_ERR_ARG_INCOMPATIBLE, "Vector lengths do not match",
                SUN_ERR_ARG_INCOMPATIBLE);
  if (destination->ops->nvconvert)
  {
    SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(destination));
    SUNErrCode err = destination->ops->nvconvert(source, destination);
    SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(destination));
    return err;
  }
  if (src_precision == dst_precision &&
      src_precision != SUN_PRECISION_COMPOSITE && destination->ops->nvscale &&
      destination->ops->nvscale == source->ops->nvscale)
  {
    SUNErrCode saved              = destination->sunctx->last_err;
    destination->sunctx->last_err = SUN_SUCCESS;
    N_VScale(SUN_RCONST(1.0), source, destination);
    SUNErrCode scale_err = destination->sunctx->last_err;
    if (scale_err == SUN_SUCCESS) { destination->sunctx->last_err = saved; }
    return scale_err < 0 ? scale_err : SUN_SUCCESS;
  }

  char src_buf[32], dst_buf[32], msg[224];
  snprintf(msg, sizeof(msg),
           "N_VConvert: no compatible conversion from %s to %s storage",
           sunPrecisionName(source->sunctx, src_precision, src_buf,
                            sizeof(src_buf)),
           sunPrecisionName(destination->sunctx, dst_precision, dst_buf,
                            sizeof(dst_buf)));
  SUNRequireMsg(SUNFALSE, SUN_ERR_ARG_INCOMPATIBLE, msg,
                SUN_ERR_ARG_INCOMPATIBLE);
}

static inline sunbooleantype nvHasWorkingPrecision(N_Vector v)
{
  return v && v->ops && v->sunctx &&
         (!v->ops->nvgetprecision ||
          v->ops->nvgetprecision(v) == SUN_PRECISION_WORKING);
}

static inline sunbooleantype nvCheckLegacyArrayPrecision(N_Vector v,
                                                         const char* func)
{
  if (!v || !v->ops) { return SUNFALSE; }
  if (nvHasWorkingPrecision(v)) { return SUNTRUE; }
  if (v->sunctx)
  {
    char work_buf[32], act_buf[32], msg[256];
    snprintf(msg, sizeof(msg),
             "%s requires %s (working) storage, but the vector stores %s "
             "(use N_VGetArrayPointerAs or N_VGetArrayPointerRaw)",
             func,
             sunPrecisionName(v->sunctx, SUN_PRECISION_WORKING, work_buf,
                              sizeof(work_buf)),
             sunPrecisionName(v->sunctx, N_VGetPrecision(v), act_buf,
                              sizeof(act_buf)));
    SUNHandleErrWithMsg(__LINE__, func, __FILE__, msg, SUN_ERR_ARG_INCOMPATIBLE,
                        v->sunctx);
  }
  return SUNFALSE;
}

sunscalartype* N_VGetArrayPointer(N_Vector v)
{
  if (!nvCheckLegacyArrayPrecision(v, __func__) || !v->ops->nvgetarraypointer)
  {
    return NULL;
  }
  return v->ops->nvgetarraypointer(v);
}

sunscalartype* N_VGetDeviceArrayPointer(N_Vector v)
{
  if (!nvCheckLegacyArrayPrecision(v, __func__) ||
      !v->ops->nvgetdevicearraypointer)
  {
    return NULL;
  }
  return v->ops->nvgetdevicearraypointer(v);
}

void N_VSetArrayPointer(sunscalartype* v_data, N_Vector v)
{
  if (nvCheckLegacyArrayPrecision(v, __func__) && v->ops->nvsetarraypointer)
  {
    v->ops->nvsetarraypointer(v_data, v);
  }
}

void N_VSetDeviceArrayPointer(sunscalartype* d_vdata, N_Vector v)
{
  if (nvCheckLegacyArrayPrecision(v, __func__) && v->ops->nvsetdevicearraypointer)
  {
    v->ops->nvsetdevicearraypointer(d_vdata, v);
  }
}

void* N_VGetArrayPointerRaw(N_Vector v)
{
  if (!v || !v->ops) { return NULL; }
  if (v->ops->nvgetarraypointerraw) { return v->ops->nvgetarraypointerraw(v); }
  return v->ops->nvgetarraypointer && nvHasWorkingPrecision(v)
           ? v->ops->nvgetarraypointer(v)
           : NULL;
}

void* N_VGetDeviceArrayPointerRaw(N_Vector v)
{
  if (!v || !v->ops) { return NULL; }
  if (v->ops->nvgetdevicearraypointerraw)
  {
    return v->ops->nvgetdevicearraypointerraw(v);
  }
  return v->ops->nvgetdevicearraypointer && nvHasWorkingPrecision(v)
           ? v->ops->nvgetdevicearraypointer(v)
           : NULL;
}

static SUNErrCode nvSetArrayPointerRaw(void* data, N_Vector v,
                                       sunbooleantype device)
{
  SUNFunctionBegin(v ? v->sunctx : NULL);
  SUNRequireMsg(v && v->ops, SUN_ERR_ARG_CORRUPT,
                "Invalid vector or operations table", SUN_ERR_ARG_CORRUPT);
  SUNErrCode (*setraw)(void*, N_Vector) =
    device ? v->ops->nvsetdevicearraypointerraw : v->ops->nvsetarraypointerraw;
  if (setraw) { return setraw(data, v); }
  void (*set)(sunscalartype*, N_Vector) = device ? v->ops->nvsetdevicearraypointer
                                                 : v->ops->nvsetarraypointer;
  if (set && nvHasWorkingPrecision(v))
  {
    set(data, v);
    return SUN_SUCCESS;
  }

  SUNRequireMsg(SUNFALSE, SUN_ERR_NOT_IMPLEMENTED,
                "Raw array pointer setter is not implemented",
                SUN_ERR_NOT_IMPLEMENTED);
}

SUNErrCode N_VSetArrayPointerRaw(void* data, N_Vector v)
{
  return nvSetArrayPointerRaw(data, v, SUNFALSE);
}

SUNErrCode N_VSetDeviceArrayPointerRaw(void* data, N_Vector v)
{
  return nvSetArrayPointerRaw(data, v, SUNTRUE);
}

static SUNErrCode nvGetArrayPointerForPrecision(N_Vector v,
                                                SUNPrecision precision,
                                                void** data_out,
                                                sunbooleantype device,
                                                const char* func)
{
  SUNFunctionBegin(v ? v->sunctx : NULL);
  SUNRequireMsg(data_out != NULL, SUN_ERR_ARG_CORRUPT,
                "Output data pointer is NULL", SUN_ERR_ARG_CORRUPT);
  *data_out = NULL;
  SUNRequireMsg(v && v->ops && v->sunctx, SUN_ERR_ARG_CORRUPT,
                "Invalid vector, operations table, or context",
                SUN_ERR_ARG_CORRUPT);
  if (precision == SUN_PRECISION_NONE ||
      precision == SUN_PRECISION_COMPOSITE ||
      !SUNPrecision_GetDescriptor(v->sunctx, precision))
  {
    char req_buf[32], msg[224];
    snprintf(msg, sizeof(msg),
             "%s requested invalid or unregistered storage precision %s", func,
             sunPrecisionName(v->sunctx, precision, req_buf, sizeof(req_buf)));
    SUNRequireMsg(SUNFALSE, SUN_ERR_ARG_INCOMPATIBLE, msg,
                  SUN_ERR_ARG_INCOMPATIBLE);
  }
  SUNPrecision actual = N_VGetPrecision(v);
  if (actual != precision)
  {
    char req_buf[32], act_buf[32], msg[224];
    snprintf(msg, sizeof(msg),
             "%s requested %s storage, but the vector stores %s", func,
             sunPrecisionName(v->sunctx, precision, req_buf, sizeof(req_buf)),
             sunPrecisionName(v->sunctx, actual, act_buf, sizeof(act_buf)));
    SUNRequireMsg(SUNFALSE, SUN_ERR_ARG_INCOMPATIBLE, msg,
                  SUN_ERR_ARG_INCOMPATIBLE);
  }
  *data_out = device ? N_VGetDeviceArrayPointerRaw(v)
                     : N_VGetArrayPointerRaw(v);
  return SUN_SUCCESS;
}

SUNErrCode N_VGetArrayPointerForPrecision(N_Vector v, SUNPrecision precision,
                                          void** data_out)
{
  return nvGetArrayPointerForPrecision(v, precision, data_out, SUNFALSE,
                                       __func__);
}

SUNErrCode N_VGetDeviceArrayPointerForPrecision(N_Vector v,
                                                SUNPrecision precision,
                                                void** data_out)
{
  return nvGetArrayPointerForPrecision(v, precision, data_out, SUNTRUE,
                                       __func__);
}

SUNComm N_VGetCommunicator(N_Vector v)
{
  if (v->ops->nvgetcommunicator) { return (v->ops->nvgetcommunicator(v)); }
  else { return (SUN_COMM_NULL); }
}

sunindextype N_VGetLength(N_Vector v)
{
  return ((sunindextype)v->ops->nvgetlength(v));
}

sunindextype N_VGetLocalLength(N_Vector v)
{
  return ((sunindextype)v->ops->nvgetlocallength(v));
}

/* -----------------------------------------------------------------
 * standard vector operations
 * -----------------------------------------------------------------*/

void N_VLinearSum(sunscalartype a, N_Vector x, sunscalartype b, N_Vector y,
                  N_Vector z)
{
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  z->ops->nvlinearsum(a, x, b, y, z);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return;
}

void N_VConst(sunscalartype c, N_Vector z)
{
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(z));
  z->ops->nvconst(c, z);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(z));
  return;
}

void N_VProd(N_Vector x, N_Vector y, N_Vector z)
{
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  z->ops->nvprod(x, y, z);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return;
}

void N_VDiv(N_Vector x, N_Vector y, N_Vector z)
{
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  z->ops->nvdiv(x, y, z);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return;
}

void N_VScale(sunscalartype c, N_Vector x, N_Vector z)
{
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  z->ops->nvscale(c, x, z);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return;
}

void N_VAbs(N_Vector x, N_Vector z)
{
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  z->ops->nvabs(x, z);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return;
}

void N_VInv(N_Vector x, N_Vector z)
{
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  z->ops->nvinv(x, z);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return;
}

void N_VAddConst(N_Vector x, sunscalartype b, N_Vector z)
{
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  z->ops->nvaddconst(x, b, z);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return;
}

static SUNPrecision nvGetRealPrecision(N_Vector v)
{
  SUNPrecision precision = N_VGetPrecision(v);
  if (precision == SUN_PRECISION_NONE) { return SUN_PRECISION_NONE; }
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  if (precision == SUN_PRECISION_WORKING) { return precision; }
#endif
  const SUNPrecisionDescriptor* desc = SUNPrecision_GetDescriptor(v->sunctx,
                                                                  precision);
  return desc && desc->domain == SUN_PRECISION_DOMAIN_REAL ? precision
                                                           : SUN_PRECISION_NONE;
}

/* How a scalar dot (global or local) is computed for vectors like v. This one
   rule backs both the N_VSupportsDotProd* queries and the N_VDotProd*
   dispatch, so the two cannot drift: use the scalar slot if it exists,
   otherwise the real slot if v stores a real format. The real path also needs
   the other operand to have the same real format; dispatch checks that. */
typedef enum
{
  NV_DOT_NONE,
  NV_DOT_SCALAR,
  NV_DOT_REAL
} nvDotPath;

static nvDotPath nvSelectDotPath(N_Vector v, sunbooleantype has_scalar_slot,
                                 sunbooleantype has_real_slot)
{
  if (has_scalar_slot) { return NV_DOT_SCALAR; }
  if (has_real_slot && nvGetRealPrecision(v) != SUN_PRECISION_NONE)
  {
    return NV_DOT_REAL;
  }
  return NV_DOT_NONE;
}

static nvDotPath nvDotPathGlobal(N_Vector v)
{
  return nvSelectDotPath(v, v->ops->nvdotprodscalar != NULL,
                         v->ops->nvdotprodreal != NULL);
}

static nvDotPath nvDotPathLocal(N_Vector v)
{
  return nvSelectDotPath(v, v->ops->nvdotprodlocalscalar != NULL,
                         v->ops->nvdotprodlocalreal != NULL);
}

sunbooleantype N_VSupportsDotProd(N_Vector v)
{
  if (!v || !v->ops) { return SUNFALSE; }
  return nvDotPathGlobal(v) != NV_DOT_NONE;
}

sunbooleantype N_VSupportsDotProdLocal(N_Vector v)
{
  if (!v || !v->ops) { return SUNFALSE; }
  return nvDotPathLocal(v) != NV_DOT_NONE;
}

/* Scalar-domain compatibility, not the presence of an operand: a NULL vector
   is compatible. Composite vectors answer from a value cached (and, for
   MPIManyVector, agreed across ranks) at construction, so this never enters
   a collective. */
sunbooleantype N_VSupportsScalar(N_Vector v)
{
  return sunVectorSupportsScalar(v);
}

#if defined(__GNUC__) || defined(__clang__)
#define SUN_NV_NOINLINE  __attribute__((noinline))
#define SUN_NV_LIKELY(x) __builtin_expect(!!(x), 1)
#elif defined(_MSC_VER)
#define SUN_NV_NOINLINE  __declspec(noinline)
#define SUN_NV_LIKELY(x) (x)
#else
#define SUN_NV_NOINLINE
#define SUN_NV_LIKELY(x) (x)
#endif

static SUN_NV_NOINLINE SUNErrCode nvDotProdRealSlow(N_Vector x, N_Vector y,
                                                    sunrealtype* result)
{
  SUNErrCode err = SUN_SUCCESS;
  if (!x || !y || !y->ops || !result)
  {
    SUNContext ctx = x ? x->sunctx : (y ? y->sunctx : NULL);
    if (ctx)
    {
      SUNHandleErrWithMsg(__LINE__, "N_VDotProdReal", __FILE__,
                          !result ? "result is NULL"
                                  : "Invalid vector or operations table",
                          SUN_ERR_ARG_CORRUPT, ctx);
    }
    return SUN_ERR_ARG_CORRUPT;
  }
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  if (y->ops->nvdotprodscalar)
  {
    /* Re(x^H y) is the exact real dot for every format. Call the slot, not
       N_VDotProd, which falls back to this function. */
    sunscalartype scalar_result;
    err = y->ops->nvdotprodscalar(x, y, &scalar_result);
    if (err == SUN_SUCCESS) { *result = SUN_REAL(scalar_result); }
  }
  else
  {
    SUNContext ctx = x->sunctx ? x->sunctx : y->sunctx;
    err            = SUN_ERR_NOT_IMPLEMENTED;
    if (ctx)
    {
      SUNHandleErrWithMsg(__LINE__, "N_VDotProdReal", __FILE__,
                          "Real dot product is not implemented", err, ctx);
    }
  }
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return err;
}

SUNErrCode N_VDotProdReal(N_Vector x, N_Vector y, sunrealtype* result)
{
  if (SUN_NV_LIKELY(x && y && y->ops && result && y->ops->nvdotprodreal))
  {
    SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
    SUNErrCode err = y->ops->nvdotprodreal(x, y, result);
    SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
    return err;
  }
  return nvDotProdRealSlow(x, y, result);
}

static SUN_NV_NOINLINE SUNErrCode nvDotProdSlow(N_Vector x, N_Vector y,
                                                sunscalartype* result)
{
  SUNErrCode err = SUN_SUCCESS;
  if (!x || !y || !y->ops || !result)
  {
    SUNContext ctx = x ? x->sunctx : (y ? y->sunctx : NULL);
    if (ctx)
    {
      SUNHandleErrWithMsg(__LINE__, "N_VDotProd", __FILE__,
                          !result ? "result is NULL"
                                  : "Invalid vector or operations table",
                          SUN_ERR_ARG_CORRUPT, ctx);
    }
    return SUN_ERR_ARG_CORRUPT;
  }
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  nvDotPath path = nvDotPathGlobal(y);
  /* A real dot is an exact fallback for matching real formats. The
     build's scalar type alone cannot tell us what x and y store. Call the
     slot, not N_VDotProdReal, which falls back to the scalar slot. */
  if (path == NV_DOT_REAL && nvGetRealPrecision(x) == nvGetRealPrecision(y))
  {
    sunrealtype real_result = SUN_RCONST(0.0);
    err                     = y->ops->nvdotprodreal(x, y, &real_result);
    if (err == SUN_SUCCESS) { *result = real_result; }
  }
  else
  {
    SUNContext ctx = x->sunctx ? x->sunctx : y->sunctx;
    err            = SUN_ERR_NOT_IMPLEMENTED;
    if (ctx)
    {
      SUNHandleErrWithMsg(__LINE__, "N_VDotProd", __FILE__,
                          "Scalar dot fallback requires a real dot slot and "
                          "matching real formats",
                          err, ctx);
    }
  }
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return err;
}

SUNErrCode N_VDotProd(N_Vector x, N_Vector y, sunscalartype* result)
{
  if (SUN_NV_LIKELY(x && y && y->ops && result && y->ops->nvdotprodscalar))
  {
    SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
    SUNErrCode err = y->ops->nvdotprodscalar(x, y, result);
    SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
    return err;
  }
  return nvDotProdSlow(x, y, result);
}

sunrealtype N_VMaxNorm(N_Vector x)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunrealtype)x->ops->nvmaxnorm(x));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunrealtype N_VWrmsNorm(N_Vector x, N_Vector w)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunrealtype)x->ops->nvwrmsnorm(x, w));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunrealtype N_VWrmsNormMask(N_Vector x, N_Vector w, N_Vector id)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunrealtype)x->ops->nvwrmsnormmask(x, w, id));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunrealtype N_VMin(N_Vector x)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunrealtype)x->ops->nvmin(x));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunrealtype N_VWL2Norm(N_Vector x, N_Vector w)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunrealtype)x->ops->nvwl2norm(x, w));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunrealtype N_VL1Norm(N_Vector x)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunrealtype)x->ops->nvl1norm(x));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

void N_VCompare(sunrealtype c, N_Vector x, N_Vector z)
{
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  z->ops->nvcompare(c, x, z);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return;
}

sunbooleantype N_VInvTest(N_Vector x, N_Vector z)
{
  sunbooleantype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunbooleantype)z->ops->nvinvtest(x, z));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunbooleantype N_VConstrMask(N_Vector c, N_Vector x, N_Vector m)
{
  sunbooleantype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(c));
  result = ((sunbooleantype)x->ops->nvconstrmask(c, x, m));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(c));
  return (result);
}

sunrealtype N_VMinQuotient(N_Vector num, N_Vector denom)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(num));
  result = ((sunrealtype)num->ops->nvminquotient(num, denom));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(num));
  return (result);
}

/* -----------------------------------------------------------------
 * OPTIONAL fused vector operations
 * -----------------------------------------------------------------*/

static inline SUNErrCode nvSaveClearErr(SUNContext sunctx)
{
  if (!sunctx) { return SUN_SUCCESS; }
  SUNErrCode saved = sunctx->last_err;
  sunctx->last_err = SUN_SUCCESS;
  return saved;
}

static inline SUNErrCode nvCheckVoidErr(SUNContext sunctx)
{
  if (!sunctx) { return SUN_SUCCESS; }
  return sunctx->last_err < 0 ? sunctx->last_err : SUN_SUCCESS;
}

static inline SUNErrCode nvFinishVoidErr(SUNContext sunctx, SUNErrCode saved)
{
  if (!sunctx) { return SUN_SUCCESS; }
  SUNErrCode err = sunctx->last_err;
  if (err == SUN_SUCCESS) { sunctx->last_err = saved; }
  return err < 0 ? err : SUN_SUCCESS;
}

SUNErrCode N_VLinearCombination(int nvec, sunscalartype* c, N_Vector* X,
                                N_Vector z)
{
  int i;
  SUNErrCode ier;

  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(X[0]));

  if (z->ops->nvlinearcombination != NULL)
  {
    ier = z->ops->nvlinearcombination(nvec, c, X, z);
  }
  else
  {
    SUNContext ctx   = z->sunctx;
    SUNErrCode saved = nvSaveClearErr(ctx);
    z->ops->nvscale(c[0], X[0], z);
    ier = nvCheckVoidErr(ctx);
    for (i = 1; i < nvec && ier == SUN_SUCCESS; i++)
    {
      z->ops->nvlinearsum(c[i], X[i], SUN_RCONST(1.0), z, z);
      ier = nvCheckVoidErr(ctx);
    }
    ier = nvFinishVoidErr(ctx, saved);
  }

  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(X[0]));
  return (ier);
}

SUNErrCode N_VScaleAddMulti(int nvec, sunscalartype* a, N_Vector x, N_Vector* Y,
                            N_Vector* Z)
{
  int i;
  SUNErrCode ier;

  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));

  if (x->ops->nvscaleaddmulti != NULL)
  {
    ier = x->ops->nvscaleaddmulti(nvec, a, x, Y, Z);
  }
  else
  {
    SUNContext ctx   = x->sunctx;
    SUNErrCode saved = nvSaveClearErr(ctx);
    ier              = SUN_SUCCESS;
    for (i = 0; i < nvec && ier == SUN_SUCCESS; i++)
    {
      x->ops->nvlinearsum(a[i], x, SUN_RCONST(1.0), Y[i], Z[i]);
      ier = nvCheckVoidErr(ctx);
    }
    ier = nvFinishVoidErr(ctx, saved);
  }

  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (ier);
}

SUNErrCode N_VDotProdMulti(int nvec, N_Vector x, N_Vector* Y,
                           sunscalartype* dotprods)
{
  int i;
  SUNErrCode ier;

  if (nvec < 0)
  {
    if (x && x->sunctx)
    {
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                          "nvec must be non-negative", SUN_ERR_ARG_OUTOFRANGE,
                          x->sunctx);
    }
    return SUN_ERR_ARG_OUTOFRANGE;
  }

  if (!x || !x->ops || (nvec > 0 && (!Y || !dotprods)))
  {
    if (x && x->sunctx)
    {
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                          "Invalid vector, operand array, or output array",
                          SUN_ERR_ARG_CORRUPT, x->sunctx);
    }
    return SUN_ERR_ARG_CORRUPT;
  }

  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));

  if (x->ops->nvdotprodmulti != NULL)
  {
    ier = x->ops->nvdotprodmulti(nvec, x, Y, dotprods);
  }
  else
  {
    ier = SUN_SUCCESS;
    for (i = 0; i < nvec; i++)
    {
      /* The multi-dot conjugates each Y[i]. The scalar dot conjugates its
         first argument, so pass Y[i] first. */
      ier = N_VDotProd(Y[i], x, &dotprods[i]);
      if (ier != SUN_SUCCESS) { break; }
    }
  }

  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (ier);
}

/* -----------------------------------------------------------------
 * OPTIONAL vector array operations
 * -----------------------------------------------------------------*/

SUNErrCode N_VLinearSumVectorArray(int nvec, sunscalartype a, N_Vector* X,
                                   sunscalartype b, N_Vector* Y, N_Vector* Z)
{
  int i;
  SUNErrCode ier;

  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(X[0]));

  if (Z[0]->ops->nvlinearsumvectorarray != NULL)
  {
    ier = Z[0]->ops->nvlinearsumvectorarray(nvec, a, X, b, Y, Z);
  }
  else
  {
    SUNContext ctx   = Z[0]->sunctx;
    SUNErrCode saved = nvSaveClearErr(ctx);
    ier              = SUN_SUCCESS;
    for (i = 0; i < nvec && ier == SUN_SUCCESS; i++)
    {
      Z[0]->ops->nvlinearsum(a, X[i], b, Y[i], Z[i]);
      ier = nvCheckVoidErr(ctx);
    }
    ier = nvFinishVoidErr(ctx, saved);
  }

  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(X[0]));
  return (ier);
}

SUNErrCode N_VScaleVectorArray(int nvec, sunscalartype* c, N_Vector* X,
                               N_Vector* Z)
{
  int i;
  SUNErrCode ier;

  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(X[0]));

  if (Z[0]->ops->nvscalevectorarray != NULL)
  {
    ier = Z[0]->ops->nvscalevectorarray(nvec, c, X, Z);
  }
  else
  {
    SUNContext ctx   = Z[0]->sunctx;
    SUNErrCode saved = nvSaveClearErr(ctx);
    ier              = SUN_SUCCESS;
    for (i = 0; i < nvec && ier == SUN_SUCCESS; i++)
    {
      Z[0]->ops->nvscale(c[i], X[i], Z[i]);
      ier = nvCheckVoidErr(ctx);
    }
    ier = nvFinishVoidErr(ctx, saved);
  }

  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(X[0]));
  return (ier);
}

SUNErrCode N_VConstVectorArray(int nvec, sunscalartype c, N_Vector* Z)
{
  int i;
  SUNErrCode ier;

  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(Z[0]));

  if (Z[0]->ops->nvconstvectorarray != NULL)
  {
    ier = Z[0]->ops->nvconstvectorarray(nvec, c, Z);
  }
  else
  {
    SUNContext ctx   = Z[0]->sunctx;
    SUNErrCode saved = nvSaveClearErr(ctx);
    ier              = SUN_SUCCESS;
    for (i = 0; i < nvec && ier == SUN_SUCCESS; i++)
    {
      Z[0]->ops->nvconst(c, Z[i]);
      ier = nvCheckVoidErr(ctx);
    }
    ier = nvFinishVoidErr(ctx, saved);
  }

  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(Z[0]));
  return (ier);
}

SUNErrCode N_VWrmsNormVectorArray(int nvec, N_Vector* X, N_Vector* W,
                                  sunrealtype* nrm)
{
  int i;
  SUNErrCode ier;

  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(X[0]));

  if (X[0]->ops->nvwrmsnormvectorarray != NULL)
  {
    ier = X[0]->ops->nvwrmsnormvectorarray(nvec, X, W, nrm);
  }
  else
  {
    SUNContext ctx   = X[0]->sunctx;
    SUNErrCode saved = nvSaveClearErr(ctx);
    ier              = SUN_SUCCESS;
    for (i = 0; i < nvec && ier == SUN_SUCCESS; i++)
    {
      nrm[i] = X[0]->ops->nvwrmsnorm(X[i], W[i]);
      ier    = nvCheckVoidErr(ctx);
    }
    ier = nvFinishVoidErr(ctx, saved);
  }

  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(X[0]));
  return (ier);
}

SUNErrCode N_VWrmsNormMaskVectorArray(int nvec, N_Vector* X, N_Vector* W,
                                      N_Vector id, sunrealtype* nrm)
{
  int i;
  SUNErrCode ier;

  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(X[0]));

  if (id->ops->nvwrmsnormmaskvectorarray != NULL)
  {
    ier = id->ops->nvwrmsnormmaskvectorarray(nvec, X, W, id, nrm);
  }
  else
  {
    SUNContext ctx   = id->sunctx;
    SUNErrCode saved = nvSaveClearErr(ctx);
    ier              = SUN_SUCCESS;
    for (i = 0; i < nvec && ier == SUN_SUCCESS; i++)
    {
      nrm[i] = id->ops->nvwrmsnormmask(X[i], W[i], id);
      ier    = nvCheckVoidErr(ctx);
    }
    ier = nvFinishVoidErr(ctx, saved);
  }

  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(X[0]));
  return (ier);
}

SUNErrCode N_VScaleAddMultiVectorArray(int nvec, int nsum, sunscalartype* a,
                                       N_Vector* X, N_Vector** Y, N_Vector** Z)
{
  int i, j, ier;
  N_Vector* YY = NULL;
  N_Vector* ZZ = NULL;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(X[0]));

  if (X[0]->ops->nvscaleaddmultivectorarray != NULL)
  {
    ier = X[0]->ops->nvscaleaddmultivectorarray(nvec, nsum, a, X, Y, Z);
  }
  else if (X[0]->ops->nvscaleaddmulti != NULL)
  {
    /* allocate arrays of vectors */
    YY = (N_Vector*)malloc(nsum * sizeof(N_Vector));
    ZZ = (N_Vector*)malloc(nsum * sizeof(N_Vector));
    if (YY == NULL || ZZ == NULL)
    {
      free(YY);
      free(ZZ);
      SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(X[0]));
      return (SUN_ERR_MALLOC_FAIL);
    }

    ier = SUN_SUCCESS;
    for (i = 0; i < nvec; i++)
    {
      for (j = 0; j < nsum; j++)
      {
        YY[j] = Y[j][i];
        ZZ[j] = Z[j][i];
      }

      ier = X[0]->ops->nvscaleaddmulti(nsum, a, X[i], YY, ZZ);
      if (ier != 0) { break; }
    }

    /* free array of vectors */
    free(YY);
    free(ZZ);
  }
  else
  {
    SUNContext ctx   = X[0]->sunctx;
    SUNErrCode saved = nvSaveClearErr(ctx);
    ier              = SUN_SUCCESS;
    for (i = 0; i < nvec && ier == SUN_SUCCESS; i++)
    {
      for (j = 0; j < nsum && ier == SUN_SUCCESS; j++)
      {
        X[0]->ops->nvlinearsum(a[j], X[i], SUN_RCONST(1.0), Y[j][i], Z[j][i]);
        ier = nvCheckVoidErr(ctx);
      }
    }
    ier = nvFinishVoidErr(ctx, saved);
  }

  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(X[0]));
  return (ier);
}

SUNErrCode N_VLinearCombinationVectorArray(int nvec, int nsum, sunscalartype* c,
                                           N_Vector** X, N_Vector* Z)
{
  int i, j, ier;
  N_Vector* Y = NULL;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(X[0][0]));

  if (Z[0]->ops->nvlinearcombinationvectorarray != NULL)
  {
    ier = Z[0]->ops->nvlinearcombinationvectorarray(nvec, nsum, c, X, Z);
  }
  else if (Z[0]->ops->nvlinearcombination != NULL)
  {
    /* allocate array of vectors */
    Y = (N_Vector*)malloc(nsum * sizeof(N_Vector));
    if (Y == NULL)
    {
      SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(X[0][0]));
      return (SUN_ERR_MALLOC_FAIL);
    }

    ier = SUN_SUCCESS;
    for (i = 0; i < nvec; i++)
    {
      for (j = 0; j < nsum; j++) { Y[j] = X[j][i]; }

      ier = Z[0]->ops->nvlinearcombination(nsum, c, Y, Z[i]);
      if (ier != 0) { break; }
    }

    /* free array of vectors */
    free(Y);
  }
  else
  {
    SUNContext ctx   = Z[0]->sunctx;
    SUNErrCode saved = nvSaveClearErr(ctx);
    ier              = SUN_SUCCESS;
    for (i = 0; i < nvec && ier == SUN_SUCCESS; i++)
    {
      Z[0]->ops->nvscale(c[0], X[0][i], Z[i]);
      ier = nvCheckVoidErr(ctx);
      for (j = 1; j < nsum && ier == SUN_SUCCESS; j++)
      {
        Z[0]->ops->nvlinearsum(c[j], X[j][i], SUN_RCONST(1.0), Z[i], Z[i]);
        ier = nvCheckVoidErr(ctx);
      }
    }
    ier = nvFinishVoidErr(ctx, saved);
  }

  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(X[0][0]));
  return (ier);
}

/* -----------------------------------------------------------------
 * OPTIONAL local reduction kernels (no parallel communication)
 * -----------------------------------------------------------------*/

SUNErrCode N_VDotProdLocalReal(N_Vector x, N_Vector y, sunrealtype* result)
{
  SUNErrCode err = SUN_SUCCESS;
  if (!x || !y || !y->ops || !result)
  {
    SUNContext ctx = x ? x->sunctx : (y ? y->sunctx : NULL);
    if (ctx)
    {
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                          !result ? "result is NULL"
                                  : "Invalid vector or operations table",
                          SUN_ERR_ARG_CORRUPT, ctx);
    }
    return SUN_ERR_ARG_CORRUPT;
  }
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  if (y->ops->nvdotprodlocalreal)
  {
    err = y->ops->nvdotprodlocalreal(x, y, result);
  }
  else if (y->ops->nvdotprodlocalscalar)
  {
    /* Re(x^H y) is the exact real dot for every format. */
    sunscalartype scalar_result;
    err = y->ops->nvdotprodlocalscalar(x, y, &scalar_result);
    if (err == SUN_SUCCESS) { *result = SUN_REAL(scalar_result); }
  }
  else
  {
    SUNContext ctx = x->sunctx ? x->sunctx : y->sunctx;
    err            = SUN_ERR_NOT_IMPLEMENTED;
    if (ctx)
    {
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                          "Real local dot product is not implemented", err,
                          ctx);
    }
  }
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return err;
}

SUNErrCode N_VDotProdLocal(N_Vector x, N_Vector y, sunscalartype* result)
{
  SUNErrCode err = SUN_SUCCESS;
  if (!x || !y || !y->ops || !result)
  {
    SUNContext ctx = x ? x->sunctx : (y ? y->sunctx : NULL);
    if (ctx)
    {
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                          !result ? "result is NULL"
                                  : "Invalid vector or operations table",
                          SUN_ERR_ARG_CORRUPT, ctx);
    }
    return SUN_ERR_ARG_CORRUPT;
  }
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  nvDotPath path = nvDotPathLocal(y);
  if (path == NV_DOT_SCALAR) { err = y->ops->nvdotprodlocalscalar(x, y, result); }
  else
  {
    /* A real local dot is an exact fallback for matching real formats, as in
       N_VDotProd. Call the slot, not N_VDotProdLocalReal, which falls back to
       this slot. */
    if (path == NV_DOT_REAL && nvGetRealPrecision(x) == nvGetRealPrecision(y))
    {
      sunrealtype real_result = SUN_RCONST(0.0);
      err                     = y->ops->nvdotprodlocalreal(x, y, &real_result);
      if (err == SUN_SUCCESS) { *result = real_result; }
    }
    else
    {
      SUNContext ctx = x->sunctx ? x->sunctx : y->sunctx;
      err            = SUN_ERR_NOT_IMPLEMENTED;
      if (ctx)
      {
        SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                            "Scalar local dot product is not implemented", err,
                            ctx);
      }
    }
  }
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (err);
}

sunrealtype N_VMaxNormLocal(N_Vector x)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunrealtype)x->ops->nvmaxnormlocal(x));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunrealtype N_VMinLocal(N_Vector x)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunrealtype)x->ops->nvminlocal(x));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunrealtype N_VL1NormLocal(N_Vector x)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunrealtype)x->ops->nvl1normlocal(x));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunrealtype N_VWSqrSumLocal(N_Vector x, N_Vector w)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunrealtype)x->ops->nvwsqrsumlocal(x, w));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunrealtype N_VWSqrSumMaskLocal(N_Vector x, N_Vector w, N_Vector id)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunrealtype)x->ops->nvwsqrsummasklocal(x, w, id));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunbooleantype N_VInvTestLocal(N_Vector x, N_Vector z)
{
  sunbooleantype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunbooleantype)z->ops->nvinvtestlocal(x, z));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunbooleantype N_VConstrMaskLocal(N_Vector c, N_Vector x, N_Vector m)
{
  sunbooleantype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  result = ((sunbooleantype)x->ops->nvconstrmasklocal(c, x, m));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (result);
}

sunrealtype N_VMinQuotientLocal(N_Vector num, N_Vector denom)
{
  sunrealtype result;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(num));
  result = ((sunrealtype)num->ops->nvminquotientlocal(num, denom));
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(num));
  return (result);
}

/* -------------------------------------------
 * OPTIONAL single buffer reduction operations
 * -------------------------------------------*/

SUNErrCode N_VDotProdMultiLocal(int nvec, N_Vector x, N_Vector* Y,
                                sunscalartype* dotprods)
{
  SUNFunctionBegin(x ? x->sunctx : NULL);
  SUNErrCode ier = SUN_SUCCESS;
  int i          = 0;

  if (nvec < 0)
  {
    if (SUNCTX_)
    {
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                          "nvec must be non-negative", SUN_ERR_ARG_OUTOFRANGE,
                          SUNCTX_);
    }
    return SUN_ERR_ARG_OUTOFRANGE;
  }

  if (!x || !x->ops || (nvec > 0 && (!Y || !dotprods)))
  {
    if (SUNCTX_)
    {
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                          "Invalid vector, operand array, or output array",
                          SUN_ERR_ARG_CORRUPT, SUNCTX_);
    }
    return SUN_ERR_ARG_CORRUPT;
  }

  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));

  if (x->ops->nvdotprodmultilocal)
  {
    ier = x->ops->nvdotprodmultilocal(nvec, x, Y, dotprods);
  }
  else if (nvDotPathLocal(x) == NV_DOT_SCALAR)
  {
    /* Multi-dot conjugates Y, unlike the scalar dot's first operand x. */
    for (i = 0; i < nvec; i++)
    {
      if (!Y[i] || !Y[i]->ops)
      {
        ier = SUN_ERR_ARG_CORRUPT;
        if (SUNCTX_)
        {
          SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                              "Vector array element is NULL", ier, SUNCTX_);
        }
        break;
      }
      ier = x->ops->nvdotprodlocalscalar(Y[i], x, &dotprods[i]);
      if (ier != SUN_SUCCESS) { break; }
    }
  }
  else
  {
    SUNPrecision precision = nvGetRealPrecision(x);
    if (nvDotPathLocal(x) != NV_DOT_REAL)
    {
      ier = SUN_ERR_NOT_IMPLEMENTED;
    }
    /* Reject the whole real fallback before writing any results. */
    for (i = 0; ier == SUN_SUCCESS && i < nvec; i++)
    {
      if (!Y[i]) { ier = SUN_ERR_ARG_CORRUPT; }
      else if (precision != nvGetRealPrecision(Y[i]))
      {
        ier = SUN_ERR_NOT_IMPLEMENTED;
      }
    }
    if (ier == SUN_SUCCESS)
    {
      for (i = 0; i < nvec; i++)
      {
        sunrealtype real_result = SUN_RCONST(0.0);
        ier = x->ops->nvdotprodlocalreal(x, Y[i], &real_result);
        if (ier != SUN_SUCCESS) { break; }
        dotprods[i] = real_result;
      }
    }
    else if (SUNCTX_)
    {
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                          ier == SUN_ERR_ARG_CORRUPT
                            ? "Vector array element is NULL"
                            : "Scalar local dot product is not implemented",
                          ier, SUNCTX_);
    }
  }

  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));

  return ier;
}

SUNErrCode N_VDotProdMultiAllReduce(int nvec, N_Vector x, sunscalartype* sum)
{
  SUNFunctionBegin(x->sunctx);
  SUNErrCode ier = SUN_SUCCESS;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  SUNAssert(x->ops->nvdotprodmultiallreduce, SUN_ERR_NOT_IMPLEMENTED);
  ier = x->ops->nvdotprodmultiallreduce(nvec, x, sum);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return ier;
}

/* ------------------------------------
 * OPTIONAL XBraid interface operations
 * ------------------------------------*/

SUNErrCode N_VBufSize(N_Vector x, sunindextype* size)
{
  SUNFunctionBegin(x->sunctx);
  SUNErrCode ier = SUN_SUCCESS;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  SUNAssert(x->ops->nvbufsize, SUN_ERR_NOT_IMPLEMENTED);
  ier = x->ops->nvbufsize(x, size);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (ier);
}

SUNErrCode N_VBufPack(N_Vector x, void* buf)
{
  SUNFunctionBegin(x->sunctx);
  SUNErrCode ier = SUN_SUCCESS;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  SUNAssert(x->ops->nvbufpack, SUN_ERR_NOT_IMPLEMENTED);
  ier = x->ops->nvbufpack(x, buf);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (ier);
}

SUNErrCode N_VBufUnpack(N_Vector x, void* buf)
{
  SUNFunctionBegin(x->sunctx);
  SUNErrCode ier = SUN_SUCCESS;
  SUNDIALS_MARK_FUNCTION_BEGIN(getSUNProfiler(x));
  SUNAssert(x->ops->nvbufunpack, SUN_ERR_NOT_IMPLEMENTED);
  ier = x->ops->nvbufunpack(x, buf);
  SUNDIALS_MARK_FUNCTION_END(getSUNProfiler(x));
  return (ier);
}

/* -----------------------------------------------------------------
 * Additional functions exported by the generic NVECTOR:
 *   N_VNewVectorArray
 *   N_VCloneEmptyVectorArray
 *   N_VCloneVectorArray
 *   N_VDestroyVectorArray
 * -----------------------------------------------------------------*/

N_Vector* N_VNewVectorArray(int count, SUNContext sunctx)
{
  SUNFunctionBegin(sunctx);
  N_Vector* vs = NULL;
  vs           = (N_Vector*)malloc(count * sizeof(N_Vector));
  SUNAssertNull(vs, SUN_ERR_MALLOC_FAIL);
  return vs;
}

N_Vector* N_VCloneEmptyVectorArray(int count, N_Vector w)
{
  SUNFunctionBegin(w->sunctx);
  N_Vector* vs = NULL;
  int j;

  SUNAssertNull(count > 0, SUN_ERR_ARG_OUTOFRANGE);

  vs = (N_Vector*)malloc(count * sizeof(N_Vector));
  SUNAssertNull(vs, SUN_ERR_MALLOC_FAIL);

  for (j = 0; j < count; j++)
  {
    vs[j] = N_VCloneEmpty(w);
    SUNCheckLastErrNoRet();
    if (SUNContext_PeekLastError(SUNCTX_) < 0)
    {
      N_VDestroyVectorArray(vs, j - 1);
      return (NULL);
    }
  }

  return (vs);
}

N_Vector* N_VCloneVectorArray(int count, N_Vector w)
{
  SUNFunctionBegin(w->sunctx);
  int j;
  N_Vector* vs = NULL;

  SUNAssertNull(count > 0, SUN_ERR_ARG_OUTOFRANGE);

  vs = (N_Vector*)malloc(count * sizeof(N_Vector));
  SUNAssertNull(vs, SUN_ERR_MALLOC_FAIL);

  for (j = 0; j < count; j++)
  {
    vs[j] = N_VClone(w);
    SUNCheckLastErrNoRet();
    if (SUNContext_PeekLastError(SUNCTX_) < 0)
    {
      N_VDestroyVectorArray(vs, j - 1);
      return (NULL);
    }
  }

  return (vs);
}

void N_VDestroyVectorArray(N_Vector* vs, int count)
{
  int j;

  if (vs == NULL) { return; }

  for (j = 0; j < count; j++)
  {
    N_VDestroy(vs[j]);
    vs[j] = NULL;
  }

  free(vs);

  return;
}

/* These function are really only for users of the Fortran interface */
N_Vector N_VGetVecAtIndexVectorArray(N_Vector* vs, int index)
{
  SUNFunctionBegin(vs[0]->sunctx);
  SUNAssertNull(index >= 0, SUN_ERR_ARG_OUTOFRANGE);
  return vs[index];
}

void N_VSetVecAtIndexVectorArray(N_Vector* vs, int index, N_Vector w)
{
  SUNFunctionBegin(w->sunctx);
  SUNAssertVoid(index >= 0, SUN_ERR_ARG_OUTOFRANGE);
  vs[index] = w;
}

/* -----------------------------------------------------------------
 * Debugging functions
 * ----------------------------------------------------------------- */

void N_VPrint(N_Vector v)
{
  if (v == NULL) { printf("NULL Vector\n"); }
  else if (v->ops->nvprint == NULL) { printf("NULL Print Op\n"); }
  else { v->ops->nvprint(v); }
}

void N_VPrintFile(N_Vector v, FILE* outfile)
{
  if (outfile != NULL)
  {
    if (v == NULL) { fprintf(outfile, "NULL Vector\n"); }
    else if (v->ops->nvprintfile == NULL)
    {
      fprintf(outfile, "NULL PrintFile Op\n");
    }
    else { v->ops->nvprintfile(v, outfile); }
  }
}
