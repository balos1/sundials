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

#include <stdio.h>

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

#endif
