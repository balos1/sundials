/* -----------------------------------------------------------------
 * Programmer(s): Daniel R. Reynolds @ UMBC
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
 * Regression tests for SUNClassicalGS reorthogonalization.
 * -----------------------------------------------------------------*/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <nvector/nvector_serial.h>
#include <sundials/sundials_iterative.h>
#include <sundials/sundials_math.h>
#include <sundials/sundials_types.h>

#define NVEC 3
#define LDIM 4

static void set_value(N_Vector v, int i, sunrealtype re, sunrealtype im)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  NV_Ith_S(v, i) = SUN_CCONST(re, im);
#else
  (void)im;
  NV_Ith_S(v, i) = re;
#endif
}

static int check_orthogonal(N_Vector v, N_Vector q, sunrealtype tol,
                            const char* label)
{
  sunscalartype dot = SUN_RCONST(0.0);
  SUNErrCode retval = N_VDotProdComplex(v, q, &dot);
  if (retval != SUN_SUCCESS || !isfinite(SUN_REAL(dot)) ||
      !isfinite(SUN_IMAG(dot)) || SUNRabs(SUN_REAL(dot)) > tol ||
      SUNRabs(SUN_IMAG(dot)) > tol)
  {
    fprintf(stderr, "%s: dot = %.17g %+.17gi (retval = %d), expected zero\n",
            label, (double)SUN_REAL(dot), (double)SUN_IMAG(dot), (int)retval);
    return 1;
  }
  return 0;
}

int main(void)
{
  SUNContext sunctx       = NULL;
  N_Vector* v             = NULL;
  N_Vector* vtemp         = NULL;
  sunscalartype** h       = NULL;
  sunscalartype* stemp    = NULL;
  sunrealtype norm        = SUN_RCONST(0.0);
  int fails               = 0;
  const sunrealtype tol   = SUN_RCONST(500.0) * SUN_UNIT_ROUNDOFF;
  const sunrealtype delta = SUN_RCONST(0.0001);

  if (SUNContext_Create(SUN_COMM_NULL, &sunctx) != SUN_SUCCESS)
  {
    fprintf(stderr, "SUNContext_Create failed\n");
    return 1;
  }

  {
    N_Vector vtemplate = N_VNew_Serial(LDIM, sunctx);
    if (vtemplate == NULL)
    {
      fprintf(stderr, "N_VNew_Serial failed\n");
      SUNContext_Free(&sunctx);
      return 1;
    }
    v = N_VCloneVectorArray(NVEC, vtemplate);
    N_VDestroy(vtemplate);
  }
  if (v == NULL)
  {
    fprintf(stderr, "N_VCloneVectorArray failed\n");
    SUNContext_Free(&sunctx);
    return 1;
  }

  vtemp = (N_Vector*)calloc(NVEC, sizeof(*vtemp));
  stemp = (sunscalartype*)calloc(NVEC, sizeof(*stemp));
  h     = (sunscalartype**)calloc(NVEC, sizeof(*h));
  if (vtemp == NULL || stemp == NULL || h == NULL)
  {
    fprintf(stderr, "workspace allocation failed\n");
    fails = 1;
    goto cleanup;
  }
  for (int i = 0; i < NVEC; i++)
  {
    h[i] = (sunscalartype*)calloc(NVEC, sizeof(**h));
    if (h[i] == NULL)
    {
      fprintf(stderr, "Hessenberg row allocation failed\n");
      fails = 1;
      goto cleanup;
    }
  }

  /* Case 1: p < k.  The old implementation used v[0] instead of v[i0]
     in the vector-array workspaces and read one entry past their active
     ranges during reorthogonalization. */
  set_value(v[0], 0, SUN_RCONST(1.0), SUN_RCONST(0.5));
  set_value(v[0], 1, SUN_RCONST(-2.0), SUN_RCONST(1.0));
  set_value(v[0], 2, SUN_RCONST(0.5), SUN_RCONST(-1.0));
  set_value(v[0], 3, SUN_RCONST(3.0), SUN_RCONST(0.25));

  set_value(v[1], 0, SUN_RCONST(1.0), SUN_RCONST(0.0));
  set_value(v[1], 1, SUN_RCONST(2.0), SUN_RCONST(-1.0));
  set_value(v[1], 2, SUN_RCONST(3.0), SUN_RCONST(0.5));
  set_value(v[1], 3, SUN_RCONST(4.0), SUN_RCONST(-0.5));

  {
    N_Vector v1_orig = N_VClone(v[1]);
    N_Vector w       = N_VClone(v[1]);
    if (v1_orig == NULL || w == NULL)
    {
      fprintf(stderr, "temporary vector allocation failed\n");
      N_VDestroy(v1_orig);
      N_VDestroy(w);
      fails = 1;
      goto cleanup;
    }

    set_value(w, 0, SUN_RCONST(4.0), SUN_RCONST(-1.0));
    set_value(w, 1, SUN_RCONST(-3.0), SUN_RCONST(2.0));
    set_value(w, 2, SUN_RCONST(2.0), SUN_RCONST(1.0));
    set_value(w, 3, SUN_RCONST(-1.0), SUN_RCONST(0.75));

    {
      sunscalartype v1norm2 = SUN_RCONST(0.0);
      fails |= N_VDotProdComplex(v[1], v[1], &v1norm2) != SUN_SUCCESS;
      N_VScale(SUN_RCONST(1.0) / SUNRsqrt(SUN_REAL(v1norm2)), v[1], v[1]);
    }
    N_VScale(SUN_RCONST(1.0), v[1], v1_orig);
    N_VLinearSum(SUN_RCONST(1.0), v[1], delta, w, v[2]);

/* Sentinels must be untouched by a p < k call. */
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
    stemp[2] = SUN_CCONST(42.0, -17.0);
#else
    stemp[2] = SUN_RCONST(42.0);
#endif
    vtemp[2] = v[0];
    norm     = SUN_RCONST(-1.0);
    fails |= SUNClassicalGS(v, h, 2, 1, &norm, stemp, vtemp) != SUN_SUCCESS;

    if (!(norm > SUN_RCONST(0.0)) || !isfinite(norm))
    {
      fprintf(stderr, "Case 1: invalid orthogonalized norm %.17g\n",
              (double)norm);
      fails = 1;
    }
    else
    {
      N_VScale(SUN_RCONST(1.0) / norm, v[2], v[2]);
      fails |= check_orthogonal(v[2], v1_orig, tol, "Case 1");
    }

    N_VDestroy(v1_orig);
    N_VDestroy(w);
  }

  /* Case 2: i0 = 0 and ||v[k]|| < 1.  The old implementation compared
     against ||v[k]||^2 and skipped a necessary reorthogonalization. */
  for (int i = 0; i < NVEC; i++) { N_VConst(SUN_RCONST(0.0), v[i]); }
  for (int i = 0; i < NVEC; i++)
  {
    for (int j = 0; j < NVEC; j++) { h[i][j] = SUN_RCONST(0.0); }
  }

  set_value(v[0], 0, SUN_RCONST(1.0), SUN_RCONST(0.0));
  set_value(v[0], 1, SUN_RCONST(2.0), SUN_RCONST(0.0));
  set_value(v[0], 2, SUN_RCONST(3.0), SUN_RCONST(0.0));
  set_value(v[0], 3, SUN_RCONST(4.0), SUN_RCONST(0.0));
  N_VScale(SUN_RCONST(1.0) / SUNRsqrt(SUN_RCONST(30.0)), v[0], v[0]);

  set_value(v[1], 0, SUN_RCONST(2.0), SUN_RCONST(0.0));
  set_value(v[1], 1, SUN_RCONST(-1.0), SUN_RCONST(0.0));
  N_VScale(SUN_RCONST(1.0) / SUNRsqrt(SUN_RCONST(5.0)), v[1], v[1]);

  {
    N_Vector w = N_VClone(v[1]);
    if (w == NULL)
    {
      fprintf(stderr, "temporary vector allocation failed\n");
      fails = 1;
      goto cleanup;
    }
    set_value(w, 0, SUN_RCONST(1.0), SUN_RCONST(-0.5));
    set_value(w, 1, SUN_RCONST(2.0), SUN_RCONST(0.25));
    set_value(w, 2, SUN_RCONST(-4.0), SUN_RCONST(1.0));
    set_value(w, 3, SUN_RCONST(2.0), SUN_RCONST(-1.0));

    N_VLinearSum(SUN_RCONST(0.01), v[1], SUN_RCONST(0.01) * delta, w, v[2]);
    norm = SUN_RCONST(-1.0);
    fails |= SUNClassicalGS(v, h, 2, 2, &norm, stemp, vtemp) != SUN_SUCCESS;
    if (!(norm > SUN_RCONST(0.0)) || !isfinite(norm))
    {
      fprintf(stderr, "Case 2: invalid orthogonalized norm %.17g\n",
              (double)norm);
      fails = 1;
    }
    else
    {
      N_VScale(SUN_RCONST(1.0) / norm, v[2], v[2]);
      fails |= check_orthogonal(v[2], v[0], tol, "Case 2 (v0)");
      fails |= check_orthogonal(v[2], v[1], tol, "Case 2 (v1)");
    }
    N_VDestroy(w);
  }

cleanup:
  if (h != NULL)
  {
    for (int i = 0; i < NVEC; i++) { free(h[i]); }
  }
  free(h);
  free(stemp);
  free(vtemp);
  N_VDestroyVectorArray(v, NVEC);
  SUNContext_Free(&sunctx);

  if (fails) { fprintf(stderr, "SUNClassicalGS regression test failed\n"); }
  return fails;
}