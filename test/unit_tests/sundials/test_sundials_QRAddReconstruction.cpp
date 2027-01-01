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
 * Regression test for delayed reorthogonalization in SUNQRAdd_DCGS2
 * and SUNQRAdd_DCGS2_SB.  The columns are built through repeated QRAdd
 * calls so that the previous column is only orthogonal to roundoff.
 * -----------------------------------------------------------------*/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <nvector/nvector_serial.h>
#include <sundials/sundials_iterative.h>
#include <sundials/sundials_math.h>
#include <sundials/sundials_types.h>

#define LDIM 4
#define MMAX 4
#define NCOL 3

/* Private workspace layout from sundials_iterative_impl.h. */
typedef struct _SUNQRData* SUNQRData;

struct _SUNQRData
{
  N_Vector vtemp;
  N_Vector vtemp2;
  sunscalartype* temp_array;
};

typedef SUNErrCode (*QRAddFn)(N_Vector*, sunscalartype*, N_Vector, int, int,
                              void*);

static SUNErrCode local_allreduce(int nvec, N_Vector x, sunscalartype* sums)
{
  (void)nvec;
  (void)x;
  (void)sums;
  return SUN_SUCCESS;
}

static void set_value(N_Vector v, int i, sunrealtype re, sunrealtype im)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  NV_Ith_S(v, i) = SUN_CCONST(re, im);
#else
  (void)im;
  NV_Ith_S(v, i) = re;
#endif
}

static int check_reconstruction(N_Vector* Q, const sunscalartype* R,
                                N_Vector* A, sunrealtype tol, const char* label)
{
  int fails      = 0;
  N_Vector recon = N_VClone(Q[0]);
  if (recon == NULL)
  {
    fprintf(stderr, "%s: clone failed\n", label);
    return 1;
  }

  for (int col = 0; col < NCOL; col++)
  {
    N_VConst(SUN_RCONST(0.0), recon);
    for (int j = 0; j <= col; j++)
    {
      N_VLinearSum(SUN_RCONST(1.0), recon, R[col * MMAX + j], Q[j], recon);
    }

    for (int i = 0; i < LDIM; i++)
    {
      const sunscalartype expected = NV_Ith_S(A[col], i);
      const sunscalartype computed = NV_Ith_S(recon, i);
      const sunrealtype real_error =
        SUNRabs(SUN_REAL(computed) - SUN_REAL(expected));
      const sunrealtype imag_error =
        SUNRabs(SUN_IMAG(computed) - SUN_IMAG(expected));

      if (!isfinite(SUN_REAL(computed)) || !isfinite(SUN_IMAG(computed)) ||
          !isfinite(real_error) || !isfinite(imag_error) || real_error > tol ||
          imag_error > tol)
      {
        fprintf(stderr,
                "%s: column %d component %d reconstruction error = "
                "%.17g %+.17gi (computed %.17g %+.17gi, expected %.17g "
                "%+.17gi)\n",
                label, col, i, (double)real_error, (double)imag_error,
                (double)SUN_REAL(computed), (double)SUN_IMAG(computed),
                (double)SUN_REAL(expected), (double)SUN_IMAG(expected));
        fails = 1;
      }
    }
  }

  N_VDestroy(recon);
  return fails;
}

static int run_case(SUNContext sunctx, QRAddFn qradd, int single_buffer,
                    const char* label)
{
  int fails               = 0;
  N_Vector tmpl           = N_VNew_Serial(LDIM, sunctx);
  N_Vector* Q             = N_VCloneVectorArray(MMAX, tmpl);
  N_Vector* A             = N_VCloneVectorArray(NCOL, tmpl);
  N_Vector df             = N_VClone(tmpl);
  N_Vector w              = N_VClone(tmpl);
  SUNQRData qrdata        = (SUNQRData)calloc(1, sizeof(*qrdata));
  sunscalartype* R        = (sunscalartype*)calloc(MMAX * MMAX, sizeof(*R));
  const sunrealtype tol   = SUN_RCONST(500.0) * SUN_UNIT_ROUNDOFF;
  const sunrealtype delta = SUNRsqrt(SUN_UNIT_ROUNDOFF);

  if (Q == NULL || A == NULL || df == NULL || w == NULL || qrdata == NULL ||
      R == NULL)
  {
    fprintf(stderr, "%s: allocation failed\n", label);
    N_VDestroyVectorArray(Q, MMAX);
    N_VDestroyVectorArray(A, NCOL);
    N_VDestroy(df);
    N_VDestroy(w);
    free(qrdata);
    free(R);
    N_VDestroy(tmpl);
    return 1;
  }

  qrdata->vtemp      = N_VClone(tmpl);
  qrdata->vtemp2     = N_VClone(tmpl);
  qrdata->temp_array = (sunscalartype*)calloc(2 * MMAX * MMAX,
                                              sizeof(sunscalartype));
  if (qrdata->vtemp == NULL || qrdata->vtemp2 == NULL ||
      qrdata->temp_array == NULL)
  {
    fprintf(stderr, "%s: workspace allocation failed\n", label);
    N_VDestroy(qrdata->vtemp);
    N_VDestroy(qrdata->vtemp2);
    free(qrdata->temp_array);
    N_VDestroyVectorArray(Q, MMAX);
    N_VDestroyVectorArray(A, NCOL);
    N_VDestroy(df);
    N_VDestroy(w);
    free(qrdata);
    free(R);
    N_VDestroy(tmpl);
    return 1;
  }

  if (single_buffer)
  {
    qrdata->vtemp->ops->nvdotprodmultiallreduce = local_allreduce;
  }

  /* First column. */
  set_value(A[0], 0, SUN_RCONST(1.0), SUN_RCONST(0.5));
  set_value(A[0], 1, SUN_RCONST(2.0), SUN_RCONST(-1.0));
  set_value(A[0], 2, SUN_RCONST(-1.0), SUN_RCONST(0.25));
  set_value(A[0], 3, SUN_RCONST(0.5), SUN_RCONST(1.5));

  /* Second column is nearly dependent on the first, leaving a small
     nonorthogonality in Q[1] after its single-projection update. */
  set_value(w, 0, SUN_RCONST(4.0), SUN_RCONST(-1.0));
  set_value(w, 1, SUN_RCONST(-3.0), SUN_RCONST(2.0));
  set_value(w, 2, SUN_RCONST(2.0), SUN_RCONST(1.0));
  set_value(w, 3, SUN_RCONST(-1.0), SUN_RCONST(0.75));
  N_VLinearSum(SUN_RCONST(1.0), A[0], delta, w, A[1]);

  /* Third column triggers delayed reorthogonalization of column 1. */
  set_value(A[2], 0, SUN_RCONST(1.0), SUN_RCONST(-2.0));
  set_value(A[2], 1, SUN_RCONST(-1.0), SUN_RCONST(0.5));
  set_value(A[2], 2, SUN_RCONST(2.0), SUN_RCONST(1.0));
  set_value(A[2], 3, SUN_RCONST(3.0), SUN_RCONST(-0.25));

  for (int m = 0; m < NCOL; m++)
  {
    N_VScale(SUN_RCONST(1.0), A[m], df);
    const SUNErrCode retval = qradd(Q, R, df, m, MMAX, qrdata);
    if (retval != SUN_SUCCESS)
    {
      fprintf(stderr, "%s: QRAdd failed at m = %d with retval = %d\n", label, m,
              (int)retval);
      fails = 1;
      goto cleanup;
    }
  }

  fails |= check_reconstruction(Q, R, A, tol, label);

cleanup:
  N_VDestroy(qrdata->vtemp);
  N_VDestroy(qrdata->vtemp2);
  free(qrdata->temp_array);
  free(qrdata);
  free(R);
  N_VDestroyVectorArray(Q, MMAX);
  N_VDestroyVectorArray(A, NCOL);
  N_VDestroy(df);
  N_VDestroy(w);
  N_VDestroy(tmpl);

  return fails;
}

int main(void)
{
  SUNContext sunctx = NULL;
  int fails         = 0;

  if (SUNContext_Create(SUN_COMM_NULL, &sunctx) != SUN_SUCCESS)
  {
    fprintf(stderr, "SUNContext_Create failed\n");
    return 1;
  }

  fails |= run_case(sunctx, SUNQRAdd_DCGS2, 0, "SUNQRAdd_DCGS2");
  fails |= run_case(sunctx, SUNQRAdd_DCGS2_SB, 1, "SUNQRAdd_DCGS2_SB");

  SUNContext_Free(&sunctx);

  if (fails) { fprintf(stderr, "SUNQRAdd reconstruction test failed\n"); }
  return fails;
}