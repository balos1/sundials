/* -----------------------------------------------------------------------------
 * SUNDIALS Copyright Start
 * Copyright (c) 2025-2026, Lawrence Livermore National Security,
 * University of Maryland Baltimore County, and the SUNDIALS contributors.
 * See the top-level LICENSE and NOTICE files for details.
 * SPDX-License-Identifier: BSD-3-Clause
 * SUNDIALS Copyright End
 * ---------------------------------------------------------------------------*/

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "kinsol/kinsol.h"
#include "kinsol/kinsol_impl.h"
#include "nvector/nvector_serial.h"
#include "sundials/sundials_math.h"

#define NVEC               8
#define MMAX               4
#define NCYCLES            6
#define NCOLS              (MMAX + NCYCLES)
#define RCOL(col, row, ld) ((col) * (ld) + (row))

static int add_column(N_Vector* Q, sunscalartype* R, N_Vector col, int m, int ld)
{
  N_Vector v = N_VClone(col);
  if (!v) { return 1; }
  N_VScale(SUN_RCONST(1.0), col, v);

  for (int j = 0; j < m; j++)
  {
    sunscalartype dot = SUN_CCONST(0.0, 0.0);
    if (N_VDotProdComplex(Q[j], v, &dot) != SUN_SUCCESS)
    {
      N_VDestroy(v);
      return 1;
    }
    R[RCOL(m, j, ld)] = dot;
    N_VLinearSum(SUN_RCONST(1.0), v, -dot, Q[j], v);
  }

  sunscalartype dot = SUN_CCONST(0.0, 0.0);
  if (N_VDotProdComplex(v, v, &dot) != SUN_SUCCESS)
  {
    N_VDestroy(v);
    return 1;
  }
  R[RCOL(m, m, ld)] = SUNRsqrt(SUN_REAL(dot));
  if (!(SUN_REAL(R[RCOL(m, m, ld)]) > SUN_RCONST(0.0)))
  {
    N_VDestroy(v);
    return 1;
  }
  N_VScale(SUN_RCONST(1.0) / R[RCOL(m, m, ld)], v, Q[m]);
  N_VDestroy(v);
  return 0;
}

static int check_qr(N_Vector* A, N_Vector* Q, sunscalartype* R, int offset,
                    int ncols, int ld, sunrealtype tol)
{
  N_Vector recon = N_VClone(Q[0]);
  N_Vector diff  = N_VClone(Q[0]);
  int retval     = 0;

  if (!recon || !diff) { return 1; }

  for (int i = 0; i < ld; i++)
  {
    for (int j = 0; j < ld; j++)
    {
      sunscalartype dot      = SUN_CCONST(0.0, 0.0);
      sunscalartype expected = (i == j) ? SUN_CCONST(1.0, 0.0)
                                        : SUN_CCONST(0.0, 0.0);
      if (N_VDotProdComplex(Q[i], Q[j], &dot) != SUN_SUCCESS)
      {
        printf("FAIL: N_VDotProdComplex returned an error\n");
        retval = 1;
        goto cleanup;
      }
      if (!isfinite(SUN_REAL(dot)) || !isfinite(SUN_IMAG(dot)) ||
          SUNabs(dot - expected) > tol)
      {
        printf("FAIL: Q^H Q entry (%d,%d) = %g%+gi, expected %g%+gi\n", i, j,
               (double)SUN_REAL(dot), (double)SUN_IMAG(dot),
               (double)SUN_REAL(expected), (double)SUN_IMAG(expected));
        retval = 1;
        goto cleanup;
      }
    }
  }

  for (int j = 0; j < ncols; j++)
  {
    N_VConst(SUN_RCONST(0.0), recon);
    for (int i = 0; i < ld; i++)
    {
      N_VLinearSum(SUN_RCONST(1.0), recon, R[RCOL(j, i, ld)], Q[i], recon);
    }
    N_VLinearSum(SUN_RCONST(1.0), recon, -SUN_RCONST(1.0), A[offset + j], diff);
    sunrealtype err = N_VMaxNorm(diff);
    if (!isfinite(err) || err > tol)
    {
      printf("FAIL: QR reconstruction column %d error = %g (tol = %g)\n",
             offset + j, (double)err, (double)tol);
      retval = 1;
      goto cleanup;
    }
  }

  for (int j = 0; j < ncols; j++)
  {
    for (int i = j + 1; i < ld; i++)
    {
      sunscalartype entry = R[RCOL(j, i, ld)];
      if (!isfinite(SUN_REAL(entry)) || !isfinite(SUN_IMAG(entry)) ||
          SUNabs(entry) > tol)
      {
        printf("FAIL: R(%d,%d) = %g%+gi is not zero\n", i, j,
               (double)SUN_REAL(entry), (double)SUN_IMAG(entry));
        retval = 1;
        goto cleanup;
      }
    }
  }

cleanup:
  N_VDestroy(recon);
  N_VDestroy(diff);
  return retval;
}

static void fill_column(N_Vector v, int col)
{
  sunscalartype* data = N_VGetArrayPointer(v);
  unsigned int state  = 17u + 101u * (unsigned int)(col + 1);

  for (int i = 0; i < NVEC; i++)
  {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    sunrealtype real = (sunrealtype)(state & 0xffff) / SUN_RCONST(32768.0) -
                       SUN_RCONST(1.0);
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    sunrealtype imag = (sunrealtype)(state & 0xffff) / SUN_RCONST(32768.0) -
                       SUN_RCONST(1.0);
    data[i] = SUN_COMPLEX(real, imag);
#else
    data[i] = real;
#endif
  }
}

int main(void)
{
  SUNContext sunctx = NULL;
  N_Vector A[NCOLS] = {NULL};
  N_Vector Q[MMAX]  = {NULL};
  sunscalartype R[MMAX * MMAX];
  struct KINMemRec kin_mem;
  int retval = 0;

  if (SUNContext_Create(SUN_COMM_NULL, &sunctx) != SUN_SUCCESS) { return 1; }

  memset(R, 0, sizeof(R));

  for (int j = 0; j < NCOLS; j++)
  {
    A[j] = N_VNew_Serial(NVEC, sunctx);
    if (!A[j]) { return 1; }
    fill_column(A[j], j);
  }
  for (int j = 0; j < MMAX; j++)
  {
    Q[j] = N_VNew_Serial(NVEC, sunctx);
    if (!Q[j]) { return 1; }
  }

  for (int j = 0; j < MMAX; j++)
  {
    if (add_column(Q, R, A[j], j, MMAX))
    {
      printf("FAIL: initial QR factorization\n");
      return 1;
    }
  }

  kin_mem.kin_vtemp2  = N_VNew_Serial(NVEC, sunctx);
  kin_mem.kin_orth_aa = KIN_ORTH_MGS;
  if (!kin_mem.kin_vtemp2) { return 1; }

  sunrealtype tol = SUN_RCONST(1000.0) * SUN_UNIT_ROUNDOFF;
  int offset      = 0;

  if (check_qr(A, Q, R, 0, MMAX, MMAX, tol))
  {
    printf("FAIL: initial check\n");
    return 1;
  }

  for (int cycle = 0; cycle < NCYCLES; cycle++, offset++)
  {
    if (KINAndersonAccQRDelete(&kin_mem, Q, R, MMAX) != KIN_SUCCESS)
    {
      printf("FAIL: KINAndersonAccQRDelete returned an error in cycle %d\n",
             cycle);
      retval = 1;
      break;
    }

    /* Deleting the oldest column leaves A[offset+1:offset+MMAX]. */
    if (check_qr(A, Q, R, offset + 1, MMAX - 1, MMAX, tol))
    {
      printf("FAIL: invalid downdated QR factorization in cycle %d\n", cycle);
      retval = 1;
      break;
    }

    /* Add a fresh column, as KINSOL does before the next deletion. */
    if (add_column(Q, R, A[offset + MMAX], MMAX - 1, MMAX))
    {
      printf("FAIL: adding a column in cycle %d\n", cycle);
      retval = 1;
      break;
    }

    if (check_qr(A, Q, R, offset + 1, MMAX, MMAX, tol))
    {
      printf("FAIL: invalid updated QR factorization in cycle %d\n", cycle);
      retval = 1;
      break;
    }
  }

  if (!retval) { printf("PASS\n"); }

  N_VDestroy(kin_mem.kin_vtemp2);
  for (int j = 0; j < NCOLS; j++) { N_VDestroy(A[j]); }
  for (int j = 0; j < MMAX; j++) { N_VDestroy(Q[j]); }
  SUNContext_Free(&sunctx);
  return retval;
}