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

#include "kinsol/kinsol.h"
#include "nvector/nvector_serial.h"
#include "sundials/sundials_math.h"

#define NEQ 3
#define ONE SUN_RCONST(1.0)

#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
#if defined(SUNDIALS_DOUBLE_PRECISION)
#define SUNsin(x) csin(x)
#define SUNcos(x) ccos(x)
#elif defined(SUNDIALS_SINGLE_PRECISION)
#define SUNsin(x) csinf(x)
#define SUNcos(x) ccosf(x)
#elif defined(SUNDIALS_EXTENDED_PRECISION)
#define SUNsin(x) csinl(x)
#define SUNcos(x) ccosl(x)
#endif
#else
#if defined(SUNDIALS_DOUBLE_PRECISION)
#define SUNsin(x) sin(x)
#define SUNcos(x) cos(x)
#elif defined(SUNDIALS_SINGLE_PRECISION)
#define SUNsin(x) sinf(x)
#define SUNcos(x) cosf(x)
#elif defined(SUNDIALS_EXTENDED_PRECISION)
#define SUNsin(x) sinl(x)
#define SUNcos(x) cosl(x)
#endif
#endif

static int fp_function(N_Vector x, N_Vector g, void* user_data)
{
  sunscalartype* xdata = N_VGetArrayPointer(x);
  sunscalartype* gdata = N_VGetArrayPointer(g);
  (void)user_data;

  if (!xdata || !gdata) { return -1; }

  sunscalartype xv = xdata[0];
  sunscalartype y  = xdata[1];
  sunscalartype z  = xdata[2];

#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  gdata[0] = (ONE / SUN_RCONST(4.0)) *
             (SUNsin(y) + SUN_CCONST(0.0, 1.0) * z + ONE);
  gdata[1] = (ONE / SUN_RCONST(5.0)) *
             (xv * xv + SUNcos(z) + SUN_CCONST(0.0, 2.0));
  gdata[2] = (ONE / SUN_RCONST(6.0)) * (SUNexp(-xv) + y + SUN_RCONST(3.0));
#else
  gdata[0] = (ONE / SUN_RCONST(3.0)) * SUNcos((y - ONE) * z) +
             ONE / SUN_RCONST(6.0);
  gdata[1] = (ONE / SUN_RCONST(9.0)) *
               SUNRsqrt(xv * xv + SUNsin(z) + SUN_RCONST(1.06)) +
             SUN_RCONST(0.9);
  gdata[2] = -(ONE / SUN_RCONST(20.0)) * SUNexp(-xv * (y - ONE)) -
             (SUN_RCONST(10.0) * SUN_RCONST(3.1415926535898) - SUN_RCONST(3.0)) /
               SUN_RCONST(60.0);
#endif

  return 0;
}

static int check_solution(N_Vector x, sunrealtype tol)
{
  const sunscalartype* data = N_VGetArrayPointer(x);
  if (!data) { return 1; }

#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  /* Keep enough digits for extended-precision builds. */
  const sunscalartype exact[NEQ] =
    {SUN_CCONST(SUN_RCONST(0.284431010495646231941),
                SUN_RCONST(0.270316860780537844951)),
     SUN_CCONST(SUN_RCONST(0.161171328433805184131),
                SUN_RCONST(0.426222405956759911599)),
     SUN_CCONST(SUN_RCONST(0.647714942265063368238),
                SUN_RCONST(0.0375487713558818918227))};
#else
  const sunscalartype exact[NEQ] = {SUN_RCONST(0.5), SUN_RCONST(1.0),
                                    -SUN_RCONST(3.1415926535898) /
                                      SUN_RCONST(6.0)};
#endif

  for (int i = 0; i < NEQ; i++)
  {
    sunrealtype real_error = SUNRabs(SUN_REAL(data[i]) - SUN_REAL(exact[i]));
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
    sunrealtype imag_error = SUNRabs(SUN_IMAG(data[i]) - SUN_IMAG(exact[i]));
    if (!isfinite(real_error) || !isfinite(imag_error) || real_error > tol ||
        imag_error > tol)
#else
    if (!isfinite(real_error) || real_error > tol)
#endif
    {
      printf("FAIL: component %d = %.17g%+.17gi, expected %.17g%+.17gi\n", i,
             (double)SUN_REAL(data[i]), (double)SUN_IMAG(data[i]),
             (double)SUN_REAL(exact[i]), (double)SUN_IMAG(exact[i]));
      return 1;
    }
  }

  return 0;
}

static int run_case(int maa, int orth, sunrealtype check_tol)
{
  SUNContext sunctx = NULL;
  N_Vector x        = NULL;
  N_Vector scale    = NULL;
  void* kmem        = NULL;
  int retval        = 0;

  if (SUNContext_Create(SUN_COMM_NULL, &sunctx) != SUN_SUCCESS) { return 1; }

  x = N_VNew_Serial(NEQ, sunctx);
  if (!x)
  {
    retval = 1;
    goto cleanup;
  }
  scale = N_VClone(x);
  if (!scale)
  {
    retval = 1;
    goto cleanup;
  }
  N_VConst(ONE, scale);

  sunscalartype* data = N_VGetArrayPointer(x);
  if (!data)
  {
    retval = 1;
    goto cleanup;
  }
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  data[0] = SUN_CCONST(0.1, 0.01);
  data[1] = SUN_CCONST(0.1, -0.02);
  data[2] = SUN_CCONST(-0.1, 0.03);
#else
  data[0] = SUN_RCONST(0.1);
  data[1] = SUN_RCONST(0.1);
  data[2] = -SUN_RCONST(0.1);
#endif

  kmem = KINCreate(sunctx);
  if (!kmem)
  {
    retval = 1;
    goto cleanup;
  }

  retval = KINInit(kmem, fp_function, x);
  if (retval) { goto cleanup; }
  retval = KINSetMAA(kmem, maa);
  if (retval) { goto cleanup; }
  retval = KINSetOrthAA(kmem, orth);
  if (retval) { goto cleanup; }
  retval = KINSetNumMaxIters(kmem, 100);
  if (retval) { goto cleanup; }
  retval = KINSetFuncNormTol(kmem, SUN_RCONST(10.0) * SUN_UNIT_ROUNDOFF);
  if (retval) { goto cleanup; }

  retval = KINSol(kmem, x, KIN_FP, scale, scale);
  if (retval != KIN_SUCCESS)
  {
    printf("FAIL: KINSol returned %d for maa=%d, orth=%d\n", retval, maa, orth);
    retval = 1;
    goto cleanup;
  }

  retval = check_solution(x, check_tol);
  if (retval) { printf("FAIL: maa=%d, orth=%d\n", maa, orth); }

cleanup:
  if (kmem) { KINFree(&kmem); }
  if (scale) { N_VDestroy(scale); }
  if (x) { N_VDestroy(x); }
  if (sunctx) { SUNContext_Free(&sunctx); }
  return retval;
}

int main(void)
{
  const int maa_values[]  = {1, 2, 3, 4, 5, 6};
  const int orth_values[] = {KIN_ORTH_MGS, KIN_ORTH_ICWY, KIN_ORTH_CGS2,
                             KIN_ORTH_DCGS2};
  sunrealtype check_tol   = SUN_RCONST(10000.0) * SUN_UNIT_ROUNDOFF;

  for (unsigned i = 0; i < sizeof(maa_values) / sizeof(maa_values[0]); i++)
  {
    for (unsigned j = 0; j < sizeof(orth_values) / sizeof(orth_values[0]); j++)
    {
      if (run_case(maa_values[i], orth_values[j], check_tol)) { return 1; }
    }
  }

  printf("PASS\n");
  return 0;
}
