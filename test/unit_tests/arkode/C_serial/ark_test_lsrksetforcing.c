/* -----------------------------------------------------------------------------
 * Programmer(s): Daniel R. Reynolds @ UMBC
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
 * Unit test for LSRKStep's internal polynomial forcing wrapper.
 * ---------------------------------------------------------------------------*/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "arkode/arkode_lsrkstep.h"
#include "arkode/arkode_lsrkstep_impl.h"
#include "nvector/nvector_serial.h"
#include "sundials/sundials_math.h"
#include "sundials/sundials_types.h"

#define NEQ       3
#define NFORCING  16
#define TSHIFT    SUN_RCONST(0.25)
#define TSCALE    SUN_RCONST(0.5)
#define TEST_TIME SUN_RCONST(0.5)

static int zero_rhs(sunrealtype t, N_Vector y, N_Vector f, void* user_data);
static void set_component(N_Vector v, sunindextype i, sunrealtype re,
                          sunrealtype im);

int main(void)
{
  SUNContext sunctx     = NULL;
  N_Vector y            = NULL;
  N_Vector f            = NULL;
  N_Vector* forcing     = NULL;
  void* arkode_mem      = NULL;
  ARKodeMem ark_mem     = NULL;
  int retval            = 0;
  int fails             = 0;
  const sunrealtype tau = (TEST_TIME - TSHIFT) / TSCALE;
  const sunrealtype tol = SUN_RCONST(100.0) * SUN_UNIT_ROUNDOFF;

  retval = SUNContext_Create(SUN_COMM_NULL, &sunctx);
  if (retval != SUN_SUCCESS)
  {
    fprintf(stderr, "SUNContext_Create failed with retval = %d\n", retval);
    return 1;
  }

  y = N_VNew_Serial(NEQ, sunctx);
  if (y == NULL)
  {
    fprintf(stderr, "N_VNew_Serial failed\n");
    SUNContext_Free(&sunctx);
    return 1;
  }
  N_VConst(SUN_RCONST(0.0), y);

  f = N_VClone(y);
  if (f == NULL)
  {
    fprintf(stderr, "N_VClone failed\n");
    N_VDestroy(y);
    SUNContext_Free(&sunctx);
    return 1;
  }

  forcing = N_VCloneVectorArray(NFORCING, y);
  if (forcing == NULL)
  {
    fprintf(stderr, "N_VCloneVectorArray failed\n");
    N_VDestroy(f);
    N_VDestroy(y);
    SUNContext_Free(&sunctx);
    return 1;
  }

  for (int j = 0; j < NFORCING; j++)
  {
    for (sunindextype i = 0; i < NEQ; i++)
    {
      set_component(forcing[j], i,
                    SUN_RCONST(0.25) * (j + 1) + SUN_RCONST(0.125) * i,
                    SUN_RCONST(0.5) * (j + 1) - SUN_RCONST(0.25) * i);
    }
  }

  arkode_mem = LSRKStepCreateSSP(zero_rhs, SUN_RCONST(0.0), y, sunctx);
  if (arkode_mem == NULL)
  {
    fprintf(stderr, "LSRKStepCreateSSP failed\n");
    fails = 1;
    goto cleanup;
  }
  ark_mem = (ARKodeMem)arkode_mem;

  retval = lsrkStep_SetInnerForcing(ark_mem, TSHIFT, TSCALE, forcing, NFORCING);
  if (retval != ARK_SUCCESS)
  {
    fprintf(stderr, "lsrkStep_SetInnerForcing failed with retval = %d\n", retval);
    fails = 1;
    goto cleanup;
  }

  retval = lsrkStep_f_forcing(TEST_TIME, y, f, arkode_mem);
  if (retval != ARK_SUCCESS)
  {
    fprintf(stderr, "lsrkStep_f_forcing failed with retval = %d\n", retval);
    fails = 1;
    goto cleanup;
  }

  for (sunindextype i = 0; i < NEQ; i++)
  {
    sunscalartype expected = SUN_RCONST(0.0);
    sunscalartype power    = SUN_RCONST(1.0);

    for (int j = 0; j < NFORCING; j++)
    {
      expected += power * NV_Ith_S(forcing[j], i);
      power *= tau;
    }

    const sunscalartype computed = NV_Ith_S(f, i);
    const sunrealtype real_error =
      SUNRabs(SUN_REAL(computed) - SUN_REAL(expected));
    const sunrealtype imag_error =
      SUNRabs(SUN_IMAG(computed) - SUN_IMAG(expected));

    if (!isfinite(SUN_REAL(computed)) || !isfinite(SUN_IMAG(computed)) ||
        !isfinite(real_error) || !isfinite(imag_error) || real_error > tol ||
        imag_error > tol)
    {
      fprintf(stderr,
              "Forcing mismatch at component %lld: computed = %.17g %+.17gi, "
              "expected = %.17g %+.17gi\n",
              (long long)i, (double)SUN_REAL(computed),
              (double)SUN_IMAG(computed), (double)SUN_REAL(expected),
              (double)SUN_IMAG(expected));
      fails = 1;
    }
  }

cleanup:
  ARKodeFree(&arkode_mem);
  if (forcing != NULL) { N_VDestroyVectorArray(forcing, NFORCING); }
  N_VDestroy(f);
  N_VDestroy(y);
  SUNContext_Free(&sunctx);

  return fails;
}

static int zero_rhs(sunrealtype t, N_Vector y, N_Vector f, void* user_data)
{
  (void)t;
  (void)y;
  (void)user_data;
  N_VConst(SUN_RCONST(0.0), f);
  return ARK_SUCCESS;
}

static void set_component(N_Vector v, sunindextype i, sunrealtype re,
                          sunrealtype im)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  NV_Ith_S(v, i) = SUN_CCONST(re, im);
#else
  (void)im;
  NV_Ith_S(v, i) = re;
#endif
}