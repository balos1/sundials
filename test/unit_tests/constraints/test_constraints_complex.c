/* -----------------------------------------------------------------------------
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
 * Verify that solvers reject complex-valued inequality constraints while
 * still allowing constraints to be disabled by passing NULL.
 * ---------------------------------------------------------------------------*/

#include <stdio.h>

#include "nvector/nvector_serial.h"
#include "sundials/sundials_context.h"
#include "sundials/sundials_types.h"

#if defined(CONSTRAINTS_TEST_ARKODE)
#include "arkode/arkode_arkstep.h"
#define SOLVER_NAME        "ARKODE"
#define EXPECTED_REJECTION ARK_STEPPER_UNSUPPORTED
#elif defined(CONSTRAINTS_TEST_CVODE)
#include "cvode/cvode.h"
#define SOLVER_NAME        "CVODE"
#define EXPECTED_REJECTION CV_ILL_INPUT
#elif defined(CONSTRAINTS_TEST_CVODES)
#include "cvodes/cvodes.h"
#define SOLVER_NAME        "CVODES"
#define EXPECTED_REJECTION CV_ILL_INPUT
#elif defined(CONSTRAINTS_TEST_IDA)
#include "ida/ida.h"
#define SOLVER_NAME        "IDA"
#define EXPECTED_REJECTION IDA_ILL_INPUT
#elif defined(CONSTRAINTS_TEST_IDAS)
#include "idas/idas.h"
#define SOLVER_NAME        "IDAS"
#define EXPECTED_REJECTION IDA_ILL_INPUT
#elif defined(CONSTRAINTS_TEST_KINSOL)
#include "kinsol/kinsol.h"
#define SOLVER_NAME        "KINSOL"
#define EXPECTED_REJECTION KIN_ILL_INPUT
#else
#error "A solver must be selected for the complex constraints test"
#endif

#if defined(CONSTRAINTS_TEST_ARKODE)
static int rhs(sunrealtype t, N_Vector y, N_Vector ydot, void* user_data)
{
  (void)t;
  (void)y;
  (void)user_data;
  N_VConst(SUN_RCONST(0.0), ydot);
  return 0;
}
#endif

int main(void)
{
  SUNContext sunctx = NULL;
  N_Vector y        = NULL;
  void* mem         = NULL;
  int flag;
  int retval = 0;

  flag = SUNContext_Create(SUN_COMM_NULL, &sunctx);
  if (flag != SUN_SUCCESS)
  {
    fprintf(stderr, "SUNContext_Create failed with flag %d\n", flag);
    return 1;
  }

  y = N_VNew_Serial(1, sunctx);
  if (y == NULL)
  {
    fprintf(stderr, "N_VNew_Serial failed\n");
    SUNContext_Free(&sunctx);
    return 1;
  }
  N_VConst(SUN_RCONST(1.0), y);

#if defined(CONSTRAINTS_TEST_ARKODE)
  mem = ARKStepCreate(rhs, NULL, SUN_RCONST(0.0), y, sunctx);
#elif defined(CONSTRAINTS_TEST_CVODE) || defined(CONSTRAINTS_TEST_CVODES)
  mem = CVodeCreate(CV_BDF, sunctx);
#elif defined(CONSTRAINTS_TEST_IDA) || defined(CONSTRAINTS_TEST_IDAS)
  mem = IDACreate(sunctx);
#elif defined(CONSTRAINTS_TEST_KINSOL)
  mem = KINCreate(sunctx);
#endif

  if (mem == NULL)
  {
    fprintf(stderr, "%s: solver creation failed\n", SOLVER_NAME);
    N_VDestroy(y);
    SUNContext_Free(&sunctx);
    return 1;
  }

#if defined(CONSTRAINTS_TEST_ARKODE)
  flag = ARKodeSetConstraints(mem, y);
#elif defined(CONSTRAINTS_TEST_CVODE) || defined(CONSTRAINTS_TEST_CVODES)
  flag = CVodeSetConstraints(mem, y);
#elif defined(CONSTRAINTS_TEST_IDA) || defined(CONSTRAINTS_TEST_IDAS)
  flag = IDASetConstraints(mem, y);
#elif defined(CONSTRAINTS_TEST_KINSOL)
  flag = KINSetConstraints(mem, y);
#endif

  if (flag != EXPECTED_REJECTION)
  {
    fprintf(stderr, "%s: expected constraint rejection %d, got %d\n",
            SOLVER_NAME, EXPECTED_REJECTION, flag);
    retval = 1;
  }

#if defined(CONSTRAINTS_TEST_ARKODE)
  flag = ARKodeSetConstraints(mem, NULL);
#elif defined(CONSTRAINTS_TEST_CVODE) || defined(CONSTRAINTS_TEST_CVODES)
  flag = CVodeSetConstraints(mem, NULL);
#elif defined(CONSTRAINTS_TEST_IDA) || defined(CONSTRAINTS_TEST_IDAS)
  flag = IDASetConstraints(mem, NULL);
#elif defined(CONSTRAINTS_TEST_KINSOL)
  flag = KINSetConstraints(mem, NULL);
#endif

  if (flag != 0)
  {
    fprintf(stderr, "%s: clearing constraints failed with flag %d\n",
            SOLVER_NAME, flag);
    retval = 1;
  }

  if (retval == 0)
  {
    printf("%s: complex constraints rejected and NULL clearing passed\n",
           SOLVER_NAME);
  }

#if defined(CONSTRAINTS_TEST_ARKODE)
  ARKodeFree(&mem);
#elif defined(CONSTRAINTS_TEST_CVODE) || defined(CONSTRAINTS_TEST_CVODES)
  CVodeFree(&mem);
#elif defined(CONSTRAINTS_TEST_IDA) || defined(CONSTRAINTS_TEST_IDAS)
  IDAFree(&mem);
#elif defined(CONSTRAINTS_TEST_KINSOL)
  KINFree(&mem);
#endif

  N_VDestroy(y);
  SUNContext_Free(&sunctx);

  return retval;
}