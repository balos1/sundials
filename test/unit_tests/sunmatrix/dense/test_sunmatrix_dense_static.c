/* -----------------------------------------------------------------
 * SUNDIALS Copyright Start
 * Copyright (c) 2025-2026, Lawrence Livermore National Security,
 * University of Maryland Baltimore County, and the SUNDIALS contributors.
 * All rights reserved.
 *
 * See the top-level LICENSE and NOTICE files for details.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * SUNDIALS Copyright End
 * -----------------------------------------------------------------
 * Pure C consumer test verifying sundials_sunmatrixdense_static links
 * cleanly without explicitly naming the C++ standard library.
 * -----------------------------------------------------------------*/

#include <stdio.h>
#include <stdlib.h>

#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>
#include <sunmatrix/sunmatrix_dense.h>

#define CHECK(cond)                                                 \
  do {                                                              \
    if (!(cond))                                                    \
    {                                                               \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);    \
      return 1;                                                     \
    }                                                               \
  }                                                                 \
  while (0)

int main(void)
{
  SUNContext ctx = NULL;
  CHECK(SUNContext_Create(SUN_COMM_NULL, &ctx) == SUN_SUCCESS);

  SUNMatrix A = SUNDenseMatrix(2, 2, ctx);
  N_Vector x  = N_VNew_Serial(2, ctx);
  N_Vector y  = N_VNew_Serial(2, ctx);
  CHECK(A && x && y);

  sunscalartype* col0 = SUNDenseMatrix_Column(A, 0);
  sunscalartype* col1 = SUNDenseMatrix_Column(A, 1);
  col0[0]             = SUN_RCONST(2.0);
  col0[1]             = SUN_RCONST(1.0);
  col1[0]             = SUN_RCONST(0.0);
  col1[1]             = SUN_RCONST(3.0);

  sunscalartype* xd = N_VGetArrayPointer(x);
  xd[0]             = SUN_RCONST(1.0);
  xd[1]             = SUN_RCONST(2.0);

  CHECK(SUNMatMatvec(A, x, y) == SUN_SUCCESS);
  sunscalartype* yd = N_VGetArrayPointer(y);
  CHECK(yd[0] == SUN_RCONST(2.0) && yd[1] == SUN_RCONST(7.0));

  N_VDestroy(y);
  N_VDestroy(x);
  SUNMatDestroy(A);
  CHECK(SUNContext_Free(&ctx) == SUN_SUCCESS);
  return 0;
}
