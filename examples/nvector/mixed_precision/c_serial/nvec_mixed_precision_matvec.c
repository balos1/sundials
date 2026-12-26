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
 * Minimal runnable C11 example demonstrating runtime mixed-precision
 * NVECTOR_SERIAL and SUNMATRIX_DENSE operations:
 *   - Runtime capability queries (N_VSupportsPrecision,
 *     SUNMatSupportsPrecision)
 *   - Tagged construction (N_VNewWithPrecision_Serial,
 *     SUNDenseMatrixWithPrecision)
 *   - Precision-checked C11 pointer access (N_VGetArrayPointerAs,
 *     SUNMatGetDataAs, SUNDenseMatrix_ColumnAs)
 *   - Mixed-precision matrix-vector product (SUNMatMatvec)
 *   - Explicit format conversion (N_VConvert)
 *   - Always-complex scaling (N_VScaleComplex + SUNComplexCoeffFrom)
 *
 * When configured with -DSUNDIALS_PRECISIONS=ESSENTIAL in a DOUBLE
 * build, this example multiplies a single-precision matrix and vector
 * into a double-precision output vector and converts the result back.
 * In working-only builds it runs the equivalent working-precision flow
 * and explains how to enable the mixed-precision path.
 * -----------------------------------------------------------------*/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <nvector/nvector_serial.h>
#include <sundials/sundials_config.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_math.h>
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
  const sunindextype N = 3;
  SUNContext sunctx    = NULL;
  CHECK(SUNContext_Create(SUN_COMM_NULL, &sunctx) == SUN_SUCCESS);

  /* Query backend capabilities at runtime using working-precision probes. */
  N_Vector vec_probe  = N_VNew_Serial(N, sunctx);
  SUNMatrix mat_probe = SUNDenseMatrix(N, N, sunctx);
  CHECK(vec_probe && mat_probe);

  const sunbooleantype has_mixed =
    N_VSupportsPrecision(vec_probe, SUN_PRECISION_SINGLE) &&
    N_VSupportsPrecision(vec_probe, SUN_PRECISION_DOUBLE) &&
    SUNMatSupportsPrecision(mat_probe, SUN_PRECISION_SINGLE);

  if (has_mixed)
  {
    /* Mixed-precision workflow: single-precision A and x -> double y,
       then explicit conversion back to single precision. */
    N_Vector x  = N_VCloneWithPrecision(vec_probe, SUN_PRECISION_SINGLE);
    N_Vector y  = N_VCloneWithPrecision(vec_probe, SUN_PRECISION_DOUBLE);
    SUNMatrix A = SUNMatCloneWithPrecision(mat_probe, SUN_PRECISION_SINGLE);
    CHECK(x && y && A);

    float* x_data  = NULL;
    double* y_data = NULL;
    float* A_data  = NULL;
    CHECK(N_VGetArrayPointerAs(x, &x_data) == SUN_SUCCESS && x_data != NULL);
    CHECK(N_VGetArrayPointerAs(y, &y_data) == SUN_SUCCESS && y_data != NULL);
    CHECK(SUNMatGetDataAs(A, &A_data) == SUN_SUCCESS && A_data != NULL);

    /* Populate A = diag(2, 3, 4) + upper superdiagonal 1, x = [1, 2, 3] */
    for (sunindextype j = 0; j < N; ++j)
    {
      float* col_j = NULL;
      CHECK(SUNDenseMatrix_ColumnAs(A, j, &col_j) == SUN_SUCCESS &&
            col_j != NULL);
      x_data[j] = (float)(j + 1);
      for (sunindextype i = 0; i < N; ++i)
      {
        col_j[i] = (i == j) ? (float)(i + 2) : ((i + 1 == j) ? 1.0f : 0.0f);
      }
    }

    /* Mixed-precision matvec: single A * single x -> double y */
    CHECK(SUNMatMatvec(A, x, y) == SUN_SUCCESS);

    /* Expected: y = [2*1 + 1*2, 3*2 + 1*3, 4*3] = [4, 9, 12] */
    CHECK(fabs(y_data[0] - 4.0) < 1e-6);
    CHECK(fabs(y_data[1] - 9.0) < 1e-6);
    CHECK(fabs(y_data[2] - 12.0) < 1e-6);

    /* Scale y by 0.5 via always-complex API with real coefficient */
    CHECK(N_VScaleComplex(SUNComplexCoeffFrom(0.5), y, y) == SUN_SUCCESS);

    /* Explicitly convert double y -> single x */
    CHECK(N_VConvert(y, x) == SUN_SUCCESS);
    CHECK(fabsf(x_data[0] - 2.0f) < 1e-5f);
    CHECK(fabsf(x_data[1] - 4.5f) < 1e-5f);
    CHECK(fabsf(x_data[2] - 6.0f) < 1e-5f);

    printf("Mixed-precision matvec & convert succeeded: x = [%.1f, %.1f, %.1f]\n",
           x_data[0], x_data[1], x_data[2]);

    SUNMatDestroy(A);
    N_VDestroy(y);
    N_VDestroy(x);
  }
  else
  {
    const SUNPrecisionDescriptor* work_desc =
      SUNPrecision_GetDescriptor(sunctx, SUN_PRECISION_WORKING);
    printf("Active build uses %s working storage without both SINGLE and "
           "DOUBLE compiled in; running working-precision fallback "
           "(configure with -DSUNDIALS_PRECISION=DOUBLE "
           "-DSUNDIALS_PRECISIONS=ESSENTIAL to enable mixed precision).\n",
           work_desc ? work_desc->name : "WORKING");

    N_Vector x  = N_VCloneWithPrecision(vec_probe, SUN_PRECISION_WORKING);
    N_Vector y  = N_VCloneWithPrecision(vec_probe, SUN_PRECISION_WORKING);
    SUNMatrix A = SUNMatCloneWithPrecision(mat_probe, SUN_PRECISION_WORKING);
    CHECK(x && y && A);

    sunscalartype* x_data = N_VGetArrayPointer(x);
    sunscalartype* y_data = N_VGetArrayPointer(y);
    CHECK(x_data && y_data);

    for (sunindextype j = 0; j < N; ++j)
    {
      sunscalartype* col_j = SUNDenseMatrix_Column(A, j);
      CHECK(col_j != NULL);
      x_data[j] = (sunscalartype)(j + 1);
      for (sunindextype i = 0; i < N; ++i)
      {
        col_j[i] = (i == j) ? (sunscalartype)(i + 2)
                            : ((i + 1 == j) ? SUN_RCONST(1.0)
                                            : SUN_RCONST(0.0));
      }
    }

    CHECK(SUNMatMatvec(A, x, y) == SUN_SUCCESS);
    CHECK(N_VScaleComplex(SUNComplexCoeffFrom(SUN_RCONST(0.5)), y, y) ==
          SUN_SUCCESS);
    CHECK(N_VConvert(y, x) == SUN_SUCCESS);
    CHECK(SUNabs(x_data[0] - SUN_RCONST(2.0)) < SUN_RCONST(1e-5));
    CHECK(SUNabs(x_data[1] - SUN_RCONST(4.5)) < SUN_RCONST(1e-5));
    CHECK(SUNabs(x_data[2] - SUN_RCONST(6.0)) < SUN_RCONST(1e-5));

    printf("Working-precision matvec & convert succeeded\n");

    SUNMatDestroy(A);
    N_VDestroy(y);
    N_VDestroy(x);
  }

  SUNMatDestroy(mat_probe);
  N_VDestroy(vec_probe);
  CHECK(SUNContext_Free(&sunctx) == SUN_SUCCESS);
  return 0;
}
