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
 * End-to-end mixed-precision stiff ODE example (Robertson kinetics):
 *
 *   dy1/dt = -0.04*y1 + 1e4*y2*y3
 *   dy2/dt =  0.04*y1 - 1e4*y2*y3 - 3e7*y2^2
 *   dy3/dt =  3e7*y2^2
 *   y(0) = [1, 0, 0],  t in [0, 1e5]
 *
 * When configured with -DSUNDIALS_PRECISIONS=ESSENTIAL in a DOUBLE
 * build, this example runs CVODE BDF with a DOUBLE-precision state
 * and outer Newton loop (rtol = 1e-8, atol = [1e-10, 1e-14, 1e-10])
 * paired with a SINGLE-precision dense Jacobian (SUNMatrix_Dense)
 * and SINGLE-precision LU factorization (SUNLinSol_Dense):
 *   1. Pure DOUBLE baseline (reference)
 *   2. Mixed-precision analytical SINGLE Jacobian + SINGLE LU
 *   3. Mixed-precision default finite-difference DQ SINGLE Jacobian
 *      + SINGLE LU (changing only the SUNMatrix constructor line!)
 *
 * Both mixed-precision solves are verified to match the DOUBLE
 * reference to full DOUBLE integration tolerances.
 * -----------------------------------------------------------------*/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <cvode/cvode.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_config.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_math.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>

#define NEQ 3

static int f_roberts(sunrealtype t, N_Vector y, N_Vector ydot, void* user_data)
{
  (void)t;
  (void)user_data;
  const sunrealtype* yd = N_VGetArrayPointer(y);
  sunrealtype* fd       = N_VGetArrayPointer(ydot);

  const sunrealtype y1 = yd[0];
  const sunrealtype y2 = yd[1];
  const sunrealtype y3 = yd[2];

  fd[0] = SUN_RCONST(-0.04) * y1 + SUN_RCONST(1.0e4) * y2 * y3;
  fd[2] = SUN_RCONST(3.0e7) * y2 * y2;
  fd[1] = -fd[0] - fd[2];
  return 0;
}

static int jac_roberts(sunrealtype t, N_Vector y, N_Vector fy, SUNMatrix J,
                       void* user_data, N_Vector tmp1, N_Vector tmp2,
                       N_Vector tmp3)
{
  (void)t;
  (void)fy;
  (void)user_data;
  (void)tmp1;
  (void)tmp2;
  (void)tmp3;

  const sunrealtype* yd = N_VGetArrayPointer(y);
  const sunrealtype y2  = yd[1];
  const sunrealtype y3  = yd[2];

  const double j00 = -0.04;
  const double j01 = 1.0e4 * (double)y3;
  const double j02 = 1.0e4 * (double)y2;
  const double j10 = 0.04;
  const double j11 = -1.0e4 * (double)y3 - 6.0e7 * (double)y2;
  const double j12 = -1.0e4 * (double)y2;
  const double j20 = 0.0;
  const double j21 = 6.0e7 * (double)y2;
  const double j22 = 0.0;

  if (SUNMatGetPrecision(J) == SUN_PRECISION_SINGLE)
  {
    float* col0 = NULL;
    float* col1 = NULL;
    float* col2 = NULL;
    if (SUNDenseMatrix_ColumnAs(J, 0, &col0) != SUN_SUCCESS ||
        SUNDenseMatrix_ColumnAs(J, 1, &col1) != SUN_SUCCESS ||
        SUNDenseMatrix_ColumnAs(J, 2, &col2) != SUN_SUCCESS || !col0 || !col1 ||
        !col2)
    {
      return -1;
    }
    col0[0] = (float)j00;
    col0[1] = (float)j10;
    col0[2] = (float)j20;
    col1[0] = (float)j01;
    col1[1] = (float)j11;
    col1[2] = (float)j21;
    col2[0] = (float)j02;
    col2[1] = (float)j12;
    col2[2] = (float)j22;
  }
  else
  {
    sunrealtype* col0 = SUNDenseMatrix_Column(J, 0);
    sunrealtype* col1 = SUNDenseMatrix_Column(J, 1);
    sunrealtype* col2 = SUNDenseMatrix_Column(J, 2);
    if (!col0 || !col1 || !col2) { return -1; }
    col0[0] = (sunrealtype)j00;
    col0[1] = (sunrealtype)j10;
    col0[2] = (sunrealtype)j20;
    col1[0] = (sunrealtype)j01;
    col1[1] = (sunrealtype)j11;
    col1[2] = (sunrealtype)j21;
    col2[0] = (sunrealtype)j02;
    col2[1] = (sunrealtype)j12;
    col2[2] = (sunrealtype)j22;
  }
  return 0;
}

static int run_solve(SUNContext sunctx, SUNPrecision mat_prec, int use_jac_fn,
                     sunrealtype out_y[NEQ], long int* out_nsteps,
                     long int* out_nlinsetups)
{
  N_Vector y      = N_VNew_Serial(NEQ, sunctx);
  N_Vector abstol = N_VNew_Serial(NEQ, sunctx);
  if (!y || !abstol) { return 1; }

  sunrealtype* yd = N_VGetArrayPointer(y);
  yd[0]           = SUN_RCONST(1.0);
  yd[1]           = SUN_RCONST(0.0);
  yd[2]           = SUN_RCONST(0.0);

#if defined(SUNDIALS_SINGLE_PRECISION)
  const sunrealtype rtol = SUN_RCONST(1.0e-4);
  sunrealtype* at        = N_VGetArrayPointer(abstol);
  at[0]                  = SUN_RCONST(1.0e-6);
  at[1]                  = SUN_RCONST(1.0e-10);
  at[2]                  = SUN_RCONST(1.0e-6);
#else
  const sunrealtype rtol = SUN_RCONST(1.0e-8);
  sunrealtype* at        = N_VGetArrayPointer(abstol);
  at[0]                  = SUN_RCONST(1.0e-10);
  at[1]                  = SUN_RCONST(1.0e-14);
  at[2]                  = SUN_RCONST(1.0e-10);
#endif

  SUNMatrix A = (mat_prec == SUN_PRECISION_WORKING)
                  ? SUNDenseMatrix(NEQ, NEQ, sunctx)
                  : SUNDenseMatrixWithPrecision(NEQ, NEQ, mat_prec, sunctx);
  if (!A) { return 1; }

  SUNLinearSolver LS = SUNLinSol_Dense(y, A, sunctx);
  if (!LS) { return 1; }

  void* cvode_mem = CVodeCreate(CV_BDF, sunctx);
  if (!cvode_mem) { return 1; }

  int flag = CVodeInit(cvode_mem, f_roberts, SUN_RCONST(0.0), y);
  if (flag == CV_SUCCESS) { flag = CVodeSVtolerances(cvode_mem, rtol, abstol); }
  if (flag == CV_SUCCESS) { flag = CVodeSetMaxNumSteps(cvode_mem, 5000); }
  if (flag == CV_SUCCESS) { flag = CVodeSetLinearSolver(cvode_mem, LS, A); }
  if (flag == CV_SUCCESS && use_jac_fn)
  {
    flag = CVodeSetJacFn(cvode_mem, jac_roberts);
  }

  sunrealtype t    = SUN_RCONST(0.0);
  sunrealtype tout = SUN_RCONST(0.4);
  for (int i = 0; i < 6 && flag == CV_SUCCESS; ++i)
  {
    flag = CVode(cvode_mem, tout, y, &t, CV_NORMAL);
    tout *= SUN_RCONST(10.0);
  }

  if (flag == CV_SUCCESS)
  {
    for (int i = 0; i < NEQ; ++i) { out_y[i] = yd[i]; }
    CVodeGetNumSteps(cvode_mem, out_nsteps);
    CVodeGetNumLinSolvSetups(cvode_mem, out_nlinsetups);
  }

  CVodeFree(&cvode_mem);
  SUNLinSolFree(LS);
  SUNMatDestroy(A);
  N_VDestroy(abstol);
  N_VDestroy(y);
  return flag != CV_SUCCESS;
}

int main(void)
{
  SUNContext sunctx = NULL;
  if (SUNContext_Create(SUN_COMM_NULL, &sunctx) != SUN_SUCCESS) { return 1; }

  sunrealtype ref_y[NEQ];
  long int ref_steps = 0, ref_setups = 0;
  if (run_solve(sunctx, SUN_PRECISION_WORKING, 1, ref_y, &ref_steps,
                &ref_setups) != 0)
  {
    fprintf(stderr, "Working-precision reference solve failed\n");
    return 1;
  }
  printf("Reference (working): y = [%.10e, %.10e, %.10e] (steps=%ld, "
         "lsetups=%ld)\n",
         (double)ref_y[0], (double)ref_y[1], (double)ref_y[2], ref_steps,
         ref_setups);

  N_Vector vec_probe  = N_VNew_Serial(NEQ, sunctx);
  SUNMatrix mat_probe = SUNDenseMatrix(NEQ, NEQ, sunctx);
  if (!vec_probe || !mat_probe) { return 1; }

  const sunbooleantype can_run_mixed =
    (N_VGetPrecision(vec_probe) == SUN_PRECISION_DOUBLE) &&
    N_VSupportsPrecision(vec_probe, SUN_PRECISION_SINGLE) &&
    SUNMatSupportsPrecision(mat_probe, SUN_PRECISION_SINGLE);

  if (can_run_mixed)
  {
    const double rel_tol  = 1.0e-6;
    const char* labels[2] = {"Mixed (SINGLE analytical Jac)",
                             "Mixed (SINGLE default DQ Jac)"};
    for (int mode = 0; mode < 2; ++mode)
    {
      sunrealtype mp_y[NEQ];
      long int mp_steps = 0, mp_setups = 0;
      const int use_jac = (mode == 0) ? 1 : 0;
      if (run_solve(sunctx, SUN_PRECISION_SINGLE, use_jac, mp_y, &mp_steps,
                    &mp_setups) != 0)
      {
        fprintf(stderr, "%s failed\n", labels[mode]);
        SUNMatDestroy(mat_probe);
        N_VDestroy(vec_probe);
        SUNContext_Free(&sunctx);
        return 1;
      }
      double max_rel = 0.0;
      for (int i = 0; i < NEQ; ++i)
      {
        const double denom = fabs((double)ref_y[i]) + 1.0e-14;
        const double rel   = fabs((double)mp_y[i] - (double)ref_y[i]) / denom;
        if (rel > max_rel) { max_rel = rel; }
      }
      printf("%s: y = [%.10e, %.10e, %.10e] (steps=%ld, lsetups=%ld, "
             "max_rel_err=%.3e)\n",
             labels[mode], (double)mp_y[0], (double)mp_y[1], (double)mp_y[2],
             mp_steps, mp_setups, max_rel);
      if (max_rel > rel_tol)
      {
        fprintf(stderr, "%s exceeded relative error tolerance %.3e > %.3e\n",
                labels[mode], max_rel, rel_tol);
        SUNMatDestroy(mat_probe);
        N_VDestroy(vec_probe);
        SUNContext_Free(&sunctx);
        return 1;
      }
    }
  }
  else
  {
    const SUNPrecisionDescriptor* work_desc =
      SUNPrecision_GetDescriptor(sunctx, SUN_PRECISION_WORKING);
    printf("Skipping mixed-precision SINGLE Jacobian cases: active build uses "
           "%s working precision without SINGLE storage enabled for "
           "NVECTOR_SERIAL and SUNMATRIX_DENSE (configure with "
           "-DSUNDIALS_PRECISION=DOUBLE -DSUNDIALS_PRECISIONS=ESSENTIAL to "
           "run them).\n",
           work_desc ? work_desc->name : "WORKING");
  }

  SUNMatDestroy(mat_probe);
  N_VDestroy(vec_probe);
  SUNContext_Free(&sunctx);
  return 0;
}
