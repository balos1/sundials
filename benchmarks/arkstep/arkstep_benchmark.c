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
 * End-to-end explicit ARKStep solver benchmark.
 *
 * Integrates a periodic forced diffusion-decay system with fixed step
 * size h = 1/64 after an untimed startup step, verifying exact step
 * counts, RHS evaluation counts, and deterministic checksums.
 * -----------------------------------------------------------------*/

#include "bench_common.h"

#include <arkode/arkode_arkstep.h>
#include <nvector/nvector_serial.h>

static void usage(FILE* stream, const char* program)
{
  fprintf(stream,
          "Usage: %s [length [steps [repeats]]]\n"
          "  length   serial vector length (>= 3, default 4096)\n"
          "  steps    timed fixed steps per run (1-1000000, default 1024)\n"
          "  repeats  independent runs (>= 1, default 5)\n"
          "Reports mean wall seconds per timed ARKodeEvolve call.\n"
          "Try lengths 32, 4096, and 262144 for small to large vectors.\n"
          "Tune steps and repeats for at least 0.1 s of total timed work.\n",
          program);
}

static int parse_range(const char* text, long min_val, long max_val, long* out)
{
  uint64_t val = 0;
  if (!bench_parse_u64(text, &val) || val < (uint64_t)min_val ||
      val > (uint64_t)max_val)
  {
    return 0;
  }
  *out = (long)val;
  return 1;
}

static int rhs(sunrealtype t, N_Vector y, N_Vector ydot, void* user_data)
{
  (void)user_data;
  const sunindextype n   = N_VGetLength(y);
  const sunscalartype* u = N_VGetArrayPointer(y);
  sunscalartype* du      = N_VGetArrayPointer(ydot);
  const sunrealtype f    = SUN_RCONST(0.125) / (SUN_RCONST(1.0) + t);

  /* Periodic diffusion with linear damping and a time-dependent source. */
  for (sunindextype i = 0; i < n; ++i)
  {
    const sunindextype left  = i == 0 ? n - 1 : i - 1;
    const sunindextype right = i == n - 1 ? 0 : i + 1;
    du[i] = SUN_RCONST(0.25) * (u[left] + u[right]) - SUN_RCONST(0.625) * u[i] +
            f;
  }
  return 0;
}

static int run_once(SUNContext ctx, N_Vector y, long steps, double* elapsed,
                    long* rhs_calls, long double* real_sum, long double* imag_sum)
{
  const sunindextype n = N_VGetLength(y);
  sunscalartype* u     = N_VGetArrayPointer(y);
  for (sunindextype i = 0; i < n; ++i)
  {
    const sunrealtype real_part = SUN_RCONST(0.5) +
                                  SUN_RCONST(0.03125) * (sunrealtype)(i % 17);
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
    const sunrealtype imag_part = SUN_RCONST(0.015625) * (sunrealtype)(i % 13);
    u[i]                        = SUN_COMPLEX(real_part, imag_part);
#else
    u[i] = real_part;
#endif
  }

  void* solver = ARKStepCreate(rhs, NULL, SUN_RCONST(0.0), y, ctx);
  if (solver == NULL) { return 1; }

  int status            = 1;
  const sunrealtype h   = SUN_RCONST(0.015625);
  const sunrealtype end = (sunrealtype)(steps + 1) * h;
  sunrealtype t         = SUN_RCONST(0.0);
  sunrealtype internal_t;
  long warm_rhs    = 0;
  long total_rhs   = 0;
  long total_steps = 0;
  long attempts    = 0;
  double start     = 0.0;
  double stop      = 0.0;
  int flag         = 0;

  if (ARKStepSetTableNum(solver, ARKODE_DIRK_NONE, ARKODE_ARK436L2SA_ERK_6_3_4) ||
      ARKodeSetInterpolantType(solver, ARK_INTERP_NONE) ||
      ARKodeSetFixedStep(solver, h) || ARKodeSetMaxNumSteps(solver, steps))
  {
    goto cleanup;
  }

  /* The first step performs deferred solver setup and is not timed. */
  if (ARKodeEvolve(solver, h, y, &t, ARK_ONE_STEP) || t != h ||
      ARKodeGetNumRhsEvals(solver, 0, &warm_rhs))
  {
    goto cleanup;
  }

  start = bench_wall_time();
  flag  = ARKodeEvolve(solver, end, y, &t, ARK_NORMAL);
  stop  = bench_wall_time();

  if (flag || start < 0.0 || stop < start || t != end ||
      ARKodeGetCurrentTime(solver, &internal_t) || internal_t != end ||
      ARKodeGetNumSteps(solver, &total_steps) || total_steps != steps + 1 ||
      ARKodeGetNumStepAttempts(solver, &attempts) || attempts != total_steps ||
      ARKodeGetNumRhsEvals(solver, 0, &total_rhs) || total_rhs <= warm_rhs)
  {
    goto cleanup;
  }

  *elapsed   = stop - start;
  *rhs_calls = total_rhs - warm_rhs;
  *real_sum  = 0.0L;
  *imag_sum  = 0.0L;
  for (sunindextype i = 0; i < n; ++i)
  {
    const long double re = (long double)SUN_REAL(u[i]);
    const long double im = (long double)SUN_IMAG(u[i]);
    const int weight     = 1 + (int)(i % 7);
    if (!bench_is_finite_ld(re) || !bench_is_finite_ld(im)) { goto cleanup; }
    *real_sum += weight * re;
    *imag_sum += weight * im;
  }
  *real_sum /= (long double)n;
  *imag_sum /= (long double)n;
  status = 0;

cleanup:
  ARKodeFree(&solver);
  return status;
}

int main(int argc, char* argv[])
{
  long length               = 4096;
  long steps                = 1024;
  long repeats              = 5;
  SUNContext ctx            = NULL;
  N_Vector y                = NULL;
  int status                = EXIT_FAILURE;
  double total              = 0.0;
  long expected_rhs         = 0;
  long double expected_real = 0.0L;
  long double expected_imag = 0.0L;
  sunscalartype sample;
  char token[192];

  if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")))
  {
    usage(stdout, argv[0]);
    return EXIT_SUCCESS;
  }

  if (argc > 4 || (argc > 1 && !parse_range(argv[1], 3, INT_MAX, &length)) ||
      (argc > 2 && !parse_range(argv[2], 1, 1000000, &steps)) ||
      (argc > 3 && !parse_range(argv[3], 1, INT_MAX, &repeats)) ||
      (uintmax_t)length > SIZE_MAX / sizeof(sample))
  {
    usage(stderr, argv[0]);
    return EXIT_FAILURE;
  }

  if (SUNContext_Create(SUN_COMM_NULL, &ctx) != SUN_SUCCESS)
  {
    return EXIT_FAILURE;
  }
  y = N_VNew_Serial((sunindextype)length, ctx);
  if (y == NULL)
  {
    fprintf(stderr, "Could not allocate the serial working vector.\n");
    goto cleanup;
  }

  for (long i = 0; i < repeats; ++i)
  {
    double elapsed       = 0.0;
    long rhs_calls       = 0;
    long double real_sum = 0.0L;
    long double imag_sum = 0.0L;
    if (run_once(ctx, y, steps, &elapsed, &rhs_calls, &real_sum, &imag_sum))
    {
      fprintf(stderr,
              "ARKStep run %ld failed (setup, timing, or step check).\n", i + 1);
      goto cleanup;
    }
    if (i == 0)
    {
      expected_rhs  = rhs_calls;
      expected_real = real_sum;
      expected_imag = imag_sum;
    }
    else if (rhs_calls != expected_rhs || real_sum != expected_real ||
             imag_sum != expected_imag)
    {
      fprintf(stderr, "ARKStep run %ld did not reproduce the first run.\n",
              i + 1);
      goto cleanup;
    }
    total += elapsed;
  }

  if (total <= 0.0)
  {
    fprintf(stderr,
            "Elapsed time is below timer resolution; increase steps.\n");
    goto cleanup;
  }

  snprintf(token, sizeof(token), "%ld:%ld:%ld:%.9Le:%.9Le", length, steps,
           expected_rhs, expected_real, expected_imag);
  if (bench_print_token_result(total / (double)repeats, token) != 0)
  {
    fprintf(stderr, "Invalid timing or checksum output.\n");
    goto cleanup;
  }
  status = EXIT_SUCCESS;

cleanup:
  N_VDestroy(y);
  SUNContext_Free(&ctx);
  return status;
}
