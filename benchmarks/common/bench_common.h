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
 * Common measurement helpers shared by the SUNDIALS benchmark suite
 * (both in-tree and standalone builds).
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_BENCH_COMMON_H
#define SUNDIALS_BENCH_COMMON_H

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreserved-macro-identifier"
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#elif !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <time.h>
#endif

#ifdef __cplusplus
#include <cmath>
#endif

#include <sundials/sundials_math.h>
#include <sundials/sundials_nvector.h>
#include <sundials/sundials_types.h>

static inline int bench_is_finite_ld(long double x)
{
#ifdef __cplusplus
  return std::isfinite(x) ? 1 : 0;
#else
  return isfinite(x) ? 1 : 0;
#endif
}

static inline int bench_is_finite_d(double x)
{
#ifdef __cplusplus
  return std::isfinite(x) ? 1 : 0;
#else
  return isfinite(x) ? 1 : 0;
#endif
}

/* Strictly parse a nonnegative decimal integer (no sign, prefix, or suffix). */
static inline int bench_parse_u64(const char* arg, uint64_t* out)
{
  char* end = NULL;
  unsigned long long val;
  if (arg == NULL || out == NULL || arg[0] < '0' || arg[0] > '9') { return 0; }
  errno = 0;
  val   = strtoull(arg, &end, 10);
  if (errno != 0 || end == arg || end == NULL || *end != '\0') { return 0; }
  *out = (uint64_t)val;
  return 1;
}

/* Strictly parse a finite floating-point argument. */
static inline int bench_parse_double(const char* arg, double* out)
{
  char* end = NULL;
  double val;
  if (arg == NULL || out == NULL || arg[0] == '\0') { return 0; }
  errno = 0;
  val   = strtod(arg, &end);
  if (errno != 0 || end == arg || end == NULL || *end != '\0' ||
      !bench_is_finite_d(val))
  {
    return 0;
  }
  *out = val;
  return 1;
}

/* Portable monotonic wall-clock timer in seconds (returns < 0 on failure). */
static inline double bench_wall_time(void)
{
#if defined(_WIN32)
  LARGE_INTEGER ticks;
  LARGE_INTEGER frequency;
  if (!QueryPerformanceCounter(&ticks) || !QueryPerformanceFrequency(&frequency))
  {
    return -1.0;
  }
  return (double)ticks.QuadPart / (double)frequency.QuadPart;
#else
  struct timespec now;
#if defined(__APPLE__)
  const clockid_t clock_id = CLOCK_UPTIME_RAW;
#else
  const clockid_t clock_id = CLOCK_MONOTONIC;
#endif
  if (clock_gettime(clock_id, &now) != 0) { return -1.0; }
  return (double)now.tv_sec + 1e-9 * (double)now.tv_nsec;
#endif
}

/* Print a single machine-readable timing line with a scalar checksum. */
static inline int bench_print_scalar_result(double seconds, sunscalartype check)
{
  const long double re = (long double)SUN_REAL(check);
  const long double im = (long double)SUN_IMAG(check);
  if (!bench_is_finite_ld(re) || !bench_is_finite_ld(im) ||
      !bench_is_finite_d(seconds) || seconds <= 0.0)
  {
    return 1;
  }
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  printf("seconds=%.17g check=%.21Lg%+.21Lgi\n", seconds, re, im);
#else
  printf("seconds=%.17g check=%.21Lg\n", seconds, re);
#endif
  return 0;
}

/* Print a single machine-readable timing line with an arbitrary check token. */
static inline int bench_print_token_result(double seconds, const char* token)
{
  if (token == NULL || token[0] == '\0' || !bench_is_finite_d(seconds) ||
      seconds <= 0.0)
  {
    return 1;
  }
  printf("seconds=%.17g check=%s\n", seconds, token);
  return 0;
}

#endif /* SUNDIALS_BENCH_COMMON_H */
