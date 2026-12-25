/* -----------------------------------------------------------------
 * Programmer(s): Scott D. Cohen, Alan C. Hindmarsh, Radu Serban,
 *                Aaron Collier and Mustafa Aggul @ LLNL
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
 * Serial NVECTOR arithmetic kernels expressed as STL/Thrust-style lambdas
 * over sundials_blas1.hpp.
 * -----------------------------------------------------------------*/

#include <cmath>
#include <utility>

#include <nvector/nvector_serial_deprecated.h>
#include <sundials/sundials_config.h>

#include "nvector_serial_impl.h"

#include "nvector_serial_formats.hpp"

namespace serial = sundials::serial;
namespace hv     = sundials::precision::blas1;
using Ops        = serial::Ops;

#ifdef SUNDIALS_SERIAL_MULTI_FORMAT
SUNErrCode serial::Convert(N_Vector source, N_Vector dest)
{
  return Ops::convert(source, dest);
}
#endif

namespace {

constexpr sunrealtype ONE = SUN_RCONST(1.0);

template<class C>
inline SUNErrCode linearSumImpl(C a, N_Vector x, C b, N_Vector y, N_Vector z)
{
  if (b == ONE && z == y)
  {
    if (a == ONE)
    {
      return Ops::transform(y, [](auto xi, auto yi) { return yi + xi; }, x, y);
    }
    if (a == -ONE)
    {
      return Ops::transform(y, [](auto xi, auto yi) { return yi - xi; }, x, y);
    }
    return Ops::transform(
      y, [](auto a, auto xi, auto yi) { return yi + a * xi; }, a, x, y);
  }
  if (a == ONE && z == x)
  {
    if (b == ONE)
    {
      return Ops::transform(x, [](auto xi, auto yi) { return xi + yi; }, x, y);
    }
    if (b == -ONE)
    {
      return Ops::transform(x, [](auto xi, auto yi) { return xi - yi; }, x, y);
    }
    return Ops::transform(
      x, [](auto b, auto xi, auto yi) { return xi + b * yi; }, b, x, y);
  }
  if (a == ONE && b == ONE)
  {
    return Ops::transform(z, [](auto xi, auto yi) { return xi + yi; }, x, y);
  }
  if (a == ONE && b == -ONE)
  {
    return Ops::transform(z, [](auto xi, auto yi) { return xi - yi; }, x, y);
  }
  if (a == -ONE && b == ONE)
  {
    return Ops::transform(z, [](auto xi, auto yi) { return yi - xi; }, x, y);
  }
  if (a == ONE || b == ONE)
  {
    if (a == ONE)
    {
      return Ops::transform(
        z, [](auto c, auto u, auto v) { return c * u + v; }, b, y, x);
    }
    return Ops::transform(
      z, [](auto c, auto u, auto v) { return c * u + v; }, a, x, y);
  }
  if (a == b)
  {
    return Ops::transform(
      z, [](auto a, auto xi, auto yi) { return a * (xi + yi); }, a, x, y);
  }
  if (a == -b)
  {
    return Ops::transform(
      z, [](auto a, auto xi, auto yi) { return a * (xi - yi); }, a, x, y);
  }
  return Ops::transform(
    z, [](auto a, auto xi, auto b, auto yi) { return a * xi + b * yi; }, a, x,
    b, y);
}

template<class C>
SUNErrCode scaleImpl(C c, N_Vector x, N_Vector z)
{
  if (c == ONE)
  {
    if (x == z && serial::Policy::IsMineFastWorking(x)) { return SUN_SUCCESS; }
    return Ops::transform(z, [](auto xi) { return xi; }, x);
  }
  if (c == -ONE)
  {
    return Ops::transform(z, [](auto xi) { return -xi; }, x);
  }
  return Ops::transform(z, [](auto c, auto xi) { return c * xi; }, c, x);
}

template<class C>
SUNErrCode constImpl(C c, N_Vector z)
{
  return Ops::transform(z, [](auto c) { return c; }, c);
}

template<class C>
SUNErrCode addConstImpl(N_Vector x, C b, N_Vector z)
{
  return Ops::transform(z, [](auto xi, auto b) { return xi + b; }, x, b);
}

template<class C>
SUNErrCode scaleAddMultiImpl(int nvec, const C* a, N_Vector x, N_Vector* Y,
                             N_Vector* Z)
{
  const int pre = Ops::preflight_array<hv::ZeroCountPolicy::NvecNoop>(
    nvec, 0, hv::Count{nvec}, a, x, Y, Z);
  if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

  for (int j = 0; j < nvec; ++j)
  {
    auto err = Ops::check_writable(Z[j], x, Y[j]);
    if (err != SUN_SUCCESS) { return err; }
    err = Ops::check_coeffs(Z[j], a + j, 1);
    if (err != SUN_SUCCESS) { return err; }
  }
  for (int j = 0; j < nvec; ++j)
  {
    linearSumImpl(a[j], x, C{1}, Y[j], Z[j]);
  }
  return SUN_SUCCESS;
}

template<class R>
SUNDIALS_BLAS_NOINLINE SUNErrCode dotProdMultiSlow(int nvec, N_Vector x,
                                                   N_Vector* Y, R* dotprods)
{
  const int pre = Ops::preflight_array<hv::ZeroCountPolicy::NvecNoop>(
    nvec, 0, hv::Count{nvec}, x, Y, dotprods);
  if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

  if constexpr (std::is_same_v<R, sunrealtype> && serial::MultiFormat)
  {
    for (int j = 0; j < nvec; ++j)
    {
      if (Ops::is_complex(x) || Ops::is_complex(Y[j]))
      {
        return Ops::reject(
          x, "Complex dot product requires a complex scalar result ABI");
      }
    }
  }
  for (int j = 0; j < nvec; ++j)
  {
    // Multi-dot conjugates Y[j], not x.
    const auto err = Ops::transform_reduce(
      dotprods + j, [](auto yi, auto xi) { return hv::conj(yi) * xi; }, Y[j],
      x);
    if (err != SUN_SUCCESS) { return err; }
  }
  return SUN_SUCCESS;
}

template<class R>
SUNErrCode dotProdMultiImpl(int nvec, N_Vector x, N_Vector* Y, R* dotprods)
{
  if constexpr (serial::MultiFormat &&
                (!std::is_same_v<R, suncomplextype> ||
                 Ops::WorkingStorage::complex))
  {
    if (SUNDIALS_BLAS_LIKELY(nvec > 0 && Y != nullptr && dotprods != nullptr &&
                             serial::Policy::IsMineFastWorking(x)))
    {
      const sunindextype N = serial::Policy::Length(x);
      const void* xd       = serial::Policy::Data(x);
      if (SUNDIALS_BLAS_LIKELY(N > 0 && xd != nullptr))
      {
        bool all_working = true;
        for (int j = 0; j < nvec; ++j)
        {
          if (!serial::Policy::IsMineFastWorking(Y[j]) ||
              serial::Policy::Length(Y[j]) != N || !serial::Policy::Data(Y[j]))
          {
            all_working = false;
            break;
          }
        }
        if (SUNDIALS_BLAS_LIKELY(all_working))
        {
          using T       = typename Ops::WorkingStorage::Value;
          const auto* xp = static_cast<const T*>(xd);
          for (int j = 0; j < nvec; ++j)
          {
            const auto* yp = static_cast<const T*>(serial::Policy::Data(Y[j]));
            T sum{};
            for (sunindextype i = 0; i < N; ++i)
            {
              sum += hv::conj(yp[i]) * xp[i];
            }
            if constexpr (std::is_same_v<R, suncomplextype>)
            {
              dotprods[j] = suncomplextype(
                static_cast<sunrealtype>(hv::real(sum)),
                static_cast<sunrealtype>(hv::imag(sum)));
            }
            else { dotprods[j] = static_cast<R>(hv::real(sum)); }
          }
          return SUN_SUCCESS;
        }
      }
    }
  }
  return dotProdMultiSlow(nvec, x, Y, dotprods);
}

template<class C>
SUNErrCode linearSumVectorArrayImpl(int nvec, C a, N_Vector* X, C b,
                                    N_Vector* Y, N_Vector* Z)
{
  const int pre = Ops::preflight_array<hv::ZeroCountPolicy::NvecNoop>(
    nvec, 0, hv::Count{nvec}, a, X, b, Y, Z);
  if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

  const C coeffs[2] = {a, b};
  for (int j = 0; j < nvec; ++j)
  {
    auto err = Ops::check_writable(Z[j], X[j], Y[j]);
    if (err != SUN_SUCCESS) { return err; }
    err = Ops::check_coeffs(Z[j], coeffs, 2);
    if (err != SUN_SUCCESS) { return err; }
  }
  for (int j = 0; j < nvec; ++j) { linearSumImpl(a, X[j], b, Y[j], Z[j]); }
  return SUN_SUCCESS;
}

template<class C>
SUNErrCode scaleVectorArrayImpl(int nvec, const C* c, N_Vector* X, N_Vector* Z)
{
  const int pre = Ops::preflight_array<hv::ZeroCountPolicy::NvecNoop>(
    nvec, 0, hv::Count{nvec}, c, X, Z);
  if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

  for (int j = 0; j < nvec; ++j)
  {
    auto err = Ops::check_writable(Z[j], X[j]);
    if (err != SUN_SUCCESS) { return err; }
    err = Ops::check_coeffs(Z[j], c + j, 1);
    if (err != SUN_SUCCESS) { return err; }
  }
  for (int j = 0; j < nvec; ++j) { scaleImpl(c[j], X[j], Z[j]); }
  return SUN_SUCCESS;
}

template<class C>
SUNErrCode constVectorArrayImpl(int nvec, C c, N_Vector* Z)
{
  const int pre = Ops::preflight_array<hv::ZeroCountPolicy::NvecNoop>(
    nvec, 0, hv::Count{nvec}, c, Z);
  if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

  for (int j = 0; j < nvec; ++j)
  {
    const auto err = Ops::check_coeffs(Z[j], &c, 1);
    if (err != SUN_SUCCESS) { return err; }
  }
  for (int j = 0; j < nvec; ++j) { constImpl(c, Z[j]); }
  return SUN_SUCCESS;
}

template<class C>
SUNErrCode scaleAddMultiVectorArrayImpl(int nvec, int nsum, const C* a,
                                        N_Vector* X, N_Vector** Y, N_Vector** Z)
{
  const int pre = Ops::preflight_array<hv::ZeroCountPolicy::NvecNoopNsumNoop>(
    nvec, nsum, hv::Count{nvec}, hv::Count{nsum}, a, X, Y, Z);
  if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

  for (int k = 0; k < nsum; ++k)
  {
    for (int j = 0; j < nvec; ++j)
    {
      auto err = Ops::check_writable(Z[k][j], X[j], Y[k][j]);
      if (err != SUN_SUCCESS) { return err; }
      err = Ops::check_coeffs(Z[k][j], a + k, 1);
      if (err != SUN_SUCCESS) { return err; }
    }
  }
  for (int k = 0; k < nsum; ++k)
  {
    for (int j = 0; j < nvec; ++j)
    {
      linearSumImpl(a[k], X[j], C{1}, Y[k][j], Z[k][j]);
    }
  }
  return SUN_SUCCESS;
}

} // namespace

/* -----------------------------------------------------------------
 * Standard Serial vector operations
 * -----------------------------------------------------------------*/

extern "C" {

void serialLinearSum(SerialScalarVal a, N_Vector x, SerialScalarVal b,
                     N_Vector y, N_Vector z)
{
  linearSumImpl(a, x, b, y, z);
}

void serialConst(SerialScalarVal c, N_Vector z) { constImpl(c, z); }

void nvProd_Serial(N_Vector x, N_Vector y, N_Vector z)
{
  Ops::transform(z, [](auto xi, auto yi) { return xi * yi; }, x, y);
}

void nvDiv_Serial(N_Vector x, N_Vector y, N_Vector z)
{
  Ops::transform(z, [](auto xi, auto yi) { return xi / yi; }, x, y);
}

void serialScale(SerialScalarVal c, N_Vector x, N_Vector z)
{
  scaleImpl(c, x, z);
}

void nvAbs_Serial(N_Vector x, N_Vector z)
{
  Ops::transform_real(z, [](auto xi) { return hv::abs(xi); }, x);
}

void nvInv_Serial(N_Vector x, N_Vector z)
{
  Ops::transform(z, [](auto xi) { return decltype(xi){1} / xi; }, x);
}

void serialAddConst(N_Vector x, SerialScalarVal b, N_Vector z)
{
  addConstImpl(x, b, z);
}

sunrealtype nvDotProdReal_Serial(N_Vector x, N_Vector y)
{
  return Ops::transform_reduce(
    sunrealtype{0}, hv::sum_op{},
    [](auto xi, auto yi) { return std::real(hv::conj(xi) * yi); }, x, y);
}

SUNErrCode nvDotProd_Serial(N_Vector x, N_Vector y, sunscalartype* result)
{
  return Ops::transform_reduce(
    result, [](auto xi, auto yi) { return hv::conj(xi) * yi; }, x, y);
}

sunrealtype nvMaxNorm_Serial(N_Vector x)
{
  return Ops::transform_reduce(
    sunrealtype{0}, hv::max_op{}, [](auto xi) { return std::abs(xi); }, x);
}

sunrealtype nvWSqrSumLocal_Serial(N_Vector x, N_Vector w)
{
  return Ops::transform_reduce(
    sunrealtype{0}, hv::sum_op{},
    [](auto xi, auto wi) { return std::norm(xi * wi); }, x, w);
}

sunrealtype nvWSqrSumMaskLocal_Serial(N_Vector x, N_Vector w, N_Vector id)
{
  return Ops::transform_reduce(
    sunrealtype{0}, hv::sum_op{},
    [](auto xi, auto wi, auto idi)
    {
      using Part = decltype(std::real(idi));
      return std::real(idi) > 0 ? std::norm(xi * wi) : Part{0};
    },
    x, w, id);
}

sunrealtype nvWrmsNorm_Serial(N_Vector x, N_Vector w)
{
  return Ops::transform_reduce_final(
    sunrealtype{0}, hv::sum_op{},
    [](auto xi, auto wi) { return std::norm(xi * wi); },
    [](auto sum, sunindextype n)
    { return n ? std::sqrt(sum / n) : decltype(sum){0}; },
    x, w);
}

sunrealtype nvWrmsNormMask_Serial(N_Vector x, N_Vector w, N_Vector id)
{
  return Ops::transform_reduce_final(
    sunrealtype{0}, hv::sum_op{},
    [](auto xi, auto wi, auto idi)
    {
      using Part = decltype(std::real(idi));
      return std::real(idi) > 0 ? std::norm(xi * wi) : Part{0};
    },
    [](auto sum, sunindextype n)
    { return n ? std::sqrt(sum / n) : decltype(sum){0}; },
    x, w, id);
}

sunrealtype nvMin_Serial(N_Vector x)
{
  return Ops::transform_reduce_if(
    SUN_BIG_REAL, hv::min_op{},
    [](auto xi, auto& val)
    {
      val = std::real(xi);
      return true;
    },
    x);
}

sunrealtype nvWL2Norm_Serial(N_Vector x, N_Vector w)
{
  return Ops::transform_reduce_final(
    sunrealtype{0}, hv::sum_op{},
    [](auto xi, auto wi) { return std::norm(xi * wi); },
    [](auto sum, sunindextype) { return std::sqrt(sum); }, x, w);
}

sunrealtype nvL1Norm_Serial(N_Vector x)
{
  return Ops::transform_reduce(
    sunrealtype{0}, hv::sum_op{}, [](auto xi) { return std::abs(xi); }, x);
}

void nvCompare_Serial(sunrealtype c, N_Vector x, N_Vector z)
{
  Ops::transform_real(
    z,
    [](auto c, auto xi)
    {
      using Part = decltype(c);
      return hv::abs(xi) >= c ? Part{1} : Part{0};
    },
    c, x);
}

sunbooleantype nvInvTest_Serial(N_Vector x, N_Vector z)
{
  return Ops::transform_if(
    z,
    [](auto xi, auto& zi)
    {
      if (xi == decltype(xi){0}) { return false; }
      zi = decltype(xi){1} / xi;
      return true;
    },
    x);
}

sunbooleantype nvConstrMask_Serial(N_Vector c, N_Vector x, N_Vector m)
{
  return Ops::transform_and_reduce_real(
    m, SUNTRUE, hv::logical_and{},
    [](auto code, auto val)
    {
      const auto con   = hv::real(code);
      const auto abs_c = hv::abs(con);
      const auto prod =
        abs_c > 0.5 ? hv::real(val) * con : decltype(con){0};
      const bool fail =
        (abs_c > 1.5 && prod <= 0) || (abs_c > 0.5 && prod < 0);
      return hv::make_pair(fail ? decltype(con){1} : decltype(con){0},
                           fail ? SUNFALSE : SUNTRUE);
    },
    c, x);
}

sunrealtype nvMinQuotient_Serial(N_Vector num, N_Vector denom)
{
  return Ops::transform_reduce_if(
    SUN_BIG_REAL, hv::min_op{},
    [](auto n, auto d, auto& q)
    {
      if (d == decltype(d){0}) { return false; }
      q = std::real(n / d);
      return true;
    },
    num, denom);
}

/* -----------------------------------------------------------------
 * Fused & vector-array Serial operations
 * -----------------------------------------------------------------*/

SUNErrCode nvLinearCombination_Serial(int nvec, sunscalartype* c, N_Vector* X,
                                      N_Vector z)
{
  return Ops::linear_combination(nvec, c, X, z);
}

SUNErrCode nvScaleAddMulti_Serial(int nvec, sunscalartype* a, N_Vector x,
                                  N_Vector* Y, N_Vector* Z)
{
  return scaleAddMultiImpl(nvec, a, x, Y, Z);
}

SUNErrCode nvDotProdMulti_Serial(int nvec, N_Vector x, N_Vector* Y,
                                 sunscalartype* dotprods)
{
  return dotProdMultiImpl(nvec, x, Y, dotprods);
}

SUNErrCode serialLinearSumVectorArray(int nvec, SerialScalarVal a, N_Vector* X,
                                      SerialScalarVal b, N_Vector* Y,
                                      N_Vector* Z)
{
  return linearSumVectorArrayImpl(nvec, a, X, b, Y, Z);
}

SUNErrCode nvScaleVectorArray_Serial(int nvec, sunscalartype* c, N_Vector* X,
                                     N_Vector* Z)
{
  return scaleVectorArrayImpl(nvec, c, X, Z);
}

SUNErrCode serialConstVectorArray(int nvec, SerialScalarVal c, N_Vector* Z)
{
  return constVectorArrayImpl(nvec, c, Z);
}

SUNErrCode nvWrmsNormVectorArray_Serial(int nvec, N_Vector* X, N_Vector* W,
                                        sunrealtype* nrm)
{
  const int pre = Ops::preflight_array<hv::ZeroCountPolicy::NvecNoop>(
    nvec, 0, hv::Count{nvec}, X, W, nrm);
  if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }
  for (int j = 0; j < nvec; ++j) { nrm[j] = nvWrmsNorm_Serial(X[j], W[j]); }
  return SUN_SUCCESS;
}

SUNErrCode nvWrmsNormMaskVectorArray_Serial(int nvec, N_Vector* X, N_Vector* W,
                                            N_Vector id, sunrealtype* nrm)
{
  const int pre = Ops::preflight_array<hv::ZeroCountPolicy::NvecNoop>(
    nvec, 0, hv::Count{nvec}, X, W, id, nrm);
  if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }
  for (int j = 0; j < nvec; ++j)
  {
    nrm[j] = nvWrmsNormMask_Serial(X[j], W[j], id);
  }
  return SUN_SUCCESS;
}

SUNErrCode nvScaleAddMultiVectorArray_Serial(int nvec, int nsum,
                                             sunscalartype* a, N_Vector* X,
                                             N_Vector** Y, N_Vector** Z)
{
  return scaleAddMultiVectorArrayImpl(nvec, nsum, a, X, Y, Z);
}

SUNErrCode nvLinearCombinationVectorArray_Serial(int nvec, int nsum,
                                                 sunscalartype* c, N_Vector** X,
                                                 N_Vector* Z)
{
  return Ops::linear_combination_array(nvec, nsum, c, X, Z);
}

#ifdef SUNDIALS_SERIAL_MULTI_FORMAT
/* Guarded fallback callbacks (distinct addresses from enabled fused ops). */
SUNErrCode nvLinearCombination_SerialFallback(int nvec, sunscalartype* c,
                                              N_Vector* X, N_Vector z)
{
  return nvLinearCombination_Serial(nvec, c, X, z);
}

SUNErrCode nvScaleAddMulti_SerialFallback(int nvec, sunscalartype* a,
                                          N_Vector x, N_Vector* Y, N_Vector* Z)
{
  return nvScaleAddMulti_Serial(nvec, a, x, Y, Z);
}

SUNErrCode nvDotProdMulti_SerialFallback(int nvec, N_Vector x, N_Vector* Y,
                                         sunscalartype* dotprods)
{
  return nvDotProdMulti_Serial(nvec, x, Y, dotprods);
}

SUNErrCode serialLinearSumVectorArrayFallback(int nvec, SerialScalarVal a,
                                              N_Vector* X, SerialScalarVal b,
                                              N_Vector* Y, N_Vector* Z)
{
  return serialLinearSumVectorArray(nvec, a, X, b, Y, Z);
}

SUNErrCode nvScaleVectorArray_SerialFallback(int nvec, sunscalartype* c,
                                             N_Vector* X, N_Vector* Z)
{
  return nvScaleVectorArray_Serial(nvec, c, X, Z);
}

SUNErrCode serialConstVectorArrayFallback(int nvec, SerialScalarVal c,
                                          N_Vector* Z)
{
  return serialConstVectorArray(nvec, c, Z);
}

SUNErrCode nvWrmsNormVectorArray_SerialFallback(int nvec, N_Vector* X,
                                                N_Vector* W, sunrealtype* nrm)
{
  return nvWrmsNormVectorArray_Serial(nvec, X, W, nrm);
}

SUNErrCode nvWrmsNormMaskVectorArray_SerialFallback(int nvec, N_Vector* X,
                                                    N_Vector* W, N_Vector id,
                                                    sunrealtype* nrm)
{
  return nvWrmsNormMaskVectorArray_Serial(nvec, X, W, id, nrm);
}

SUNErrCode nvScaleAddMultiVectorArray_SerialFallback(
  int nvec, int nsum, sunscalartype* a, N_Vector* X, N_Vector** Y, N_Vector** Z)
{
  return nvScaleAddMultiVectorArray_Serial(nvec, nsum, a, X, Y, Z);
}

SUNErrCode nvLinearCombinationVectorArray_SerialFallback(
  int nvec, int nsum, sunscalartype* c, N_Vector** X, N_Vector* Z)
{
  return nvLinearCombinationVectorArray_Serial(nvec, nsum, c, X, Z);
}

/* Explicit always-complex Serial operations */
SUNErrCode nvLinearSumComplex_Serial(SUNComplexCoefficient a, N_Vector x,
                                     SUNComplexCoefficient b, N_Vector y,
                                     N_Vector z)
{
  return linearSumImpl(a, x, b, y, z);
}

SUNErrCode nvConstComplex_Serial(SUNComplexCoefficient c, N_Vector z)
{
  return constImpl(c, z);
}

SUNErrCode nvScaleComplex_Serial(SUNComplexCoefficient c, N_Vector x,
                                 N_Vector z)
{
  return scaleImpl(c, x, z);
}

SUNErrCode nvAddConstComplex_Serial(N_Vector x, SUNComplexCoefficient b,
                                    N_Vector z)
{
  return addConstImpl(x, b, z);
}

SUNErrCode nvDotProdComplex_Serial(N_Vector x, N_Vector y,
                                   suncomplextype* result)
{
  return Ops::transform_reduce(
    result, [](auto xi, auto yi) { return hv::conj(xi) * yi; }, x, y);
}

SUNErrCode nvDotProdMultiComplex_Serial(int nvec, N_Vector x, N_Vector* Y,
                                        suncomplextype* result)
{
  return dotProdMultiImpl(nvec, x, Y, result);
}

SUNErrCode nvLinearCombinationComplex_Serial(int nvec, suncomplextype* c,
                                             N_Vector* X, N_Vector z)
{
  return Ops::linear_combination(nvec, c, X, z);
}

SUNErrCode nvScaleAddMultiComplex_Serial(int nvec, suncomplextype* a,
                                         N_Vector x, N_Vector* Y, N_Vector* Z)
{
  return scaleAddMultiImpl(nvec, a, x, Y, Z);
}

SUNErrCode nvLinearSumVectorArrayComplex_Serial(
  int nvec, SUNComplexCoefficient a, N_Vector* X, SUNComplexCoefficient b,
  N_Vector* Y, N_Vector* Z)
{
  return linearSumVectorArrayImpl(nvec, a, X, b, Y, Z);
}

SUNErrCode nvScaleVectorArrayComplex_Serial(int nvec, suncomplextype* c,
                                            N_Vector* X, N_Vector* Z)
{
  return scaleVectorArrayImpl(nvec, c, X, Z);
}

SUNErrCode nvConstVectorArrayComplex_Serial(int nvec, SUNComplexCoefficient c,
                                            N_Vector* Z)
{
  return constVectorArrayImpl(nvec, c, Z);
}

SUNErrCode nvScaleAddMultiVectorArrayComplex_Serial(
  int nvec, int nsum, suncomplextype* a, N_Vector* X, N_Vector** Y,
  N_Vector** Z)
{
  return scaleAddMultiVectorArrayImpl(nvec, nsum, a, X, Y, Z);
}

SUNErrCode nvLinearCombinationVectorArrayComplex_Serial(
  int nvec, int nsum, suncomplextype* c, N_Vector** X, N_Vector* Z)
{
  return Ops::linear_combination_array(nvec, nsum, c, X, Z);
}
#endif

} // extern "C"

/* Deprecated concrete exports whose signatures are shared by C and C++. */

void N_VAbs_Serial(N_Vector x, N_Vector z) { nvAbs_Serial(x, z); }

void N_VCompare_Serial(sunrealtype c, N_Vector x, N_Vector z)
{
  nvCompare_Serial(c, x, z);
}

sunbooleantype N_VConstrMask_Serial(N_Vector c, N_Vector x, N_Vector m)
{
  return nvConstrMask_Serial(c, x, m);
}

void N_VDiv_Serial(N_Vector x, N_Vector y, N_Vector z) { nvDiv_Serial(x, y, z); }

sunrealtype N_VDotProdReal_Serial(N_Vector x, N_Vector y)
{
  return nvDotProdReal_Serial(x, y);
}

sunbooleantype N_VInvTest_Serial(N_Vector x, N_Vector z)
{
  return nvInvTest_Serial(x, z);
}

void N_VInv_Serial(N_Vector x, N_Vector z) { nvInv_Serial(x, z); }

sunrealtype N_VL1Norm_Serial(N_Vector x) { return nvL1Norm_Serial(x); }

sunrealtype N_VMaxNorm_Serial(N_Vector x) { return nvMaxNorm_Serial(x); }

sunrealtype N_VMinQuotient_Serial(N_Vector num, N_Vector denom)
{
  return nvMinQuotient_Serial(num, denom);
}

sunrealtype N_VMin_Serial(N_Vector x) { return nvMin_Serial(x); }

void N_VProd_Serial(N_Vector x, N_Vector y, N_Vector z)
{
  nvProd_Serial(x, y, z);
}

sunrealtype N_VWL2Norm_Serial(N_Vector x, N_Vector w)
{
  return nvWL2Norm_Serial(x, w);
}

sunrealtype N_VWSqrSumLocal_Serial(N_Vector x, N_Vector w)
{
  return nvWSqrSumLocal_Serial(x, w);
}

sunrealtype N_VWSqrSumMaskLocal_Serial(N_Vector x, N_Vector w, N_Vector id)
{
  return nvWSqrSumMaskLocal_Serial(x, w, id);
}

SUNErrCode N_VWrmsNormMaskVectorArray_Serial(int nvecs, N_Vector* X,
                                             N_Vector* W, N_Vector id,
                                             sunrealtype* nrm)
{
  return nvWrmsNormMaskVectorArray_Serial(nvecs, X, W, id, nrm);
}

sunrealtype N_VWrmsNormMask_Serial(N_Vector x, N_Vector w, N_Vector id)
{
  return nvWrmsNormMask_Serial(x, w, id);
}

SUNErrCode N_VWrmsNormVectorArray_Serial(int nvecs, N_Vector* X, N_Vector* W,
                                         sunrealtype* nrm)
{
  return nvWrmsNormVectorArray_Serial(nvecs, X, W, nrm);
}

sunrealtype N_VWrmsNorm_Serial(N_Vector x, N_Vector w)
{
  return nvWrmsNorm_Serial(x, w);
}
