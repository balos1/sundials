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
 * Shared device-agnostic N_Vector BLAS-1 kernel definitions built on
 * sundials_blas1.hpp.
 *
 * Any contiguous N_Vector backend (Serial, OpenMP, CUDA, HIP, SYCL, ...)
 * supplies a Policy + Exec and gets the complete set of standard, fused,
 * vector-array, and always-complex arithmetic operations with zero
 * duplicated lambda code. Every lambda uses SUNDIALS_LAMBDA and blas::*
 * math helpers so kernels remain portable across host and device backends.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_NVECTOR_BLAS1_OPS_HPP
#define SUNDIALS_NVECTOR_BLAS1_OPS_HPP

#include <type_traits>

#include "sundials_blas1.hpp"

namespace sundials::precision::nvector_ops {

namespace blas  = sundials::precision::blas;
namespace blas1 = sundials::precision::blas1;
namespace exec  = sundials::precision::exec;

namespace detail {

struct AddMap
{
  template<class T>
  SUNDIALS_HOST_DEVICE auto operator()(T a, T b) const
  {
    return a + b;
  }
};

struct SubMap
{
  template<class T>
  SUNDIALS_HOST_DEVICE auto operator()(T a, T b) const
  {
    return a - b;
  }
};

struct AxpyMap
{
  template<class C, class T>
  SUNDIALS_HOST_DEVICE auto operator()(C c, T u, T v) const
  {
    return c * u + v;
  }
};

struct ScaledAddMap
{
  template<class C, class T>
  SUNDIALS_HOST_DEVICE auto operator()(C a, T x, T y) const
  {
    return a * (x + y);
  }
};

struct ScaledSubMap
{
  template<class C, class T>
  SUNDIALS_HOST_DEVICE auto operator()(C a, T x, T y) const
  {
    return a * (x - y);
  }
};

struct AxpbyMap
{
  template<class C, class T>
  SUNDIALS_HOST_DEVICE auto operator()(C a, T x, C b, T y) const
  {
    return a * x + b * y;
  }
};

struct ScaleMap
{
  template<class C, class T>
  SUNDIALS_HOST_DEVICE auto operator()(C c, T x) const
  {
    return c * x;
  }
};

struct ConstMap
{
  template<class C>
  SUNDIALS_HOST_DEVICE auto operator()(C c) const
  {
    return c;
  }
};

struct ConjProdMap
{
  template<class T>
  SUNDIALS_HOST_DEVICE auto operator()(T a, T b) const
  {
    return blas::conj(a) * b;
  }
};

struct AbsMap
{
  template<class T>
  SUNDIALS_HOST_DEVICE auto operator()(T x) const
  {
    return blas::abs(x);
  }
};

struct WSqrSumMap
{
  template<class T>
  SUNDIALS_HOST_DEVICE auto operator()(T xi, T wi) const
  {
    return blas::norm(xi * wi);
  }
};

struct WSqrSumMaskMap
{
  template<class T>
  SUNDIALS_HOST_DEVICE auto operator()(T xi, T wi, T idi) const
  {
    using Part = decltype(blas::real(idi));
    return blas::real(idi) > 0 ? blas::norm(xi * wi) : Part{0};
  }
};

} // namespace detail

template<class Policy, class Exec = exec::Serial>
struct Ops
{
  using Engine = blas1::Engine<Policy, Exec>;
  using Handle = typename Policy::Handle;

  static constexpr sunrealtype ONE = SUN_RCONST(1.0);

  // Check whether a scalar coefficient is identically real +/- 1.
  template<class C>
  static bool is_pos_one(C c)
  {
    return blas::coeff_real(c) == ONE && blas::coeff_imag(c) == SUN_RCONST(0.0);
  }

  template<class C>
  static bool is_neg_one(C c)
  {
    return blas::coeff_real(c) == -ONE &&
           blas::coeff_imag(c) == SUN_RCONST(0.0);
  }

  template<class C>
  static bool coeffs_equal(C a, C b)
  {
    return blas::coeff_real(a) == blas::coeff_real(b) &&
           blas::coeff_imag(a) == blas::coeff_imag(b);
  }

  template<class C>
  static bool coeffs_negated(C a, C b)
  {
    return blas::coeff_real(a) == -blas::coeff_real(b) &&
           blas::coeff_imag(a) == -blas::coeff_imag(b);
  }

  static SUNErrCode Convert(Handle source, Handle dest)
  {
    return Engine::convert(source, dest);
  }

  template<class C>
  static SUNErrCode LinearSum(C a, Handle x, C b, Handle y, Handle z)
  {
    if (is_pos_one(b) && z == y)
    {
      if (is_pos_one(a)) { return Engine::transform(y, detail::AddMap{}, y, x); }
      if (is_neg_one(a)) { return Engine::transform(y, detail::SubMap{}, y, x); }
      return Engine::transform(y, detail::AxpyMap{}, a, x, y);
    }
    if (is_pos_one(a) && z == x)
    {
      if (is_pos_one(b)) { return Engine::transform(x, detail::AddMap{}, x, y); }
      if (is_neg_one(b)) { return Engine::transform(x, detail::SubMap{}, x, y); }
      return Engine::transform(x, detail::AxpyMap{}, b, y, x);
    }
    if (is_pos_one(a) && is_pos_one(b))
    {
      return Engine::transform(z, detail::AddMap{}, x, y);
    }
    if (is_pos_one(a) && is_neg_one(b))
    {
      return Engine::transform(z, detail::SubMap{}, x, y);
    }
    if (is_neg_one(a) && is_pos_one(b))
    {
      return Engine::transform(z, detail::SubMap{}, y, x);
    }
    if (is_pos_one(a))
    {
      return Engine::transform(z, detail::AxpyMap{}, b, y, x);
    }
    if (is_pos_one(b))
    {
      return Engine::transform(z, detail::AxpyMap{}, a, x, y);
    }
    if (coeffs_equal(a, b))
    {
      return Engine::transform(z, detail::ScaledAddMap{}, a, x, y);
    }
    if (coeffs_negated(a, b))
    {
      return Engine::transform(z, detail::ScaledSubMap{}, a, x, y);
    }
    return Engine::transform(z, detail::AxpbyMap{}, a, x, b, y);
  }

  template<class C>
  static SUNErrCode Const(C c, Handle z)
  {
    return Engine::transform(z, detail::ConstMap{}, c);
  }

  static SUNErrCode Prod(Handle x, Handle y, Handle z)
  {
    return Engine::transform(
      z, SUNDIALS_LAMBDA(auto xi, auto yi) { return xi * yi; }, x, y);
  }

  static SUNErrCode Div(Handle x, Handle y, Handle z)
  {
    return Engine::transform(
      z, SUNDIALS_LAMBDA(auto xi, auto yi) { return xi / yi; }, x, y);
  }

  template<class C>
  static SUNErrCode Scale(C c, Handle x, Handle z)
  {
    if (is_pos_one(c))
    {
      if (x == z && Policy::IsMineFastWorking(x)) { return SUN_SUCCESS; }
      return Engine::transform(z, SUNDIALS_LAMBDA(auto xi) { return xi; }, x);
    }
    if (is_neg_one(c))
    {
      return Engine::transform(z, SUNDIALS_LAMBDA(auto xi) { return -xi; }, x);
    }
    return Engine::transform(z, detail::ScaleMap{}, c, x);
  }

  static SUNErrCode Abs(Handle x, Handle z)
  {
    return Engine::transform_real(
      z, SUNDIALS_LAMBDA(auto xi) { return blas::abs(xi); }, x);
  }

  static SUNErrCode Inv(Handle x, Handle z)
  {
    return Engine::transform(
      z, SUNDIALS_LAMBDA(auto xi) { return decltype(xi){1} / xi; }, x);
  }

  template<class C>
  static SUNErrCode AddConst(Handle x, C b, Handle z)
  {
    return Engine::transform(
      z, SUNDIALS_LAMBDA(auto xi, auto bv) { return xi + bv; }, x, b);
  }

  static SUNErrCode DotProdReal(Handle x, Handle y, sunrealtype* result)
  {
    // Real part of Hermitian inner product Re(x^H y) for every format.
    return Engine::transform_reduce_real(
      result,
      SUNDIALS_LAMBDA(auto xi, auto yi)
      { return blas::real(blas::conj(xi) * yi); },
      x, y);
  }

  template<class OutScalar>
  static SUNErrCode DotProd(Handle x, Handle y, OutScalar* result)
  {
    return Engine::transform_reduce(result, detail::ConjProdMap{}, x, y);
  }

  static sunrealtype MaxNorm(Handle x)
  {
    return Engine::transform_reduce(sunrealtype{0}, blas::max_op{},
                                    detail::AbsMap{}, x);
  }

  static sunrealtype WSqrSumLocal(Handle x, Handle w)
  {
    return Engine::transform_reduce(sunrealtype{0}, blas::sum_op{},
                                    detail::WSqrSumMap{}, x, w);
  }

  static sunrealtype WSqrSumMaskLocal(Handle x, Handle w, Handle id)
  {
    return Engine::transform_reduce(sunrealtype{0}, blas::sum_op{},
                                    detail::WSqrSumMaskMap{}, x, w, id);
  }

  static sunrealtype WrmsNorm(Handle x, Handle w)
  {
    return Engine::transform_reduce_final(
      sunrealtype{0}, blas::sum_op{}, detail::WSqrSumMap{},
      [](auto sum, sunindextype n)
      { return n ? blas::sqrt(sum / n) : decltype(sum){0}; },
      x, w);
  }

  static sunrealtype WrmsNormMask(Handle x, Handle w, Handle id)
  {
    return Engine::transform_reduce_final(
      sunrealtype{0}, blas::sum_op{}, detail::WSqrSumMaskMap{},
      [](auto sum, sunindextype n)
      { return n ? blas::sqrt(sum / n) : decltype(sum){0}; },
      x, w, id);
  }

  static sunrealtype Min(Handle x)
  {
    return Engine::transform_reduce_if(
      SUN_BIG_REAL, blas::min_op{},
      SUNDIALS_LAMBDA(auto xi, auto& val)
      {
        val = blas::real(xi);
        return true;
      },
      x);
  }

  static sunrealtype WL2Norm(Handle x, Handle w)
  {
    return Engine::transform_reduce_final(
      sunrealtype{0}, blas::sum_op{}, detail::WSqrSumMap{},
      [](auto sum, sunindextype) { return blas::sqrt(sum); }, x, w);
  }

  static sunrealtype L1Norm(Handle x)
  {
    return Engine::transform_reduce(sunrealtype{0}, blas::sum_op{},
                                    detail::AbsMap{}, x);
  }

  static SUNErrCode Compare(sunrealtype c, Handle x, Handle z)
  {
    return Engine::transform_real(
      z,
      SUNDIALS_LAMBDA(auto cv, auto xi)
      {
        using Part = decltype(cv);
        return blas::abs(xi) >= cv ? Part{1} : Part{0};
      },
      c, x);
  }

  static sunbooleantype InvTest(Handle x, Handle z)
  {
    return Engine::transform_if(
      z,
      SUNDIALS_LAMBDA(auto xi, auto& zi)
      {
        if (xi == decltype(xi){0}) { return false; }
        zi = decltype(xi){1} / xi;
        return true;
      },
      x);
  }

  static sunbooleantype ConstrMask(Handle c, Handle x, Handle m)
  {
    return Engine::transform_and_reduce_real(
      m, SUNTRUE, blas::logical_and{},
      SUNDIALS_LAMBDA(auto code, auto val)
      {
        const auto con   = blas::real(code);
        const auto abs_c = blas::abs(con);
        const auto prod =
          abs_c > 0.5 ? blas::real(val) * con : decltype(con){0};
        const bool fail =
          (abs_c > 1.5 && prod <= 0) || (abs_c > 0.5 && prod < 0);
        return blas::make_pair(fail ? decltype(con){1} : decltype(con){0},
                               fail ? SUNFALSE : SUNTRUE);
      },
      c, x);
  }

  static sunrealtype MinQuotient(Handle num, Handle denom)
  {
    return Engine::transform_reduce_if(
      SUN_BIG_REAL, blas::min_op{},
      SUNDIALS_LAMBDA(auto n, auto d, auto& q)
      {
        if (d == decltype(d){0}) { return false; }
        q = blas::real(n / d);
        return true;
      },
      num, denom);
  }

  template<class C>
  static SUNErrCode LinearCombination(int nvec, const C* c, Handle* X, Handle z)
  {
    return Engine::linear_combination(nvec, c, X, z);
  }

  template<class C>
  SUNDIALS_BLAS_NOINLINE static SUNErrCode ScaleAddMultiSlow(int nvec,
                                                             const C* a,
                                                             Handle x,
                                                             Handle* Y,
                                                             Handle* Z)
  {
    const int pre = Engine::template preflight_array<
      blas::ZeroCountPolicy::NvecNoop>(nvec, 0, blas::Count{nvec}, a, x, Y, Z);
    if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

    for (int j = 0; j < nvec; ++j)
    {
      auto err = Engine::check_writable(Z[j], x, Y[j]);
      if (err != SUN_SUCCESS) { return err; }
      err = Engine::check_coeffs(Z[j], a + j, 1);
      if (err != SUN_SUCCESS) { return err; }
    }
    const C one = []()
    {
      if constexpr (std::is_same_v<C, SUNComplexCoefficient>)
      {
        return SUNComplexCoeff(ONE, SUN_RCONST(0.0));
      }
      else { return C{1}; }
    }();
    for (int j = 0; j < nvec; ++j) { LinearSum(a[j], x, one, Y[j], Z[j]); }
    return SUN_SUCCESS;
  }

  template<class C>
  static SUNErrCode ScaleAddMulti(int nvec, const C* a, Handle x, Handle* Y,
                                  Handle* Z)
  {
    // Fast path for all-working-precision operands: avoids per-operand format
    // validation on small vectors, dispatches to single-launch MultiTransform
    // on GPU executors (HasFusedMultiHooks), and runs a direct typed loop on
    // exec::Serial instead of N separate LinearSum calls.
    if (SUNDIALS_BLAS_LIKELY(nvec > 0 && a != nullptr && Y != nullptr &&
                             Z != nullptr))
    {
      blas1::detail::WorkingFastCheck<Policy> fast;
      fast.Check(x);
      for (int j = 0; j < nvec && fast.ok; ++j)
      {
        fast.Check(Y[j]);
        fast.Check(Z[j]);
      }
      if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
      {
        if constexpr (blas::detail::is_complex_coeff_v<C> &&
                      !Engine::WorkingStorage::complex)
        {
          const auto cerr = Engine::check_coeffs(Z[0], a, nvec);
          if (cerr != SUN_SUCCESS) { return cerr; }
        }
        if constexpr (blas::detail::HasFusedMultiHooks<Exec>::value)
        {
          const auto ctx = blas::detail::GetExecContext<Policy>(Z[0]);
          return Exec::template MultiTransform<Policy,
                                               typename Engine::WorkingStorage>(
            ctx, nvec, Z, detail::AxpyMap{}, std::make_index_sequence<3>{},
            blas::detail::MakeArrayArg(a), x, blas::detail::MakeArrayArg(Y));
        }
        else if constexpr (std::is_same_v<Exec, exec::Serial> &&
                           Engine::WorkingStorage::direct_native)
        {
          using T            = typename Engine::WorkingStorage::Value;
          const sunindextype N = fast.length;
          const auto* xp     = static_cast<const T*>(Policy::Data(x));
          for (int j = 0; j < nvec; ++j)
          {
            const auto aj  = blas::detail::ConvertScalar<T>(a[j]);
            const auto* yp = static_cast<const T*>(Policy::Data(Y[j]));
            auto* zp       = static_cast<T*>(Policy::Data(Z[j]));
            if (zp == yp)
            {
              for (sunindextype i = 0; i < N; ++i) { zp[i] += aj * xp[i]; }
            }
            else
            {
              for (sunindextype i = 0; i < N; ++i)
              {
                zp[i] = aj * xp[i] + yp[i];
              }
            }
          }
          return SUN_SUCCESS;
        }
        else
        {
          for (int j = 0; j < nvec; ++j)
          {
            const auto ctx = blas::detail::GetExecContext<Policy>(Z[j]);
            Exec::template Transform<Policy, typename Engine::WorkingStorage>(
              ctx, Z[j], detail::AxpyMap{}, std::make_index_sequence<3>{},
              a[j], x, Y[j]);
          }
          return SUN_SUCCESS;
        }
      }
    }
    return ScaleAddMultiSlow(nvec, a, x, Y, Z);
  }

  template<class R>
  SUNDIALS_BLAS_NOINLINE static SUNErrCode DotProdMultiSlow(int nvec, Handle x,
                                                            Handle* Y,
                                                            R* dotprods)
  {
    const int pre = Engine::template preflight_array<
      blas::ZeroCountPolicy::NvecNoop>(nvec, 0, blas::Count{nvec}, x, Y,
                                       dotprods);
    if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

    if constexpr (std::is_same_v<R, sunrealtype> && Policy::MultiFormat)
    {
      for (int j = 0; j < nvec; ++j)
      {
        if (Engine::is_complex(x) || Engine::is_complex(Y[j]))
        {
          return Engine::reject(
            x, "Complex dot product requires a complex scalar result ABI");
        }
      }
    }
    for (int j = 0; j < nvec; ++j)
    {
      // Multi-dot conjugates Y[j], not x.
      const auto err = Engine::transform_reduce(dotprods + j,
                                                detail::ConjProdMap{}, Y[j], x);
      if (err != SUN_SUCCESS) { return err; }
    }
    return SUN_SUCCESS;
  }

  template<class R>
  static SUNErrCode DotProdMulti(int nvec, Handle x, Handle* Y, R* dotprods)
  {
    if constexpr ((!std::is_same_v<R, suncomplextype> ||
                   Engine::WorkingStorage::complex) &&
                  (std::is_same_v<Exec, exec::Serial> ||
                   blas::detail::HasFusedMultiHooks<Exec>::value))
    {
      if (SUNDIALS_BLAS_LIKELY(nvec > 0 && Y != nullptr &&
                               dotprods != nullptr &&
                               Policy::IsMineFastWorking(x)))
      {
        const sunindextype N = Policy::Length(x);
        const void* xd       = Policy::Data(x);
        if (SUNDIALS_BLAS_LIKELY(N > 0 && xd != nullptr))
        {
          bool all_working = true;
          for (int j = 0; j < nvec; ++j)
          {
            if (!Policy::IsMineFastWorking(Y[j]) || Policy::Length(Y[j]) != N ||
                !Policy::Data(Y[j]))
            {
              all_working = false;
              break;
            }
          }
          if (SUNDIALS_BLAS_LIKELY(all_working))
          {
            if constexpr (blas::detail::HasFusedMultiHooks<Exec>::value)
            {
              using T        = typename Engine::WorkingStorage::Value;
              const auto ctx = blas::detail::GetExecContext<Policy>(x);
              return Exec::template MultiReduce<Policy,
                                                typename Engine::WorkingStorage>(
                ctx, nvec, N, dotprods, T{}, blas::sum_op{},
                detail::ConjProdMap{},
                [](auto acc, sunindextype) { return acc; },
                std::make_index_sequence<2>{}, blas::detail::MakeArrayArg(Y),
                x);
            }
            else
            {
              using T        = typename Engine::WorkingStorage::Value;
              const auto* xp = static_cast<const T*>(xd);
              for (int j = 0; j < nvec; ++j)
              {
                const auto* yp = static_cast<const T*>(Policy::Data(Y[j]));
                T sum{};
                for (sunindextype i = 0; i < N; ++i)
                {
                  sum += blas::conj(yp[i]) * xp[i];
                }
                if constexpr (std::is_same_v<R, suncomplextype>)
                {
                  dotprods[j] = suncomplextype(
                    static_cast<sunrealtype>(blas::real(sum)),
                    static_cast<sunrealtype>(blas::imag(sum)));
                }
                else { dotprods[j] = static_cast<R>(blas::real(sum)); }
              }
              return SUN_SUCCESS;
            }
          }
        }
      }
    }
    return DotProdMultiSlow(nvec, x, Y, dotprods);
  }

  template<class C>
  SUNDIALS_BLAS_NOINLINE static SUNErrCode LinearSumVectorArraySlow(
    int nvec, C a, Handle* X, C b, Handle* Y, Handle* Z)
  {
    const int pre = Engine::template preflight_array<
      blas::ZeroCountPolicy::NvecNoop>(nvec, 0, blas::Count{nvec}, a, X, b, Y,
                                       Z);
    if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

    const C coeffs[2] = {a, b};
    for (int j = 0; j < nvec; ++j)
    {
      auto err = Engine::check_writable(Z[j], X[j], Y[j]);
      if (err != SUN_SUCCESS) { return err; }
      err = Engine::check_coeffs(Z[j], coeffs, 2);
      if (err != SUN_SUCCESS) { return err; }
    }
    for (int j = 0; j < nvec; ++j) { LinearSum(a, X[j], b, Y[j], Z[j]); }
    return SUN_SUCCESS;
  }

  template<class C>
  static SUNErrCode LinearSumVectorArray(int nvec, C a, Handle* X, C b,
                                         Handle* Y, Handle* Z)
  {
    if (SUNDIALS_BLAS_LIKELY(nvec > 0 && X != nullptr && Y != nullptr &&
                             Z != nullptr))
    {
      blas1::detail::WorkingFastCheck<Policy> fast;
      for (int j = 0; j < nvec && fast.ok; ++j)
      {
        fast.Check(X[j]);
        fast.Check(Y[j]);
        fast.Check(Z[j]);
      }
      if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
      {
        if constexpr (blas::detail::is_complex_coeff_v<C> &&
                      !Engine::WorkingStorage::complex)
        {
          const C coeffs[2] = {a, b};
          const auto cerr   = Engine::check_coeffs(Z[0], coeffs, 2);
          if (cerr != SUN_SUCCESS) { return cerr; }
        }
        if constexpr (blas::detail::HasFusedMultiHooks<Exec>::value)
        {
          const auto ctx = blas::detail::GetExecContext<Policy>(Z[0]);
          return Exec::template MultiTransform<Policy,
                                               typename Engine::WorkingStorage>(
            ctx, nvec, Z, detail::AxpbyMap{}, std::make_index_sequence<4>{}, a,
            blas::detail::MakeArrayArg(X), b, blas::detail::MakeArrayArg(Y));
        }
        else
        {
          for (int j = 0; j < nvec; ++j) { LinearSum(a, X[j], b, Y[j], Z[j]); }
          return SUN_SUCCESS;
        }
      }
    }
    return LinearSumVectorArraySlow(nvec, a, X, b, Y, Z);
  }

  template<class C>
  SUNDIALS_BLAS_NOINLINE static SUNErrCode ScaleVectorArraySlow(int nvec,
                                                                const C* c,
                                                                Handle* X,
                                                                Handle* Z)
  {
    const int pre = Engine::template preflight_array<
      blas::ZeroCountPolicy::NvecNoop>(nvec, 0, blas::Count{nvec}, c, X, Z);
    if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

    for (int j = 0; j < nvec; ++j)
    {
      auto err = Engine::check_writable(Z[j], X[j]);
      if (err != SUN_SUCCESS) { return err; }
      err = Engine::check_coeffs(Z[j], c + j, 1);
      if (err != SUN_SUCCESS) { return err; }
    }
    for (int j = 0; j < nvec; ++j) { Scale(c[j], X[j], Z[j]); }
    return SUN_SUCCESS;
  }

  template<class C>
  static SUNErrCode ScaleVectorArray(int nvec, const C* c, Handle* X, Handle* Z)
  {
    if (SUNDIALS_BLAS_LIKELY(nvec > 0 && c != nullptr && X != nullptr &&
                             Z != nullptr))
    {
      blas1::detail::WorkingFastCheck<Policy> fast;
      for (int j = 0; j < nvec && fast.ok; ++j)
      {
        fast.Check(X[j]);
        fast.Check(Z[j]);
      }
      if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
      {
        if constexpr (blas::detail::is_complex_coeff_v<C> &&
                      !Engine::WorkingStorage::complex)
        {
          const auto cerr = Engine::check_coeffs(Z[0], c, nvec);
          if (cerr != SUN_SUCCESS) { return cerr; }
        }
        if constexpr (blas::detail::HasFusedMultiHooks<Exec>::value)
        {
          const auto ctx = blas::detail::GetExecContext<Policy>(Z[0]);
          return Exec::template MultiTransform<Policy,
                                               typename Engine::WorkingStorage>(
            ctx, nvec, Z, detail::ScaleMap{}, std::make_index_sequence<2>{},
            blas::detail::MakeArrayArg(c), blas::detail::MakeArrayArg(X));
        }
        else
        {
          for (int j = 0; j < nvec; ++j) { Scale(c[j], X[j], Z[j]); }
          return SUN_SUCCESS;
        }
      }
    }
    return ScaleVectorArraySlow(nvec, c, X, Z);
  }

  template<class C>
  SUNDIALS_BLAS_NOINLINE static SUNErrCode ConstVectorArraySlow(int nvec, C c,
                                                                Handle* Z)
  {
    const int pre = Engine::template preflight_array<
      blas::ZeroCountPolicy::NvecNoop>(nvec, 0, blas::Count{nvec}, c, Z);
    if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

    for (int j = 0; j < nvec; ++j)
    {
      const auto err = Engine::check_coeffs(Z[j], &c, 1);
      if (err != SUN_SUCCESS) { return err; }
    }
    for (int j = 0; j < nvec; ++j) { Const(c, Z[j]); }
    return SUN_SUCCESS;
  }

  template<class C>
  static SUNErrCode ConstVectorArray(int nvec, C c, Handle* Z)
  {
    if (SUNDIALS_BLAS_LIKELY(nvec > 0 && Z != nullptr))
    {
      blas1::detail::WorkingFastCheck<Policy> fast;
      for (int j = 0; j < nvec && fast.ok; ++j) { fast.Check(Z[j]); }
      if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
      {
        if constexpr (blas::detail::is_complex_coeff_v<C> &&
                      !Engine::WorkingStorage::complex)
        {
          const auto cerr = Engine::check_coeffs(Z[0], &c, 1);
          if (cerr != SUN_SUCCESS) { return cerr; }
        }
        if constexpr (blas::detail::HasFusedMultiHooks<Exec>::value)
        {
          const auto ctx = blas::detail::GetExecContext<Policy>(Z[0]);
          return Exec::template MultiTransform<Policy,
                                               typename Engine::WorkingStorage>(
            ctx, nvec, Z, detail::ConstMap{}, std::make_index_sequence<1>{}, c);
        }
        else
        {
          for (int j = 0; j < nvec; ++j) { Const(c, Z[j]); }
          return SUN_SUCCESS;
        }
      }
    }
    return ConstVectorArraySlow(nvec, c, Z);
  }

  SUNDIALS_BLAS_NOINLINE static SUNErrCode WrmsNormVectorArraySlow(
    int nvec, Handle* X, Handle* W, sunrealtype* nrm)
  {
    const int pre = Engine::template preflight_array<
      blas::ZeroCountPolicy::NvecNoop>(nvec, 0, blas::Count{nvec}, X, W, nrm);
    if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }
    for (int j = 0; j < nvec; ++j) { nrm[j] = WrmsNorm(X[j], W[j]); }
    return SUN_SUCCESS;
  }

  static SUNErrCode WrmsNormVectorArray(int nvec, Handle* X, Handle* W,
                                        sunrealtype* nrm)
  {
    if (SUNDIALS_BLAS_LIKELY(nvec > 0 && X != nullptr && W != nullptr &&
                             nrm != nullptr))
    {
      blas1::detail::WorkingFastCheck<Policy> fast;
      for (int j = 0; j < nvec && fast.ok; ++j)
      {
        fast.Check(X[j]);
        fast.Check(W[j]);
      }
      if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
      {
        if constexpr (blas::detail::HasFusedMultiHooks<Exec>::value)
        {
          using Part =
            decltype(blas::real(typename Engine::WorkingStorage::Value{}));
          const auto ctx = blas::detail::GetExecContext<Policy>(X[0]);
          return Exec::template MultiReduce<Policy,
                                            typename Engine::WorkingStorage>(
            ctx, nvec, fast.length, nrm, Part{0}, blas::sum_op{},
            detail::WSqrSumMap{},
            [](auto sum, sunindextype n)
            { return n ? blas::sqrt(sum / n) : decltype(sum){0}; },
            std::make_index_sequence<2>{}, blas::detail::MakeArrayArg(X),
            blas::detail::MakeArrayArg(W));
        }
        else
        {
          for (int j = 0; j < nvec; ++j) { nrm[j] = WrmsNorm(X[j], W[j]); }
          return SUN_SUCCESS;
        }
      }
    }
    return WrmsNormVectorArraySlow(nvec, X, W, nrm);
  }

  SUNDIALS_BLAS_NOINLINE static SUNErrCode WrmsNormMaskVectorArraySlow(
    int nvec, Handle* X, Handle* W, Handle id, sunrealtype* nrm)
  {
    const int pre = Engine::template preflight_array<
      blas::ZeroCountPolicy::NvecNoop>(nvec, 0, blas::Count{nvec}, X, W, id,
                                       nrm);
    if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }
    for (int j = 0; j < nvec; ++j) { nrm[j] = WrmsNormMask(X[j], W[j], id); }
    return SUN_SUCCESS;
  }

  static SUNErrCode WrmsNormMaskVectorArray(int nvec, Handle* X, Handle* W,
                                            Handle id, sunrealtype* nrm)
  {
    if (SUNDIALS_BLAS_LIKELY(nvec > 0 && X != nullptr && W != nullptr &&
                             nrm != nullptr))
    {
      blas1::detail::WorkingFastCheck<Policy> fast;
      fast.Check(id);
      for (int j = 0; j < nvec && fast.ok; ++j)
      {
        fast.Check(X[j]);
        fast.Check(W[j]);
      }
      if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
      {
        if constexpr (blas::detail::HasFusedMultiHooks<Exec>::value)
        {
          using Part =
            decltype(blas::real(typename Engine::WorkingStorage::Value{}));
          const auto ctx = blas::detail::GetExecContext<Policy>(X[0]);
          return Exec::template MultiReduce<Policy,
                                            typename Engine::WorkingStorage>(
            ctx, nvec, fast.length, nrm, Part{0}, blas::sum_op{},
            detail::WSqrSumMaskMap{},
            [](auto sum, sunindextype n)
            { return n ? blas::sqrt(sum / n) : decltype(sum){0}; },
            std::make_index_sequence<3>{}, blas::detail::MakeArrayArg(X),
            blas::detail::MakeArrayArg(W), id);
        }
        else
        {
          for (int j = 0; j < nvec; ++j)
          {
            nrm[j] = WrmsNormMask(X[j], W[j], id);
          }
          return SUN_SUCCESS;
        }
      }
    }
    return WrmsNormMaskVectorArraySlow(nvec, X, W, id, nrm);
  }

  template<class C>
  SUNDIALS_BLAS_NOINLINE static SUNErrCode ScaleAddMultiVectorArraySlow(
    int nvec, int nsum, const C* a, Handle* X, Handle** Y, Handle** Z)
  {
    const int pre = Engine::template preflight_array<
      blas::ZeroCountPolicy::NvecNoopNsumNoop>(nvec, nsum, blas::Count{nvec},
                                               blas::Count{nsum}, a, X, Y, Z);
    if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

    for (int k = 0; k < nsum; ++k)
    {
      for (int j = 0; j < nvec; ++j)
      {
        auto err = Engine::check_writable(Z[k][j], X[j], Y[k][j]);
        if (err != SUN_SUCCESS) { return err; }
        err = Engine::check_coeffs(Z[k][j], a + k, 1);
        if (err != SUN_SUCCESS) { return err; }
      }
    }
    const C one = []()
    {
      if constexpr (std::is_same_v<C, SUNComplexCoefficient>)
      {
        return SUNComplexCoeff(ONE, SUN_RCONST(0.0));
      }
      else { return C{1}; }
    }();
    for (int k = 0; k < nsum; ++k)
    {
      for (int j = 0; j < nvec; ++j)
      {
        LinearSum(a[k], X[j], one, Y[k][j], Z[k][j]);
      }
    }
    return SUN_SUCCESS;
  }

  template<class C>
  static SUNErrCode ScaleAddMultiVectorArray(int nvec, int nsum, const C* a,
                                             Handle* X, Handle** Y, Handle** Z)
  {
    if (SUNDIALS_BLAS_LIKELY(nvec > 0 && nsum > 0 && a != nullptr &&
                             X != nullptr && Y != nullptr && Z != nullptr))
    {
      blas1::detail::WorkingFastCheck<Policy> fast;
      for (int j = 0; j < nvec && fast.ok; ++j) { fast.Check(X[j]); }
      for (int k = 0; k < nsum && fast.ok; ++k)
      {
        if (!Y[k] || !Z[k])
        {
          fast.ok = false;
          break;
        }
        for (int j = 0; j < nvec && fast.ok; ++j)
        {
          fast.Check(Y[k][j]);
          fast.Check(Z[k][j]);
        }
      }
      if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
      {
        if constexpr (blas::detail::is_complex_coeff_v<C> &&
                      !Engine::WorkingStorage::complex)
        {
          const auto cerr = Engine::check_coeffs(Z[0][0], a, nsum);
          if (cerr != SUN_SUCCESS) { return cerr; }
        }
        if constexpr (blas::detail::HasFusedMultiHooks<Exec>::value)
        {
          for (int k = 0; k < nsum; ++k)
          {
            const auto ctx = blas::detail::GetExecContext<Policy>(Z[k][0]);
            const auto err =
              Exec::template MultiTransform<Policy,
                                            typename Engine::WorkingStorage>(
                ctx, nvec, Z[k], detail::AxpyMap{},
                std::make_index_sequence<3>{}, a[k],
                blas::detail::MakeArrayArg(X),
                blas::detail::MakeArrayArg(Y[k]));
            if (err != SUN_SUCCESS) { return err; }
          }
          return SUN_SUCCESS;
        }
        else
        {
          const C one = []()
          {
            if constexpr (std::is_same_v<C, SUNComplexCoefficient>)
            {
              return SUNComplexCoeff(ONE, SUN_RCONST(0.0));
            }
            else { return C{1}; }
          }();
          for (int k = 0; k < nsum; ++k)
          {
            for (int j = 0; j < nvec; ++j)
            {
              LinearSum(a[k], X[j], one, Y[k][j], Z[k][j]);
            }
          }
          return SUN_SUCCESS;
        }
      }
    }
    return ScaleAddMultiVectorArraySlow(nvec, nsum, a, X, Y, Z);
  }

  template<class C>
  static SUNErrCode LinearCombinationVectorArray(int nvec, int nsum, const C* c,
                                                 Handle** X, Handle* Z)
  {
    return Engine::linear_combination_array(nvec, nsum, c, X, Z);
  }
};

} // namespace sundials::precision::nvector_ops

#endif // SUNDIALS_NVECTOR_BLAS1_OPS_HPP
