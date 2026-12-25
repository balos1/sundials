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
 * Shared device-agnostic types, macros, combiners, and scalar helpers
 * for SUNDIALS BLAS-1/BLAS-2 runtime mixed-precision engines.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_BLAS_TYPES_HPP
#define SUNDIALS_BLAS_TYPES_HPP

#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>

#include <sundials/precision/sundials_format_dispatch.hpp>
#include <sundials/priv/sundials_errors_impl.h>
#include <sundials/sundials_math.h>
#include <sundials/sundials_types.h>

#ifndef SUNDIALS_HOST_DEVICE
#if defined(__CUDACC__) || defined(__HIPCC__)
#define SUNDIALS_HOST_DEVICE __host__ __device__
#else
#define SUNDIALS_HOST_DEVICE
#endif
#endif

#ifndef SUNDIALS_LAMBDA
#if defined(__CUDACC__)
// nvcc supports generic __device__ extended lambdas, whereas generic
// __host__ __device__ extended lambdas are disallowed by nvcc.
#define SUNDIALS_LAMBDA [=] __device__
#elif defined(__HIPCC__)
#define SUNDIALS_LAMBDA [=] __host__ __device__
#else
#define SUNDIALS_LAMBDA [=]
#endif
#endif

#ifndef SUNDIALS_BLAS_NOINLINE
#if defined(__GNUC__) || defined(__clang__)
#define SUNDIALS_BLAS_NOINLINE __attribute__((noinline))
#define SUNDIALS_BLAS_LIKELY(x) __builtin_expect(!!(x), 1)
#elif defined(_MSC_VER)
#define SUNDIALS_BLAS_NOINLINE __declspec(noinline)
#define SUNDIALS_BLAS_LIKELY(x) (x)
#else
#define SUNDIALS_BLAS_NOINLINE
#define SUNDIALS_BLAS_LIKELY(x) (x)
#endif
#endif

namespace sundials::precision::blas {

namespace sp = sundials::precision;

#if defined(SUNDIALS_SINGLE_PRECISION)
inline constexpr SUNPrecision WorkingReal = SUN_PRECISION_SINGLE;
#elif defined(SUNDIALS_DOUBLE_PRECISION)
inline constexpr SUNPrecision WorkingReal = SUN_PRECISION_DOUBLE;
#else
inline constexpr SUNPrecision WorkingReal = SUN_PRECISION_EXTENDED;
#endif

inline constexpr SUNPrecision WorkingComplex =
  sp::join(WorkingReal, SUN_PRECISION_COMPLEX_SINGLE);

// ---- Portable host+device math and tuple helpers ----
// Work identically on real scalars, std::complex (host), and
// cuda::std::complex (CUDA host+device).

template<class First, class Second>
struct pair
{
  using first_type  = First;
  using second_type = Second;
  First first;
  Second second;
};

template<class First, class Second>
SUNDIALS_HOST_DEVICE inline pair<First, Second> make_pair(First a, Second b)
{
  return pair<First, Second>{a, b};
}

template<class T>
SUNDIALS_HOST_DEVICE inline auto real(T x)
{
  if constexpr (sp::detail::is_complex<T>::value) { return x.real(); }
  else { return x; }
}

template<class T>
SUNDIALS_HOST_DEVICE inline auto imag(T x)
{
  if constexpr (sp::detail::is_complex<T>::value) { return x.imag(); }
  else { return T{0}; }
}

template<class T>
SUNDIALS_HOST_DEVICE inline T conj(T x)
{
  if constexpr (sp::detail::is_complex<T>::value)
  {
    return T{x.real(), -x.imag()};
  }
  else { return x; }
}

template<class T>
SUNDIALS_HOST_DEVICE inline auto norm(T x)
{
  if constexpr (sp::detail::is_complex<T>::value)
  {
    return x.real() * x.real() + x.imag() * x.imag();
  }
  else { return x * x; }
}

template<class T>
SUNDIALS_HOST_DEVICE inline auto abs(T x)
{
  if constexpr (sp::detail::is_complex<T>::value)
  {
#if defined(__CUDACC__)
    using Part = typename T::value_type;
    return cuda::std::abs(cuda::std::complex<Part>{x.real(), x.imag()});
#else
    return std::abs(x);
#endif
  }
  else if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>
#if !defined(__CUDA_ARCH__)
                     || std::is_same_v<T, long double>
#endif
  )
  {
    return std::abs(x);
  }
  else { return static_cast<T>(std::abs(static_cast<float>(x))); }
}

template<class T>
SUNDIALS_HOST_DEVICE inline auto sqrt(T x)
{
  return std::sqrt(x);
}

SUNDIALS_HOST_DEVICE inline sunrealtype coeff_real(sunrealtype c) { return c; }
SUNDIALS_HOST_DEVICE inline sunrealtype coeff_imag(sunrealtype) { return 0; }
SUNDIALS_HOST_DEVICE inline sunrealtype coeff_real(SUNComplexCoefficient c)
{
  return c.re;
}
SUNDIALS_HOST_DEVICE inline sunrealtype coeff_imag(SUNComplexCoefficient c)
{
  return c.im;
}
inline sunrealtype coeff_real(suncomplextype c) { return c.real(); }
inline sunrealtype coeff_imag(suncomplextype c) { return c.imag(); }
#if defined(__CUDACC__)
template<class T>
SUNDIALS_HOST_DEVICE inline sunrealtype coeff_real(cuda::std::complex<T> c)
{
  return static_cast<sunrealtype>(c.real());
}
template<class T>
SUNDIALS_HOST_DEVICE inline sunrealtype coeff_imag(cuda::std::complex<T> c)
{
  return static_cast<sunrealtype>(c.imag());
}
#endif

// ---- Standard / Thrust-style reduction combiners ----

struct sum_op
{
  template<class T>
  SUNDIALS_HOST_DEVICE T operator()(T a, T b) const
  {
    return a + b;
  }
};

struct max_op
{
  template<class T>
  SUNDIALS_HOST_DEVICE T operator()(T a, T b) const
  {
    return a < b ? b : a;
  }
};

struct min_op
{
  template<class T>
  SUNDIALS_HOST_DEVICE T operator()(T a, T b) const
  {
    return b < a ? b : a;
  }
};

struct logical_and
{
  SUNDIALS_HOST_DEVICE sunbooleantype operator()(sunbooleantype a,
                                                 sunbooleantype b) const
  {
    return (a && b) ? SUNTRUE : SUNFALSE;
  }
};

struct Count
{
  int value;
};

struct EmptyExecContext
{};

enum class Reduction
{
  None,
  Real,
  Complex
};

enum class ZeroCountPolicy
{
  NvecNoop,
  NvecReject,
  NvecNoopNsumNoop,
  NvecNoopNsumReject
};

using ComputeFormats = sp::format_list<
  SUN_PRECISION_WORKING
#if !(defined(SUNDIALS_SINGLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_REAL))
  , SUN_PRECISION_SINGLE
#endif
#if !(defined(SUNDIALS_DOUBLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_REAL))
  , SUN_PRECISION_DOUBLE
#endif
#if !(defined(SUNDIALS_SINGLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_COMPLEX))
  , SUN_PRECISION_COMPLEX_SINGLE
#endif
#if !(defined(SUNDIALS_DOUBLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_COMPLEX))
  , SUN_PRECISION_COMPLEX_DOUBLE
#endif
#if defined(SUNDIALS_EXTENDED_PRECISION)
#if !defined(SUNDIALS_SCALAR_TYPE_REAL)
  , SUN_PRECISION_EXTENDED
#endif
#if !defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  , SUN_PRECISION_COMPLEX_EXTENDED
#endif
#endif
  >;

SUNDIALS_HOST_DEVICE inline bool IsComplexPrecision(SUNPrecision id)
{
  return id >= SUN_PRECISION_COMPLEX_HALF &&
         id <= SUN_PRECISION_COMPLEX_EXTENDED;
}

// ---- Call-site source location capture (C++17) ----

#if defined(__has_builtin)
#if __has_builtin(__builtin_FUNCTION) && __has_builtin(__builtin_FILE) && \
  __has_builtin(__builtin_LINE)
#define SUN_BLAS_HAS_SOURCE_BUILTINS 1
#endif
#elif defined(__GNUC__) || (defined(_MSC_VER) && _MSC_VER >= 1927)
#define SUN_BLAS_HAS_SOURCE_BUILTINS 1
#endif

struct SourceLocation
{
  const char* func = "SUNDIALS";
  const char* file = __FILE__;
  int line         = 0;
};

template<class T>
struct WithLoc
{
  T value;
  SourceLocation loc;

#if defined(SUN_BLAS_HAS_SOURCE_BUILTINS)
  WithLoc(T v, const char* fn = __builtin_FUNCTION(),
          const char* f = __builtin_FILE(), int l = __builtin_LINE())
    : value(v), loc{fn, f, l}
  {}
#else
  WithLoc(T v) : value(v), loc{} {}
#endif
};

inline SUNErrCode RejectCtx(SUNContext ctx, SourceLocation loc,
                            const char* message,
                            SUNErrCode code = SUN_ERR_ARG_INCOMPATIBLE)
{
  SUNHandleErrWithMsg(loc.line, loc.func, loc.file, message, code, ctx);
  return code;
}

inline SUNErrCode RejectCtx(SUNContext ctx, const char* operation,
                            const char* message,
                            SUNErrCode code = SUN_ERR_ARG_INCOMPATIBLE)
{
  SUNHandleErrWithMsg(__LINE__, operation, __FILE__, message, code, ctx);
  return code;
}

namespace detail {

template<class T>
inline constexpr bool is_complex_coeff_v =
  std::is_same_v<std::remove_cv_t<T>, suncomplextype> ||
  std::is_same_v<std::remove_cv_t<T>, SUNComplexCoefficient>;

// Convert a scalar coefficient argument into the appropriate lambda argument
// type:
// - Real floating-point scalars become Part (works with both Part and
//   std::complex<Part> arithmetic and real comparisons like std::abs(x) >= c).
// - Complex scalars become T (std::complex<Part> when T is complex, or real T
//   when T is real and imaginary part was verified zero).
template<class T, class C>
SUNDIALS_HOST_DEVICE inline auto ConvertScalar(C c)
{
  using Part = decltype(blas::real(T{}));
  if constexpr (is_complex_coeff_v<C>)
  {
    if constexpr (sp::detail::is_complex<T>::value)
    {
      return T{static_cast<Part>(coeff_real(c)),
               static_cast<Part>(coeff_imag(c))};
    }
    else { return static_cast<T>(coeff_real(c)); }
  }
  else { return static_cast<Part>(c); }
}

template<class Handle, class T, class Arg>
inline auto SampleArg(Arg arg)
{
  if constexpr (std::is_same_v<Arg, Handle>) { return T{}; }
  else { return ConvertScalar<T>(arg); }
}

// Optional Policy::ExecContext(Handle) hook (defaults to EmptyExecContext).
template<class Policy, class = void>
struct HasExecContext : std::false_type
{};

template<class Policy>
struct HasExecContext<
  Policy, std::void_t<decltype(Policy::ExecContext(
            std::declval<typename Policy::Handle>()))>> : std::true_type
{};

template<class Policy>
inline auto GetExecContext(typename Policy::Handle h)
{
  if constexpr (HasExecContext<Policy>::value)
  {
    return Policy::ExecContext(h);
  }
  else
  {
    (void)h;
    return EmptyExecContext{};
  }
}

} // namespace detail
} // namespace sundials::precision::blas

#endif // SUNDIALS_BLAS_TYPES_HPP
