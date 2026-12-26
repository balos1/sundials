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
 * Device-agnostic BLAS-1 (1D) runtime mixed-precision engine.
 *
 * Handles operand validation, format dispatch, compute-width promotion,
 * complex-to-real checks, and call-site error reporting. Actual element
 * loops and mixed-format storage access are delegated to a pluggable Exec
 * policy (exec::Serial by default; future OpenMP, CUDA, HIP, SYCL, etc.).
 *
 * Adding a new 1D vector or matrix operation only requires writing a lambda
 * in the backend -- never modifying this header.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_BLAS1_HPP
#define SUNDIALS_BLAS1_HPP

#include <cassert>
#include <limits>
#include <type_traits>
#include <utility>

#include "sundials_blas_exec_serial.hpp"
#include "sundials_blas_types.hpp"

namespace sundials::precision::blas1 {

namespace sp   = sundials::precision;
namespace blas = sundials::precision::blas;
namespace exec = sundials::precision::exec;

using blas::abs;
using blas::ComputeFormats;
using blas::conj;
using blas::Count;
using blas::imag;
using blas::IsComplexPrecision;
using blas::logical_and;
using blas::make_pair;
using blas::max_op;
using blas::min_op;
using blas::norm;
using blas::pair;
using blas::real;
using blas::Reduction;
using blas::RejectCtx;
using blas::SourceLocation;
using blas::sqrt;
using blas::sum_op;
using blas::WithLoc;
using blas::ZeroCountPolicy;

namespace detail {

// Validate every operand before entering an execution backend.
template<class Policy>
struct Operands
{
  using Handle = typename Policy::Handle;

  enum class FailureReason
  {
    None,
    NullHandle,
    NullArrayPointer,
    WrongBackend,
    InvalidLength,
    NullData,
    ShapeMismatch,
    InvalidCount,
    UnsupportedFormat
  };

  Handle first                 = nullptr;
  int columns                  = 0;
  int rows                     = 0;
  SUNPrecision uniform         = SUN_PRECISION_NONE;
  SUNPrecision compute         = SUN_PRECISION_NONE;
  SUNPrecision scalar_compute  = SUN_PRECISION_NONE;
  Reduction reduction          = Reduction::None;
  bool carries_scalar          = false;
  bool pointers_valid          = true;
  bool shapes_valid            = true;
  FailureReason failure_reason = FailureReason::None;
  SUNPrecision bad_precision   = SUN_PRECISION_NONE;

  bool Fail(FailureReason reason, SUNPrecision prec = SUN_PRECISION_NONE)
  {
    if (failure_reason == FailureReason::None)
    {
      failure_reason = reason;
      bad_precision  = prec;
    }
    return false;
  }

  bool Check(Handle h)
  {
    if (!h)
    {
      pointers_valid = false;
      return Fail(FailureReason::NullHandle);
    }
    if (!first) { first = h; }
    if (!Policy::IsMine(h)) { return Fail(FailureReason::WrongBackend); }
    const sunindextype len = Policy::Length(h);
    if (len < 0) { return Fail(FailureReason::InvalidLength); }
    if (len && !Policy::Data(h)) { return Fail(FailureReason::NullData); }
    if (!Policy::ShapesMatch(first, h))
    {
      shapes_valid = false;
      return Fail(FailureReason::ShapeMismatch);
    }
    const SUNPrecision prec = Policy::Precision(h);
    if (uniform != SUN_PRECISION_COMPOSITE && uniform == prec)
    {
      if (uniform == SUN_PRECISION_NONE)
      {
        return Fail(FailureReason::UnsupportedFormat, prec);
      }
      return true;
    }
    uniform        = uniform == SUN_PRECISION_NONE ? prec : SUN_PRECISION_COMPOSITE;
    const auto add = [&](auto id)
    {
      constexpr auto free = sp::compute_for<sp::op_kind::scalar_free, id.value>;
      constexpr auto scalar =
        sp::compute_for<sp::op_kind::scalar_carrying, id.value>;
      compute        = sp::join(compute, free);
      scalar_compute = sp::join(scalar_compute, scalar);
      return SUN_SUCCESS;
    };
    if (sp::dispatch<typename Policy::Formats>(prec, add) != SUN_SUCCESS)
    {
      return Fail(FailureReason::UnsupportedFormat, prec);
    }
    return true;
  }

  void AddValidated(Handle h)
  {
    const SUNPrecision prec = Policy::Precision(h);
    if (uniform != SUN_PRECISION_COMPOSITE && uniform == prec) { return; }
    uniform = uniform == SUN_PRECISION_NONE ? prec : SUN_PRECISION_COMPOSITE;
    const auto add = [&](auto id)
    {
      constexpr auto free = sp::compute_for<sp::op_kind::scalar_free, id.value>;
      constexpr auto scalar =
        sp::compute_for<sp::op_kind::scalar_carrying, id.value>;
      compute        = sp::join(compute, free);
      scalar_compute = sp::join(scalar_compute, scalar);
      return SUN_SUCCESS;
    };
    [[maybe_unused]] const auto err =
      sp::dispatch_known<typename Policy::Formats>(prec, add);
    assert(err == SUN_SUCCESS);
  }

  template<class T>
  void AddValidated(T)
  {
    carries_scalar = true;
  }

  bool Check(Count count)
  {
    if (!columns) { columns = count.value; }
    else { rows = count.value; }
    if (count.value <= 0) { return Fail(FailureReason::InvalidCount); }
    return true;
  }

  bool Check(Handle* handles)
  {
    if (!handles)
    {
      pointers_valid = false;
      return Fail(FailureReason::NullArrayPointer);
    }
    for (int i = 0; i < columns; ++i)
    {
      if (!Check(handles[i])) { return false; }
    }
    return true;
  }

  bool Check(Handle** handles)
  {
    if (!handles)
    {
      pointers_valid = false;
      return Fail(FailureReason::NullArrayPointer);
    }
    for (int i = 0; i < rows; ++i)
    {
      if (!Check(handles[i])) { return false; }
    }
    return true;
  }

  template<class T>
  bool Check(T arg)
  {
    static_assert(!std::is_integral_v<T>,
                  "Pass array counts as Count; other ints are not operands");
    carries_scalar = true;
    if constexpr (std::is_pointer_v<T>)
    {
      if (arg == nullptr)
      {
        pointers_valid = false;
        Fail(FailureReason::NullArrayPointer);
      }
    }
    return true;
  }

  template<class... Args>
  bool CheckAll(Args... args)
  {
    return (Check(args) && ...) && pointers_valid;
  }

  SUNErrCode FailureCode() const
  {
    if (!pointers_valid) { return SUN_ERR_ARG_CORRUPT; }
    if (!shapes_valid) { return Policy::ShapeMismatchErr; }
    return SUN_ERR_ARG_INCOMPATIBLE;
  }

  const char* FormatError(SUNContext ctx, char* buf, size_t buf_size) const
  {
    switch (failure_reason)
    {
    case FailureReason::NullHandle: return "Null operand handle";
    case FailureReason::NullArrayPointer:
      return "Null operand or coefficient array pointer";
    case FailureReason::WrongBackend:
      return "Operand belongs to an incompatible backend";
    case FailureReason::InvalidLength: return "Operand has negative length";
    case FailureReason::NullData:
      return "Operand has NULL data pointer for non-empty storage";
    case FailureReason::ShapeMismatch:
      return "Operand lengths or dimensions do not match";
    case FailureReason::InvalidCount:
      return "Operand array count must be positive";
    case FailureReason::UnsupportedFormat:
    {
      char prec_buf[32];
      std::snprintf(buf, buf_size,
                    "Storage precision %s is not compiled in for this backend",
                    blas::PrecisionName(ctx, bad_precision, prec_buf,
                                        sizeof(prec_buf)));
      return buf;
    }
    default: return "Invalid operand, shape, or pointer";
    }
  }

  SUNPrecision Compute() const
  {
    switch (reduction)
    {
    case Reduction::Real: return sp::join(compute, blas::WorkingReal);
    case Reduction::Complex: return sp::join(compute, blas::WorkingComplex);
    default: return carries_scalar ? scalar_compute : compute;
    }
  }
};

// Zero-indirect-call fast check for working-precision ops.
template<class Policy>
struct WorkingFastCheck
{
  using Handle = typename Policy::Handle;

  Handle first        = nullptr;
  sunindextype length = -1;
  bool ok             = true;

  void Check(Handle h)
  {
    if (!Policy::IsMineFastWorking(h))
    {
      ok = false;
      return;
    }
    const sunindextype len = Policy::Length(h);
    if (len <= 0 || !Policy::Data(h))
    {
      ok = false;
      return;
    }
    if (!first)
    {
      first  = h;
      length = len;
    }
    else if (!Policy::ShapesMatch(first, h)) { ok = false; }
  }

  template<class T>
  void Check(T arg)
  {
    if constexpr (std::is_pointer_v<T>)
    {
      if (!arg) { ok = false; }
    }
  }
};

// Dispatch an already-validated Operands bundle to Exec::DirectStorage or
// Exec::MixedStorage.
template<class Policy, class Exec, class R, Reduction Red = Reduction::None,
         class F>
R RunStorage(const Operands<Policy>& operands, F&& body)
{
  std::conditional_t<std::is_void_v<R>, bool, R> result{};
  const auto invoke = [&](auto storage_tag)
  {
    if constexpr (std::is_void_v<R>) { body(storage_tag); }
    else { result = body(storage_tag); }
  };
  if (operands.uniform != SUN_PRECISION_COMPOSITE)
  {
    sp::dispatch_known<typename Policy::Formats>(
      operands.uniform,
      [&](auto id)
      {
        constexpr auto free =
          sp::compute_for<sp::op_kind::scalar_free, id.value>;
        constexpr auto scalar =
          sp::compute_for<sp::op_kind::scalar_carrying, id.value>;
        if constexpr (Red == Reduction::Real)
        {
          constexpr auto red = sp::join(free, blas::WorkingReal);
          invoke(typename Exec::template DirectStorage<
                 Policy, id.value, sp::compute_type<red>>{});
        }
        else if constexpr (Red == Reduction::Complex)
        {
          constexpr auto red = sp::join(free, blas::WorkingComplex);
          invoke(typename Exec::template DirectStorage<
                 Policy, id.value, sp::compute_type<red>>{});
        }
        else if constexpr (free != scalar)
        {
          if (operands.carries_scalar)
          {
            invoke(typename Exec::template DirectStorage<
                   Policy, id.value, sp::compute_type<scalar>>{});
          }
          else
          {
            invoke(typename Exec::template DirectStorage<
                   Policy, id.value, sp::compute_type<free>>{});
          }
        }
        else
        {
          invoke(typename Exec::template DirectStorage<
                 Policy, id.value, sp::compute_type<free>>{});
        }
        return SUN_SUCCESS;
      });
  }
  else
  {
    sp::dispatch_known<ComputeFormats>(
      operands.Compute(),
      [&](auto id)
      {
        if constexpr ((Red == Reduction::Real &&
                       sp::join(id.value, blas::WorkingReal) != id.value) ||
                      (Red == Reduction::Complex &&
                       sp::join(id.value, blas::WorkingComplex) != id.value))
        {
          return SUN_SUCCESS;
        }
        else
        {
          invoke(typename Exec::template MixedStorage<Policy, id.value>{});
          return SUN_SUCCESS;
        }
      });
  }
  if constexpr (!std::is_void_v<R>) { return result; }
}

template<class Policy, class Arg>
inline SUNErrCode CheckOneScalarCoeff(SourceLocation loc,
                                      typename Policy::Handle z, Arg arg)
{
  if constexpr (blas::detail::is_complex_coeff_v<Arg>)
  {
    if (!IsComplexPrecision(Policy::Precision(z)) && blas::coeff_imag(arg) != 0)
    {
      return RejectCtx(Policy::Context(z), loc,
                       "Nonzero imaginary coefficient cannot be applied to "
                       "real storage");
    }
  }
  else
  {
    (void)loc;
    (void)z;
    (void)arg;
  }
  return SUN_SUCCESS;
}

template<class Policy, class... Args>
inline SUNErrCode CheckScalarCoeffs(SourceLocation loc,
                                    typename Policy::Handle z, Args... args)
{
  SUNErrCode err = SUN_SUCCESS;
  ((err == SUN_SUCCESS ? (err = CheckOneScalarCoeff<Policy>(loc, z, args))
                       : err),
   ...);
  return err;
}

template<class Handle, class First, class... Rest>
inline Handle FirstHandle(First first, Rest... rest)
{
  if constexpr (std::is_same_v<First, Handle>) { return first; }
  else if constexpr (sizeof...(Rest) > 0)
  {
    return FirstHandle<Handle>(rest...);
  }
  else { return nullptr; }
}

} // namespace detail

// ---- Public STL/Thrust-style BLAS-1 Engine ----

template<class Policy, class Exec = exec::Serial>
struct Engine
{
  using Handle = typename Policy::Handle;
  using WorkingStorage =
    typename Exec::template DirectStorage<Policy, SUN_PRECISION_WORKING>;

  static bool is_complex(Handle h)
  {
    return IsComplexPrecision(Policy::Context(h), Policy::Precision(h));
  }

  static SUNErrCode reject(Handle h, SourceLocation loc, const char* msg,
                           SUNErrCode code = SUN_ERR_ARG_INCOMPATIBLE)
  {
    return RejectCtx(Policy::Context(h), loc, msg, code);
  }

  static SUNErrCode reject(WithLoc<Handle> h, const char* msg,
                           SUNErrCode code = SUN_ERR_ARG_INCOMPATIBLE)
  {
    return RejectCtx(Policy::Context(h.value), h.loc, msg, code);
  }

  SUNDIALS_BLAS_NOINLINE static SUNErrCode reject_operands(
    const detail::Operands<Policy>& operands, SourceLocation loc)
  {
    char msg[192];
    SUNContext ctx = operands.first ? Policy::Context(operands.first) : nullptr;
    return reject(operands.first, loc,
                  operands.FormatError(ctx, msg, sizeof(msg)),
                  operands.FailureCode());
  }

  SUNDIALS_BLAS_NOINLINE static SUNErrCode reject_complex_to_real(
    Handle z, SourceLocation loc)
  {
    char dst_buf[32], msg[192];
    SUNContext ctx = z ? Policy::Context(z) : nullptr;
    std::snprintf(msg, sizeof(msg),
                  "Complex inputs/result cannot be written to real (%s) "
                  "destination storage",
                  blas::PrecisionName(ctx, Policy::Precision(z), dst_buf,
                                      sizeof(dst_buf)));
    return reject(z, loc, msg);
  }

  // Check coefficient array compatibility against a destination handle z.
  template<class C>
  static SUNErrCode check_coeffs(WithLoc<Handle> z, const C* a, int n)
  {
    if (!a)
    {
      return reject(z.value, z.loc, "Null coefficient pointer",
                    SUN_ERR_ARG_CORRUPT);
    }
    if constexpr (blas::detail::is_complex_coeff_v<C>)
    {
      if (!is_complex(z.value))
      {
        for (int i = 0; i < n; ++i)
        {
          if (blas::coeff_imag(a[i]) != 0)
          {
            return reject(z.value, z.loc,
                          "Nonzero imaginary coefficient cannot be applied to "
                          "real storage");
          }
        }
      }
    }
    return SUN_SUCCESS;
  }

  // Check that real destination z does not receive complex inputs.
  template<class... H>
  static SUNErrCode check_writable(WithLoc<Handle> z, H... inputs)
  {
    if constexpr (Policy::MultiFormat)
    {
      if (!is_complex(z.value) && (is_complex(inputs) || ...))
      {
        return reject_complex_to_real(z.value, z.loc);
      }
    }
    else
    {
      (void)z;
      ((void)inputs, ...);
    }
    return SUN_SUCCESS;
  }

  // Validate counts and handle/scalar array operands upfront before writing.
  // Returns > 0 on valid zero-count noop, SUN_SUCCESS (0) to proceed, or < 0.
  template<ZeroCountPolicy ZeroPolicy, class... Args>
  static int preflight_array(WithLoc<int> nvec_loc, int nsum, Args... args)
  {
    const int nvec = nvec_loc.value;
    if (nvec < 0) { return SUN_ERR_ARG_OUTOFRANGE; }
    if constexpr (ZeroPolicy == ZeroCountPolicy::NvecReject)
    {
      if (!nvec) { return SUN_ERR_ARG_OUTOFRANGE; }
    }
    else if constexpr (ZeroPolicy == ZeroCountPolicy::NvecNoopNsumNoop ||
                       ZeroPolicy == ZeroCountPolicy::NvecNoopNsumReject)
    {
      if (nsum < 0) { return SUN_ERR_ARG_OUTOFRANGE; }
      if (!nvec) { return 1; }
      if (!nsum)
      {
        return ZeroPolicy == ZeroCountPolicy::NvecNoopNsumNoop
                 ? 1
                 : SUN_ERR_ARG_OUTOFRANGE;
      }
    }
    else
    {
      if (!nvec) { return 1; }
    }

    detail::Operands<Policy> operands;
    if (!operands.CheckAll(args...))
    {
      return reject_operands(operands, nvec_loc.loc);
    }
    return SUN_SUCCESS;
  }

  // Shared write-path dispatcher for transform / transform_if / transform_and_reduce.
  template<class R, class Body, class... Args>
  SUNDIALS_BLAS_NOINLINE static R dispatch_write_slow(SourceLocation loc,
                                                      Handle z, R err_ret,
                                                      Body&& body, Args... args)
  {
    const auto fail = [&](SUNErrCode code) -> R
    {
      if constexpr (std::is_same_v<R, SUNErrCode>) { return code; }
      else { return err_ret; }
    };
    detail::Operands<Policy> operands;
    if (!operands.CheckAll(z, args...))
    {
      return fail(reject_operands(operands, loc));
    }
    const auto err = detail::CheckScalarCoeffs<Policy>(loc, z, args...);
    if (err != SUN_SUCCESS) { return fail(err); }
    return detail::RunStorage<Policy, Exec, R>(operands, body);
  }

  template<class R, class Body, class... Args>
  static R dispatch_write(SourceLocation loc, Handle z, R err_ret, Body&& body,
                          Args... args)
  {
    const auto fail = [&](SUNErrCode code) -> R
    {
      if constexpr (std::is_same_v<R, SUNErrCode>) { return code; }
      else { return err_ret; }
    };

    if constexpr (!Policy::MultiFormat)
    {
      if constexpr (Policy::ValidateInSingleFormat)
      {
        if (!z || !Policy::IsMine(z))
        {
          const auto code = z ? SUN_ERR_ARG_WRONGTYPE : SUN_ERR_ARG_CORRUPT;
          reject(z, loc, "Invalid operand", code);
          return fail(code);
        }
        SUNErrCode verr = SUN_SUCCESS;
        auto check_arg  = [&](auto arg)
        {
          if constexpr (std::is_same_v<decltype(arg), Handle>)
          {
            if (verr != SUN_SUCCESS) { return; }
            if (!arg) { verr = SUN_ERR_ARG_CORRUPT; }
            else if (!Policy::IsMine(arg)) { verr = SUN_ERR_ARG_WRONGTYPE; }
            else if (!Policy::ShapesMatch(z, arg))
            {
              verr = Policy::ShapeMismatchErr;
            }
          }
        };
        (check_arg(args), ...);
        if (verr != SUN_SUCCESS)
        {
          reject(z, loc, "Invalid operand or shape mismatch", verr);
          return fail(verr);
        }
      }
      const auto err = detail::CheckScalarCoeffs<Policy>(loc, z, args...);
      if (err != SUN_SUCCESS) { return fail(err); }
      return body(WorkingStorage{});
    }
    else
    {
      detail::WorkingFastCheck<Policy> fast;
      fast.Check(z);
      (fast.Check(args), ...);
      if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
      {
        const auto err = detail::CheckScalarCoeffs<Policy>(loc, z, args...);
        if (SUNDIALS_BLAS_LIKELY(err == SUN_SUCCESS))
        {
          return body(WorkingStorage{});
        }
        return fail(err);
      }
      return dispatch_write_slow(loc, z, err_ret, std::forward<Body>(body),
                                 args...);
    }
  }

  // Shared read-only real-reduction dispatcher.
  template<class Body, class... Args>
  SUNDIALS_BLAS_NOINLINE static sunrealtype dispatch_real_reduce_slow(
    SourceLocation loc, Body&& body, Args... args)
  {
    detail::Operands<Policy> operands;
    operands.reduction = Reduction::Real;
    if (!operands.CheckAll(args...))
    {
      reject_operands(operands, loc);
      return std::numeric_limits<sunrealtype>::quiet_NaN();
    }
    const sunindextype N = Policy::Length(operands.first);
    return detail::RunStorage<Policy, Exec, sunrealtype, Reduction::Real>(
      operands, [&](auto storage) { return body(storage, N, operands.first); });
  }

  template<class Body, class... Args>
  static sunrealtype dispatch_real_reduce(SourceLocation loc, Body&& body,
                                          Args... args)
  {
    if constexpr (!Policy::MultiFormat)
    {
      Handle first = detail::FirstHandle<Handle>(args...);
      return body(WorkingStorage{}, Policy::Length(first), first);
    }
    else
    {
      detail::WorkingFastCheck<Policy> fast;
      (fast.Check(args), ...);
      if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
      {
        return body(WorkingStorage{}, fast.length, fast.first);
      }
      return dispatch_real_reduce_slow(loc, std::forward<Body>(body), args...);
    }
  }

  // ---- 1. transform: z[i] = fn(args_i...) ----
  // When RealOutput == false (default), complex compute formats require a
  // complex destination z. When RealOutput == true (transform_real, e.g., Abs,
  // Compare), complex inputs may write real results into a real destination z.
  // Checking Storage::complex avoids evaluating decltype(fn(...)) on the host,
  // which is required for nvcc generic __device__ lambdas.
  template<bool RealOutput, class Fn, class... Args>
  static SUNErrCode transform_impl(WithLoc<Handle> z, Fn&& fn, Args... args)
  {
    return dispatch_write<SUNErrCode>(
      z.loc, z.value, SUN_ERR_ARG_INCOMPATIBLE,
      [&](auto storage) -> SUNErrCode
      {
        using Storage = decltype(storage);
        if constexpr (!RealOutput && Storage::mixed && Storage::complex)
        {
          if (!is_complex(z.value))
          {
            return reject_complex_to_real(z.value, z.loc);
          }
        }
        const auto ctx = blas::detail::GetExecContext<Policy>(z.value);
        Exec::template Transform<Policy, Storage>(
          ctx, z.value, fn, std::index_sequence_for<Args...>{}, args...);
        return SUN_SUCCESS;
      },
      args...);
  }

  template<class Fn, class... Args>
  static SUNErrCode transform(WithLoc<Handle> z, Fn&& fn, Args... args)
  {
    return transform_impl<false>(z, std::forward<Fn>(fn), args...);
  }

  template<class Fn, class... Args>
  static SUNErrCode transform_real(WithLoc<Handle> z, Fn&& fn, Args... args)
  {
    return transform_impl<true>(z, std::forward<Fn>(fn), args...);
  }

  // ---- 1b. transform_strided: z[start + k*stride] = fn(z[...]) ----
  template<class Fn>
  static SUNErrCode transform_strided(WithLoc<Handle> z_loc, sunindextype start,
                                      sunindextype count, sunindextype stride,
                                      Fn&& fn)
  {
    Handle z = z_loc.value;
    if (!z || !Policy::IsMine(z))
    {
      const auto code = z ? SUN_ERR_ARG_WRONGTYPE : SUN_ERR_ARG_CORRUPT;
      return reject(z, z_loc.loc, "Invalid operand", code);
    }
    if (count < 0)
    {
      return reject(z, z_loc.loc,
                    "Strided transform count must be non-negative",
                    SUN_ERR_ARG_OUTOFRANGE);
    }
    const sunindextype len = Policy::Length(z);
    if (len < 0 || (len > 0 && !Policy::Data(z)))
    {
      return reject(z, z_loc.loc, "Invalid vector data or length",
                    SUN_ERR_ARG_CORRUPT);
    }
    if (count == 0) { return SUN_SUCCESS; }
    if (start < 0 || start >= len || stride < 0 ||
        (count > 1 && stride == 0) ||
        (count > 1 && stride > (len - 1 - start) / (count - 1)))
    {
      return reject(z, z_loc.loc, "Strided transform out of range",
                    SUN_ERR_ARG_OUTOFRANGE);
    }
    const auto ctx = blas::detail::GetExecContext<Policy>(z);
    const auto run = [&](auto id)
    {
      Exec::template TransformStrided<Policy, id.value>(ctx, z, start, count,
                                                        stride, fn);
      return SUN_SUCCESS;
    };
    if constexpr (!Policy::MultiFormat)
    {
      return run(std::integral_constant<SUNPrecision, SUN_PRECISION_WORKING>{});
    }
    else
    {
      const auto err =
        sp::dispatch<typename Policy::Formats>(Policy::Precision(z), run);
      if (err != SUN_SUCCESS)
      {
        char prec_buf[32], msg[192];
        std::snprintf(msg, sizeof(msg),
                      "Storage precision %s is not compiled in for this "
                      "backend",
                      blas::PrecisionName(Policy::Context(z),
                                          Policy::Precision(z), prec_buf,
                                          sizeof(prec_buf)));
        return reject(z, z_loc.loc, msg, err);
      }
      return SUN_SUCCESS;
    }
  }

  // ---- 2. transform_if: conditional write + all-true boolean ----
  template<class Fn, class... Args>
  static sunbooleantype transform_if(WithLoc<Handle> z, Fn&& fn, Args... args)
  {
    return dispatch_write<sunbooleantype>(
      z.loc, z.value, SUNFALSE,
      [&](auto storage) -> sunbooleantype
      {
        using Storage = decltype(storage);
        if constexpr (Storage::mixed && Storage::complex)
        {
          if (!is_complex(z.value))
          {
            reject_complex_to_real(z.value, z.loc);
            return SUNFALSE;
          }
        }
        const auto ctx = blas::detail::GetExecContext<Policy>(z.value);
        return Exec::template TransformIf<Policy, Storage>(
          ctx, z.value, fn, std::index_sequence_for<Args...>{}, args...);
      },
      args...);
  }

  // ---- 3. transform_and_reduce: write + boolean reduction ----
  template<bool RealOutput, class Combine, class Fn, class... Args>
  static sunbooleantype transform_and_reduce_impl(WithLoc<Handle> z,
                                                  sunbooleantype init,
                                                  Combine combine, Fn&& fn,
                                                  Args... args)
  {
    return dispatch_write<sunbooleantype>(
      z.loc, z.value, SUNFALSE,
      [&](auto storage) -> sunbooleantype
      {
        using Storage = decltype(storage);
        if constexpr (!RealOutput && Storage::mixed && Storage::complex)
        {
          if (!is_complex(z.value))
          {
            reject_complex_to_real(z.value, z.loc);
            return SUNFALSE;
          }
        }
        const auto ctx = blas::detail::GetExecContext<Policy>(z.value);
        return Exec::template TransformAndReduce<Policy, Storage>(
          ctx, z.value, init, combine, fn, std::index_sequence_for<Args...>{},
          args...);
      },
      args...);
  }

  template<class Combine, class Fn, class... Args>
  static sunbooleantype transform_and_reduce(WithLoc<Handle> z,
                                             sunbooleantype init,
                                             Combine combine, Fn&& fn,
                                             Args... args)
  {
    return transform_and_reduce_impl<false>(z, init, combine,
                                            std::forward<Fn>(fn), args...);
  }

  template<class Combine, class Fn, class... Args>
  static sunbooleantype transform_and_reduce_real(WithLoc<Handle> z,
                                                  sunbooleantype init,
                                                  Combine combine, Fn&& fn,
                                                  Args... args)
  {
    return transform_and_reduce_impl<true>(z, init, combine,
                                           std::forward<Fn>(fn), args...);
  }

  // ---- 4a. transform_reduce (real, with finalize) ----
  template<class Combine, class MapFn, class Finalize, class... Args>
  static sunrealtype transform_reduce_final(WithLoc<sunrealtype> init,
                                            Combine combine, MapFn&& map_fn,
                                            Finalize&& finalize, Args... args)
  {
    return dispatch_real_reduce(
      init.loc,
      [&](auto storage, sunindextype N, Handle first) -> sunrealtype
      {
        using Storage  = decltype(storage);
        using Part     = decltype(blas::real(typename Storage::Value{}));
        const auto ctx = blas::detail::GetExecContext<Policy>(first);
        const Part acc = Exec::template Reduce<Policy, Storage>(
          ctx, N, static_cast<Part>(init.value), combine, map_fn,
          std::index_sequence_for<Args...>{}, args...);
        return static_cast<sunrealtype>(finalize(acc, N));
      },
      args...);
  }

  // ---- 4b. transform_reduce (real, direct return) ----
  template<class Combine, class MapFn, class... Args>
  static sunrealtype transform_reduce(WithLoc<sunrealtype> init,
                                      Combine combine, MapFn&& map_fn,
                                      Args... args)
  {
    return transform_reduce_final(
      init, combine, std::forward<MapFn>(map_fn),
      [](auto acc, sunindextype) { return acc; }, args...);
  }

  // ---- 4c. transform_reduce_if (conditional real reduction) ----
  template<class Combine, class MapIfFn, class... Args>
  static sunrealtype transform_reduce_if(WithLoc<sunrealtype> empty_val,
                                         Combine combine, MapIfFn&& map_if_fn,
                                         Args... args)
  {
    return dispatch_real_reduce(
      empty_val.loc,
      [&](auto storage, sunindextype N, Handle first) -> sunrealtype
      {
        using Storage  = decltype(storage);
        const auto ctx = blas::detail::GetExecContext<Policy>(first);
        return Exec::template ReduceIf<Policy, Storage>(
          ctx, N, empty_val.value, combine, map_if_fn,
          std::index_sequence_for<Args...>{}, args...);
      },
      args...);
  }

  template<class OutScalar, class RunWith, class... Args>
  SUNDIALS_BLAS_NOINLINE static SUNErrCode transform_reduce_scalar_slow(
    SourceLocation loc, RunWith&& run_with, Args... args)
  {
    constexpr bool want_complex =
      std::is_same_v<std::remove_cv_t<OutScalar>, suncomplextype>;
    constexpr Reduction red =
      want_complex ? Reduction::Complex : Reduction::Real;
    detail::Operands<Policy> operands;
    operands.reduction = red;
    if (!operands.CheckAll(args...))
    {
      return reject_operands(operands, loc);
    }
    const sunindextype N = Policy::Length(operands.first);
    return detail::RunStorage<Policy, Exec, SUNErrCode, red>(
      operands,
      [&](auto storage) { return run_with(storage, N, operands.first); });
  }

  // ---- 4d. transform_reduce (scalar/complex sum into OutScalar* result) ----
  template<class OutScalar, bool AllowComplexToReal, class MapFn, class... Args>
  static SUNErrCode transform_reduce_scalar_impl(SourceLocation loc,
                                                 OutScalar* result,
                                                 MapFn&& map_fn, Args... args)
  {
    if (!SUNDIALS_BLAS_LIKELY(result != nullptr))
    {
      return reject(detail::FirstHandle<Handle>(args...), loc,
                    "Output result pointer is NULL", SUN_ERR_ARG_CORRUPT);
    }

    constexpr bool want_complex =
      std::is_same_v<std::remove_cv_t<OutScalar>, suncomplextype>;

    const auto run_with = [&](auto storage, sunindextype N,
                              Handle first) -> SUNErrCode
    {
      using Storage = decltype(storage);
      using T       = typename Storage::Value;
      if constexpr (!want_complex && !AllowComplexToReal && Storage::complex)
      {
        return reject(
          first, loc,
          "Complex dot product requires a complex scalar result ABI");
      }
      else
      {
        using Acc = std::conditional_t<
          !want_complex && AllowComplexToReal,
          decltype(blas::real(T{})), T>;
        const auto ctx         = blas::detail::GetExecContext<Policy>(first);
        SUNContext sunctx      = Policy::Context(first);
        const SUNErrCode saved = sunctx ? sunctx->last_err : SUN_SUCCESS;
        if (sunctx) { sunctx->last_err = SUN_SUCCESS; }
        const Acc sum = Exec::template Reduce<Policy, Storage>(
          ctx, N, Acc{}, sum_op{}, map_fn, std::index_sequence_for<Args...>{},
          args...);
        if (sunctx && sunctx->last_err != SUN_SUCCESS)
        {
          return sunctx->last_err;
        }
        if (sunctx) { sunctx->last_err = saved; }
        if constexpr (want_complex)
        {
          *result = suncomplextype(static_cast<sunrealtype>(blas::real(sum)),
                                   static_cast<sunrealtype>(blas::imag(sum)));
        }
        else { *result = static_cast<OutScalar>(blas::real(sum)); }
        return SUN_SUCCESS;
      }
    };

    if constexpr (!Policy::MultiFormat)
    {
      Handle first = detail::FirstHandle<Handle>(args...);
      return run_with(WorkingStorage{}, Policy::Length(first), first);
    }
    else
    {
      if constexpr (!want_complex || WorkingStorage::complex)
      {
        detail::WorkingFastCheck<Policy> fast;
        (fast.Check(args), ...);
        if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
        {
          return run_with(WorkingStorage{}, fast.length, fast.first);
        }
      }
      return transform_reduce_scalar_slow<OutScalar>(loc, run_with, args...);
    }
  }

  template<class MapFn, class... Args>
  static SUNErrCode transform_reduce(WithLoc<sunrealtype*> result,
                                     MapFn&& map_fn, Args... args)
  {
    return transform_reduce_scalar_impl<sunrealtype, false>(
      result.loc, result.value, std::forward<MapFn>(map_fn), args...);
  }

  template<class MapFn, class... Args>
  static SUNErrCode transform_reduce_real(WithLoc<sunrealtype*> result,
                                          MapFn&& map_fn, Args... args)
  {
    return transform_reduce_scalar_impl<sunrealtype, true>(
      result.loc, result.value, std::forward<MapFn>(map_fn), args...);
  }

  template<class MapFn, class... Args>
  static SUNErrCode transform_reduce(WithLoc<suncomplextype*> result,
                                     MapFn&& map_fn, Args... args)
  {
    return transform_reduce_scalar_impl<suncomplextype, false>(
      result.loc, result.value, std::forward<MapFn>(map_fn), args...);
  }

  // ---- 5. linear_combination: z = sum_{j=0}^{n-1} c[j] * X[j] ----
  template<class Coeff>
  SUNDIALS_BLAS_NOINLINE static SUNErrCode linear_combination_slow(
    WithLoc<int> n_loc, const Coeff* c, Handle* X, Handle z)
  {
    const int n   = n_loc.value;
    const int pre = preflight_array<ZeroCountPolicy::NvecReject>(
      n_loc, 0, Count{n}, c, X, z);
    if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

    for (int j = 0; j < n; ++j)
    {
      if constexpr (Policy::MultiFormat)
      {
        if (!is_complex(z) && is_complex(X[j]))
        {
          return reject_complex_to_real(z, n_loc.loc);
        }
      }
    }
    const auto cerr = check_coeffs(WithLoc<Handle>{z, n_loc.loc}, c, n);
    if (cerr != SUN_SUCCESS) { return cerr; }

    const auto ctx = blas::detail::GetExecContext<Policy>(z);
    detail::Operands<Policy> operands;
    operands.AddValidated(c);
    operands.AddValidated(z);
    for (int j = 0; j < n; ++j) { operands.AddValidated(X[j]); }
    detail::RunStorage<Policy, Exec, void>(
      operands,
      [&](auto storage)
      {
        Exec::template LinearCombination<Policy, decltype(storage)>(
          ctx, n, c, X, nullptr, 0, z);
      });
    return SUN_SUCCESS;
  }

  template<class Coeff>
  static SUNErrCode linear_combination(WithLoc<int> n_loc, const Coeff* c,
                                       Handle* X, Handle z)
  {
    const int n = n_loc.value;
    if (SUNDIALS_BLAS_LIKELY(n > 0 && c != nullptr && X != nullptr))
    {
      detail::WorkingFastCheck<Policy> fast;
      fast.Check(z);
      for (int j = 0; j < n && fast.ok; ++j) { fast.Check(X[j]); }
      if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
      {
        if constexpr (blas::detail::is_complex_coeff_v<Coeff> &&
                      !WorkingStorage::complex)
        {
          const auto cerr = check_coeffs(WithLoc<Handle>{z, n_loc.loc}, c, n);
          if (cerr != SUN_SUCCESS) { return cerr; }
        }
        const auto ctx = blas::detail::GetExecContext<Policy>(z);
        Exec::template LinearCombination<Policy, WorkingStorage>(ctx, n, c, X,
                                                                 nullptr, 0, z);
        return SUN_SUCCESS;
      }
    }
    return linear_combination_slow(n_loc, c, X, z);
  }

  template<class Coeff>
  SUNDIALS_BLAS_NOINLINE static SUNErrCode linear_combination_array_slow(
    WithLoc<int> nvec_loc, int nsum, const Coeff* c, Handle** X, Handle* Z)
  {
    const int nvec = nvec_loc.value;
    const int pre  = preflight_array<ZeroCountPolicy::NvecNoopNsumReject>(
      nvec_loc, nsum, Count{nvec}, Count{nsum}, c, X, Z);
    if (pre != SUN_SUCCESS) { return pre > 0 ? SUN_SUCCESS : pre; }

    for (int j = 0; j < nvec; ++j)
    {
      for (int k = 0; k < nsum; ++k)
      {
        if constexpr (Policy::MultiFormat)
        {
          if (!is_complex(Z[j]) && is_complex(X[k][j]))
          {
            return reject_complex_to_real(Z[j], nvec_loc.loc);
          }
        }
      }
      const auto cerr = check_coeffs(WithLoc<Handle>{Z[j], nvec_loc.loc}, c,
                                     nsum);
      if (cerr != SUN_SUCCESS) { return cerr; }
    }

    for (int j = 0; j < nvec; ++j)
    {
      const auto ctx = blas::detail::GetExecContext<Policy>(Z[j]);
      if constexpr (!Policy::MultiFormat)
      {
        Exec::template LinearCombination<Policy, WorkingStorage>(
          ctx, nsum, c, nullptr, X, j, Z[j]);
      }
      else
      {
        detail::Operands<Policy> operands;
        operands.AddValidated(c);
        operands.AddValidated(Z[j]);
        for (int k = 0; k < nsum; ++k) { operands.AddValidated(X[k][j]); }
        detail::RunStorage<Policy, Exec, void>(
          operands,
          [&](auto storage)
          {
            Exec::template LinearCombination<Policy, decltype(storage)>(
              ctx, nsum, c, nullptr, X, j, Z[j]);
          });
      }
    }
    return SUN_SUCCESS;
  }

  template<class Coeff>
  static SUNErrCode linear_combination_array(WithLoc<int> nvec_loc, int nsum,
                                             const Coeff* c, Handle** X,
                                             Handle* Z)
  {
    const int nvec = nvec_loc.value;
    if (SUNDIALS_BLAS_LIKELY(nvec > 0 && nsum > 0 && c != nullptr &&
                             X != nullptr && Z != nullptr))
    {
      detail::WorkingFastCheck<Policy> fast;
      for (int j = 0; j < nvec && fast.ok; ++j) { fast.Check(Z[j]); }
      for (int k = 0; k < nsum && fast.ok; ++k)
      {
        if (!X[k])
        {
          fast.ok = false;
          break;
        }
        for (int j = 0; j < nvec && fast.ok; ++j) { fast.Check(X[k][j]); }
      }
      if (SUNDIALS_BLAS_LIKELY(fast.ok && fast.length > 0))
      {
        if constexpr (blas::detail::is_complex_coeff_v<Coeff> &&
                      !WorkingStorage::complex)
        {
          const auto cerr =
            check_coeffs(WithLoc<Handle>{Z[0], nvec_loc.loc}, c, nsum);
          if (cerr != SUN_SUCCESS) { return cerr; }
        }
        for (int j = 0; j < nvec; ++j)
        {
          const auto ctx = blas::detail::GetExecContext<Policy>(Z[j]);
          Exec::template LinearCombination<Policy, WorkingStorage>(
            ctx, nsum, c, nullptr, X, j, Z[j]);
        }
        return SUN_SUCCESS;
      }
    }
    return linear_combination_array_slow(nvec_loc, nsum, c, X, Z);
  }

  // ---- 6. convert: format conversion ----
  static SUNErrCode convert(WithLoc<Handle> source_loc, Handle dest)
  {
    Handle source     = source_loc.value;
    Handle err_handle = dest && Policy::Context(dest) ? dest : source;
    if (!Policy::IsMine(source) || !Policy::IsMine(dest))
    {
      return reject(err_handle, source_loc.loc,
                    "Incompatible operand type for conversion");
    }
    if (!Policy::ShapesMatch(source, dest))
    {
      return reject(err_handle, source_loc.loc,
                    "Incompatible shapes for conversion",
                    Policy::ShapeMismatchErr);
    }
    const sunindextype len = Policy::Length(source);
    if (len < 0)
    {
      return reject(err_handle, source_loc.loc, "Invalid conversion length",
                    SUN_ERR_ARG_CORRUPT);
    }
    const void* src_data = Policy::Data(source);
    void* dst_data       = Policy::Data(dest);
    if (len > 0 && (!src_data || !dst_data))
    {
      return reject(err_handle, source_loc.loc, "Null conversion data pointer",
                    SUN_ERR_ARG_CORRUPT);
    }
    const auto ctx       = blas::detail::GetExecContext<Policy>(dest);
    const SUNErrCode err = Exec::template Convert<Policy>(
      ctx, len, src_data, Policy::Precision(source), dst_data,
      Policy::Precision(dest));
    if (err != SUN_SUCCESS)
    {
      return reject(
        err_handle, source_loc.loc,
        "Incompatible precision or overlapping storage for conversion", err);
    }
    return SUN_SUCCESS;
  }
};

} // namespace sundials::precision::blas1

#endif // SUNDIALS_BLAS1_HPP
