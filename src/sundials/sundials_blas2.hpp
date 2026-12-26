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
 * Device-agnostic BLAS-2 (matrix-vector) runtime mixed-precision engine.
 *
 * Handles operand validation, dimension checks, precision/domain checks,
 * and delegates execution to a pluggable Exec policy (exec::Serial by
 * default; future OpenMP, CUDA, HIP, SYCL, etc.).
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_BLAS2_HPP
#define SUNDIALS_BLAS2_HPP

#include <limits>
#include <utility>

#include <sundials/sundials_nvector.h>

#include "sundials_blas1.hpp"

namespace sundials::precision::blas2 {

namespace sp   = sundials::precision;
namespace blas = sundials::precision::blas;
namespace exec = sundials::precision::exec;

template<class Policy, class Exec = exec::Serial>
struct Engine
{
  using Handle = typename Policy::Handle;

  // Column-major 2D matrix-vector product:
  //   Transpose == false: y[i] = mac_fn(...mac_fn(0, A[i, 0], x[0])..., A[i, N-1], x[N-1])
  //   Transpose == true : y[j] = mac_fn(...mac_fn(0, A[0, j], x[0])..., A[M-1, j], x[M-1])
  template<bool Transpose, class MacFn>
  static SUNErrCode col_major_matvec_impl(blas::SourceLocation loc, Handle A,
                                          N_Vector x, N_Vector y,
                                          MacFn&& mac_fn)
  {
    auto reject = [&](const char* msg,
                      SUNErrCode code = SUN_ERR_ARG_INCOMPATIBLE)
    { return blas::RejectCtx(Policy::Context(A), loc, msg, code); };

    if (!A || !x || !y || !A->ops || !x->ops || !y->ops)
    {
      return reject("Null matrix or vector operand", SUN_ERR_ARG_CORRUPT);
    }
    if (!Policy::IsMine(A))
    {
      return reject("Incompatible matrix handle", SUN_ERR_ARG_WRONGTYPE);
    }
    if (!Exec::HasVectorData(x) || !Exec::HasVectorData(y))
    {
      return SUN_ERR_ARG_DIMSMISMATCH;
    }

    const sunindextype M = Policy::Rows(A);
    const sunindextype N = Policy::Cols(A);
    if (M < 0 || N < 0)
    {
      return reject("Matrix dimensions must be non-negative",
                    SUN_ERR_ARG_DIMSMISMATCH);
    }
    if (!x->ops->nvgetlength || !y->ops->nvgetlength)
    {
      return reject("Vector missing nvgetlength operation",
                    SUN_ERR_ARG_DIMSMISMATCH);
    }
    const sunindextype expected_x = Transpose ? M : N;
    const sunindextype expected_y = Transpose ? N : M;
    const sunindextype len_x      = x->ops->nvgetlength(x);
    const sunindextype len_y      = y->ops->nvgetlength(y);
    if (len_x < 0 || len_y < 0 || len_x != expected_x || len_y != expected_y)
    {
      return SUN_ERR_ARG_DIMSMISMATCH;
    }
    if (M > 0 && N > std::numeric_limits<sunindextype>::max() / M)
    {
      return reject("Matrix element count overflows index type",
                    SUN_ERR_ARG_OUTOFRANGE);
    }
    const sunindextype mat_elems = M * N;

    auto vec_precision = [](N_Vector v) -> SUNPrecision
    {
      if (!v->sunctx) { return SUN_PRECISION_NONE; }
      return v->ops->nvgetprecision ? v->ops->nvgetprecision(v)
                                    : SUN_PRECISION_WORKING;
    };

    const SUNPrecision prec_A = Policy::QueryPrecision(A);
    const SUNPrecision prec_x = vec_precision(x);
    const SUNPrecision prec_y = vec_precision(y);
    SUNContext sunctx         = Policy::Context(A);

    size_t bytes_A = 0;
    size_t bytes_x = 0;
    size_t bytes_y = 0;
    if constexpr (!Policy::MultiFormat)
    {
      if (prec_A != SUN_PRECISION_WORKING || prec_x != SUN_PRECISION_WORKING ||
          prec_y != SUN_PRECISION_WORKING)
      {
        char w_buf[32], a_buf[32], x_buf[32], y_buf[32], msg[256];
        std::snprintf(
          msg, sizeof(msg),
          "Matvec requires %s (working) storage (got A=%s, x=%s, y=%s; "
          "configure with -DSUNDIALS_PRECISIONS=... for mixed-precision "
          "storage)",
          blas::PrecisionName(sunctx, SUN_PRECISION_WORKING, w_buf,
                              sizeof(w_buf)),
          blas::PrecisionName(sunctx, prec_A, a_buf, sizeof(a_buf)),
          blas::PrecisionName(sunctx, prec_x, x_buf, sizeof(x_buf)),
          blas::PrecisionName(sunctx, prec_y, y_buf, sizeof(y_buf)));
        return reject(msg);
      }
      bytes_A = sp::format_traits<SUN_PRECISION_WORKING>::bytes;
      bytes_x = bytes_A;
      bytes_y = bytes_A;
    }
    else
    {
      const auto known_A = sp::dispatch<typename Policy::Formats>(
        prec_A,
        [&](auto tag)
        {
          bytes_A = sp::format_traits<decltype(tag)::value>::bytes;
          return SUN_SUCCESS;
        });
      const auto known_x = sp::dispatch<blas::AllBuiltinStorageFormats>(
        prec_x,
        [&](auto tag)
        {
          bytes_x = sp::format_traits<decltype(tag)::value>::bytes;
          return SUN_SUCCESS;
        });
      const auto known_y = sp::dispatch<blas::AllBuiltinStorageFormats>(
        prec_y,
        [&](auto tag)
        {
          bytes_y = sp::format_traits<decltype(tag)::value>::bytes;
          return SUN_SUCCESS;
        });
      if (known_A != SUN_SUCCESS || known_x != SUN_SUCCESS ||
          known_y != SUN_SUCCESS)
      {
        char a_buf[32], x_buf[32], y_buf[32], msg[224];
        std::snprintf(msg, sizeof(msg),
                      "Unsupported storage precision for Matvec "
                      "(A=%s, x=%s, y=%s)",
                      blas::PrecisionName(sunctx, prec_A, a_buf, sizeof(a_buf)),
                      blas::PrecisionName(sunctx, prec_x, x_buf, sizeof(x_buf)),
                      blas::PrecisionName(sunctx, prec_y, y_buf, sizeof(y_buf)));
        return reject(msg);
      }
      if (!blas::IsComplexPrecision(sunctx, prec_y) &&
          (blas::IsComplexPrecision(sunctx, prec_A) ||
           blas::IsComplexPrecision(sunctx, prec_x)))
      {
        char a_buf[32], x_buf[32], y_buf[32], msg[224];
        std::snprintf(msg, sizeof(msg),
                      "Complex Matvec (A=%s, x=%s) requires a complex "
                      "destination vector (got y=%s)",
                      blas::PrecisionName(sunctx, prec_A, a_buf, sizeof(a_buf)),
                      blas::PrecisionName(sunctx, prec_x, x_buf, sizeof(x_buf)),
                      blas::PrecisionName(sunctx, prec_y, y_buf, sizeof(y_buf)));
        return reject(msg);
      }
    }

    size_t a_bytes = 0;
    size_t x_bytes = 0;
    size_t y_bytes = 0;
    if (!blas::detail::CheckedByteSize(mat_elems, bytes_A, a_bytes) ||
        !blas::detail::CheckedByteSize(expected_x, bytes_x, x_bytes) ||
        !blas::detail::CheckedByteSize(expected_y, bytes_y, y_bytes))
    {
      return reject("Matvec buffer byte size overflows size_t",
                    SUN_ERR_ARG_OUTOFRANGE);
    }

    if (expected_y == 0) { return SUN_SUCCESS; }
    if (expected_x == 0)
    {
      if (y->ops->nvconst)
      {
        N_VConst(SUN_RCONST(0.0), y);
        return SUN_SUCCESS;
      }
      void* yd = Exec::VectorData(y);
      if (!yd) { return SUN_ERR_MEM_FAIL; }
      const auto ctx = blas::detail::GetExecContext<Policy>(A);
      return Exec::template ColMajorMatvec<Policy, Transpose>(
        ctx, M, N, nullptr, prec_A, nullptr, prec_x, yd, prec_y,
        std::forward<MacFn>(mac_fn));
    }

    const void* ad = Policy::Data(A);
    const void* xd = Exec::VectorData(x);
    void* yd       = Exec::VectorData(y);
    if (!ad || !xd || !yd) { return SUN_ERR_MEM_FAIL; }
    if (blas::detail::RangesOverlap(xd, x_bytes, yd, y_bytes) ||
        blas::detail::RangesOverlap(ad, a_bytes, yd, y_bytes))
    {
      return reject("Matvec destination vector overlaps input operand",
                    SUN_ERR_ARG_INCOMPATIBLE);
    }

    const auto ctx = blas::detail::GetExecContext<Policy>(A);

    return Exec::template ColMajorMatvec<Policy, Transpose>(
      ctx, M, N, ad, prec_A, xd, prec_x, yd, prec_y,
      std::forward<MacFn>(mac_fn));
  }

  template<class MacFn>
  static SUNErrCode col_major_matvec(blas::WithLoc<Handle> A, N_Vector x,
                                     N_Vector y, MacFn&& mac_fn)
  {
    return col_major_matvec_impl<false>(A.loc, A.value, x, y,
                                        std::forward<MacFn>(mac_fn));
  }

  template<class MacFn>
  static SUNErrCode col_major_matvec_t(blas::WithLoc<Handle> A, N_Vector x,
                                       N_Vector y, MacFn&& mac_fn)
  {
    return col_major_matvec_impl<true>(A.loc, A.value, x, y,
                                       std::forward<MacFn>(mac_fn));
  }
};

} // namespace sundials::precision::blas2

#endif // SUNDIALS_BLAS2_HPP
