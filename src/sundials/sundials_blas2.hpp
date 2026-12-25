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
  //   Transpose == false: y[i] = sum_j prod_fn(A[i, j], x[j])
  //   Transpose == true : y[j] = sum_i prod_fn(A[i, j], x[i])
  template<bool Transpose, class ProdFn>
  static SUNErrCode col_major_matvec_impl(blas::SourceLocation loc, Handle A,
                                          N_Vector x, N_Vector y,
                                          ProdFn&& prod_fn)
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

    const sunindextype M          = Policy::Rows(A);
    const sunindextype N          = Policy::Cols(A);
    const sunindextype expected_x = Transpose ? M : N;
    const sunindextype expected_y = Transpose ? N : M;
    if (N_VGetLength(x) != expected_x || N_VGetLength(y) != expected_y)
    {
      return SUN_ERR_ARG_DIMSMISMATCH;
    }

    const SUNPrecision prec_A = Policy::QueryPrecision(A);
    const SUNPrecision prec_x = N_VGetPrecision(x);
    const SUNPrecision prec_y = N_VGetPrecision(y);

    if constexpr (!Policy::MultiFormat)
    {
      if (prec_A != SUN_PRECISION_WORKING || prec_x != SUN_PRECISION_WORKING ||
          prec_y != SUN_PRECISION_WORKING)
      {
        return reject("Matvec requires working matrix and vector storage");
      }
    }

    const void* ad = Policy::Data(A);
    const void* xd = Exec::VectorData(x);
    void* yd       = Exec::VectorData(y);
    if (!ad || !xd || !yd || xd == yd) { return SUN_ERR_MEM_FAIL; }

    const auto ctx = blas::detail::GetExecContext<Policy>(A);

    // Fast path: all operands in working precision.
    if (prec_A == SUN_PRECISION_WORKING && prec_x == SUN_PRECISION_WORKING &&
        prec_y == SUN_PRECISION_WORKING)
    {
      return Exec::template ColMajorMatvec<Policy, Transpose>(
        ctx, M, N, ad, prec_A, xd, prec_x, yd, prec_y,
        std::forward<ProdFn>(prod_fn));
    }

    if constexpr (!Policy::MultiFormat)
    {
      return reject("Matvec requires working matrix and vector storage");
    }
    else
    {
      const auto known_A = sp::dispatch<typename Policy::Formats>(
        prec_A, [](auto) { return SUN_SUCCESS; });
      const auto known_x = sp::dispatch<blas::ComputeFormats>(
        prec_x, [](auto) { return SUN_SUCCESS; });
      const auto known_y = sp::dispatch<blas::ComputeFormats>(
        prec_y, [](auto) { return SUN_SUCCESS; });
      if (known_A != SUN_SUCCESS || known_x != SUN_SUCCESS ||
          known_y != SUN_SUCCESS)
      {
        return reject("Unsupported matrix or vector precision for Matvec");
      }
      if (!blas::IsComplexPrecision(prec_y) &&
          (blas::IsComplexPrecision(prec_A) ||
           blas::IsComplexPrecision(prec_x)))
      {
        return reject("Complex matvec requires a complex destination vector");
      }

      return Exec::template ColMajorMatvec<Policy, Transpose>(
        ctx, M, N, ad, prec_A, xd, prec_x, yd, prec_y,
        std::forward<ProdFn>(prod_fn));
    }
  }

  template<class ProdFn>
  static SUNErrCode col_major_matvec(blas::WithLoc<Handle> A, N_Vector x,
                                     N_Vector y, ProdFn&& prod_fn)
  {
    return col_major_matvec_impl<false>(A.loc, A.value, x, y,
                                        std::forward<ProdFn>(prod_fn));
  }

  template<class ProdFn>
  static SUNErrCode col_major_matvec_t(blas::WithLoc<Handle> A, N_Vector x,
                                       N_Vector y, ProdFn&& prod_fn)
  {
    return col_major_matvec_impl<true>(A.loc, A.value, x, y,
                                       std::forward<ProdFn>(prod_fn));
  }
};

} // namespace sundials::precision::blas2

#endif // SUNDIALS_BLAS2_HPP
