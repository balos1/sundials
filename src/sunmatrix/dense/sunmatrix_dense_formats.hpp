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
 * Thin Dense SUNMatrix backend policy plugging into sundials_blas1.hpp
 * and sundials_blas2.hpp.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_SUNMATRIX_DENSE_FORMATS_HPP
#define SUNDIALS_SUNMATRIX_DENSE_FORMATS_HPP

#include "sundials_blas2.hpp"

namespace sundials::dense {

namespace sp    = sundials::precision;
namespace blas1 = sundials::precision::blas1;
namespace blas2 = sundials::precision::blas2;

// Put SUN_PRECISION_WORKING first so working-precision dispatch matches first.
using Formats = sp::format_list<
  SUN_PRECISION_WORKING
#if defined(SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_SINGLE) && \
  !(defined(SUNDIALS_SINGLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_REAL))
  , SUN_PRECISION_SINGLE
#endif
#if defined(SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_DOUBLE) && \
  !(defined(SUNDIALS_DOUBLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_REAL))
  , SUN_PRECISION_DOUBLE
#endif
#if defined(SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_COMPLEX_SINGLE) && \
  !(defined(SUNDIALS_SINGLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_COMPLEX))
  , SUN_PRECISION_COMPLEX_SINGLE
#endif
#if defined(SUNDIALS_SUNMATRIX_DENSE_HAVE_PRECISION_COMPLEX_DOUBLE) && \
  !(defined(SUNDIALS_DOUBLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_COMPLEX))
  , SUN_PRECISION_COMPLEX_DOUBLE
#endif
  >;

inline constexpr bool MultiFormat =
  !std::is_same_v<Formats, sp::format_list<SUN_PRECISION_WORKING>>;

struct Policy
{
  using Handle                                 = SUNMatrix;
  using Formats                                = dense::Formats;
  static constexpr bool MultiFormat            = dense::MultiFormat;
  static constexpr bool ValidateInSingleFormat = true;
  static constexpr SUNErrCode ShapeMismatchErr = SUN_ERR_ARG_DIMSMISMATCH;

  static SUNContext Context(SUNMatrix A) { return A ? A->sunctx : nullptr; }

  static bool IsMine(SUNMatrix A)
  {
    return A && A->content && A->ops && A->ops->getid &&
           (A->ops->getid == SUNMatGetID_Dense ||
            A->ops->getid(A) == SUNMATRIX_DENSE);
  }

  // Zero-indirect-call fast check used at the top of host::Engine.
  static bool IsMineFastWorking(SUNMatrix A)
  {
    return A && A->content && A->ops && A->ops->getid == SUNMatGetID_Dense &&
           SM_CONTENT_D(A)->precision == SUN_PRECISION_WORKING;
  }

  static sunindextype Rows(SUNMatrix A) { return SM_ROWS_D(A); }

  static sunindextype Cols(SUNMatrix A) { return SM_COLUMNS_D(A); }

  static sunindextype Length(SUNMatrix A) { return SM_LDATA_D(A); }

  static bool ShapesMatch(SUNMatrix A, SUNMatrix B)
  {
    return SM_ROWS_D(A) == SM_ROWS_D(B) && SM_COLUMNS_D(A) == SM_COLUMNS_D(B);
  }

  static void* Data(SUNMatrix A)
  {
    auto* c = SM_CONTENT_D(A);
    return c->raw_data ? c->raw_data : static_cast<void*>(c->data);
  }

  static SUNPrecision Precision(SUNMatrix A)
  {
    return SM_CONTENT_D(A)->precision;
  }

  static SUNPrecision QueryPrecision(SUNMatrix A)
  {
    return SUNMatGetPrecision(A);
  }
};

using Ops   = blas1::Engine<Policy>;
using Blas2 = blas2::Engine<Policy>;

inline SUNPrecision Precision(SUNMatrix A) { return Policy::Precision(A); }

inline SUNErrCode Reject(SUNMatrix A, const char* operation,
                         const char* message,
                         SUNErrCode code = SUN_ERR_ARG_INCOMPATIBLE)
{
  return blas1::RejectCtx(Policy::Context(A), operation, message, code);
}

} // namespace sundials::dense

#endif
