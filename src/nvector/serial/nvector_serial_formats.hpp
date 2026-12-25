/* -----------------------------------------------------------------
 * SUNDIALS Copyright Start
 * Copyright (c) 2025-2026, Lawrence Livermore National Security,
 * University of Maryland Baltimore County, and the SUNDIALS contributors.
 * See the top-level LICENSE and NOTICE files for details.
 * SPDX-License-Identifier: BSD-3-Clause
 * SUNDIALS Copyright End
 * -----------------------------------------------------------------
 * Thin Serial backend policy plugging into sundials_blas1.hpp.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_NVECTOR_SERIAL_FORMATS_HPP
#define SUNDIALS_NVECTOR_SERIAL_FORMATS_HPP

#include "sundials_blas1.hpp"

namespace sundials::serial {

namespace sp    = sundials::precision;
namespace blas1 = sundials::precision::blas1;

// Put SUN_PRECISION_WORKING first so working-precision dispatch matches on the
// very first check.
using Formats = sp::format_list<
  SUN_PRECISION_WORKING
#if defined(SUNDIALS_SERIAL_HAVE_PRECISION_SINGLE) && \
  !(defined(SUNDIALS_SINGLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_REAL))
  , SUN_PRECISION_SINGLE
#endif
#if defined(SUNDIALS_SERIAL_HAVE_PRECISION_DOUBLE) && \
  !(defined(SUNDIALS_DOUBLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_REAL))
  , SUN_PRECISION_DOUBLE
#endif
#if defined(SUNDIALS_SERIAL_HAVE_PRECISION_COMPLEX_SINGLE) && \
  !(defined(SUNDIALS_SINGLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_COMPLEX))
  , SUN_PRECISION_COMPLEX_SINGLE
#endif
#if defined(SUNDIALS_SERIAL_HAVE_PRECISION_COMPLEX_DOUBLE) && \
  !(defined(SUNDIALS_DOUBLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_COMPLEX))
  , SUN_PRECISION_COMPLEX_DOUBLE
#endif
  >;

inline constexpr bool MultiFormat =
  !std::is_same_v<Formats, sp::format_list<SUN_PRECISION_WORKING>>;

struct Policy
{
  using Handle                                 = N_Vector;
  using Formats                                = serial::Formats;
  static constexpr bool MultiFormat            = serial::MultiFormat;
  static constexpr bool ValidateInSingleFormat = false;
  static constexpr SUNErrCode ShapeMismatchErr = SUN_ERR_ARG_INCOMPATIBLE;

  static SUNContext Context(N_Vector v) { return v ? v->sunctx : nullptr; }

  static bool IsMine(N_Vector v)
  {
    return v && v->content && v->ops && v->ops->nvgetvectorid &&
           (v->ops->nvgetvectorid == serialGetVectorID ||
            v->ops->nvgetvectorid(v) == SUNDIALS_NVEC_SERIAL);
  }

  // Zero-indirect-call fast check used at the top of host::Engine.
  static bool IsMineFastWorking(N_Vector v)
  {
    return v && v->content && v->ops &&
           v->ops->nvgetvectorid == serialGetVectorID &&
           NV_CONTENT_S(v)->precision == SUN_PRECISION_WORKING;
  }

  static sunindextype Length(N_Vector v) { return NV_CONTENT_S(v)->length; }

  static bool ShapesMatch(N_Vector a, N_Vector b)
  {
    return Length(a) == Length(b);
  }

  static void* Data(N_Vector v) { return NV_CONTENT_S(v)->data; }

  static SUNPrecision Precision(N_Vector v)
  {
    return NV_CONTENT_S(v)->precision;
  }
};

using Ops = blas1::Engine<Policy>;

inline SUNPrecision Precision(N_Vector v) { return Policy::Precision(v); }

inline SUNErrCode Reject(N_Vector v, const char* operation, const char* message,
                         SUNErrCode code = SUN_ERR_ARG_INCOMPATIBLE)
{
  return blas1::RejectCtx(Policy::Context(v), operation, message, code);
}

SUNDIALS_NO_EXPORT SUNErrCode Convert(N_Vector source, N_Vector dest);

} // namespace sundials::serial

#endif
