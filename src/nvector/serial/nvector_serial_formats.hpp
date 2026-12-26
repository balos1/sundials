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
#include "sundials_compiled_formats.hpp"

namespace sundials::serial {

namespace sp    = sundials::precision;
namespace blas1 = sundials::precision::blas1;

using Formats                 = sp::compiled::nvector_serial;
inline constexpr bool MultiFormat = sp::compiled::nvector_serial_multi_format;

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
