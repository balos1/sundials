/* -----------------------------------------------------------------
 * Programmer(s): Daniel Reynolds @ UMBC
 *                David Gardner @ LLNL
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
 * Dense SUNMatrix arithmetic kernels expressed as STL/Thrust-style
 * lambdas over sundials_blas1.hpp and sundials_blas2.hpp.
 * -----------------------------------------------------------------*/

#include <algorithm>

#include <sundials/sundials_config.h>

#include "sunmatrix_dense_impl.h"

#include "sunmatrix_dense_formats.hpp"

namespace dense = sundials::dense;
namespace host  = sundials::precision::blas1;
using Ops       = dense::Ops;
using Blas2     = dense::Blas2;

namespace {

template<class C>
SUNErrCode scaleAddIImpl(C c, SUNMatrix A)
{
  const auto err =
    Ops::transform(A, SUNDIALS_LAMBDA(auto c, auto a) { return c * a; }, c, A);
  if (err != SUN_SUCCESS) { return err; }
  const sunindextype M = SM_CONTENT_D(A)->M;
  return Ops::transform_strided(
    A, 0, std::min(M, SM_CONTENT_D(A)->N), M + 1,
    SUNDIALS_LAMBDA(auto diag) { return diag + decltype(diag){1}; });
}

} // namespace

extern "C" {

SUNErrCode denseConvert(SUNMatrix A, SUNMatrix B) { return Ops::convert(A, B); }

SUNErrCode SUNMatZero_Dense(SUNMatrix A)
{
  return Ops::transform(A, SUNDIALS_LAMBDA() { return sunrealtype{0}; });
}

SUNErrCode SUNMatCopy_Dense(SUNMatrix A, SUNMatrix B)
{
  return Ops::transform(B, SUNDIALS_LAMBDA(auto a) { return a; }, A);
}

SUNErrCode denseScaleAdd(DenseScalarVal c, SUNMatrix A, SUNMatrix B)
{
  return Ops::transform(
    A, SUNDIALS_LAMBDA(auto c, auto a, auto b) { return c * a + b; }, c, A, B);
}

SUNErrCode denseScaleAddI(DenseScalarVal c, SUNMatrix A)
{
  return scaleAddIImpl(c, A);
}

#ifdef SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT
SUNErrCode denseScaleAddComplex(SUNComplexCoefficient c, SUNMatrix A,
                                SUNMatrix B)
{
  return Ops::transform(
    A, SUNDIALS_LAMBDA(auto c, auto a, auto b) { return c * a + b; }, c, A, B);
}

SUNErrCode denseScaleAddIComplex(SUNComplexCoefficient c, SUNMatrix A)
{
  return scaleAddIImpl(c, A);
}
#endif

SUNErrCode SUNMatMatvec_Dense(SUNMatrix A, N_Vector x, N_Vector y)
{
  return Blas2::col_major_matvec(
    A, x, y,
    SUNDIALS_LAMBDA(auto acc, auto a_ij, auto x_j)
    { return acc + a_ij * x_j; });
}

SUNErrCode SUNMatHermitianTransposeVec_Dense(SUNMatrix A, N_Vector x, N_Vector y)
{
  return Blas2::col_major_matvec_t(
    A, x, y,
    SUNDIALS_LAMBDA(auto acc, auto a_ij, auto x_i)
    { return acc + host::conj(a_ij) * x_i; });
}

} // extern "C"
