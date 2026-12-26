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
 * Serial NVECTOR arithmetic kernels: thin C ABI wrapper around the
 * shared device-agnostic N_Vector BLAS-1 ops in
 * sundials_nvector_blas1_ops.hpp.
 * -----------------------------------------------------------------*/

#include <nvector/nvector_serial_deprecated.h>
#include <sundials/sundials_config.h>

#include "nvector_serial_impl.h"

#include "nvector_serial_formats.hpp"
#include "sundials_nvector_blas1_ops.hpp"

namespace serial = sundials::serial;
using KernelOps =
  sundials::precision::nvector_ops::Ops<serial::Policy,
                                        sundials::precision::exec::Serial>;

#ifdef SUNDIALS_NVECTOR_SERIAL_MULTI_FORMAT
SUNErrCode serial::Convert(N_Vector source, N_Vector dest)
{
  return KernelOps::Convert(source, dest);
}
#endif

extern "C" {

/* -----------------------------------------------------------------
 * Standard Serial vector operations
 * -----------------------------------------------------------------*/

void serialLinearSum(SerialScalarVal a, N_Vector x, SerialScalarVal b,
                     N_Vector y, N_Vector z)
{
  KernelOps::LinearSum(a, x, b, y, z);
}

void serialConst(SerialScalarVal c, N_Vector z) { KernelOps::Const(c, z); }

void nvProd_Serial(N_Vector x, N_Vector y, N_Vector z)
{
  KernelOps::Prod(x, y, z);
}

void nvDiv_Serial(N_Vector x, N_Vector y, N_Vector z)
{
  KernelOps::Div(x, y, z);
}

void serialScale(SerialScalarVal c, N_Vector x, N_Vector z)
{
  KernelOps::Scale(c, x, z);
}

void nvAbs_Serial(N_Vector x, N_Vector z) { KernelOps::Abs(x, z); }

void nvInv_Serial(N_Vector x, N_Vector z) { KernelOps::Inv(x, z); }

void serialAddConst(N_Vector x, SerialScalarVal b, N_Vector z)
{
  KernelOps::AddConst(x, b, z);
}

SUNErrCode nvDotProdReal_Serial(N_Vector x, N_Vector y, sunrealtype* result)
{
  return KernelOps::DotProdReal(x, y, result);
}

SUNErrCode nvDotProd_Serial(N_Vector x, N_Vector y, sunscalartype* result)
{
  return KernelOps::DotProd(x, y, result);
}

sunrealtype nvMaxNorm_Serial(N_Vector x) { return KernelOps::MaxNorm(x); }

sunrealtype nvWSqrSumLocal_Serial(N_Vector x, N_Vector w)
{
  return KernelOps::WSqrSumLocal(x, w);
}

sunrealtype nvWSqrSumMaskLocal_Serial(N_Vector x, N_Vector w, N_Vector id)
{
  return KernelOps::WSqrSumMaskLocal(x, w, id);
}

sunrealtype nvWrmsNorm_Serial(N_Vector x, N_Vector w)
{
  return KernelOps::WrmsNorm(x, w);
}

sunrealtype nvWrmsNormMask_Serial(N_Vector x, N_Vector w, N_Vector id)
{
  return KernelOps::WrmsNormMask(x, w, id);
}

sunrealtype nvMin_Serial(N_Vector x) { return KernelOps::Min(x); }

sunrealtype nvWL2Norm_Serial(N_Vector x, N_Vector w)
{
  return KernelOps::WL2Norm(x, w);
}

sunrealtype nvL1Norm_Serial(N_Vector x) { return KernelOps::L1Norm(x); }

void nvCompare_Serial(sunrealtype c, N_Vector x, N_Vector z)
{
  KernelOps::Compare(c, x, z);
}

sunbooleantype nvInvTest_Serial(N_Vector x, N_Vector z)
{
  return KernelOps::InvTest(x, z);
}

sunbooleantype nvConstrMask_Serial(N_Vector c, N_Vector x, N_Vector m)
{
  return KernelOps::ConstrMask(c, x, m);
}

sunrealtype nvMinQuotient_Serial(N_Vector num, N_Vector denom)
{
  return KernelOps::MinQuotient(num, denom);
}

/* -----------------------------------------------------------------
 * Fused & vector-array Serial operations
 * -----------------------------------------------------------------*/

SUNErrCode nvLinearCombination_Serial(int nvec, sunscalartype* c, N_Vector* X,
                                      N_Vector z)
{
  return KernelOps::LinearCombination(nvec, c, X, z);
}

SUNErrCode nvScaleAddMulti_Serial(int nvec, sunscalartype* a, N_Vector x,
                                  N_Vector* Y, N_Vector* Z)
{
  return KernelOps::ScaleAddMulti(nvec, a, x, Y, Z);
}

SUNErrCode nvDotProdMulti_Serial(int nvec, N_Vector x, N_Vector* Y,
                                 sunscalartype* dotprods)
{
  return KernelOps::DotProdMulti(nvec, x, Y, dotprods);
}

SUNErrCode serialLinearSumVectorArray(int nvec, SerialScalarVal a, N_Vector* X,
                                      SerialScalarVal b, N_Vector* Y,
                                      N_Vector* Z)
{
  return KernelOps::LinearSumVectorArray(nvec, a, X, b, Y, Z);
}

SUNErrCode nvScaleVectorArray_Serial(int nvec, sunscalartype* c, N_Vector* X,
                                     N_Vector* Z)
{
  return KernelOps::ScaleVectorArray(nvec, c, X, Z);
}

SUNErrCode serialConstVectorArray(int nvec, SerialScalarVal c, N_Vector* Z)
{
  return KernelOps::ConstVectorArray(nvec, c, Z);
}

SUNErrCode nvWrmsNormVectorArray_Serial(int nvec, N_Vector* X, N_Vector* W,
                                        sunrealtype* nrm)
{
  return KernelOps::WrmsNormVectorArray(nvec, X, W, nrm);
}

SUNErrCode nvWrmsNormMaskVectorArray_Serial(int nvec, N_Vector* X, N_Vector* W,
                                            N_Vector id, sunrealtype* nrm)
{
  return KernelOps::WrmsNormMaskVectorArray(nvec, X, W, id, nrm);
}

SUNErrCode nvScaleAddMultiVectorArray_Serial(int nvec, int nsum,
                                             sunscalartype* a, N_Vector* X,
                                             N_Vector** Y, N_Vector** Z)
{
  return KernelOps::ScaleAddMultiVectorArray(nvec, nsum, a, X, Y, Z);
}

SUNErrCode nvLinearCombinationVectorArray_Serial(int nvec, int nsum,
                                                 sunscalartype* c, N_Vector** X,
                                                 N_Vector* Z)
{
  return KernelOps::LinearCombinationVectorArray(nvec, nsum, c, X, Z);
}

#ifdef SUNDIALS_NVECTOR_SERIAL_MULTI_FORMAT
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
  return KernelOps::LinearSum(a, x, b, y, z);
}

SUNErrCode nvConstComplex_Serial(SUNComplexCoefficient c, N_Vector z)
{
  return KernelOps::Const(c, z);
}

SUNErrCode nvScaleComplex_Serial(SUNComplexCoefficient c, N_Vector x,
                                 N_Vector z)
{
  return KernelOps::Scale(c, x, z);
}

SUNErrCode nvAddConstComplex_Serial(N_Vector x, SUNComplexCoefficient b,
                                    N_Vector z)
{
  return KernelOps::AddConst(x, b, z);
}

SUNErrCode nvDotProdComplex_Serial(N_Vector x, N_Vector y,
                                   suncomplextype* result)
{
  return KernelOps::DotProd(x, y, result);
}

SUNErrCode nvDotProdMultiComplex_Serial(int nvec, N_Vector x, N_Vector* Y,
                                        suncomplextype* result)
{
  return KernelOps::DotProdMulti(nvec, x, Y, result);
}

SUNErrCode nvLinearCombinationComplex_Serial(int nvec, suncomplextype* c,
                                             N_Vector* X, N_Vector z)
{
  return KernelOps::LinearCombination(nvec, c, X, z);
}

SUNErrCode nvScaleAddMultiComplex_Serial(int nvec, suncomplextype* a,
                                         N_Vector x, N_Vector* Y, N_Vector* Z)
{
  return KernelOps::ScaleAddMulti(nvec, a, x, Y, Z);
}

SUNErrCode nvLinearSumVectorArrayComplex_Serial(
  int nvec, SUNComplexCoefficient a, N_Vector* X, SUNComplexCoefficient b,
  N_Vector* Y, N_Vector* Z)
{
  return KernelOps::LinearSumVectorArray(nvec, a, X, b, Y, Z);
}

SUNErrCode nvScaleVectorArrayComplex_Serial(int nvec, suncomplextype* c,
                                            N_Vector* X, N_Vector* Z)
{
  return KernelOps::ScaleVectorArray(nvec, c, X, Z);
}

SUNErrCode nvConstVectorArrayComplex_Serial(int nvec, SUNComplexCoefficient c,
                                            N_Vector* Z)
{
  return KernelOps::ConstVectorArray(nvec, c, Z);
}

SUNErrCode nvScaleAddMultiVectorArrayComplex_Serial(
  int nvec, int nsum, suncomplextype* a, N_Vector* X, N_Vector** Y,
  N_Vector** Z)
{
  return KernelOps::ScaleAddMultiVectorArray(nvec, nsum, a, X, Y, Z);
}

SUNErrCode nvLinearCombinationVectorArrayComplex_Serial(
  int nvec, int nsum, suncomplextype* c, N_Vector** X, N_Vector* Z)
{
  return KernelOps::LinearCombinationVectorArray(nvec, nsum, c, X, Z);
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

SUNErrCode N_VDotProdReal_Serial(N_Vector x, N_Vector y, sunrealtype* result)
{
  return nvDotProdReal_Serial(x, y, result);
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
