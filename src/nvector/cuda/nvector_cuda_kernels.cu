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
 * CUDA NVECTOR arithmetic kernels: thin C ABI wrapper around the
 * shared device-agnostic N_Vector BLAS-1 ops in
 * sundials_nvector_blas1_ops.hpp executed via exec::Cuda (used for
 * both working-only and multi-precision builds).
 * -----------------------------------------------------------------*/

#include <sundials/sundials_config.h>

#include "nvector_cuda_formats.cuh"

using KernelOps = sundials::nvec_cuda::KernelOps;

extern "C" {

/* Standard CUDA vector operations */

void nvLinearSum_Cuda(sunscalartype a, N_Vector x, sunscalartype b, N_Vector y,
                      N_Vector z)
{
  KernelOps::LinearSum(a, x, b, y, z);
}

void nvConst_Cuda(sunscalartype c, N_Vector z) { KernelOps::Const(c, z); }

void nvProd_Cuda(N_Vector x, N_Vector y, N_Vector z)
{
  KernelOps::Prod(x, y, z);
}

void nvDiv_Cuda(N_Vector x, N_Vector y, N_Vector z)
{
  KernelOps::Div(x, y, z);
}

void nvScale_Cuda(sunscalartype c, N_Vector x, N_Vector z)
{
  KernelOps::Scale(c, x, z);
}

void nvAbs_Cuda(N_Vector x, N_Vector z) { KernelOps::Abs(x, z); }

void nvInv_Cuda(N_Vector x, N_Vector z) { KernelOps::Inv(x, z); }

void nvAddConst_Cuda(N_Vector x, sunscalartype b, N_Vector z)
{
  KernelOps::AddConst(x, b, z);
}

SUNErrCode nvDotProdReal_Cuda(N_Vector x, N_Vector y, sunrealtype* result)
{
  return KernelOps::DotProdReal(x, y, result);
}

SUNErrCode nvDotProd_Cuda(N_Vector x, N_Vector y, sunscalartype* result)
{
  return KernelOps::DotProd(x, y, result);
}

sunrealtype nvMaxNorm_Cuda(N_Vector x) { return KernelOps::MaxNorm(x); }

sunrealtype nvWSqrSumLocal_Cuda(N_Vector x, N_Vector w)
{
  return KernelOps::WSqrSumLocal(x, w);
}

sunrealtype nvWSqrSumMaskLocal_Cuda(N_Vector x, N_Vector w, N_Vector id)
{
  return KernelOps::WSqrSumMaskLocal(x, w, id);
}

sunrealtype nvWrmsNorm_Cuda(N_Vector x, N_Vector w)
{
  return KernelOps::WrmsNorm(x, w);
}

sunrealtype nvWrmsNormMask_Cuda(N_Vector x, N_Vector w, N_Vector id)
{
  return KernelOps::WrmsNormMask(x, w, id);
}

sunrealtype nvMin_Cuda(N_Vector x) { return KernelOps::Min(x); }

sunrealtype nvWL2Norm_Cuda(N_Vector x, N_Vector w)
{
  return KernelOps::WL2Norm(x, w);
}

sunrealtype nvL1Norm_Cuda(N_Vector x) { return KernelOps::L1Norm(x); }

void nvCompare_Cuda(sunrealtype c, N_Vector x, N_Vector z)
{
  KernelOps::Compare(c, x, z);
}

sunbooleantype nvInvTest_Cuda(N_Vector x, N_Vector z)
{
  return KernelOps::InvTest(x, z);
}

sunbooleantype nvConstrMask_Cuda(N_Vector c, N_Vector x, N_Vector m)
{
  return KernelOps::ConstrMask(c, x, m);
}

sunrealtype nvMinQuotient_Cuda(N_Vector num, N_Vector denom)
{
  return KernelOps::MinQuotient(num, denom);
}

/* Fused & vector-array CUDA operations */

SUNErrCode nvLinearCombination_Cuda(int nvec, sunscalartype* c, N_Vector* X,
                                    N_Vector z)
{
  return KernelOps::LinearCombination(nvec, c, X, z);
}

SUNErrCode nvScaleAddMulti_Cuda(int nvec, sunscalartype* a, N_Vector x,
                                N_Vector* Y, N_Vector* Z)
{
  return KernelOps::ScaleAddMulti(nvec, a, x, Y, Z);
}

SUNErrCode nvDotProdMulti_Cuda(int nvec, N_Vector x, N_Vector* Y,
                               sunscalartype* dotprods)
{
  return KernelOps::DotProdMulti(nvec, x, Y, dotprods);
}

SUNErrCode nvLinearSumVectorArray_Cuda(int nvec, sunscalartype a, N_Vector* X,
                                       sunscalartype b, N_Vector* Y,
                                       N_Vector* Z)
{
  return KernelOps::LinearSumVectorArray(nvec, a, X, b, Y, Z);
}

SUNErrCode nvScaleVectorArray_Cuda(int nvec, sunscalartype* c, N_Vector* X,
                                   N_Vector* Z)
{
  return KernelOps::ScaleVectorArray(nvec, c, X, Z);
}

SUNErrCode nvConstVectorArray_Cuda(int nvec, sunscalartype c, N_Vector* Z)
{
  return KernelOps::ConstVectorArray(nvec, c, Z);
}

SUNErrCode nvWrmsNormVectorArray_Cuda(int nvec, N_Vector* X, N_Vector* W,
                                      sunrealtype* nrm)
{
  return KernelOps::WrmsNormVectorArray(nvec, X, W, nrm);
}

SUNErrCode nvWrmsNormMaskVectorArray_Cuda(int nvec, N_Vector* X, N_Vector* W,
                                          N_Vector id, sunrealtype* nrm)
{
  return KernelOps::WrmsNormMaskVectorArray(nvec, X, W, id, nrm);
}

SUNErrCode nvScaleAddMultiVectorArray_Cuda(int nvec, int nsum, sunscalartype* a,
                                           N_Vector* X, N_Vector** Y,
                                           N_Vector** Z)
{
  return KernelOps::ScaleAddMultiVectorArray(nvec, nsum, a, X, Y, Z);
}

SUNErrCode nvLinearCombinationVectorArray_Cuda(int nvec, int nsum,
                                               sunscalartype* c, N_Vector** X,
                                               N_Vector* Z)
{
  return KernelOps::LinearCombinationVectorArray(nvec, nsum, c, X, Z);
}

#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
SUNErrCode nvConvert_Cuda(N_Vector source, N_Vector dest)
{
  return KernelOps::Convert(source, dest);
}

/* Guarded fallback callbacks (distinct addresses from enabled fused ops). */

SUNErrCode nvLinearCombination_CudaFallback(int nvec, sunscalartype* c,
                                            N_Vector* X, N_Vector z)
{
  return nvLinearCombination_Cuda(nvec, c, X, z);
}

SUNErrCode nvScaleAddMulti_CudaFallback(int nvec, sunscalartype* a, N_Vector x,
                                        N_Vector* Y, N_Vector* Z)
{
  return nvScaleAddMulti_Cuda(nvec, a, x, Y, Z);
}

SUNErrCode nvDotProdMulti_CudaFallback(int nvec, N_Vector x, N_Vector* Y,
                                       sunscalartype* dotprods)
{
  return nvDotProdMulti_Cuda(nvec, x, Y, dotprods);
}

SUNErrCode nvLinearSumVectorArray_CudaFallback(int nvec, sunscalartype a,
                                               N_Vector* X, sunscalartype b,
                                               N_Vector* Y, N_Vector* Z)
{
  return nvLinearSumVectorArray_Cuda(nvec, a, X, b, Y, Z);
}

SUNErrCode nvScaleVectorArray_CudaFallback(int nvec, sunscalartype* c,
                                           N_Vector* X, N_Vector* Z)
{
  return nvScaleVectorArray_Cuda(nvec, c, X, Z);
}

SUNErrCode nvConstVectorArray_CudaFallback(int nvec, sunscalartype c,
                                           N_Vector* Z)
{
  return nvConstVectorArray_Cuda(nvec, c, Z);
}

SUNErrCode nvWrmsNormVectorArray_CudaFallback(int nvec, N_Vector* X,
                                              N_Vector* W, sunrealtype* nrm)
{
  return nvWrmsNormVectorArray_Cuda(nvec, X, W, nrm);
}

SUNErrCode nvWrmsNormMaskVectorArray_CudaFallback(int nvec, N_Vector* X,
                                                  N_Vector* W, N_Vector id,
                                                  sunrealtype* nrm)
{
  return nvWrmsNormMaskVectorArray_Cuda(nvec, X, W, id, nrm);
}

SUNErrCode nvScaleAddMultiVectorArray_CudaFallback(int nvec, int nsum,
                                                   sunscalartype* a,
                                                   N_Vector* X, N_Vector** Y,
                                                   N_Vector** Z)
{
  return nvScaleAddMultiVectorArray_Cuda(nvec, nsum, a, X, Y, Z);
}

SUNErrCode nvLinearCombinationVectorArray_CudaFallback(int nvec, int nsum,
                                                       sunscalartype* c,
                                                       N_Vector** X,
                                                       N_Vector* Z)
{
  return nvLinearCombinationVectorArray_Cuda(nvec, nsum, c, X, Z);
}

/* Explicit always-complex CUDA operations */

SUNErrCode nvLinearSumComplex_Cuda(SUNComplexCoefficient a, N_Vector x,
                                   SUNComplexCoefficient b, N_Vector y,
                                   N_Vector z)
{
  return KernelOps::LinearSum(a, x, b, y, z);
}

SUNErrCode nvConstComplex_Cuda(SUNComplexCoefficient c, N_Vector z)
{
  return KernelOps::Const(c, z);
}

SUNErrCode nvScaleComplex_Cuda(SUNComplexCoefficient c, N_Vector x, N_Vector z)
{
  return KernelOps::Scale(c, x, z);
}

SUNErrCode nvAddConstComplex_Cuda(N_Vector x, SUNComplexCoefficient b,
                                  N_Vector z)
{
  return KernelOps::AddConst(x, b, z);
}

SUNErrCode nvDotProdComplex_Cuda(N_Vector x, N_Vector y, suncomplextype* result)
{
  return KernelOps::DotProd(x, y, result);
}

SUNErrCode nvDotProdMultiComplex_Cuda(int nvec, N_Vector x, N_Vector* Y,
                                      suncomplextype* result)
{
  return KernelOps::DotProdMulti(nvec, x, Y, result);
}

SUNErrCode nvLinearCombinationComplex_Cuda(int nvec, suncomplextype* c,
                                           N_Vector* X, N_Vector z)
{
  return KernelOps::LinearCombination(nvec, c, X, z);
}

SUNErrCode nvScaleAddMultiComplex_Cuda(int nvec, suncomplextype* a, N_Vector x,
                                       N_Vector* Y, N_Vector* Z)
{
  return KernelOps::ScaleAddMulti(nvec, a, x, Y, Z);
}

SUNErrCode nvLinearSumVectorArrayComplex_Cuda(
  int nvec, SUNComplexCoefficient a, N_Vector* X, SUNComplexCoefficient b,
  N_Vector* Y, N_Vector* Z)
{
  return KernelOps::LinearSumVectorArray(nvec, a, X, b, Y, Z);
}

SUNErrCode nvScaleVectorArrayComplex_Cuda(int nvec, suncomplextype* c,
                                          N_Vector* X, N_Vector* Z)
{
  return KernelOps::ScaleVectorArray(nvec, c, X, Z);
}

SUNErrCode nvConstVectorArrayComplex_Cuda(int nvec, SUNComplexCoefficient c,
                                          N_Vector* Z)
{
  return KernelOps::ConstVectorArray(nvec, c, Z);
}

SUNErrCode nvScaleAddMultiVectorArrayComplex_Cuda(
  int nvec, int nsum, suncomplextype* a, N_Vector* X, N_Vector** Y,
  N_Vector** Z)
{
  return KernelOps::ScaleAddMultiVectorArray(nvec, nsum, a, X, Y, Z);
}

SUNErrCode nvLinearCombinationVectorArrayComplex_Cuda(
  int nvec, int nsum, suncomplextype* c, N_Vector** X, N_Vector* Z)
{
  return KernelOps::LinearCombinationVectorArray(nvec, nsum, c, X, Z);
}
#endif /* SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT */

} // extern "C"
