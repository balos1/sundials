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
 * Private implementation header shared between nvector_cuda.cu and
 * nvector_cuda_kernels.cu.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_NVECTOR_CUDA_IMPL_H
#define SUNDIALS_NVECTOR_CUDA_IMPL_H

#include <nvector/nvector_cuda.h>
#include <sundials/sundials_config.h>
#include <sundials/sundials_precision.h>

struct N_PrivateVectorContent_Cuda_
{
  sunbooleantype use_managed_mem; /* do data pointers use managed memory */
  SUNPrecision precision;         /* storage format of host/device buffers */
  SUNMemory scratch[2];           /* reusable device scratch for reductions */
  size_t scratch_bytes[2];        /* allocated byte capacity of scratch[] */
};

typedef struct N_PrivateVectorContent_Cuda_* N_PrivateVectorContent_Cuda;

#define NVEC_CUDA_CONTENT(x) ((N_VectorContent_Cuda)((x)->content))
#define NVEC_CUDA_PRIVATE(x) \
  ((N_PrivateVectorContent_Cuda)(NVEC_CUDA_CONTENT(x)->priv))
#define NVEC_CUDA_STREAM(x) (NVEC_CUDA_CONTENT(x)->stream_exec_policy->stream())

#ifdef __cplusplus
extern "C" {
#endif

SUNDIALS_NO_EXPORT N_Vector_ID nvGetVectorID_CudaImpl(N_Vector v);
SUNDIALS_NO_EXPORT SUNPrecision nvGetPrecision_Cuda(N_Vector v);
SUNDIALS_NO_EXPORT void* nvScratch_CudaImpl(void* owner, int slot,
                                            size_t bytes);

/* Standard CUDA vector operations (backed by shared BLAS-1 Ops + exec::Cuda) */
SUNDIALS_NO_EXPORT void nvLinearSum_Cuda(sunscalartype a, N_Vector x,
                                         sunscalartype b, N_Vector y,
                                         N_Vector z);
SUNDIALS_NO_EXPORT void nvConst_Cuda(sunscalartype c, N_Vector z);
SUNDIALS_NO_EXPORT void nvProd_Cuda(N_Vector x, N_Vector y, N_Vector z);
SUNDIALS_NO_EXPORT void nvDiv_Cuda(N_Vector x, N_Vector y, N_Vector z);
SUNDIALS_NO_EXPORT void nvScale_Cuda(sunscalartype c, N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT void nvAbs_Cuda(N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT void nvInv_Cuda(N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT void nvAddConst_Cuda(N_Vector x, sunscalartype b,
                                        N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProdReal_Cuda(N_Vector x, N_Vector y,
                                                 sunrealtype* result);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProd_Cuda(N_Vector x, N_Vector y,
                                             sunscalartype* result);
SUNDIALS_NO_EXPORT sunrealtype nvMaxNorm_Cuda(N_Vector x);
SUNDIALS_NO_EXPORT sunrealtype nvWSqrSumLocal_Cuda(N_Vector x, N_Vector w);
SUNDIALS_NO_EXPORT sunrealtype nvWSqrSumMaskLocal_Cuda(N_Vector x, N_Vector w,
                                                       N_Vector id);
SUNDIALS_NO_EXPORT sunrealtype nvWrmsNorm_Cuda(N_Vector x, N_Vector w);
SUNDIALS_NO_EXPORT sunrealtype nvWrmsNormMask_Cuda(N_Vector x, N_Vector w,
                                                   N_Vector id);
SUNDIALS_NO_EXPORT sunrealtype nvMin_Cuda(N_Vector x);
SUNDIALS_NO_EXPORT sunrealtype nvWL2Norm_Cuda(N_Vector x, N_Vector w);
SUNDIALS_NO_EXPORT sunrealtype nvL1Norm_Cuda(N_Vector x);
SUNDIALS_NO_EXPORT void nvCompare_Cuda(sunrealtype c, N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT sunbooleantype nvInvTest_Cuda(N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT sunbooleantype nvConstrMask_Cuda(N_Vector c, N_Vector x,
                                                    N_Vector m);
SUNDIALS_NO_EXPORT sunrealtype nvMinQuotient_Cuda(N_Vector num, N_Vector denom);

/* Fused & vector-array CUDA operations */
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombination_Cuda(int nvec,
                                                       sunscalartype* c,
                                                       N_Vector* X, N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMulti_Cuda(int nvec, sunscalartype* a,
                                                   N_Vector x, N_Vector* Y,
                                                   N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProdMulti_Cuda(int nvec, N_Vector x,
                                                  N_Vector* Y,
                                                  sunscalartype* dotprods);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearSumVectorArray_Cuda(
  int nvec, sunscalartype a, N_Vector* X, sunscalartype b, N_Vector* Y,
  N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleVectorArray_Cuda(int nvec,
                                                      sunscalartype* c,
                                                      N_Vector* X, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvConstVectorArray_Cuda(int nvec, sunscalartype c,
                                                      N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvWrmsNormVectorArray_Cuda(int nvec, N_Vector* X,
                                                         N_Vector* W,
                                                         sunrealtype* nrm);
SUNDIALS_NO_EXPORT SUNErrCode nvWrmsNormMaskVectorArray_Cuda(
  int nvec, N_Vector* X, N_Vector* W, N_Vector id, sunrealtype* nrm);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMultiVectorArray_Cuda(
  int nvec, int nsum, sunscalartype* a, N_Vector* X, N_Vector** Y,
  N_Vector** Z);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombinationVectorArray_Cuda(
  int nvec, int nsum, sunscalartype* c, N_Vector** X, N_Vector* Z);

#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
SUNDIALS_NO_EXPORT SUNErrCode nvConvert_Cuda(N_Vector source, N_Vector dest);

/* Guarded fallback fused & vector-array CUDA operations (distinct addresses) */
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombination_CudaFallback(
  int nvec, sunscalartype* c, N_Vector* X, N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMulti_CudaFallback(
  int nvec, sunscalartype* a, N_Vector x, N_Vector* Y, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProdMulti_CudaFallback(
  int nvec, N_Vector x, N_Vector* Y, sunscalartype* dotprods);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearSumVectorArray_CudaFallback(
  int nvec, sunscalartype a, N_Vector* X, sunscalartype b, N_Vector* Y,
  N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleVectorArray_CudaFallback(
  int nvec, sunscalartype* c, N_Vector* X, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvConstVectorArray_CudaFallback(
  int nvec, sunscalartype c, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvWrmsNormVectorArray_CudaFallback(
  int nvec, N_Vector* X, N_Vector* W, sunrealtype* nrm);
SUNDIALS_NO_EXPORT SUNErrCode nvWrmsNormMaskVectorArray_CudaFallback(
  int nvec, N_Vector* X, N_Vector* W, N_Vector id, sunrealtype* nrm);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMultiVectorArray_CudaFallback(
  int nvec, int nsum, sunscalartype* a, N_Vector* X, N_Vector** Y,
  N_Vector** Z);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombinationVectorArray_CudaFallback(
  int nvec, int nsum, sunscalartype* c, N_Vector** X, N_Vector* Z);

/* Explicit always-complex CUDA operations */
SUNDIALS_NO_EXPORT SUNErrCode nvLinearSumComplex_Cuda(
  SUNComplexCoefficient a, N_Vector x, SUNComplexCoefficient b, N_Vector y,
  N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvConstComplex_Cuda(SUNComplexCoefficient c,
                                                  N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleComplex_Cuda(SUNComplexCoefficient c,
                                                  N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvAddConstComplex_Cuda(N_Vector x,
                                                     SUNComplexCoefficient b,
                                                     N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProdComplex_Cuda(N_Vector x, N_Vector y,
                                                    suncomplextype* result);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProdMultiComplex_Cuda(
  int nvec, N_Vector x, N_Vector* Y, suncomplextype* result);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombinationComplex_Cuda(
  int nvec, suncomplextype* c, N_Vector* X, N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMultiComplex_Cuda(
  int nvec, suncomplextype* a, N_Vector x, N_Vector* Y, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearSumVectorArrayComplex_Cuda(
  int nvec, SUNComplexCoefficient a, N_Vector* X, SUNComplexCoefficient b,
  N_Vector* Y, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleVectorArrayComplex_Cuda(
  int nvec, suncomplextype* c, N_Vector* X, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvConstVectorArrayComplex_Cuda(
  int nvec, SUNComplexCoefficient c, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMultiVectorArrayComplex_Cuda(
  int nvec, int nsum, suncomplextype* a, N_Vector* X, N_Vector** Y,
  N_Vector** Z);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombinationVectorArrayComplex_Cuda(
  int nvec, int nsum, suncomplextype* c, N_Vector** X, N_Vector* Z);
#endif

#ifdef __cplusplus
}
#endif

#endif /* SUNDIALS_NVECTOR_CUDA_IMPL_H */
