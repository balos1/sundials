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
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_NVECTOR_SERIAL_IMPL_H
#define SUNDIALS_NVECTOR_SERIAL_IMPL_H

#include <nvector/nvector_serial.h>

#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
/* By-value scalar parameters cross the C/C++ boundary via the portable
   SUNComplexCoefficient struct; pointer parameters use sunscalartype* whose
   in-memory layout is identical in C and C++. */
typedef SUNComplexCoefficient SerialScalarVal;
#else
typedef sunrealtype SerialScalarVal;
#endif

struct N_VectorContent_Serial_
{
  sunindextype length;
  sunbooleantype own_data;
  void* data;
  SUNPrecision precision;
};

#ifdef __cplusplus
extern "C" {
#endif

SUNDIALS_NO_EXPORT void serialInstallOps(N_Vector v);
SUNDIALS_NO_EXPORT N_Vector_ID serialGetVectorID(N_Vector v);
SUNDIALS_NO_EXPORT SUNErrCode serialReplaceWorking(void* data, N_Vector v);
SUNDIALS_NO_EXPORT SUNErrCode serialReplaceRaw(void* data, N_Vector v);

/* Standard vector operations */
SUNDIALS_NO_EXPORT void serialLinearSum(SerialScalarVal a, N_Vector x,
                                        SerialScalarVal b, N_Vector y,
                                        N_Vector z);
SUNDIALS_NO_EXPORT void serialConst(SerialScalarVal c, N_Vector z);
SUNDIALS_NO_EXPORT void nvProd_Serial(N_Vector x, N_Vector y, N_Vector z);
SUNDIALS_NO_EXPORT void nvDiv_Serial(N_Vector x, N_Vector y, N_Vector z);
SUNDIALS_NO_EXPORT void serialScale(SerialScalarVal c, N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT void nvAbs_Serial(N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT void nvInv_Serial(N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT void serialAddConst(N_Vector x, SerialScalarVal b,
                                       N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProdReal_Serial(N_Vector x, N_Vector y,
                                                   sunrealtype* result);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProd_Serial(N_Vector x, N_Vector y,
                                               sunscalartype* result);
SUNDIALS_NO_EXPORT sunrealtype nvMaxNorm_Serial(N_Vector x);
SUNDIALS_NO_EXPORT sunrealtype nvWrmsNorm_Serial(N_Vector x, N_Vector w);
SUNDIALS_NO_EXPORT sunrealtype nvWrmsNormMask_Serial(N_Vector x, N_Vector w,
                                                     N_Vector id);
SUNDIALS_NO_EXPORT sunrealtype nvMin_Serial(N_Vector x);
SUNDIALS_NO_EXPORT sunrealtype nvWL2Norm_Serial(N_Vector x, N_Vector w);
SUNDIALS_NO_EXPORT sunrealtype nvL1Norm_Serial(N_Vector x);
SUNDIALS_NO_EXPORT void nvCompare_Serial(sunrealtype c, N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT sunbooleantype nvInvTest_Serial(N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT sunbooleantype nvConstrMask_Serial(N_Vector c, N_Vector x,
                                                      N_Vector m);
SUNDIALS_NO_EXPORT sunrealtype nvMinQuotient_Serial(N_Vector num,
                                                    N_Vector denom);
SUNDIALS_NO_EXPORT sunrealtype nvWSqrSumLocal_Serial(N_Vector x, N_Vector w);
SUNDIALS_NO_EXPORT sunrealtype nvWSqrSumMaskLocal_Serial(N_Vector x, N_Vector w,
                                                         N_Vector id);

/* Optional fused & vector-array operations */
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombination_Serial(int nvec,
                                                         sunscalartype* c,
                                                         N_Vector* X,
                                                         N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMulti_Serial(int nvec, sunscalartype* a,
                                                     N_Vector x, N_Vector* Y,
                                                     N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProdMulti_Serial(int nvec, N_Vector x,
                                                    N_Vector* Y,
                                                    sunscalartype* dotprods);
SUNDIALS_NO_EXPORT SUNErrCode serialLinearSumVectorArray(
  int nvec, SerialScalarVal a, N_Vector* X, SerialScalarVal b, N_Vector* Y,
  N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleVectorArray_Serial(int nvec,
                                                        sunscalartype* c,
                                                        N_Vector* X,
                                                        N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode serialConstVectorArray(int nvec,
                                                     SerialScalarVal c,
                                                     N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvWrmsNormVectorArray_Serial(int nvec,
                                                           N_Vector* X,
                                                           N_Vector* W,
                                                           sunrealtype* nrm);
SUNDIALS_NO_EXPORT SUNErrCode nvWrmsNormMaskVectorArray_Serial(
  int nvec, N_Vector* X, N_Vector* W, N_Vector id, sunrealtype* nrm);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMultiVectorArray_Serial(
  int nvec, int nsum, sunscalartype* a, N_Vector* X, N_Vector** Y,
  N_Vector** Z);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombinationVectorArray_Serial(
  int nvec, int nsum, sunscalartype* c, N_Vector** X, N_Vector* Z);

#ifdef SUNDIALS_NVECTOR_SERIAL_MULTI_FORMAT
/* Guarded fallback callbacks when fused/array ops are toggled off in
   multi-format builds. */
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombination_SerialFallback(
  int nvec, sunscalartype* c, N_Vector* X, N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMulti_SerialFallback(int nvec,
                                                             sunscalartype* a,
                                                             N_Vector x,
                                                             N_Vector* Y,
                                                             N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProdMulti_SerialFallback(
  int nvec, N_Vector x, N_Vector* Y, sunscalartype* dotprods);
SUNDIALS_NO_EXPORT SUNErrCode serialLinearSumVectorArrayFallback(
  int nvec, SerialScalarVal a, N_Vector* X, SerialScalarVal b, N_Vector* Y,
  N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleVectorArray_SerialFallback(
  int nvec, sunscalartype* c, N_Vector* X, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode serialConstVectorArrayFallback(int nvec,
                                                             SerialScalarVal c,
                                                             N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvWrmsNormVectorArray_SerialFallback(
  int nvec, N_Vector* X, N_Vector* W, sunrealtype* nrm);
SUNDIALS_NO_EXPORT SUNErrCode nvWrmsNormMaskVectorArray_SerialFallback(
  int nvec, N_Vector* X, N_Vector* W, N_Vector id, sunrealtype* nrm);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMultiVectorArray_SerialFallback(
  int nvec, int nsum, sunscalartype* a, N_Vector* X, N_Vector** Y,
  N_Vector** Z);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombinationVectorArray_SerialFallback(
  int nvec, int nsum, sunscalartype* c, N_Vector** X, N_Vector* Z);

/* Explicit always-complex operations */
SUNDIALS_NO_EXPORT SUNErrCode nvLinearSumComplex_Serial(
  SUNComplexCoefficient a, N_Vector x, SUNComplexCoefficient b, N_Vector y,
  N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvConstComplex_Serial(SUNComplexCoefficient c,
                                                    N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleComplex_Serial(SUNComplexCoefficient c,
                                                    N_Vector x, N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvAddConstComplex_Serial(N_Vector x,
                                                       SUNComplexCoefficient b,
                                                       N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProdComplex_Serial(N_Vector x, N_Vector y,
                                                      suncomplextype* result);
SUNDIALS_NO_EXPORT SUNErrCode nvDotProdMultiComplex_Serial(
  int nvec, N_Vector x, N_Vector* Y, suncomplextype* result);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombinationComplex_Serial(
  int nvec, suncomplextype* c, N_Vector* X, N_Vector z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMultiComplex_Serial(
  int nvec, suncomplextype* a, N_Vector x, N_Vector* Y, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearSumVectorArrayComplex_Serial(
  int nvec, SUNComplexCoefficient a, N_Vector* X, SUNComplexCoefficient b,
  N_Vector* Y, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleVectorArrayComplex_Serial(
  int nvec, suncomplextype* c, N_Vector* X, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvConstVectorArrayComplex_Serial(
  int nvec, SUNComplexCoefficient c, N_Vector* Z);
SUNDIALS_NO_EXPORT SUNErrCode nvScaleAddMultiVectorArrayComplex_Serial(
  int nvec, int nsum, suncomplextype* a, N_Vector* X, N_Vector** Y,
  N_Vector** Z);
SUNDIALS_NO_EXPORT SUNErrCode nvLinearCombinationVectorArrayComplex_Serial(
  int nvec, int nsum, suncomplextype* c, N_Vector** X, N_Vector* Z);
#endif

#ifdef __cplusplus
}
#endif

#endif
