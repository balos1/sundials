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

#ifndef SUNDIALS_SUNMATRIX_DENSE_IMPL_H
#define SUNDIALS_SUNMATRIX_DENSE_IMPL_H

#include <sunmatrix/sunmatrix_dense.h>

#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
typedef SUNComplexCoefficient DenseScalarVal;
#else
typedef sunrealtype DenseScalarVal;
#endif

struct SUNMatrixContent_Dense_
{
  sunindextype M;
  sunindextype N;
  sunindextype ldata;
  void* data;
  sunscalartype** cols;
  SUNPrecision precision;
};

#ifdef __cplusplus
extern "C" {
#endif

SUNDIALS_NO_EXPORT void denseInstallOps(SUNMatrix A);
SUNDIALS_NO_EXPORT SUNPrecision denseGetPrecision(SUNMatrix A);
SUNDIALS_NO_EXPORT sunbooleantype denseSupportsPrecision(SUNMatrix A,
                                                         SUNPrecision precision);
SUNDIALS_NO_EXPORT SUNMatrix denseCloneWithPrecision(SUNMatrix A,
                                                     SUNPrecision precision);
SUNDIALS_NO_EXPORT void* denseGetDataRaw(SUNMatrix A);
SUNDIALS_NO_EXPORT SUNErrCode denseConvert(SUNMatrix A, SUNMatrix B);

SUNDIALS_NO_EXPORT SUNErrCode denseScaleAdd(DenseScalarVal c, SUNMatrix A,
                                            SUNMatrix B);
SUNDIALS_NO_EXPORT SUNErrCode denseScaleAddI(DenseScalarVal c, SUNMatrix A);

#ifdef SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT
SUNDIALS_NO_EXPORT SUNErrCode denseScaleAddComplex(SUNComplexCoefficient c,
                                                   SUNMatrix A, SUNMatrix B);
SUNDIALS_NO_EXPORT SUNErrCode denseScaleAddIComplex(SUNComplexCoefficient c,
                                                    SUNMatrix A);
#endif

#ifdef __cplusplus
}
#endif

#endif
