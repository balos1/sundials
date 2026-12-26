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
 * Native C scalar ABI and ops installation for SUNMATRIX_DENSE.
 * -----------------------------------------------------------------*/

#include "sundials_macros.h"
#include "sunmatrix_dense_impl.h"

SUNMatrix_ID SUNMatGetID_Dense(SUNDIALS_MAYBE_UNUSED SUNMatrix A)
{
  return SUNMATRIX_DENSE;
}

SUNErrCode SUNMatScaleAdd_Dense(sunscalartype c, SUNMatrix A, SUNMatrix B)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  return denseScaleAdd(SUNComplexToCoeff(c), A, B);
#else
  return denseScaleAdd(c, A, B);
#endif
}

SUNErrCode SUNMatScaleAddI_Dense(sunscalartype c, SUNMatrix A)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  return denseScaleAddI(SUNComplexToCoeff(c), A);
#else
  return denseScaleAddI(c, A);
#endif
}

void denseInstallOps(SUNMatrix A)
{
  A->ops->getid                    = SUNMatGetID_Dense;
  A->ops->clone                    = SUNMatClone_Dense;
  A->ops->destroy                  = SUNMatDestroy_Dense;
  A->ops->zero                     = SUNMatZero_Dense;
  A->ops->copy                     = SUNMatCopy_Dense;
  A->ops->convert                  = denseConvert;
  A->ops->scaleadd                 = SUNMatScaleAdd_Dense;
  A->ops->scaleaddi                = SUNMatScaleAddI_Dense;
  A->ops->matvec                   = SUNMatMatvec_Dense;
  A->ops->mathermitiantransposevec = SUNMatHermitianTransposeVec_Dense;
  A->ops->getdataraw               = denseGetDataRaw;
  A->ops->supportsprecision        = denseSupportsPrecision;

#ifdef SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT
  A->ops->getprecision       = denseGetPrecision;
  A->ops->clonewithprecision = denseCloneWithPrecision;
  A->ops->scaleaddcomplex    = denseScaleAddComplex;
  A->ops->scaleaddicomplex   = denseScaleAddIComplex;
#endif
}
