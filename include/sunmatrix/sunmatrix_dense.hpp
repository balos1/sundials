/* -----------------------------------------------------------------------------
 * SUNDIALS Copyright Start
 * Copyright (c) 2025-2026, Lawrence Livermore National Security,
 * University of Maryland Baltimore County, and the SUNDIALS contributors.
 * All rights reserved.
 *
 * See the top-level LICENSE and NOTICE files for details.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * SUNDIALS Copyright End
 * -----------------------------------------------------------------------------
 * C++ helpers for SUNMATRIX_DENSE
 * ---------------------------------------------------------------------------*/

#ifndef SUNDIALS_SUNMATRIX_DENSE_HPP
#define SUNDIALS_SUNMATRIX_DENSE_HPP

#include <sundials/sundials_matrix.hpp>
#include <sunmatrix/sunmatrix_dense.h>

namespace sundials {

// Precision-checked dense column getter backed by
// SUNDenseMatrix_ColumnForPrecision.
template<class T>
inline T* GetDenseColumn(SUNMatrix A, sunindextype j)
{
  void* ptr = nullptr;
  if (SUNDenseMatrix_ColumnForPrecision(
        A, j, impl::ArrayPointerPrecision<T>::value, &ptr) != SUN_SUCCESS)
  {
    return nullptr;
  }
  return static_cast<T*>(ptr);
}

} // namespace sundials

#endif /* SUNDIALS_SUNMATRIX_DENSE_HPP */
