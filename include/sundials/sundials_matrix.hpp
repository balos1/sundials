/* -----------------------------------------------------------------------------
 * Programmer(s): Cody J. Balos @ LLNL
 * -----------------------------------------------------------------------------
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
 * -----------------------------------------------------------------------------
 * C++ view of SUNDIALS SUNMatrix
 * ---------------------------------------------------------------------------*/

#ifndef SUNDIALS_SUNDIALS_MATRIX_HPP
#define SUNDIALS_SUNDIALS_MATRIX_HPP

#include <utility>

#include <sundials/sundials_base.hpp>
#include <sundials/sundials_classview.hpp>
#include <sundials/sundials_matrix.h>
#include <sundials/sundials_nvector.hpp>

namespace sundials {
namespace impl {
using BaseMatrix = BaseObject<SUNMatrix_, SUNMatrix_Ops_>;
} // namespace impl

// Precision-checked typed getter backed by SUNMatGetDataForPrecision.
template<class T>
inline T* GetData(SUNMatrix A)
{
  void* ptr = nullptr;
  if (SUNMatGetDataForPrecision(A, impl::ArrayPointerPrecision<T>::value,
                                &ptr) != SUN_SUCCESS)
  {
    return nullptr;
  }
  return static_cast<T*>(ptr);
}

namespace experimental {
struct SUNMatrixDeleter
{
  void operator()(SUNMatrix A) { SUNMatDestroy(A); }
};

using SUNMatrixView = ClassView<SUNMatrix, SUNMatrixDeleter>;
} // namespace experimental
} // namespace sundials

#endif
