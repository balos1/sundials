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
 * C++ view of SUNDIALS NVector
 * ---------------------------------------------------------------------------*/

#ifndef SUNDIALS_SUNDIALS_NVECTOR_HPP
#define SUNDIALS_SUNDIALS_NVECTOR_HPP

#include <memory>
#include <utility>

#include <sundials/sundials_base.hpp>
#include <sundials/sundials_classview.hpp>
#include <sundials/sundials_nvector.h>
#include "sundials/priv/sundials_context_impl.h"

namespace sundials {
namespace impl {
using BaseNVector = BaseObject<N_Vector_, N_Vector_Ops_>;

template<class T>
struct ArrayPointerPrecision;

template<>
struct ArrayPointerPrecision<float>
{
  static constexpr SUNPrecision value = SUN_PRECISION_SINGLE;
};

template<>
struct ArrayPointerPrecision<double>
{
  static constexpr SUNPrecision value = SUN_PRECISION_DOUBLE;
};

template<>
struct ArrayPointerPrecision<long double>
{
  static constexpr SUNPrecision value = SUN_PRECISION_EXTENDED;
};

template<>
struct ArrayPointerPrecision<suncomplexfloat>
{
  static constexpr SUNPrecision value = SUN_PRECISION_COMPLEX_SINGLE;
};

template<>
struct ArrayPointerPrecision<suncomplexdouble>
{
  static constexpr SUNPrecision value = SUN_PRECISION_COMPLEX_DOUBLE;
};

template<>
struct ArrayPointerPrecision<std::complex<long double>>
{
  static constexpr SUNPrecision value = SUN_PRECISION_COMPLEX_EXTENDED;
};
} // namespace impl

// Precision-checked typed getters backed by N_VGet(Device)ArrayPointerForPrecision.
template<class T>
inline T* GetArrayPointer(N_Vector v)
{
  void* ptr = nullptr;
  if (N_VGetArrayPointerForPrecision(v, impl::ArrayPointerPrecision<T>::value,
                                     &ptr) != SUN_SUCCESS)
  {
    return nullptr;
  }
  return static_cast<T*>(ptr);
}

template<class T>
inline T* GetDeviceArrayPointer(N_Vector v)
{
  void* ptr = nullptr;
  if (N_VGetDeviceArrayPointerForPrecision(
        v, impl::ArrayPointerPrecision<T>::value, &ptr) != SUN_SUCCESS)
  {
    return nullptr;
  }
  return static_cast<T*>(ptr);
}

namespace experimental {

struct N_VectorDeleter
{
  void operator()(N_Vector v) { N_VDestroy(v); }
};

using N_VectorView = ClassView<N_Vector, N_VectorDeleter>;
} // namespace experimental
} // namespace sundials

#endif
