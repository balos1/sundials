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

#include <type_traits>

#include <sundials/sundials_matrix.h>
#include <sundials/sundials_matrix.hpp>
#include <sundials/sundials_nvector.h>
#include <sundials/sundials_nvector.hpp>

static_assert(
  std::is_same_v<decltype(&N_VGetPrecision), SUNPrecision (*)(N_Vector)>);
static_assert(std::is_same_v<decltype(&N_VSupportsPrecision),
                             sunbooleantype (*)(N_Vector, SUNPrecision)>);
static_assert(std::is_same_v<decltype(&N_VCloneWithPrecision),
                             N_Vector (*)(N_Vector, SUNPrecision)>);
static_assert(
  std::is_same_v<decltype(&N_VConvert), SUNErrCode (*)(N_Vector, N_Vector)>);
static_assert(std::is_same_v<decltype(&N_VGetArrayPointerRaw), void* (*)(N_Vector)>);
static_assert(
  std::is_same_v<decltype(&N_VGetDeviceArrayPointerRaw), void* (*)(N_Vector)>);
static_assert(std::is_same_v<decltype(&N_VSetArrayPointerRaw),
                             SUNErrCode (*)(void*, N_Vector)>);
static_assert(std::is_same_v<decltype(&N_VSetDeviceArrayPointerRaw),
                             SUNErrCode (*)(void*, N_Vector)>);
static_assert(
  std::is_same_v<decltype(&SUNMatGetPrecision), SUNPrecision (*)(SUNMatrix)>);
static_assert(std::is_same_v<decltype(&SUNMatSupportsPrecision),
                             sunbooleantype (*)(SUNMatrix, SUNPrecision)>);
static_assert(std::is_same_v<decltype(&SUNMatCloneWithPrecision),
                             SUNMatrix (*)(SUNMatrix, SUNPrecision)>);
static_assert(
  std::is_same_v<decltype(&SUNMatConvert), SUNErrCode (*)(SUNMatrix, SUNMatrix)>);
static_assert(std::is_same_v<decltype(&SUNMatGetDataRaw), void* (*)(SUNMatrix)>);
static_assert(std::is_same_v<decltype(&SUNMatGetDataForPrecision),
                             SUNErrCode (*)(SUNMatrix, SUNPrecision, void**)>);

extern "C" int check_precision_api_cpp(N_Vector v, void* host, void* device)
{
  suncomplexdouble* host_data = sundials::GetArrayPointer<suncomplexdouble>(v);
  suncomplexdouble* device_data =
    sundials::GetDeviceArrayPointer<suncomplexdouble>(v);
  return N_VGetPrecision(v) != SUN_PRECISION_COMPLEX_DOUBLE ||
         host_data != host || device_data != device;
}

extern "C" int check_matrix_precision_api_cpp(SUNMatrix A, void* expected)
{
  suncomplexdouble* data = sundials::GetData<suncomplexdouble>(A);
  float* wrong           = sundials::GetData<float>(A);
  return SUNMatGetPrecision(A) != SUN_PRECISION_COMPLEX_DOUBLE ||
         data != expected || wrong != nullptr;
}
