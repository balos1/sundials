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
 * ----------------------------------------------------------------- */

#include <cstdio>
#include <type_traits>

#include <nvector/nvector_serial.h>
#include <sunmatrix/sunmatrix_dense.h>

#define CHECK_SIGNATURE(name, ...)                                            \
  static_assert(std::is_same_v<decltype(&name), SUNErrCode (*)(__VA_ARGS__)>, \
                #name)

using Coeff = SUNComplexCoefficient;
static_assert(!std::is_same_v<Coeff, suncomplextype>);
CHECK_SIGNATURE(N_VLinearSumComplex, Coeff, N_Vector, Coeff, N_Vector, N_Vector);
CHECK_SIGNATURE(N_VScaleComplex, Coeff, N_Vector, N_Vector);
CHECK_SIGNATURE(N_VConstComplex, Coeff, N_Vector);
CHECK_SIGNATURE(N_VAddConstComplex, N_Vector, Coeff, N_Vector);
CHECK_SIGNATURE(N_VDotProdComplex, N_Vector, N_Vector, suncomplextype*);
CHECK_SIGNATURE(N_VDotProdLocalComplex, N_Vector, N_Vector, suncomplextype*);
CHECK_SIGNATURE(N_VDotProdMultiComplex, int, N_Vector, N_Vector*,
                suncomplextype*);
CHECK_SIGNATURE(N_VDotProdMultiLocalComplex, int, N_Vector, N_Vector*,
                suncomplextype*);
CHECK_SIGNATURE(N_VDotProdMultiAllReduceComplex, int, N_Vector, suncomplextype*);
CHECK_SIGNATURE(N_VLinearCombinationComplex, int, suncomplextype*, N_Vector*,
                N_Vector);
CHECK_SIGNATURE(N_VScaleAddMultiComplex, int, suncomplextype*, N_Vector,
                N_Vector*, N_Vector*);
CHECK_SIGNATURE(N_VLinearSumVectorArrayComplex, int, Coeff, N_Vector*, Coeff,
                N_Vector*, N_Vector*);
CHECK_SIGNATURE(N_VScaleVectorArrayComplex, int, suncomplextype*, N_Vector*,
                N_Vector*);
CHECK_SIGNATURE(N_VConstVectorArrayComplex, int, Coeff, N_Vector*);
CHECK_SIGNATURE(N_VScaleAddMultiVectorArrayComplex, int, int, suncomplextype*,
                N_Vector*, N_Vector**, N_Vector**);
CHECK_SIGNATURE(N_VLinearCombinationVectorArrayComplex, int, int,
                suncomplextype*, N_Vector**, N_Vector*);
CHECK_SIGNATURE(SUNMatScaleAddComplex, Coeff, SUNMatrix, SUNMatrix);
CHECK_SIGNATURE(SUNMatScaleAddIComplex, Coeff, SUNMatrix);

#define CHECK(condition)                                                   \
  do {                                                                     \
    if (!(condition))                                                      \
    {                                                                      \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
      return 1;                                                            \
    }                                                                      \
  }                                                                        \
  while (0)

extern "C" int test_complex_api_cpp(N_Vector x, N_Vector y, N_Vector z,
                                    SUNMatrix A, SUNMatrix B)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  const Coeff a = SUNComplexCoeff(2, -3), b = SUNComplexCoeff(-4, 5);
  const sunscalartype aa(2, -3), bb(-4, 5), u(3, 2), v(-2, 1);
  suncomplextype coeffs[] = {{2, -3}, {-4, 5}};
#else
  const Coeff a = SUNComplexCoeff(2, 0), b = SUNComplexCoeff(-4, 0);
  const sunscalartype aa = 2, bb = -4, u = 3, v = -2;
  suncomplextype coeffs[] = {{2, 0}, {-4, 0}};
#endif
  sunscalartype* z_data    = N_VGetArrayPointer(z);
  N_VGetArrayPointer(x)[0] = u;
  N_VGetArrayPointer(y)[0] = v;
  sunscalartype* A_data    = SUNDenseMatrix_Data(A);
  sunscalartype* B_data    = SUNDenseMatrix_Data(B);
  A_data[0]                = u;
  B_data[0]                = v;
  N_Vector X[] = {x}, Y[] = {y}, Z[] = {z};

  // Call the C exports directly; a C shim would hide a by-value ABI mismatch.
  CHECK(N_VConstComplex(a, z) == SUN_SUCCESS && z_data[0] == aa);
  CHECK(N_VScaleComplex(b, x, z) == SUN_SUCCESS && z_data[0] == bb * u);
  CHECK(N_VAddConstComplex(x, a, z) == SUN_SUCCESS && z_data[0] == u + aa);
  CHECK(N_VLinearSumComplex(a, x, b, y, z) == SUN_SUCCESS);
  CHECK(z_data[0] == aa * u + bb * v);
  CHECK(N_VLinearSumVectorArrayComplex(1, b, X, a, Y, Z) == SUN_SUCCESS);
  CHECK(z_data[0] == bb * u + aa * v);
  CHECK(N_VConstVectorArrayComplex(1, b, Z) == SUN_SUCCESS && z_data[0] == bb);
  CHECK(SUNMatScaleAddComplex(a, A, B) == SUN_SUCCESS);
  CHECK(A_data[0] == aa * u + v);
  CHECK(SUNMatScaleAddIComplex(b, A) == SUN_SUCCESS);
  CHECK(A_data[0] == bb * (aa * u + v) + sunscalartype(1));

  N_Vector operands[] = {x, y};
  CHECK(N_VLinearCombinationComplex(2, coeffs, operands, z) == SUN_SUCCESS);
  CHECK(z_data[0] == aa * u + bb * v);
  suncomplextype dot;
  CHECK(N_VDotProdComplex(x, y, &dot) == SUN_SUCCESS);
  CHECK(dot == std::conj(suncomplextype(u)) * suncomplextype(v));
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  // Verify aggregate init and nonzero-imag rejection on real storage in C++.
  CHECK(N_VScaleComplex(Coeff{2, -3}, x, z) == SUN_ERR_ARG_INCOMPATIBLE);
#endif
  return 0;
}
