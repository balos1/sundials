/* -----------------------------------------------------------------
 * Programmer(s): Scott D. Cohen, Alan C. Hindmarsh, Radu Serban,
 *                and Aaron Collier @ LLNL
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
 * This is the header file for the serial implementation of the
 * NVECTOR module.
 *
 * Notes:
 *
 *   - The definition of the generic N_Vector structure can be found
 *     in the header file sundials_nvector.h.
 *
 *   - The definition of the type 'sunrealtype' can be found in the
 *     header file sundials_types.h, and it may be changed (at the
 *     configuration stage) according to the user's needs.
 *     The sundials_types.h file also contains the definition
 *     for the type 'sunbooleantype'.
 *
 *   - N_Vector arguments to arithmetic vector operations need not
 *     be distinct. For example, the following call:
 *
 *       N_VLinearSum(a,x,b,y,y);
 *
 *     (which stores the result of the operation a*x+b*y in y)
 *     is legal.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_NVECTOR_SERIAL_H
#define SUNDIALS_NVECTOR_SERIAL_H

#include <stdio.h>
#include <sundials/sundials_nvector.h>

#ifdef __cplusplus /* wrapper to enable C++ usage */
extern "C" {
#endif

/*
 * -----------------------------------------------------------------
 * SERIAL implementation of N_Vector
 * -----------------------------------------------------------------
 */

typedef struct N_VectorContent_Serial_* N_VectorContent_Serial;

/*
 * -----------------------------------------------------------------
 * Deprecated compatibility macros NV_CONTENT_S, NV_LENGTH_S,
 * NV_OWN_DATA_S, and NV_DATA_S.
 *
 * N_VectorContent_Serial is opaque; these macros are read-only shims
 * and are deprecated in favor of N_VGetLength, N_VGetOwnData_Serial,
 * and N_VGetArrayPointer (or N_VGetArrayPointerAs /
 * sundials::GetArrayPointer<T> for mixed-precision vectors).
 * NV_Ith_S has been removed; obtain the data pointer once outside
 * loops via N_VGetArrayPointer(v) and index it directly.
 * -----------------------------------------------------------------
 */

#define NV_CONTENT_S(v) ((N_VectorContent_Serial)(v->content))

#define NV_LENGTH_S(v) (N_VGetLength(v))

#define NV_OWN_DATA_S(v) (N_VGetOwnData_Serial(v))

#define NV_DATA_S(v) (N_VGetArrayPointer(v))

/*
 * -----------------------------------------------------------------
 * Functions exported by nvector_serial
 * -----------------------------------------------------------------
 */

SUNDIALS_EXPORT
N_Vector N_VNewEmpty_Serial(sunindextype vec_length, SUNContext sunctx);

SUNDIALS_EXPORT
N_Vector N_VNew_Serial(sunindextype vec_length, SUNContext sunctx);

SUNDIALS_EXPORT
N_Vector N_VMake_Serial(sunindextype vec_length, sunscalartype* v_data_1d,
                        SUNContext sunctx);

/* Release owned storage and borrow v_data; an unchanged pointer keeps ownership. */
SUNDIALS_EXPORT
SUNErrCode N_VReplaceArrayPointer_Serial(sunscalartype* v_data, N_Vector v);
/* Allocate uninitialized storage in a compiled Serial format. Mixed-format
   arithmetic is supported across compiled formats (real values may be
   promoted to complex; writing a complex-valued result requires complex
   storage). N_VConvert allows width changes and real-to-complex promotion,
   but not complex-to-real projection. When converting between different
   formats, the buffers must not overlap. */
SUNDIALS_EXPORT
N_Vector N_VNewWithPrecision_Serial(sunindextype length, SUNPrecision precision,
                                    SUNContext sunctx);

/* Borrow v_data, which must match the requested storage format. Use raw or
   format-specific accessors for non-working storage. Setting a different raw
   pointer via N_VSetArrayPointerRaw or N_VReplaceArrayPointerRaw_Serial
   releases any owned data and borrows the replacement across all storage
   formats. N_VBufSize reports storage size in bytes.

   Coefficients and scalar dot-product results still use sunscalartype.
   Always-complex operations take SUNComplexCoefficient by value and reject
   coefficients with a nonzero imaginary part when writing to real storage
   with SUN_ERR_ARG_INCOMPATIBLE. The regular scalar dot product rejects
   complex storage in a real build; use N_VDotProdComplex there.
   N_VDotProdReal remains available in both builds. */
SUNDIALS_EXPORT
N_Vector N_VMakeWithPrecision_Serial(sunindextype length, SUNPrecision precision,
                                     void* v_data, SUNContext sunctx);

/* Format-independent replacement with the same ownership semantics as
   N_VReplaceArrayPointer_Serial, for storage of any compiled format. */
SUNDIALS_EXPORT
SUNErrCode N_VReplaceArrayPointerRaw_Serial(void* v_data, N_Vector v);

/* Report whether a Serial vector owns its data. */
SUNDIALS_EXPORT
sunbooleantype N_VGetOwnData_Serial(N_Vector v);
/*
 * -----------------------------------------------------------------
 * Enable / disable fused vector operations
 * -----------------------------------------------------------------
 */

SUNDIALS_EXPORT
SUNErrCode N_VEnableFusedOps_Serial(N_Vector v, sunbooleantype tf);

SUNDIALS_EXPORT
SUNErrCode N_VEnableLinearCombination_Serial(N_Vector v, sunbooleantype tf);

SUNDIALS_EXPORT
SUNErrCode N_VEnableScaleAddMulti_Serial(N_Vector v, sunbooleantype tf);

SUNDIALS_EXPORT
SUNErrCode N_VEnableDotProdMulti_Serial(N_Vector v, sunbooleantype tf);

SUNDIALS_EXPORT
SUNErrCode N_VEnableLinearSumVectorArray_Serial(N_Vector v, sunbooleantype tf);

SUNDIALS_EXPORT
SUNErrCode N_VEnableScaleVectorArray_Serial(N_Vector v, sunbooleantype tf);

SUNDIALS_EXPORT
SUNErrCode N_VEnableConstVectorArray_Serial(N_Vector v, sunbooleantype tf);

SUNDIALS_EXPORT
SUNErrCode N_VEnableWrmsNormVectorArray_Serial(N_Vector v, sunbooleantype tf);

SUNDIALS_EXPORT
SUNErrCode N_VEnableWrmsNormMaskVectorArray_Serial(N_Vector v, sunbooleantype tf);

SUNDIALS_EXPORT
SUNErrCode N_VEnableScaleAddMultiVectorArray_Serial(N_Vector v,
                                                    sunbooleantype tf);

SUNDIALS_EXPORT
SUNErrCode N_VEnableLinearCombinationVectorArray_Serial(N_Vector v,
                                                        sunbooleantype tf);

#ifdef __cplusplus
}
#endif

#endif
