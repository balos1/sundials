/*
 * -----------------------------------------------------------------
 * Programmer(s): Daniel Reynolds @ UMBC
 *                David Gardner @ LLNL
 * Based on code sundials_direct.h by: Radu Serban @ LLNL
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
 * This is the header file for the dense implementation of the
 * SUNMATRIX module, SUNMATRIX_DENSE.
 *
 * Notes:
 *   - The definition of the generic SUNMatrix structure can be found
 *     in the header file sundials_matrix.h.
 *   - The definition of the type 'sunscalartype' can be found in the
 *     header file sundials_types.h, and it may be changed (at the
 *     configuration stage) according to the user's needs.
 *     The sundials_types.h file also contains the definition
 *     for the type 'sunbooleantype' and 'indextype'.
 * -----------------------------------------------------------------
 */

#ifndef SUNDIALS_SUNMATRIX_DENSE_H
#define SUNDIALS_SUNMATRIX_DENSE_H

#include <stdio.h>
#include <sundials/sundials_matrix.h>

#ifdef __cplusplus /* wrapper to enable C++ usage */
extern "C" {
#endif

/* ----------------------------------
 * Dense implementation of SUNMatrix
 * ---------------------------------- */

typedef struct SUNMatrixContent_Dense_* SUNMatrixContent_Dense;

/* -----------------------------------------------------------------
 * Deprecated compatibility macros SM_CONTENT_D, SM_ROWS_D,
 * SM_COLUMNS_D, SM_LDATA_D, SM_DATA_D, SM_COLS_D, and SM_COLUMN_D.
 *
 * SUNMatrixContent_Dense is opaque; these macros are read-only shims
 * and are deprecated in favor of SUNDenseMatrix_Rows,
 * SUNDenseMatrix_Columns, SUNDenseMatrix_LData, SUNDenseMatrix_Data,
 * SUNDenseMatrix_Cols, and SUNDenseMatrix_Column (or SUNMatGetDataRaw
 * for mixed-precision matrices).
 * SM_ELEMENT_D has been removed; obtain a column pointer via
 * SUNDenseMatrix_Column(A, j) or SUNDenseMatrix_Data(A) outside loops
 * and index it directly.
 * ----------------------------------------------------------------- */

#define SM_CONTENT_D(A) ((SUNMatrixContent_Dense)(A->content))

#define SM_ROWS_D(A) (SUNDenseMatrix_Rows(A))

#define SM_COLUMNS_D(A) (SUNDenseMatrix_Columns(A))

#define SM_LDATA_D(A) (SUNDenseMatrix_LData(A))

#define SM_DATA_D(A) (SUNDenseMatrix_Data(A))

#define SM_COLS_D(A) (SUNDenseMatrix_Cols(A))

#define SM_COLUMN_D(A, j) (SUNDenseMatrix_Column(A, j))

/* ---------------------------------------
 * Exported Functions for SUNMATRIX_DENSE
 * --------------------------------------- */

SUNDIALS_EXPORT SUNMatrix SUNDenseMatrix(sunindextype M, sunindextype N,
                                         SUNContext sunctx);

/* Allocate a zero-initialized dense matrix in a compiled storage format
   (configured via SUNDIALS_PRECISIONS or SUNDIALS_SUNMATRIX_DENSE_PRECISIONS).
   Legacy typed accessors (SUNDenseMatrix_Data, SUNDenseMatrix_Cols,
   SUNDenseMatrix_Column) require working precision; use SUNMatGetDataRaw for
   non-working storage.
   Mixed-format arithmetic (Copy, ScaleAdd, ScaleAddI, Matvec,
   HermitianTransposeVec) and SUNMatConvert allow width changes and
   real-to-complex promotion, and reject complex-to-real projection or nonzero
   imaginary coefficients targeting real storage with SUN_ERR_ARG_INCOMPATIBLE. */
SUNDIALS_EXPORT SUNMatrix SUNDenseMatrixWithPrecision(sunindextype M,
                                                      sunindextype N,
                                                      SUNPrecision precision,
                                                      SUNContext sunctx);

SUNDIALS_EXPORT void SUNDenseMatrix_Print(SUNMatrix A, FILE* outfile);

SUNDIALS_EXPORT sunindextype SUNDenseMatrix_Rows(SUNMatrix A);
SUNDIALS_EXPORT sunindextype SUNDenseMatrix_Columns(SUNMatrix A);
SUNDIALS_EXPORT sunindextype SUNDenseMatrix_LData(SUNMatrix A);
SUNDIALS_EXPORT sunscalartype* SUNDenseMatrix_Data(SUNMatrix A);
SUNDIALS_EXPORT sunscalartype** SUNDenseMatrix_Cols(SUNMatrix A);
SUNDIALS_EXPORT sunscalartype* SUNDenseMatrix_Column(SUNMatrix A, sunindextype j);

/* Store a working-precision column of length M into column j of A, converting
   into A's compiled storage format when needed. Rejects complex-to-real
   conversion with SUN_ERR_ARG_INCOMPATIBLE. */
SUNDIALS_EXPORT SUNErrCode SUNDenseMatrix_SetColumn(SUNMatrix A, sunindextype j,
                                                    const sunscalartype* col);

/* Precision-checked dense column getter requiring an exact storage precision
   match and valid column index 0 <= j < N. */
SUNDIALS_EXPORT SUNErrCode SUNDenseMatrix_ColumnForPrecision(
  SUNMatrix A, sunindextype j, SUNPrecision precision, void** col_out);

#if !defined(__cplusplus) && !defined(SWIG)
/* C11 type-generic dense column accessor verifying storage precision against
   *ptr_out. */
#define SUNDenseMatrix_ColumnAs(A, j, ptr_out)                                \
  SUNDenseMatrix_ColumnForPrecision((A), (j), SUN_PTR_PRECISION_(ptr_out),    \
                                    (void**)(ptr_out))
#endif /* !__cplusplus && !SWIG */

SUNDIALS_EXPORT SUNMatrix_ID SUNMatGetID_Dense(SUNMatrix A);
SUNDIALS_EXPORT SUNMatrix SUNMatClone_Dense(SUNMatrix A);
SUNDIALS_EXPORT void SUNMatDestroy_Dense(SUNMatrix A);
SUNDIALS_EXPORT SUNErrCode SUNMatZero_Dense(SUNMatrix A);
SUNDIALS_EXPORT SUNErrCode SUNMatCopy_Dense(SUNMatrix A, SUNMatrix B);
SUNDIALS_EXPORT SUNErrCode SUNMatScaleAdd_Dense(sunscalartype c, SUNMatrix A,
                                                SUNMatrix B);
SUNDIALS_EXPORT SUNErrCode SUNMatScaleAddI_Dense(sunscalartype c, SUNMatrix A);
SUNDIALS_EXPORT SUNErrCode SUNMatMatvec_Dense(SUNMatrix A, N_Vector x,
                                              N_Vector y);
SUNDIALS_EXPORT SUNErrCode SUNMatHermitianTransposeVec_Dense(SUNMatrix A,
                                                             N_Vector x,
                                                             N_Vector y);

#ifdef __cplusplus
}
#endif

#endif
