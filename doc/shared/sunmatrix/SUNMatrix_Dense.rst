..
   Programmer(s): Daniel R. Reynolds @ UMBC
   ----------------------------------------------------------------
   SUNDIALS Copyright Start
   Copyright (c) 2025-2026, Lawrence Livermore National Security,
   University of Maryland Baltimore County, and the SUNDIALS contributors.
   Copyright (c) 2013-2025, Lawrence Livermore National Security
   and Southern Methodist University.
   Copyright (c) 2002-2013, Lawrence Livermore National Security.
   All rights reserved.

   See the top-level LICENSE and NOTICE files for details.

   SPDX-License-Identifier: BSD-3-Clause
   SUNDIALS Copyright End
   ----------------------------------------------------------------

.. _SUNMatrix.Dense:

The SUNMATRIX_DENSE Module
======================================

The dense implementation of the ``SUNMatrix`` module, SUNMATRIX_DENSE,
stores an :math:`M \times N` dense matrix in column-major order. Its content
type, ``SUNMatrixContent_Dense``, is opaque; use the accessor functions below
rather than accessing the ``SUNMatrix`` content structure directly.

.. versionchanged:: x.y.z

   ``SUNMatrixContent_Dense`` is now opaque, the ``SM_ELEMENT_D`` macro has
   been removed, and the remaining ``SM_CONTENT_D``, ``SM_ROWS_D``,
   ``SM_COLUMNS_D``, ``SM_LDATA_D``, ``SM_DATA_D``, ``SM_COLS_D``, and
   ``SM_COLUMN_D`` macros are deprecated read-only shims. Obtain a column or
   data pointer once outside loops via :c:func:`SUNDenseMatrix_Column` or
   :c:func:`SUNDenseMatrix_Data` (or :c:func:`SUNMatGetDataRaw` for
   non-working storage precisions) and index it directly.

The header file to be included when using this module is
``sunmatrix/sunmatrix_dense.h``.


The SUNMATRIX_DENSE module defines dense implementations of all matrix
operations listed in :numref:`SUNMatrix.Ops`. Their names are obtained
from those in that section by appending the suffix ``_Dense``
(e.g. ``SUNMatCopy_Dense``).  The module SUNMATRIX_DENSE provides the
following additional user-callable routines:


.. c:function:: SUNMatrix SUNDenseMatrix(sunindextype M, sunindextype N, SUNContext sunctx)

   This constructor function creates and allocates memory for a dense
   ``SUNMatrix`` at working precision.  Its arguments are the number of rows,
   ``M``, and columns, ``N``, for the dense matrix.


.. c:function:: SUNMatrix SUNDenseMatrixWithPrecision(sunindextype M, sunindextype N, SUNPrecision precision, SUNContext sunctx)

   .. versionadded:: x.y.z

   Allocates a zero-initialized dense ``SUNMatrix`` in a compiled storage
   format. Additional single, double, complex single, and complex double
   formats are selected with ``SUNDIALS_PRECISIONS`` (or overridden per module
   with ``SUNDIALS_SUNMATRIX_DENSE_PRECISIONS``).
   Unavailable formats return ``NULL`` and report ``SUN_ERR_ARG_INCOMPATIBLE``.

   Legacy typed accessors (:c:func:`SUNDenseMatrix_Data`,
   :c:func:`SUNDenseMatrix_Cols`, :c:func:`SUNDenseMatrix_Column`) require
   working-precision storage; use ``SUNMatGetDataAs``,
   ``SUNDenseMatrix_ColumnAs``, :c:func:`SUNDenseMatrix_ColumnForPrecision`,
   ``sundials::GetData<T>`` / ``sundials::GetDenseColumn<T>`` (in C++17), or
   :c:func:`SUNMatGetDataRaw` for non-working storage. Query compiled formats at
   runtime with :c:func:`SUNMatSupportsPrecision`. In builds with multiple dense
   formats, :c:func:`SUNMatZero`,
   :c:func:`SUNMatCopy`, :c:func:`SUNMatConvert`, :c:func:`SUNMatScaleAdd`,
   :c:func:`SUNMatScaleAddI`, :c:func:`SUNMatScaleAddComplex`,
   :c:func:`SUNMatScaleAddIComplex`, :c:func:`SUNMatMatvec`, and
   :c:func:`SUNMatHermitianTransposeVec` support mixed-format operands (width
   changes and real-to-complex promotion) and reject complex-to-real projection
   or nonzero imaginary coefficients targeting real storage with
   ``SUN_ERR_ARG_INCOMPATIBLE``.


.. c:function:: void SUNDenseMatrix_Print(SUNMatrix A, FILE* outfile)

   This function prints the content of a dense ``SUNMatrix`` to the
   output stream specified by ``outfile``.  Note: ``stdout``
   or ``stderr`` may be used as arguments for ``outfile`` to print
   directly to standard output or standard error, respectively.


.. c:function:: sunindextype SUNDenseMatrix_Rows(SUNMatrix A)

   This function returns the number of rows in the dense ``SUNMatrix``.


.. c:function:: sunindextype SUNDenseMatrix_Columns(SUNMatrix A)

   This function returns the number of columns in the dense ``SUNMatrix``.


.. c:function:: sunindextype SUNDenseMatrix_LData(SUNMatrix A)

   This function returns the length of the data array for the dense ``SUNMatrix``.


.. c:function:: sunrealtype* SUNDenseMatrix_Data(SUNMatrix A)

   This function returns a pointer to the data array for the dense ``SUNMatrix``.


.. c:function:: sunrealtype** SUNDenseMatrix_Cols(SUNMatrix A)

   This function returns a pointer to the cols array for the dense ``SUNMatrix``.


.. c:function:: sunrealtype* SUNDenseMatrix_Column(SUNMatrix A, sunindextype j)

   This function returns a pointer to the first entry of the jth
   column of the dense ``SUNMatrix``.  The resulting pointer should
   be indexed over the range ``0`` to ``M-1``.


.. c:function:: SUNErrCode SUNDenseMatrix_ColumnForPrecision(SUNMatrix A, sunindextype j, SUNPrecision precision, void** col_out)

   Precision-checked dense column accessor requiring an exact storage format
   match between :c:func:`SUNMatGetPrecision` and *precision* and a valid column
   index ``0 <= j < N``. On success, ``*col_out`` receives a borrowed pointer to
   the start of column *j* (indexed over ``0`` to ``M-1``). In C11, the
   type-generic macro ``SUNDenseMatrix_ColumnAs(A, j, &ptr)`` infers
   *precision* from ``ptr``. In C++17 (``<sunmatrix/sunmatrix_dense.hpp>``),
   ``sundials::GetDenseColumn<T>(A, j)`` checks the precision and returns
   ``T*`` (or ``nullptr`` on error).



**Notes**

* When looping over the components of a dense ``SUNMatrix A``,
  the most efficient approaches are to:

  * First obtain the component array via ``A_data = SUNDenseMatrix_Data(A)``,
    or equivalently ``A_data = SM_DATA_D(A)``, and then access ``A_data[i]``
    within the loop.

  * First obtain the array of column pointers via
    ``A_cols = SUNDenseMatrix_Cols(A)``, or equivalently
    ``A_cols = SM_COLS_D(A)``, and then access ``A_cols[j][i]`` within the loop.

  * Within a loop over the columns, access the column pointer via
    ``A_colj = SUNDenseMatrix_Column(A,j)`` and then to access the
    entries within that column using ``A_colj[i]`` within the loop.

  All three of these are more efficient than
  using ``SM_ELEMENT_D(A,i,j)`` within a double loop.

* Within the ``SUNMatMatvec_Dense`` routine, internal consistency
  checks are performed to ensure that the matrix is called with
  consistent ``N_Vector`` implementations.  These are currently
  limited to: NVECTOR_SERIAL and NVECTOR_OPENMP.
  As additional compatible vector implementations are added to
  SUNDIALS, these will be included within this compatibility check.
