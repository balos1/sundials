.. ----------------------------------------------------------------
   SUNDIALS Copyright Start
   Copyright (c) 2025-2026, Lawrence Livermore National Security,
   University of Maryland Baltimore County, and the SUNDIALS contributors.
   All rights reserved.

   See the top-level LICENSE and NOTICE files for details.

   SPDX-License-Identifier: BSD-3-Clause
   SUNDIALS Copyright End
   ----------------------------------------------------------------

.. _SUNDIALS.MixedPrecision:

Mixed-Precision Support
=======================

.. versionadded:: x.y.z

SUNDIALS separates a build's **working precision** (the scalar type used by
time integrators, nonlinear solvers, tolerances, and time values) from an
individual vector or matrix's **storage precision** (the element representation
stored in memory). By default, every vector and matrix uses the configured
working precision (``SUN_PRECISION_WORKING``) with zero multi-format dispatch
overhead. When enabled at configure time, supported modules can store and
operate on narrower or complex formats alongside working-precision objects.

Currently supported multi-precision modules are ``NVECTOR_SERIAL``, composite
vectors (``NVECTOR_MANYVECTOR``, ``NVECTOR_MPIMANYVECTOR``,
``NVECTOR_MPIPLUSX``), and ``SUNMATRIX_DENSE``.

Working Precision vs. Storage Precision
---------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - Concept / Option
     - Scope
     - Meaning
   * - ``SUNDIALS_PRECISION``
     - Configure-time (global)
     - Floating-point width of ``sunrealtype`` (``SINGLE``, ``DOUBLE``, or
       ``EXTENDED``). Sets the working precision of time steps, error control,
       and solver state vectors.
   * - ``SUNDIALS_SCALAR_TYPE``
     - Configure-time (global)
     - Scalar domain of ``sunscalartype`` (``REAL`` or ``COMPLEX``).
   * - ``SUN_PRECISION_WORKING``
     - Compile-time constant
     - The :c:type:`SUNPrecision` format ID matching the build's
       ``SUNDIALS_PRECISION`` and ``SUNDIALS_SCALAR_TYPE`` (for example,
       ``SUN_PRECISION_DOUBLE`` in a default ``DOUBLE`` / ``REAL`` build).
   * - ``SUNDIALS_PRECISIONS``
     - Configure-time (opt-in)
     - Semicolon-separated list of storage formats compiled into all
       multi-precision modules (default: ``WORKING``; pass ``ESSENTIAL`` for
       real and complex single/double up to ``SUNDIALS_PRECISION``).
   * - ``SUNDIALS_<MODULE>_PRECISIONS``
     - Configure-time (override)
     - Per-module override of ``SUNDIALS_PRECISIONS`` (for example,
       ``SUNDIALS_NVECTOR_SERIAL_PRECISIONS`` or
       ``SUNDIALS_SUNMATRIX_DENSE_PRECISIONS``). Empty inherits
       ``SUNDIALS_PRECISIONS``.

**Which solver inputs must stay in working precision?**

SUNDIALS time integrators and nonlinear solvers operate in
``SUN_PRECISION_WORKING``. Any vector that a package clones as a template or
combines directly with its internal state — including the state vector ``y``,
tolerance vectors (``abstol``), constraint vectors, DAE algebraic/differential
``id`` vectors, sensitivity vectors, and user output vectors — must use
``SUN_PRECISION_WORKING`` storage. Non-working storage formats are intended for
explicitly constructed mixed-precision vectors and matrices (such as narrower
storage buffers, mixed-precision matrix-vector products, or auxiliary
operator/Jacobian storage).

Configuring Precision Support
-----------------------------

Enable additional compiled storage formats at CMake configure time with
``SUNDIALS_PRECISIONS``. Pass ``ESSENTIAL`` to enable real and complex single
and double formats up to ``SUNDIALS_PRECISION`` across all supported modules
(for example, in a ``DOUBLE`` build:
``SINGLE;DOUBLE;COMPLEX_SINGLE;COMPLEX_DOUBLE``):

.. code-block:: bash

   cmake -S sundials -B build -DSUNDIALS_PRECISIONS=ESSENTIAL

Individual modules can override ``SUNDIALS_PRECISIONS`` when needed (an empty
value inherits ``SUNDIALS_PRECISIONS``):

* ``SUNDIALS_NVECTOR_SERIAL_PRECISIONS`` -- override formats for
  ``NVECTOR_SERIAL``.
* ``SUNDIALS_SUNMATRIX_DENSE_PRECISIONS`` -- override formats for
  ``SUNMATRIX_DENSE``.

Downstream CMake projects can inspect
``SUNDIALS_NVECTOR_SERIAL_COMPILED_PRECISIONS`` and
``SUNDIALS_SUNMATRIX_DENSE_COMPILED_PRECISIONS`` exported by
``SUNDIALSConfig.cmake``.

Constructing, Querying, and Converting Objects
----------------------------------------------

* **Check backend support at runtime:** :c:func:`N_VSupportsPrecision` and
  :c:func:`SUNMatSupportsPrecision` are local, non-collective capability queries
  that report whether an object's backend supports a given
  :c:type:`SUNPrecision` in the active SUNDIALS installation, without relying on
  backend-specific preprocessor macros or trial construction.

* **Create or clone at a chosen format:**

  - :c:func:`N_VNewWithPrecision_Serial`, :c:func:`N_VMakeWithPrecision_Serial`,
    and :c:func:`N_VCloneWithPrecision`
  - :c:func:`N_VCloneWithPrecisions_ManyVector` and
    :c:func:`N_VCloneWithPrecisions_MPIManyVector` (per-subvector precisions)
  - :c:func:`SUNDenseMatrixWithPrecision` and :c:func:`SUNMatCloneWithPrecision`

* **Query storage formats:** :c:func:`N_VGetPrecision` and
  :c:func:`SUNMatGetPrecision` return the :c:type:`SUNPrecision` format ID
  (or ``SUN_PRECISION_COMPOSITE`` for heterogeneous composite vectors). Look up
  format metadata via the :ref:`SUNContext precision registry
  <SUNDIALS.SUNContext.PrecisionRegistry>`.

* **Convert between compatible formats:** :c:func:`N_VConvert` and
  :c:func:`SUNMatConvert` convert between compiled widths and promote real data
  to complex storage. Complex-to-real projection is rejected with
  ``SUN_ERR_ARG_INCOMPATIBLE`` without modifying the destination.

Accessing Typed Data Pointers
-----------------------------

Legacy typed accessors (:c:func:`N_VGetArrayPointer`,
:c:func:`SUNDenseMatrix_Data`, :c:func:`SUNDenseMatrix_Column`) require
``SUN_PRECISION_WORKING`` storage. For any compiled storage format:

* **In C11:** use precision-checked type-generic accessors:

  .. code-block:: c

     float* x_data = NULL;
     float* A_data = NULL;
     float* col0   = NULL;
     N_VGetArrayPointerAs(x, &x_data);
     SUNMatGetDataAs(A, &A_data);
     SUNDenseMatrix_ColumnAs(A, 0, &col0);

  Explicit-precision forms (:c:func:`N_VGetArrayPointerForPrecision`,
  :c:func:`N_VGetDeviceArrayPointerForPrecision`,
  :c:func:`SUNMatGetDataForPrecision`,
  :c:func:`SUNDenseMatrix_ColumnForPrecision`) and untyped raw getters
  (:c:func:`N_VGetArrayPointerRaw`, :c:func:`SUNMatGetDataRaw`) are also
  available.

* **In C++17:** include ``<sundials/sundials_nvector.hpp>``,
  ``<sundials/sundials_matrix.hpp>``, or ``<sunmatrix/sunmatrix_dense.hpp>``
  and call ``sundials::GetArrayPointer<T>(v)``, ``sundials::GetData<T>(A)``, or
  ``sundials::GetDenseColumn<T>(A, j)``.

Always-Complex Operations and Error Handling
--------------------------------------------

The :ref:`always-complex vector <NVectors.Ops.Complex>` and
:ref:`matrix <SUNMatrix.Ops.Complex>` operations accept
:c:type:`SUNComplexCoefficient` by value (construct via ``SUNComplexCoeff`` or
the C11 ``SUNComplexCoeffFrom`` helper) in both REAL and COMPLEX builds.

All format guards and precision-API rejections are enforced and reported
through the :c:type:`SUNContext` error handler in both Debug and Release
builds. If an application intentionally recovers from an expected rejection
(such as ``SUN_ERR_ARG_INCOMPATIBLE``), drain the recorded status with
:c:func:`SUNContext_GetLastError` before calling subsequent SUNDIALS
constructors or destructors.

Minimal Example
---------------

See ``examples/nvector/mixed_precision/c_serial/nvec_mixed_precision_matvec.c``
for a complete runnable C11 example demonstrating runtime capability discovery,
mixed-precision Serial vectors, Dense matrix-vector products, precision-checked
pointers, and explicit conversion:

.. code-block:: c

   N_Vector x  = N_VNewWithPrecision_Serial(N, SUN_PRECISION_SINGLE, sunctx);
   N_Vector y  = N_VNewWithPrecision_Serial(N, SUN_PRECISION_DOUBLE, sunctx);
   SUNMatrix A = SUNDenseMatrixWithPrecision(N, N, SUN_PRECISION_SINGLE, sunctx);

   float* x_data = NULL;
   float* col0   = NULL;
   N_VGetArrayPointerAs(x, &x_data);
   SUNDenseMatrix_ColumnAs(A, 0, &col0);
   /* ... populate x_data and columns of A ... */

   SUNMatMatvec(A, x, y); /* mixed single A, single x -> double y */
   N_VConvert(y, x);      /* explicit double -> single conversion */
