..
   SUNDIALS Copyright Start
   Copyright (c) 2025-2026, Lawrence Livermore National Security,
   University of Maryland Baltimore County, and the SUNDIALS contributors.
   All rights reserved.

   See the top-level LICENSE and NOTICE files for details.

   SPDX-License-Identifier: BSD-3-Clause
   SUNDIALS Copyright End
   -----------------------------------------------------------------------------

.. _SourceCode.MixedPrecisionDesign:

Mixed-Precision Architecture and Design
=======================================

This page documents the motivation, architectural decisions, and extension
points behind SUNDIALS' runtime mixed-precision support across core types,
``N_Vector``, and ``SUNMatrix``. For user-facing configuration and API usage,
see :ref:`SUNDIALS.MixedPrecision`.

Goals and Guiding Principles
----------------------------

SUNDIALS' mixed-precision design is organized around three constraints:

#. **Two-tier developer experience.** Everyday solver and package developers
   continue writing ordinary C with ``sunrealtype``, ``sunscalartype``, and
   standard ``N_V*`` / ``SUNMat*`` calls. Vector and matrix backend developers
   express kernels as concise, RAJA/Kokkos-style lambdas. Only core engine
   maintainers need to understand the template dispatch, promotion rules, and
   storage-format plumbing that make runtime mixing work.
#. **Zero overhead for single-precision builds.** By default
   (``SUNDIALS_PRECISIONS=WORKING``), only ``SUN_PRECISION_WORKING`` is
   compiled. All multi-format dispatch tables, mixed-format tiling, and
   cross-precision checks are eliminated at compile time via ``if constexpr``,
   meeting a strict 1% performance gate against the pre-mixed-precision
   baseline (see ``benchmarks/performance/README.md``).
#. **Explicit, uniform runtime safety.** When multiple storage formats are
   compiled in, unsupported format combinations, complex-to-real projections,
   and nonzero imaginary coefficients targeting real storage are rejected
   consistently in both Debug and Release builds rather than causing silent
   narrowing or undefined behavior.

Key Design Decisions and Rationale
----------------------------------

Language Baseline: C11 and C++17
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

SUNDIALS requires a C11 compiler (Visual Studio 2019 16.8 / MSVC v1928 or
newer) and a C++17 compiler to build the library, while keeping the public API
strictly C-compatible so pure-C applications never need a C++ compiler:

* **Why C11:** ``_Generic`` enables type-safe C convenience macros
  (``SUNComplexCoeffFrom``, ``N_VGetArrayPointerAs``,
  ``N_VGetDeviceArrayPointerAs``) without forcing users to memorize
  per-precision function-name suffixes. (Optional C11 headers such as
  ``<stdatomic.h>`` and ``<threads.h>`` are avoided for portability.)
* **Why C++17:** ``if constexpr``, fold expressions, ``std::void_t``, and
  ``std::is_same_v`` allow the internal format traits and BLAS engines to
  eliminate multi-format machinery completely in working-only builds and keep
  per-operation boilerplate to a single lambda. C++20 is not required.

Format Identity, ``SUNContext`` Registry, and ``SUNComplexCoefficient``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **Tagged objects with ``SUNPrecision``:** Each multi-precision vector or
  matrix stores its runtime :c:type:`SUNPrecision` tag (``HALF``, ``BFLOAT16``,
  ``SINGLE``, ``DOUBLE``, ``EXTENDED``, ``COMPLEX_*``, ``COMPOSITE``, or
  user-registered IDs ``>= SUN_PRECISION_USER_MIN``).
* **Context-scoped registry:** Format descriptors live on :c:type:`SUNContext`
  rather than process-global mutable tables, avoiding initialization-order and
  thread-safety hazards across independent contexts.
* **``SUNComplexCoefficient``:** Always-complex operations
  (``N_VScaleComplex``, ``SUNMatScaleAddComplex``, etc.) pass scalar
  coefficients by value as ``struct { sunrealtype re; sunrealtype im; }``
  rather than ``suncomplextype``. This gives a single C/C++ ABI in *both*
  ``REAL`` and ``COMPLEX`` builds so real-working solvers can still manipulate
  complex-valued vectors and matrices when compiled in.

``SUNErrCode`` Out-Parameter ABI for Real Dot Products
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``nvdotprodreal`` and ``nvdotprodlocalreal`` were changed from returning
``sunrealtype`` to:

.. code-block:: c

   SUNErrCode (*nvdotprodreal)(N_Vector x, N_Vector y, sunrealtype* result);
   SUNErrCode (*nvdotprodlocalreal)(N_Vector x, N_Vector y, sunrealtype* result);

Returning ``sunrealtype`` previously had no clean way to report incompatible
vector formats or complex inputs passed to a real dot product without smuggling
failures through ``SUNContext`` last-error state or returning sentinel values.
The out-parameter ABI matches ``nvdotprod`` / ``nvdotprodlocal`` and allows
callers to use standard ``SUNCheckCall`` error propagation.

Opaque Content Structs and Removal of Element Macros
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``N_VectorContent_Serial`` and ``SUNMatrixContent_Dense`` were moved to
private implementation headers (``nvector_serial_impl.h``,
``sunmatrix_dense_impl.h``) with a single untyped ``void* data`` backing
pointer, and the element-indexing macros ``NV_Ith_S`` and ``SM_ELEMENT_D``
were removed (remaining ``NV_*_S`` and ``SM_*_D`` macros are deprecated
read-only shims):

* **Why opaque:** In a multi-format build, the underlying buffer may hold
  ``float``, ``double``, or complex elements rather than ``sunscalartype``.
  Exposing a typed ``sunscalartype* data`` field in a public struct either
  causes undefined behavior on non-working storage or forces split-brain dual
  pointers (``data`` vs ``raw_data``) that can drift out of sync.
* **Why remove ``NV_Ith_S`` / ``SM_ELEMENT_D``:** Per-element macros inside
  inner loops cannot validate storage precision without crippling performance,
  and silently misindex non-working buffers. Callers should fetch a typed
  pointer once outside the loop via ``N_VGetArrayPointer`` (working storage),
  ``N_VGetArrayPointerAs`` (C11), ``sundials::GetArrayPointer<T>`` (C++17), or
  ``SUNMatGetDataRaw``.

Uniform Debug and Release Error Enforcement (``SUNRequireMsg``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unlike ``SUNAssert`` (which compiles out when ``SUNDIALS_ENABLE_ERROR_CHECKS``
is ``OFF``), format guards, domain checks, and precision-API rejections use
``SUNRequireMsg`` (in ``include/sundials/priv/sundials_errors_impl.h``) or
``blas::RejectCtx``. Both always validate the condition and invoke
``SUNHandleErrWithMsg`` in Debug *and* Release builds so callers observe
consistent ``SUN_ERR_ARG_INCOMPATIBLE`` behavior regardless of build type.
Applications that intentionally catch and recover from a rejection must clear
the recorded status with :c:func:`SUNContext_GetLastError`.

CMake Configuration Model
^^^^^^^^^^^^^^^^^^^^^^^^^

``cmake/SundialsPrecisionOptions.cmake`` and ``cmake/SundialsSetupPrecision.cmake``
separate user intent from compiled backend support:

* **Master option with inheritance:** ``SUNDIALS_PRECISIONS`` (default
  ``WORKING``) sets the default format request list for all multi-precision
  modules (e.g., ``-DSUNDIALS_PRECISIONS=ESSENTIAL``). Per-module overrides
  (``SUNDIALS_NVECTOR_SERIAL_PRECISIONS``,
  ``SUNDIALS_SUNMATRIX_DENSE_PRECISIONS``) default to ``""`` (empty = inherit
  ``SUNDIALS_PRECISIONS``) rather than caching ``"WORKING"``, so reconfiguring
  an existing build directory with ``-DSUNDIALS_PRECISIONS=...`` propagates
  reliably without stale-cache surprises.
* **Working-precision ceiling:** Formats wider than ``SUNDIALS_PRECISION`` are
  rejected at configure time. (``QUAD`` is never accepted because ``QUAD`` is
  not a supported working precision.)
* **Request vs. compiled separation:** ``sundials_config.h`` distinguishes
  ``SUNDIALS_<BACKEND>_REQUEST_PRECISION_<FMT>`` from
  ``SUNDIALS_<BACKEND>_HAVE_PRECISION_<FMT>`` and defines
  ``SUNDIALS_<BACKEND>_MULTI_FORMAT`` only when more than one format is
  compiled. CMake also generates the private C++ header
  ``sundials_compiled_formats.hpp`` containing the centralized
  ``sundials::precision::compiled::<backend>`` ``format_list`` aliases so
  backends and linear solvers share a single source of truth without
  duplicating preprocessor format lists. Requesting an unimplemented format
  emits a configure warning rather than silently enabling broken code, and
  ``SUNDIALSConfig.cmake`` exports ``SUNDIALS_<BACKEND>_COMPILED_PRECISIONS``
  for downstream consumers.

MPI Collective Safety for Composite Vectors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All format and capability queries (``N_VGetPrecision``,
``N_VSupportsPrecision``, ``N_VSupportsScalar``, ``N_VSupportsDotProd``,
``SUNMatGetPrecision``, ``SUNMatSupportsPrecision``, ``sunCheckWorkingVector``)
are strictly rank-local and
never enter MPI collectives. Composite MPI vectors (``MPIManyVector``,
``MPIPlusX``) agree subvector counts, composite precision tags, and domain
metadata across their communicator once during construction/cloning. Multi-dot
and reduction routines avoid rank-divergent collective branches (such as taking
a single ``MPI_Allreduce`` on some ranks and per-subvector reductions on
others).

Engine Architecture
-------------------

The runtime mixed-precision arithmetic layer is split into four clean layers so
that backend implementations remain small and portable across CPU and GPU
targets:

.. code-block:: text

   +------------------------------------------------------------------------+
   | C ABI Module Entrypoints                                               |
   |   src/nvector/serial/nvector_serial_kernels.cpp  (thin C wrapper)      |
   |   src/sunmatrix/dense/sunmatrix_dense_kernels.cpp (matrix lambdas)     |
   +------------------------------------------------------------------------+
                                       |
                                       v
   +------------------------------------------------------------------------+
   | Shared Operation Definitions (Backend- & Device-Agnostic Lambdas)      |
   |   src/sundials/sundials_nvector_blas1_ops.hpp    (all N_Vector ops)    |
   +------------------------------------------------------------------------+
                                       |
                                       v
   +------------------------------------------------------------------------+
   | Validation, Dispatch, & Promotion Engines                              |
   |   src/sundials/sundials_blas1.hpp   (1D vector/matrix ops)             |
   |   src/sundials/sundials_blas2.hpp   (2D col-major matvec / matvec_t)   |
   |   src/sundials/sundials_blas_types.hpp (math helpers, WithLoc, errors) |
   +------------------------------------------------------------------------+
                                       |
                                       v
   +------------------------------------------------------------------------+
   | Pluggable Execution Policy (Exec)                                      |
   |   src/sundials/sundials_blas_exec_serial.hpp  (exec::Serial)           |
   |   (Future: exec::OpenMP, exec::Cuda, exec::Hip, exec::Sycl, ...)       |
   +------------------------------------------------------------------------+

How Dispatch and Promotion Work
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

#. **Zero-overhead single-format path:** When ``Policy::MultiFormat`` is
   ``false``, ``blas1::Engine`` dispatches directly to ``WorkingStorage`` via
   ``if constexpr`` with no runtime format inspection.
#. **Working-precision fast path in multi-format builds:** When
   ``Policy::MultiFormat`` is ``true``, ``blas1::Engine`` runs
   ``WorkingFastCheck<Policy>`` (checking ``IsMineFastWorking``, matching
   lengths, and non-null data without indirect vtable calls). If all operands
   are working-precision, execution stays inline on ``WorkingStorage``; mixed
   formats and errors branch to ``SUNDIALS_BLAS_NOINLINE`` slow paths so hot
   instruction caches stay compact.
#. **Compute-width promotion:** For mixed-format operands, the engine computes
   the promoted compute format using ``sp::compute_for<op_kind, Id>`` and
   ``sp::join`` (separating ``scalar_free`` operations like ``Copy``/``Abs``
   from ``scalar_carrying`` operations like ``LinearSum``/``Scale`` so narrow
   storage formats promote cleanly without premature rounding). Complex-to-real
   writes and nonzero imaginary coefficients targeting real destinations are
   rejected before any memory is modified.
#. **Uniform vs. mixed storage execution:**
   * If all operands share one compiled format, ``exec::Serial`` runs a direct
     loop (tiling narrow formats like half/bfloat16 in compute precision so
     accumulations do not round on every step).
   * If operands have mixed formats, ``exec::Serial`` streams cache-friendly
     tiles through ``RawReader`` / ``RawWriter`` adapters (1D dispatch per
     operand rather than :math:`O(F^k)` template instantiation blowup).
   * For BLAS-2 ``ColMajorMatvec``, mixed-format execution dispatches 1D on
     matrix ``A``'s storage format so the :math:`O(MN)` inner loop reads ``A``
     directly without per-column indirect calls or tile copies.
#. **Automatic call-site diagnostics:** Engine entrypoints accept
   ``blas::WithLoc<Handle>``, which uses C++17 compiler source-location
   builtins (``__builtin_FUNCTION``, ``__builtin_FILE``, ``__builtin_LINE``) to
   capture caller locations automatically without repeating ``__func__`` at
   every call site.
#. **FMA-friendly lambdas:** Operations that multiply and accumulate (such as
   ``LinearSum``, ``ScaleAdd``, and ``ColMajorMatvec``'s 3-argument
   ``mac_fn(acc, a_ij, x_j)``) keep ``*`` and ``+`` in a single C++ expression
   inside the lambda so compilers legally emit fused multiply-add instructions
   under default ``-ffp-contract=on``.

Extending Mixed-Precision Support
---------------------------------

Adding a New BLAS-1 or BLAS-2 Operation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Do not edit ``sundials_blas1.hpp`` or ``sundials_blas2.hpp`` to add a new
elementwise, reduction, or matrix-vector operation. Instead, compose one of the
existing engine primitives with a ``SUNDIALS_LAMBDA`` and ``blas::*`` math
helpers:

.. code-block:: cpp

   // Example: z[i] = abs(a * x[i] + b * y[i])
   Ops::transform_real(
     z,
     SUNDIALS_LAMBDA(auto a, auto x, auto b, auto y)
     { return blas::abs(a * x + b * y); },
     a, x, b, y);

   // Example: column-major y = A * x with fused multiply-accumulate
   Blas2::col_major_matvec(
     A, x, y,
     SUNDIALS_LAMBDA(auto acc, auto a_ij, auto x_j)
     { return acc + a_ij * x_j; });

Available BLAS-1 primitives in ``sundials_blas1.hpp``:

* **Writes:** ``transform``, ``transform_real``, ``transform_strided``,
  ``transform_if``
* **Reductions:** ``transform_reduce``, ``transform_reduce_final``,
  ``transform_reduce_if``
* **Fused write + reduce:** ``transform_and_reduce``,
  ``transform_and_reduce_real``
* **Multi-vector linear combinations:** ``linear_combination``,
  ``linear_combination_array``
* **Explicit format conversion:** ``convert``

Always use ``blas::abs``, ``blas::real``, ``blas::imag``, ``blas::conj``,
``blas::norm``, ``blas::sqrt``, and ``blas::make_pair`` instead of ``std::*``
so the same lambda compiles unchanged on both CPU and GPU execution policies.

Porting a Contiguous ``N_Vector`` or ``SUNMatrix`` Backend
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

#. **Register the backend in CMake:** Add the backend name to
   ``_SUNDIALS_PRECISION_BACKENDS`` in ``cmake/SundialsPrecisionOptions.cmake``,
   enable its compiled formats in ``cmake/SundialsSetupPrecision.cmake``, and
   export ``SUNDIALS_<BACKEND>_COMPILED_PRECISIONS`` in
   ``cmake/SUNDIALSConfig.cmake.in``.
#. **Make content opaque and add a ``precision`` field:** Move the content
   struct to a private ``*_impl.h`` header with a single ``void* data`` buffer
   and a ``SUNPrecision precision`` field. Enforce working-precision checks on
   legacy typed accessors.
#. **Define a thin ``Policy`` struct** (see
   ``src/nvector/serial/nvector_serial_formats.hpp`` and
   ``src/sunmatrix/dense/sunmatrix_dense_formats.hpp``): alias ``Formats`` and
   ``MultiFormat`` directly from the generated ``sundials_compiled_formats.hpp``
   and expose ``Handle``, ``ValidateInSingleFormat``,
   ``ShapeMismatchErr``, ``Context``, ``IsMine``, ``IsMineFastWorking``,
   ``Length`` (plus ``Rows`` / ``Cols`` / ``QueryPrecision`` for BLAS-2),
   ``ShapesMatch``, ``Data``, and ``Precision``.
#. **Reuse shared kernels:** For ``N_Vector`` backends, instantiate
   ``sundials::precision::nvector_ops::Ops<Policy, Exec>`` from
   ``src/sundials/sundials_nvector_blas1_ops.hpp`` and forward the C ABI slots
   to it. For ``SUNMatrix`` backends, call ``blas1::Engine<Policy, Exec>`` and
   ``blas2::Engine<Policy, Exec>``.
#. **Test and benchmark:** Add a ``test_<module>_formats`` unit test covering
   every compiled format pair, mixed arithmetic, conversion, and rejection
   cases, and verify the ``WORKING``-only 1% performance gate using
   ``benchmarks/performance/compare.py``.

Implementing a New Execution Policy (``Exec``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To target a new execution space (such as OpenMP, CUDA, HIP, or SYCL) without
duplicating validation, promotion, or kernel lambdas, provide an ``Exec``
struct implementing the same interface as ``exec::Serial`` in
``src/sundials/sundials_blas_exec_serial.hpp``:

* Nested storage adapters ``DirectStorage<Policy, Id, Compute>`` and
  ``MixedStorage<Policy, Id>``
* BLAS-1 execution hooks: ``Transform``, ``TransformStrided``, ``TransformIf``,
  ``TransformAndReduce``, ``TransformReduce``, ``TransformReduceIf``,
  ``LinearCombination``, ``Convert``
* BLAS-2 execution hooks: ``HasVectorData``, ``VectorData``, ``ColMajorMatvec``
* Optional ``Policy::ExecContext(Handle)`` hook (e.g., to pass a CUDA/HIP
  stream or execution policy through to the ``Exec`` methods)

Because all kernel lambdas are annotated with ``SUNDIALS_LAMBDA`` and use
``blas::*`` helpers, plugging a new ``Exec`` into ``nvector_ops::Ops<Policy,
Exec>`` immediately brings up the entire ``N_Vector`` operation suite on the
new execution space.
