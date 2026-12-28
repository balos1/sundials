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
 * -----------------------------------------------------------------
 * Multi-precision dense LU factorization (GETRF) and triangular solve
 * (GETRS) kernels for SUNLINSOL_DENSE.
 * -----------------------------------------------------------------*/

#include <sundials/sundials_config.h>

#ifdef SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT

#include <cstring>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include <sundials/priv/sundials_errors_impl.h>
#include <sundials/sundials_errors.h>
#include <sundials/sundials_precision.hpp>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>

#include "sundials_blas_types.hpp"
#include "sundials_compiled_formats.hpp"

namespace {

namespace sp   = sundials::precision;
namespace blas = sundials::precision::blas;

using DenseFormats = sp::compiled::sunmatrix_dense;

template<class RealT>
inline bool isFiniteReal(RealT v)
{
  return (v - v) == RealT{0};
}

template<class T>
sunindextype denseGETRF(T* a, sunindextype m, sunindextype n, sunindextype* p)
{
  const T zero{0};
  const T one{1};

  for (sunindextype k = 0; k < n; ++k)
  {
    T* col_k = a + k * m;

    /* Partial pivoting: find largest magnitude entry at or below diagonal
       while detecting any non-finite (Inf/NaN) entry in the active column. */
    sunindextype l = k;
    auto max_val   = blas::abs(col_k[k]);
    auto residue   = max_val - max_val; /* 0 unless an entry is not finite */
    for (sunindextype i = k + 1; i < m; ++i)
    {
      const auto val = blas::abs(col_k[i]);
      residue += val - val;
      if (val > max_val)
      {
        max_val = val;
        l       = i;
      }
    }
    p[k] = l;

    if (residue != decltype(residue){0} || col_k[l] == zero) { return k + 1; }

    /* Swap rows k and l across all columns */
    if (l != k)
    {
      for (sunindextype j = 0; j < n; ++j)
      {
        T* col_j = a + j * m;
        std::swap(col_j[l], col_j[k]);
      }
    }

    /* Scale multipliers below diagonal in column k */
    const T mult = one / col_k[k];
    if (!isFiniteReal(blas::abs(mult))) { return k + 1; }
    for (sunindextype i = k + 1; i < m; ++i) { col_k[i] *= mult; }

    /* Trailing submatrix rank-1 update */
    for (sunindextype j = k + 1; j < n; ++j)
    {
      T* col_j     = a + j * m;
      const T a_kj = col_j[k];
      if (a_kj != zero)
      {
        for (sunindextype i = k + 1; i < m; ++i) { col_j[i] -= a_kj * col_k[i]; }
      }
    }
  }

  return 0;
}

template<class MatT, class VecT>
SUNErrCode denseGETRS(const MatT* a, sunindextype n, const sunindextype* p,
                      VecT* b)
{
  if (n <= 0) { return SUN_SUCCESS; }
  for (sunindextype k = 0; k < n; ++k)
  {
    if (p[k] < 0 || p[k] >= n) { return SUN_ERR_ARG_CORRUPT; }
  }

  auto to_vec = [](MatT v) -> VecT
  {
    if constexpr (std::is_same_v<MatT, VecT>) { return v; }
    else if constexpr (sp::detail::is_complex<VecT>::value)
    {
      using Part = typename VecT::value_type;
      if constexpr (sp::detail::is_complex<MatT>::value)
      {
        return VecT{static_cast<Part>(v.real()), static_cast<Part>(v.imag())};
      }
      else { return VecT{static_cast<Part>(v), Part{0}}; }
    }
    else { return static_cast<VecT>(v); }
  };

  /* Apply row permutations */
  for (sunindextype k = 0; k < n; ++k)
  {
    const sunindextype pk = p[k];
    if (pk != k) { std::swap(b[k], b[pk]); }
  }

  /* Solve L * y = P * b */
  for (sunindextype k = 0; k < n - 1; ++k)
  {
    const MatT* col_k = a + k * n;
    const VecT bk     = b[k];
    for (sunindextype i = k + 1; i < n; ++i) { b[i] -= to_vec(col_k[i]) * bk; }
  }

  /* Solve U * x = y */
  for (sunindextype k = n - 1; k > 0; --k)
  {
    const MatT* col_k = a + k * n;
    b[k] /= to_vec(col_k[k]);
    const VecT bk = b[k];
    for (sunindextype i = 0; i < k; ++i) { b[i] -= to_vec(col_k[i]) * bk; }
  }
  b[0] /= to_vec(a[0]);
  return SUN_SUCCESS;
}

template<class DstT>
SUNErrCode copyConvertVector(const void* src_data, SUNPrecision src_prec,
                             DstT* dst_data, sunindextype n)
{
  return sp::dispatch<blas::AllBuiltinStorageFormats>(
    src_prec,
    [&](auto src_tag) -> SUNErrCode
    {
      using SrcTraits = sp::format_traits<decltype(src_tag)::value>;
      using SrcT      = typename SrcTraits::storage_type;
      if constexpr (!sp::detail::is_complex<DstT>::value &&
                    SrcTraits::domain == SUN_PRECISION_DOMAIN_COMPLEX)
      {
        return SUN_ERR_ARG_INCOMPATIBLE;
      }
      else
      {
        const auto* src = static_cast<const SrcT*>(src_data);
        if constexpr (std::is_same_v<SrcT, DstT>)
        {
          std::memcpy(dst_data, src, static_cast<size_t>(n) * sizeof(DstT));
        }
        else
        {
          for (sunindextype i = 0; i < n; ++i)
          {
            dst_data[i] = SrcTraits::template load<DstT>(src + i);
          }
        }
        return SUN_SUCCESS;
      }
    });
}

bool isCompiledDenseFormat(SUNPrecision p)
{
  return sp::dispatch<DenseFormats>(p, [](auto) { return SUN_SUCCESS; }) ==
         SUN_SUCCESS;
}

bool isBuiltinVectorFormat(SUNPrecision p)
{
  return sp::dispatch<blas::AllBuiltinStorageFormats>(
           p, [](auto) { return SUN_SUCCESS; }) == SUN_SUCCESS;
}

} // namespace

extern "C" {

SUNErrCode sunLinSolDenseCheckCreateFormats(SUNContext sunctx, N_Vector y,
                                            SUNMatrix A)
{
  const SUNPrecision prec_A = SUNMatGetPrecision(A);
  const SUNPrecision prec_y = N_VGetPrecision(y);
  if (!isCompiledDenseFormat(prec_A) || !isBuiltinVectorFormat(prec_y))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Dense solver requires compiled dense matrix and "
                        "supported vector storage",
                        SUN_ERR_ARG_INCOMPATIBLE, sunctx);
    return SUN_ERR_ARG_INCOMPATIBLE;
  }
  if (blas::IsComplexPrecision(sunctx, prec_A) &&
      !blas::IsComplexPrecision(sunctx, prec_y))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Complex dense matrix requires complex vector storage",
                        SUN_ERR_ARG_INCOMPATIBLE, sunctx);
    return SUN_ERR_ARG_INCOMPATIBLE;
  }
  return SUN_SUCCESS;
}

int sunLinSolDenseSetupMP(SUNLinearSolver S, SUNMatrix A, sunindextype* pivots,
                          sunindextype* last_flag)
{
  const SUNPrecision prec_A = SUNMatGetPrecision(A);
  if (!isCompiledDenseFormat(prec_A))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Dense setup requires compiled dense matrix storage",
                        SUN_ERR_ARG_INCOMPATIBLE, S->sunctx);
    return SUN_ERR_ARG_INCOMPATIBLE;
  }

  const sunindextype M = SUNDenseMatrix_Rows(A);
  const sunindextype N = SUNDenseMatrix_Columns(A);
  if (M < 0 || N < 0 || M != N)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Dense setup requires a square matrix",
                        SUN_ERR_ARG_DIMSMISMATCH, S->sunctx);
    return SUN_ERR_ARG_DIMSMISMATCH;
  }
  if (M == 0)
  {
    *last_flag = SUN_SUCCESS;
    return SUN_SUCCESS;
  }

  void* data = SUNMatGetDataRaw(A);
  if (!data)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Dense matrix has NULL backing data",
                        SUN_ERR_ARG_CORRUPT, S->sunctx);
    return SUN_ERR_ARG_CORRUPT;
  }

  sunindextype flag = 0;
  const SUNErrCode err = sp::dispatch_known<DenseFormats>(
    prec_A,
    [&](auto a_tag) -> SUNErrCode
    {
      using MatT = typename sp::format_traits<decltype(a_tag)::value>::storage_type;
      flag       = denseGETRF<MatT>(static_cast<MatT*>(data), M, N, pivots);
      return SUN_SUCCESS;
    });
  if (err != SUN_SUCCESS) { return err; }

  *last_flag = flag;
  return flag > 0 ? SUNLS_LUFACT_FAIL : SUN_SUCCESS;
}

int sunLinSolDenseSolveMP(SUNLinearSolver S, SUNMatrix A, N_Vector x,
                          N_Vector b, const sunindextype* pivots)
{
  const SUNPrecision prec_A = SUNMatGetPrecision(A);
  const SUNPrecision prec_x = N_VGetPrecision(x);
  const SUNPrecision prec_b = N_VGetPrecision(b);

  if (!isCompiledDenseFormat(prec_A) || !isBuiltinVectorFormat(prec_x) ||
      !isBuiltinVectorFormat(prec_b))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Dense solve requires compiled dense matrix and "
                        "supported vector storage",
                        SUN_ERR_ARG_INCOMPATIBLE, S->sunctx);
    return SUN_ERR_ARG_INCOMPATIBLE;
  }

  if (!blas::IsComplexPrecision(S->sunctx, prec_x) &&
      (blas::IsComplexPrecision(S->sunctx, prec_A) ||
       blas::IsComplexPrecision(S->sunctx, prec_b)))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Complex dense solve requires complex solution vector "
                        "storage",
                        SUN_ERR_ARG_INCOMPATIBLE, S->sunctx);
    return SUN_ERR_ARG_INCOMPATIBLE;
  }

  const sunindextype N = SUNDenseMatrix_Rows(A);
  if (N < 0 || SUNDenseMatrix_Columns(A) != N)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Dense solve requires a square matrix",
                        SUN_ERR_ARG_DIMSMISMATCH, S->sunctx);
    return SUN_ERR_ARG_DIMSMISMATCH;
  }
  if (N == 0) { return SUN_SUCCESS; }

  for (sunindextype k = 0; k < N; ++k)
  {
    if (pivots[k] < 0 || pivots[k] >= N)
    {
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                          "Dense solve pivot index is out of range",
                          SUN_ERR_ARG_CORRUPT, S->sunctx);
      return SUN_ERR_ARG_CORRUPT;
    }
  }

  const void* a_data = SUNMatGetDataRaw(A);
  void* x_data       = N_VGetArrayPointerRaw(x);
  const void* b_data = N_VGetArrayPointerRaw(b);
  if (!a_data || !x_data || !b_data)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Dense solve received NULL matrix or vector data",
                        SUN_ERR_ARG_CORRUPT, S->sunctx);
    return SUN_ERR_ARG_CORRUPT;
  }

  try
  {
    return sp::dispatch_known<DenseFormats>(
      prec_A,
      [&](auto a_tag) -> SUNErrCode
      {
        using MatTraits = sp::format_traits<decltype(a_tag)::value>;
        using MatT      = typename MatTraits::storage_type;

        return sp::dispatch_known<blas::AllBuiltinStorageFormats>(
          prec_x,
          [&](auto x_tag) -> SUNErrCode
          {
            constexpr SUNPrecision x_id = decltype(x_tag)::value;
            using XTraits               = sp::format_traits<x_id>;
            using XStorageT             = typename XTraits::storage_type;
            using XComputeT =
              sp::compute_type<sp::compute_for<sp::op_kind::scalar_carrying, x_id>>;

            if constexpr (MatTraits::domain == SUN_PRECISION_DOMAIN_COMPLEX &&
                          XTraits::domain == SUN_PRECISION_DOMAIN_REAL)
            {
              return SUN_ERR_ARG_INCOMPATIBLE;
            }
            else
            {
              const auto* a_ptr = static_cast<const MatT*>(a_data);
              if constexpr (std::is_same_v<XStorageT, XComputeT>)
              {
                auto* x_ptr = static_cast<XStorageT*>(x_data);
                if (x != b)
                {
                  const auto err =
                    copyConvertVector<XStorageT>(b_data, prec_b, x_ptr, N);
                  if (err != SUN_SUCCESS) { return err; }
                }
                return denseGETRS<MatT, XStorageT>(a_ptr, N, pivots, x_ptr);
              }
              else
              {
                /* Narrow vector storage (e.g. HALF/BFLOAT16): solve in compute
                   precision and round once on store. */
                std::vector<XComputeT> work(static_cast<size_t>(N));
                const auto err =
                  copyConvertVector<XComputeT>(b_data, prec_b, work.data(), N);
                if (err != SUN_SUCCESS) { return err; }
                const auto solve_err =
                  denseGETRS<MatT, XComputeT>(a_ptr, N, pivots, work.data());
                if (solve_err != SUN_SUCCESS) { return solve_err; }
                auto* x_ptr = static_cast<XStorageT*>(x_data);
                for (sunindextype i = 0; i < N; ++i)
                {
                  XTraits::store(x_ptr + i, work[static_cast<size_t>(i)]);
                }
                return SUN_SUCCESS;
              }
            }
          });
      });
  }
  catch (const std::bad_alloc&)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Dense solve workspace allocation failed",
                        SUN_ERR_MALLOC_FAIL, S->sunctx);
    return SUN_ERR_MALLOC_FAIL;
  }
  catch (...)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Unexpected exception in dense solve", SUN_ERR_GENERIC,
                        S->sunctx);
    return SUN_ERR_GENERIC;
  }
}

} // extern "C"

#endif /* SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT */
