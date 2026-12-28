/* -----------------------------------------------------------------
 * Programmer(s): Daniel Reynolds @ UMBC
 *                David Gardner @ LLNL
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
 * Lifecycle, cloning, printing, and accessors for SUNMATRIX_DENSE.
 * -----------------------------------------------------------------*/

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

#include <sundials/priv/sundials_context_impl.h>
#include <sundials/priv/sundials_errors_impl.h>

#include "sunmatrix_dense_impl.h"

#include "sunmatrix_dense_formats.hpp"

namespace dense = sundials::dense;
namespace sp    = sundials::precision;

namespace {

static_assert(sizeof(sunscalartype) ==
              sp::format_traits<SUN_PRECISION_WORKING>::bytes);

bool isWorking(SUNPrecision precision)
{
  if constexpr (dense::MultiFormat)
  {
    return precision == SUN_PRECISION_WORKING;
  }
  return true;
}

SUNErrCode storageLayout(sunindextype M, sunindextype N, SUNPrecision precision,
                         sunindextype& ldata, size_t& elem_bytes)
{
  if (M <= 0 || N <= 0) { return SUN_ERR_ARG_OUTOFRANGE; }

  elem_bytes = sizeof(sunscalartype);
  if (precision != SUN_PRECISION_WORKING)
  {
    if constexpr (!dense::MultiFormat) { return SUN_ERR_ARG_INCOMPATIBLE; }
    else
    {
      const auto err = sp::dispatch<dense::Formats>(
        precision,
        [&](auto id)
        {
          elem_bytes = sp::format_traits<id.value>::bytes;
          return SUN_SUCCESS;
        });
      if (err != SUN_SUCCESS) { return err; }
    }
  }

  constexpr auto max_idx =
    static_cast<std::uintmax_t>(std::numeric_limits<sunindextype>::max());
  constexpr auto max_sz =
    static_cast<std::uintmax_t>(std::numeric_limits<size_t>::max());
  const auto uM = static_cast<std::uintmax_t>(M);
  const auto uN = static_cast<std::uintmax_t>(N);
  if (uM > max_idx / uN || uM * uN > max_sz / elem_bytes)
  {
    return SUN_ERR_ARG_OUTOFRANGE;
  }
  ldata = M * N;
  return SUN_SUCCESS;
}

SUNMatrix create(sunindextype M, sunindextype N, SUNPrecision precision,
                 SUNContext sunctx)
{
  if (!sunctx) { return nullptr; }
  sunindextype ldata = 0;
  size_t elem_bytes  = 0;
  if (const auto err = storageLayout(M, N, precision, ldata, elem_bytes);
      err != SUN_SUCCESS)
  {
    char req_buf[32], msg[256];
    const char* err_msg = nullptr;
    if (err == SUN_ERR_ARG_INCOMPATIBLE)
    {
      std::snprintf(
        msg, sizeof(msg),
        "Requested Dense SUNMatrix storage precision %s is not compiled in "
        "(configure with -DSUNDIALS_PRECISIONS=... or "
        "-DSUNDIALS_SUNMATRIX_DENSE_PRECISIONS=...)",
        sp::blas::PrecisionName(sunctx, precision, req_buf, sizeof(req_buf)));
      err_msg = msg;
    }
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, err_msg, err, sunctx);
    return nullptr;
  }

  SUNMatrix A = SUNMatNewEmpty(sunctx);
  if (!A) { return nullptr; }
  denseInstallOps(A);

  auto* content = static_cast<SUNMatrixContent_Dense>(
    std::malloc(sizeof(struct SUNMatrixContent_Dense_)));
  if (!content)
  {
    SUNMatFreeEmpty(A);
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, nullptr,
                        SUN_ERR_MALLOC_FAIL, sunctx);
    return nullptr;
  }

  content->M         = M;
  content->N         = N;
  content->ldata     = ldata;
  content->data      = nullptr;
  content->cols      = nullptr;
  content->precision = precision;
  A->content         = content;

  content->data = std::calloc(static_cast<size_t>(ldata), elem_bytes);
  if (!content->data)
  {
    SUNMatDestroy_Dense(A);
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, nullptr,
                        SUN_ERR_MALLOC_FAIL, sunctx);
    return nullptr;
  }

  if (isWorking(precision))
  {
    auto* typed_data = static_cast<sunscalartype*>(content->data);
    content->cols    = static_cast<sunscalartype**>(
      std::malloc(static_cast<size_t>(N) * sizeof(sunscalartype*)));
    if (!content->cols)
    {
      SUNMatDestroy_Dense(A);
      SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, nullptr,
                          SUN_ERR_MALLOC_FAIL, sunctx);
      return nullptr;
    }
    for (sunindextype j = 0; j < N; ++j)
    {
      content->cols[j] = typed_data + j * M;
    }
  }

  return A;
}

bool requireWorkingAccess(SUNMatrix A, const char* fn)
{
  if (!dense::Policy::IsMine(A))
  {
    SUNHandleErrWithMsg(__LINE__, fn, __FILE__, nullptr, SUN_ERR_ARG_WRONGTYPE,
                        A ? A->sunctx : nullptr);
    return false;
  }
  if (!isWorking(dense::Precision(A)))
  {
    char work_buf[32], act_buf[32], msg[256];
    std::snprintf(
      msg, sizeof(msg),
      "%s requires %s (working) storage, but the dense matrix stores %s "
      "(use SUNMatGetDataAs, SUNDenseMatrix_ColumnAs, or SUNMatGetDataRaw)",
      fn,
      sp::blas::PrecisionName(A->sunctx, SUN_PRECISION_WORKING, work_buf,
                              sizeof(work_buf)),
      sp::blas::PrecisionName(A->sunctx, dense::Precision(A), act_buf,
                              sizeof(act_buf)));
    dense::Reject(A, fn, msg);
    return false;
  }
  return true;
}

} // namespace

extern "C" {

SUNPrecision denseGetPrecision(SUNMatrix A) { return dense::Precision(A); }

sunbooleantype denseSupportsPrecision(SUNMatrix, SUNPrecision precision)
{
  return sp::contains<dense::Formats>(precision) ? SUNTRUE : SUNFALSE;
}

SUNMatrix denseCloneWithPrecision(SUNMatrix A, SUNPrecision precision)
{
  if (!A || !A->content) { return nullptr; }
  return create(SM_CONTENT_D(A)->M, SM_CONTENT_D(A)->N, precision, A->sunctx);
}

void* denseGetDataRaw(SUNMatrix A)
{
  if (!A || !A->content) { return nullptr; }
  return dense::Policy::Data(A);
}

SUNMatrix SUNDenseMatrix(sunindextype M, sunindextype N, SUNContext sunctx)
{
  return create(M, N, SUN_PRECISION_WORKING, sunctx);
}

SUNMatrix SUNDenseMatrixWithPrecision(sunindextype M, sunindextype N,
                                      SUNPrecision precision, SUNContext sunctx)
{
  return create(M, N, precision, sunctx);
}

SUNMatrix SUNMatClone_Dense(SUNMatrix A)
{
  if (!A || !A->content) { return nullptr; }
  return create(SM_CONTENT_D(A)->M, SM_CONTENT_D(A)->N, dense::Precision(A),
                A->sunctx);
}

void SUNMatDestroy_Dense(SUNMatrix A)
{
  if (!A) { return; }
  if (auto* content = SM_CONTENT_D(A))
  {
    if (content->data) { std::free(content->data); }
    if (content->cols) { std::free(content->cols); }
    std::free(content);
    A->content = nullptr;
  }
  SUNMatFreeEmpty(A);
}

sunindextype SUNDenseMatrix_Rows(SUNMatrix A)
{
  SUNFunctionBegin(A->sunctx);
  SUNAssertNoRet(SUNMatGetID(A) == SUNMATRIX_DENSE, SUN_ERR_ARG_WRONGTYPE);
  return SM_CONTENT_D(A)->M;
}

sunindextype SUNDenseMatrix_Columns(SUNMatrix A)
{
  SUNFunctionBegin(A->sunctx);
  SUNAssertNoRet(SUNMatGetID(A) == SUNMATRIX_DENSE, SUN_ERR_ARG_WRONGTYPE);
  return SM_CONTENT_D(A)->N;
}

sunindextype SUNDenseMatrix_LData(SUNMatrix A)
{
  SUNFunctionBegin(A->sunctx);
  SUNAssertNoRet(SUNMatGetID(A) == SUNMATRIX_DENSE, SUN_ERR_ARG_WRONGTYPE);
  return SM_CONTENT_D(A)->ldata;
}

sunscalartype* SUNDenseMatrix_Data(SUNMatrix A)
{
  if (!requireWorkingAccess(A, __func__)) { return nullptr; }
  return static_cast<sunscalartype*>(SM_CONTENT_D(A)->data);
}

sunscalartype** SUNDenseMatrix_Cols(SUNMatrix A)
{
  if (!requireWorkingAccess(A, __func__)) { return nullptr; }
  return SM_CONTENT_D(A)->cols;
}

sunscalartype* SUNDenseMatrix_Column(SUNMatrix A, sunindextype j)
{
  if (!requireWorkingAccess(A, __func__)) { return nullptr; }
  return SM_CONTENT_D(A)->cols[j];
}

SUNErrCode SUNDenseMatrix_SetColumn(SUNMatrix A, sunindextype j,
                                    const sunscalartype* col)
{
  SUNContext ctx = A ? A->sunctx : nullptr;
  if (!A || !A->ops || !A->content || !col)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Invalid dense matrix or column pointer",
                        SUN_ERR_ARG_CORRUPT, ctx);
    return SUN_ERR_ARG_CORRUPT;
  }
  if (!dense::Policy::IsMine(A))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Matrix is not a SUNMATRIX_DENSE",
                        SUN_ERR_ARG_WRONGTYPE, ctx);
    return SUN_ERR_ARG_WRONGTYPE;
  }

  auto* content = SM_CONTENT_D(A);
  if (j < 0 || j >= content->N)
  {
    return dense::Reject(A, __func__, "Column index out of range",
                         SUN_ERR_ARG_OUTOFRANGE);
  }
  if (content->M <= 0) { return SUN_SUCCESS; }
  if (!content->data)
  {
    return dense::Reject(A, __func__, "Dense matrix has NULL data pointer",
                         SUN_ERR_ARG_CORRUPT);
  }

  const SUNPrecision actual = dense::Precision(A);
  if (isWorking(actual))
  {
    std::memcpy(content->cols[j], col,
                static_cast<size_t>(content->M) * sizeof(sunscalartype));
    return SUN_SUCCESS;
  }

  if constexpr (dense::MultiFormat)
  {
    const SUNErrCode err = sp::dispatch<dense::Formats>(
      actual,
      [&](auto id) -> SUNErrCode
      {
        using Traits      = sp::format_traits<id.value>;
        using StorageType = typename Traits::storage_type;
        if constexpr (sp::detail::is_complex<sunscalartype>::value &&
                      Traits::domain != SUN_PRECISION_DOMAIN_COMPLEX)
        {
          return SUN_ERR_ARG_INCOMPATIBLE;
        }
        else
        {
          auto* dst = static_cast<StorageType*>(content->data) +
                      static_cast<size_t>(j) * static_cast<size_t>(content->M);
          for (sunindextype i = 0; i < content->M; ++i)
          {
            Traits::store(dst + i, col[i]);
          }
          return SUN_SUCCESS;
        }
      });
    if (err != SUN_SUCCESS)
    {
      return dense::Reject(A, __func__,
                           "Incompatible storage format for "
                           "SUNDenseMatrix_SetColumn",
                           err);
    }
    return SUN_SUCCESS;
  }

  return dense::Reject(A, __func__,
                       "Non-working dense matrix format is not compiled in",
                       SUN_ERR_ARG_INCOMPATIBLE);
}

SUNErrCode SUNDenseMatrix_ColumnForPrecision(SUNMatrix A, sunindextype j,
                                             SUNPrecision precision,
                                             void** col_out)
{
  SUNContext ctx = A ? A->sunctx : nullptr;
  if (!col_out)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Output column pointer is NULL", SUN_ERR_ARG_CORRUPT,
                        ctx);
    return SUN_ERR_ARG_CORRUPT;
  }
  *col_out = nullptr;
  if (!A || !A->ops || !A->content)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Invalid dense matrix handle", SUN_ERR_ARG_CORRUPT, ctx);
    return SUN_ERR_ARG_CORRUPT;
  }
  if (!dense::Policy::IsMine(A))
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Matrix is not a SUNMATRIX_DENSE",
                        SUN_ERR_ARG_WRONGTYPE, ctx);
    return SUN_ERR_ARG_WRONGTYPE;
  }

  const auto* content       = SM_CONTENT_D(A);
  const SUNPrecision actual = dense::Precision(A);
  if (actual != precision)
  {
    char req_buf[32], act_buf[32], msg[224];
    std::snprintf(msg, sizeof(msg),
                  "SUNDenseMatrix_ColumnForPrecision requested %s storage, "
                  "but the dense matrix stores %s",
                  sp::blas::PrecisionName(ctx, precision, req_buf,
                                          sizeof(req_buf)),
                  sp::blas::PrecisionName(ctx, actual, act_buf,
                                          sizeof(act_buf)));
    return dense::Reject(A, __func__, msg, SUN_ERR_ARG_INCOMPATIBLE);
  }
  if (j < 0 || j >= content->N)
  {
    return dense::Reject(A, __func__, "Column index out of range",
                         SUN_ERR_ARG_OUTOFRANGE);
  }
  if (!content->data) { return SUN_SUCCESS; }

  size_t elem_bytes = sizeof(sunscalartype);
  if constexpr (dense::MultiFormat)
  {
    if (!isWorking(actual))
    {
      const auto err = sp::dispatch<dense::Formats>(
        actual,
        [&](auto id)
        {
          elem_bytes = sp::format_traits<id.value>::bytes;
          return SUN_SUCCESS;
        });
      if (err != SUN_SUCCESS) { return err; }
    }
  }
  *col_out = static_cast<char*>(content->data) +
             static_cast<size_t>(j) * static_cast<size_t>(content->M) *
               elem_bytes;
  return SUN_SUCCESS;
}

void SUNDenseMatrix_Print(SUNMatrix A, FILE* outfile)
{
  SUNFunctionBegin(A->sunctx);
  SUNAssertVoid(SUNMatGetID(A) == SUNMATRIX_DENSE, SUN_ERR_ARG_WRONGTYPE);

  const auto* content = SM_CONTENT_D(A);
  const void* raw     = dense::Policy::Data(A);
  const auto print    = [&](auto id)
  {
    using Traits           = sp::format_traits<id.value>;
    using StorageType      = typename Traits::storage_type;
    constexpr bool is_cplx = Traits::domain == SUN_PRECISION_DOMAIN_COMPLEX;
    const auto* ptr        = static_cast<const StorageType*>(raw);

    std::fprintf(outfile, "\n");
    for (sunindextype i = 0; i < content->M; ++i)
    {
      for (sunindextype j = 0; j < content->N; ++j)
      {
        const auto val =
          Traits::template load<StorageType>(ptr + j * content->M + i);
        if constexpr (id.value == SUN_PRECISION_WORKING)
        {
          if constexpr (is_cplx)
          {
            std::fprintf(outfile, SUN_FORMAT_E " + " SUN_FORMAT_E "I  ",
                         std::real(val), std::imag(val));
          }
          else { std::fprintf(outfile, SUN_FORMAT_E "  ", std::real(val)); }
        }
        else
        {
          using Part           = decltype(std::real(val));
          constexpr int digits = std::numeric_limits<Part>::max_digits10 - 1;
          std::fprintf(outfile, "% .*Le", digits,
                       static_cast<long double>(std::real(val)));
          if constexpr (is_cplx)
          {
            std::fprintf(outfile, " + % .*LeI", digits,
                         static_cast<long double>(std::imag(val)));
          }
          std::fprintf(outfile, "  ");
        }
      }
      std::fprintf(outfile, "\n");
    }
    return SUN_SUCCESS;
  };

  if constexpr (dense::MultiFormat)
  {
    if (!isWorking(content->precision))
    {
      sp::dispatch<dense::Formats>(content->precision, print);
      return;
    }
  }
  print(std::integral_constant<SUNPrecision, SUN_PRECISION_WORKING>{});
}

} // extern "C"
