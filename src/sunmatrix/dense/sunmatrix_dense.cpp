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
    const char* msg = nullptr;
    if (err == SUN_ERR_ARG_INCOMPATIBLE)
    {
      msg = dense::MultiFormat
              ? "Requested Dense SUNMatrix storage precision is not compiled "
                "in (configure SUNDIALS_SUNMATRIX_DENSE_PRECISIONS)"
              : "Dense SUNMatrix requires working precision storage";
    }
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, msg, err, sunctx);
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
  content->raw_data  = nullptr;
  content->precision = precision;
  A->content         = content;

  content->raw_data = std::calloc(static_cast<size_t>(ldata), elem_bytes);
  if (!content->raw_data)
  {
    SUNMatDestroy_Dense(A);
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, nullptr,
                        SUN_ERR_MALLOC_FAIL, sunctx);
    return nullptr;
  }

  if (isWorking(precision))
  {
    content->data = static_cast<sunscalartype*>(content->raw_data);
    content->cols = static_cast<sunscalartype**>(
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
      content->cols[j] = content->data + j * M;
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
    dense::Reject(A, fn, "Legacy dense matrix access requires working precision");
    return false;
  }
  return true;
}

} // namespace

extern "C" {

SUNPrecision denseGetPrecision(SUNMatrix A) { return dense::Precision(A); }

SUNMatrix denseCloneWithPrecision(SUNMatrix A, SUNPrecision precision)
{
  if (!A || !A->content) { return nullptr; }
  return create(SM_ROWS_D(A), SM_COLUMNS_D(A), precision, A->sunctx);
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
  return create(SM_ROWS_D(A), SM_COLUMNS_D(A), dense::Precision(A), A->sunctx);
}

void SUNMatDestroy_Dense(SUNMatrix A)
{
  if (!A) { return; }
  if (auto* content = SM_CONTENT_D(A))
  {
    void* buf = content->raw_data ? content->raw_data
                                  : static_cast<void*>(content->data);
    if (buf) { std::free(buf); }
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
  return SM_ROWS_D(A);
}

sunindextype SUNDenseMatrix_Columns(SUNMatrix A)
{
  SUNFunctionBegin(A->sunctx);
  SUNAssertNoRet(SUNMatGetID(A) == SUNMATRIX_DENSE, SUN_ERR_ARG_WRONGTYPE);
  return SM_COLUMNS_D(A);
}

sunindextype SUNDenseMatrix_LData(SUNMatrix A)
{
  SUNFunctionBegin(A->sunctx);
  SUNAssertNoRet(SUNMatGetID(A) == SUNMATRIX_DENSE, SUN_ERR_ARG_WRONGTYPE);
  return SM_LDATA_D(A);
}

sunscalartype* SUNDenseMatrix_Data(SUNMatrix A)
{
  if (!requireWorkingAccess(A, __func__)) { return nullptr; }
  return SM_DATA_D(A);
}

sunscalartype** SUNDenseMatrix_Cols(SUNMatrix A)
{
  if (!requireWorkingAccess(A, __func__)) { return nullptr; }
  return SM_COLS_D(A);
}

sunscalartype* SUNDenseMatrix_Column(SUNMatrix A, sunindextype j)
{
  if (!requireWorkingAccess(A, __func__)) { return nullptr; }
  return SM_COLUMN_D(A, j);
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
