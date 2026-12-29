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
 * Thin CUDA NVECTOR backend policy plugging into
 * sundials_nvector_blas1_ops.hpp + exec::Cuda for both working-only
 * and multi-precision builds.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_NVECTOR_CUDA_FORMATS_CUH
#define SUNDIALS_NVECTOR_CUDA_FORMATS_CUH

#include <algorithm>
#include <limits>

#include "nvector_cuda_impl.h"

#include "sundials_blas_exec_cuda.cuh"
#include "sundials_compiled_formats.hpp"
#include "sundials_nvector_blas1_ops.hpp"

namespace sundials::nvec_cuda {

namespace sp   = sundials::precision;
namespace exec = sundials::precision::exec;

using Formats                     = sp::compiled::nvector_cuda;
inline constexpr bool MultiFormat = sp::compiled::nvector_cuda_multi_format;

struct Policy
{
  using Handle                                 = N_Vector;
  using Formats                                = nvec_cuda::Formats;
  static constexpr bool MultiFormat            = nvec_cuda::MultiFormat;
  static constexpr bool ValidateInSingleFormat = false;
  static constexpr SUNErrCode ShapeMismatchErr = SUN_ERR_ARG_INCOMPATIBLE;

  static SUNContext Context(N_Vector v) { return v ? v->sunctx : nullptr; }

  static bool IsMine(N_Vector v)
  {
    return v && v->content && v->ops && v->ops->nvgetvectorid &&
           (v->ops->nvgetvectorid == nvGetVectorID_CudaImpl ||
            v->ops->nvgetvectorid(v) == SUNDIALS_NVEC_CUDA);
  }

  static bool IsMineFastWorking(N_Vector v)
  {
    return v && v->content && NVEC_CUDA_CONTENT(v)->priv && v->ops &&
           v->ops->nvgetvectorid == nvGetVectorID_CudaImpl &&
           NVEC_CUDA_PRIVATE(v)->precision == SUN_PRECISION_WORKING;
  }

  static sunindextype Length(N_Vector v) { return NVEC_CUDA_CONTENT(v)->length; }

  static bool ShapesMatch(N_Vector a, N_Vector b)
  {
    return Length(a) == Length(b);
  }

  static void* Data(N_Vector v)
  {
    return NVEC_CUDA_CONTENT(v)->device_data
             ? NVEC_CUDA_CONTENT(v)->device_data->ptr
             : nullptr;
  }

  static SUNPrecision Precision(N_Vector v)
  {
    return NVEC_CUDA_CONTENT(v)->priv ? NVEC_CUDA_PRIVATE(v)->precision
                                      : SUN_PRECISION_WORKING;
  }

  static exec::CudaExecContext ExecContext(N_Vector v)
  {
    exec::CudaExecContext ctx{};
    if (!v || !v->content) { return ctx; }
    ctx.sunctx        = v->sunctx;
    ctx.scratch_owner = v;
    ctx.scratch       = nvScratch_CudaImpl;
    const auto* vc    = NVEC_CUDA_CONTENT(v);
    const size_t n = vc->length > 0 ? static_cast<size_t>(vc->length) : 0;

    if (vc->stream_exec_policy)
    {
      if (const cudaStream_t* s = vc->stream_exec_policy->stream())
      {
        ctx.stream = *s;
      }
      const size_t b = vc->stream_exec_policy->blockSize(n);
      if (b > 0 && b <= static_cast<size_t>(exec::cuda_detail::kMaxBlockSize))
      {
        ctx.block_size = static_cast<int>(b);
      }
      if (n > 0)
      {
        const size_t g = vc->stream_exec_policy->gridSize(n, b);
        if (g > 0)
        {
          ctx.max_blocks =
            g > static_cast<size_t>(std::numeric_limits<int>::max())
              ? std::numeric_limits<int>::max()
              : static_cast<int>(g);
        }
      }
    }

    if (vc->reduce_exec_policy)
    {
      if (const cudaStream_t* s = vc->reduce_exec_policy->stream())
      {
        ctx.reduce_stream     = *s;
        ctx.has_reduce_stream = true;
      }
#ifdef SUNDIALS_ENABLE_THRUST_REDUCTIONS
      ctx.use_thrust_reductions = vc->reduce_exec_policy->usesThrust();
#endif
      // ThrustExecPolicy reports dummy grid/block sizes; preserve default
      // multi-block parameters for any mixed-precision block-reduce fallback.
      if (!ctx.use_thrust_reductions)
      {
        const size_t rb = vc->reduce_exec_policy->blockSize(n);
        if (rb > 0 && rb <= static_cast<size_t>(exec::cuda_detail::kMaxBlockSize))
        {
          ctx.reduce_block_size = static_cast<int>(rb);
        }
        if (n > 0)
        {
          const size_t rg = vc->reduce_exec_policy->gridSize(n, rb);
          if (rg > 0)
          {
            ctx.reduce_max_blocks = static_cast<int>(
              std::min<size_t>(rg, static_cast<size_t>(
                                     exec::cuda_detail::kDefaultMaxBlocks)));
          }
        }
      }
    }

    return ctx;
  }
};

using KernelOps = sundials::precision::nvector_ops::Ops<Policy, exec::Cuda>;

} // namespace sundials::nvec_cuda

#endif /* SUNDIALS_NVECTOR_CUDA_FORMATS_CUH */
