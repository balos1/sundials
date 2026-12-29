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
 * Shared CUDA/HIP/SYCL stream, event-timer, and N_Vector policy helpers.
 * Define BENCH_GPU_CUDA, BENCH_GPU_HIP, or BENCH_GPU_SYCL before including.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_BENCH_GPU_HPP
#define SUNDIALS_BENCH_GPU_HPP

#include <cstdio>

#include "bench_common.h"

#if defined(BENCH_GPU_CUDA)
#include <cuda_runtime.h>
#include <nvector/nvector_cuda.h>
#elif defined(BENCH_GPU_HIP)
#include <hip/hip_runtime.h>
#include <nvector/nvector_hip.h>
#elif defined(BENCH_GPU_SYCL)
#include <chrono>
#include <nvector/nvector_sycl.h>
#include <optional>
#include <sycl/sycl.hpp>
#else
#error \
  "Define BENCH_GPU_CUDA, BENCH_GPU_HIP, or BENCH_GPU_SYCL before including bench_gpu.hpp."
#endif

namespace sundials_bench {

enum class BenchGpuPolicy
{
  Atomic,
  Block,
  Thrust
};

#if defined(BENCH_GPU_SYCL)
using bench_stream_t = ::sycl::queue*;

struct BenchGpuStream
{
  std::optional<::sycl::queue> queue;
  bench_stream_t stream = nullptr;
  mutable std::chrono::steady_clock::time_point start_tp{};
  bool valid = false;

  BenchGpuStream()
  {
    try
    {
#if SYCL_LANGUAGE_VERSION >= 2020 && !defined(SUNDIALS_SYCL_2020_UNSUPPORTED)
      queue.emplace(::sycl::gpu_selector_v,
                    ::sycl::property_list{::sycl::property::queue::in_order{}});
#else
      ::sycl::gpu_selector selector;
      queue.emplace(selector,
                    ::sycl::property_list{::sycl::property::queue::in_order{}});
#endif
      stream = &(*queue);
      valid  = true;
    }
    catch (const ::sycl::exception& e)
    {
      std::fprintf(stderr, "SYCL queue creation failed: %s\n", e.what());
      valid = false;
    }
  }

  ~BenchGpuStream() = default;

  BenchGpuStream(const BenchGpuStream&)            = delete;
  BenchGpuStream& operator=(const BenchGpuStream&) = delete;

  bool sync() const
  {
    if (!valid || stream == nullptr) { return false; }
    try
    {
      stream->wait_and_throw();
      return true;
    }
    catch (const ::sycl::exception& e)
    {
      std::fprintf(stderr, "SYCL wait_and_throw failed: %s\n", e.what());
      return false;
    }
  }

  bool record_start() const
  {
    if (!valid || stream == nullptr) { return false; }
    start_tp = std::chrono::steady_clock::now();
    return true;
  }

  bool elapsed_seconds(double* out) const
  {
    if (!sync()) { return false; }
    const auto end_tp = std::chrono::steady_clock::now();
    *out = std::chrono::duration<double>(end_tp - start_tp).count();
    return true;
  }
};

inline N_Vector bench_gpu_create_vector(sunindextype length,
                                        BenchGpuPolicy policy,
                                        sunbooleantype use_fused,
                                        bench_stream_t stream, SUNContext ctx)
{
  /* NVECTOR_SYCL only provides BlockReduceExecPolicy (no Atomic/Thrust). */
  if (stream == nullptr || policy != BenchGpuPolicy::Block) { return nullptr; }
  N_Vector x = N_VNew_Sycl(length, stream, ctx);
  if (x == nullptr) { return nullptr; }
  SUNSyclThreadDirectExecPolicy stream_policy(256);
  SUNSyclBlockReduceExecPolicy block_policy(256, 0);
  if (N_VSetKernelExecPolicy_Sycl(x, &stream_policy, &block_policy) !=
        SUN_SUCCESS ||
      N_VEnableFusedOps_Sycl(x, use_fused) != SUN_SUCCESS)
  {
    N_VDestroy(x);
    return nullptr;
  }
  return x;
}

inline bool bench_gpu_read_first_scalar(N_Vector v, bench_stream_t stream,
                                        sunscalartype* out)
{
  const auto* dptr =
    static_cast<const sunscalartype*>(N_VGetDeviceArrayPointer(v));
  if (stream == nullptr || dptr == nullptr) { return false; }
  try
  {
    stream->memcpy(out, dptr, sizeof(*out)).wait_and_throw();
    return true;
  }
  catch (const ::sycl::exception& e)
  {
    std::fprintf(stderr, "SYCL memcpy failed: %s\n", e.what());
    return false;
  }
}

#else

#if defined(BENCH_GPU_CUDA)
using bench_stream_t  = cudaStream_t;
using bench_event_t   = cudaEvent_t;
using bench_gpu_err_t = cudaError_t;
#define BENCH_GPU_SUCCESS            cudaSuccess
#define BENCH_GPU_ERR_STR(e)         cudaGetErrorString(e)
#define BENCH_STREAM_NONBLOCKING     cudaStreamNonBlocking
#define BENCH_MEMCPY_D2H             cudaMemcpyDeviceToHost
#define BENCH_STREAM_CREATE(s, f)    cudaStreamCreateWithFlags((s), (f))
#define BENCH_STREAM_DESTROY(s)      cudaStreamDestroy(s)
#define BENCH_STREAM_SYNC(s)         cudaStreamSynchronize(s)
#define BENCH_EVENT_CREATE(e)        cudaEventCreate(e)
#define BENCH_EVENT_DESTROY(e)       cudaEventDestroy(e)
#define BENCH_EVENT_RECORD(e, s)     cudaEventRecord((e), (s))
#define BENCH_EVENT_SYNC(e)          cudaEventSynchronize(e)
#define BENCH_EVENT_ELAPSED(m, a, b) cudaEventElapsedTime((m), (a), (b))
#define BENCH_MEMCPY_ASYNC(d, s, n, k, st) \
  cudaMemcpyAsync((d), (s), (n), (k), (st))
#define BENCH_GET_LAST_ERROR() cudaGetLastError()
#else
using bench_stream_t  = hipStream_t;
using bench_event_t   = hipEvent_t;
using bench_gpu_err_t = hipError_t;
#define BENCH_GPU_SUCCESS            hipSuccess
#define BENCH_GPU_ERR_STR(e)         hipGetErrorString(e)
#define BENCH_STREAM_NONBLOCKING     hipStreamNonBlocking
#define BENCH_MEMCPY_D2H             hipMemcpyDeviceToHost
#define BENCH_STREAM_CREATE(s, f)    hipStreamCreateWithFlags((s), (f))
#define BENCH_STREAM_DESTROY(s)      hipStreamDestroy(s)
#define BENCH_STREAM_SYNC(s)         hipStreamSynchronize(s)
#define BENCH_EVENT_CREATE(e)        hipEventCreate(e)
#define BENCH_EVENT_DESTROY(e)       hipEventDestroy(e)
#define BENCH_EVENT_RECORD(e, s)     hipEventRecord((e), (s))
#define BENCH_EVENT_SYNC(e)          hipEventSynchronize(e)
#define BENCH_EVENT_ELAPSED(m, a, b) hipEventElapsedTime((m), (a), (b))
#define BENCH_MEMCPY_ASYNC(d, s, n, k, st) \
  hipMemcpyAsync((d), (s), (n), (k), (st))
#define BENCH_GET_LAST_ERROR() hipGetLastError()
#endif

inline bool bench_gpu_ok(bench_gpu_err_t err, const char* call)
{
  if (err == BENCH_GPU_SUCCESS) { return true; }
  std::fprintf(stderr, "%s: %s\n", call, BENCH_GPU_ERR_STR(err));
  return false;
}

#define BENCH_GPU_OK(call) ::sundials_bench::bench_gpu_ok((call), #call)

struct BenchGpuStream
{
  bench_stream_t stream = nullptr;
  bench_event_t start   = nullptr;
  bench_event_t stop    = nullptr;
  bool valid            = false;

  BenchGpuStream()
  {
    valid = BENCH_GPU_OK(BENCH_STREAM_CREATE(&stream, BENCH_STREAM_NONBLOCKING)) &&
            BENCH_GPU_OK(BENCH_EVENT_CREATE(&start)) &&
            BENCH_GPU_OK(BENCH_EVENT_CREATE(&stop));
  }

  ~BenchGpuStream()
  {
    if (stop != nullptr) { (void)BENCH_GPU_OK(BENCH_EVENT_DESTROY(stop)); }
    if (start != nullptr) { (void)BENCH_GPU_OK(BENCH_EVENT_DESTROY(start)); }
    if (stream != nullptr) { (void)BENCH_GPU_OK(BENCH_STREAM_DESTROY(stream)); }
  }

  BenchGpuStream(const BenchGpuStream&)            = delete;
  BenchGpuStream& operator=(const BenchGpuStream&) = delete;

  bool sync() const
  {
    return valid && BENCH_GPU_OK(BENCH_STREAM_SYNC(stream)) &&
           BENCH_GPU_OK(BENCH_GET_LAST_ERROR());
  }

  bool record_start() const
  { return valid && BENCH_GPU_OK(BENCH_EVENT_RECORD(start, stream)); }

  bool elapsed_seconds(double* out) const
  {
    float ms = 0.0f;
    if (!valid || !BENCH_GPU_OK(BENCH_EVENT_RECORD(stop, stream)) ||
        !BENCH_GPU_OK(BENCH_EVENT_SYNC(stop)) ||
        !BENCH_GPU_OK(BENCH_GET_LAST_ERROR()) ||
        !BENCH_GPU_OK(BENCH_EVENT_ELAPSED(&ms, start, stop)))
    {
      return false;
    }
    *out = static_cast<double>(ms) * 1e-3;
    return true;
  }
};

inline N_Vector bench_gpu_create_vector(sunindextype length,
                                        BenchGpuPolicy policy,
                                        sunbooleantype use_fused,
                                        bench_stream_t stream, SUNContext ctx)
{
#if defined(BENCH_GPU_CUDA)
  N_Vector x = N_VNew_Cuda(length, ctx);
  if (x == nullptr) { return nullptr; }
  SUNCudaThreadDirectExecPolicy stream_policy(256, stream);
  SUNCudaBlockReduceExecPolicy block_policy(256, 0, stream);
  SUNCudaBlockReduceAtomicExecPolicy atomic_policy(256, 0, stream);
  SUNCudaExecPolicy* reduce_policy =
    (policy == BenchGpuPolicy::Block)
      ? static_cast<SUNCudaExecPolicy*>(&block_policy)
      : static_cast<SUNCudaExecPolicy*>(&atomic_policy);
#if defined(SUNDIALS_ENABLE_THRUST_REDUCTIONS)
  SUNCudaThrustExecPolicy thrust_policy(stream);
  if (policy == BenchGpuPolicy::Thrust) { reduce_policy = &thrust_policy; }
#else
  if (policy == BenchGpuPolicy::Thrust)
  {
    N_VDestroy(x);
    return nullptr;
  }
#endif
  if (N_VSetKernelExecPolicy_Cuda(x, &stream_policy, reduce_policy) !=
        SUN_SUCCESS ||
      N_VEnableFusedOps_Cuda(x, use_fused) != SUN_SUCCESS)
  {
    N_VDestroy(x);
    return nullptr;
  }
  return x;
#else
  N_Vector x = N_VNew_Hip(length, ctx);
  if (x == nullptr) { return nullptr; }
  SUNHipThreadDirectExecPolicy stream_policy(256, stream);
  SUNHipBlockReduceExecPolicy block_policy(256, 0, stream);
  SUNHipBlockReduceAtomicExecPolicy atomic_policy(256, 0, stream);
  SUNHipExecPolicy* reduce_policy =
    (policy == BenchGpuPolicy::Block)
      ? static_cast<SUNHipExecPolicy*>(&block_policy)
      : static_cast<SUNHipExecPolicy*>(&atomic_policy);
#if defined(SUNDIALS_ENABLE_THRUST_REDUCTIONS)
  SUNHipThrustExecPolicy thrust_policy(stream);
  if (policy == BenchGpuPolicy::Thrust) { reduce_policy = &thrust_policy; }
#else
  if (policy == BenchGpuPolicy::Thrust)
  {
    N_VDestroy(x);
    return nullptr;
  }
#endif
  if (N_VSetKernelExecPolicy_Hip(x, &stream_policy, reduce_policy) != SUN_SUCCESS ||
      N_VEnableFusedOps_Hip(x, use_fused) != SUN_SUCCESS)
  {
    N_VDestroy(x);
    return nullptr;
  }
  return x;
#endif
}

inline bool bench_gpu_read_first_scalar(N_Vector v, bench_stream_t stream,
                                        sunscalartype* out)
{
  const auto* dptr =
    static_cast<const sunscalartype*>(N_VGetDeviceArrayPointer(v));
  return dptr != nullptr &&
         BENCH_GPU_OK(BENCH_MEMCPY_ASYNC(out, dptr, sizeof(*out),
                                         BENCH_MEMCPY_D2H, stream)) &&
         BENCH_GPU_OK(BENCH_STREAM_SYNC(stream));
}

#endif /* BENCH_GPU_SYCL */

} // namespace sundials_bench

#endif /* SUNDIALS_BENCH_GPU_HPP */
