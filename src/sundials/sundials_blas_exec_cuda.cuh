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
 * CUDA GPU execution backend (exec::Cuda) for SUNDIALS BLAS-1 and
 * BLAS-2 runtime mixed-precision engines.
 *
 * Plugs directly into sundials::precision::blas1::Engine<Policy, exec::Cuda>
 * and sundials::precision::blas2::Engine<Policy, exec::Cuda>.
 *
 * - Uniform-format fast paths pass direct typed device pointers to
 *   __global__ kernels (zero dispatch overhead per element).
 * - Mixed-format paths pass trivially-copyable { ptr, SUNPrecision }
 *   tagged views into __global__ kernels (no host function pointers,
 *   no stack tiles).
 * - Complex arithmetic on device uses cuda::std::complex<T> (layout-
 *   compatible with std::complex<T> / suncomplextype).
 * - Policy::ExecContext(h) may return CudaExecContext (stream, block
 *   size) or omit it to use default stream 0 and 256 threads/block.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_BLAS_EXEC_CUDA_CUH
#define SUNDIALS_BLAS_EXEC_CUDA_CUH

#if !defined(__CUDACC__)
#error "sundials_blas_exec_cuda.cuh must be compiled with a CUDA compiler (nvcc)"
#endif

#include <algorithm>
#include <array>
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cuda/std/complex>
#include <cuda_runtime.h>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include <sundials/sundials_config.h>
#include <sundials/sundials_nvector.h>

#ifdef SUNDIALS_ENABLE_THRUST_REDUCTIONS
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform_reduce.h>
#endif

#include "sundials_blas_types.hpp"

namespace sundials::precision::exec {

namespace sp   = sundials::precision;
namespace blas = sundials::precision::blas;

// Optional execution context returned by Policy::ExecContext(Handle).
// The first three fields preserve aggregate initialization compatibility
// ({stream, block_size, max_blocks}).
struct CudaExecContext
{
  cudaStream_t stream        = nullptr;
  int block_size             = 256;
  int max_blocks             = 1024;
  cudaStream_t reduce_stream = nullptr;
  bool has_reduce_stream     = false;
  int reduce_block_size      = 256;
  int reduce_max_blocks      = 1024;
  bool use_thrust_reductions = false;
  SUNContext sunctx          = nullptr;
  void* scratch_owner        = nullptr;
  void* (*scratch)(void* owner, int slot, size_t bytes) = nullptr;
};

namespace cuda_detail {

// Map host std::complex<T> to device-callable cuda::std::complex<T>.
template<class T>
struct DeviceScalar
{
  using type = T;
};

template<class T>
struct DeviceScalar<std::complex<T>>
{
  using type = ::cuda::std::complex<T>;
};

#if defined(SUNDIALS_HOST_HAVE_NATIVE_HALF) && !defined(__CUDA_ARCH__)
template<>
struct DeviceScalar<_Float16>
{
  using type = float;
};
#endif

#if defined(SUNDIALS_HOST_HAVE_NATIVE_BFLOAT16) && !defined(__CUDA_ARCH__)
template<>
struct DeviceScalar<__bf16>
{
  using type = float;
};
#endif

template<class T>
using DeviceScalar_t = typename DeviceScalar<T>::type;

inline constexpr int kBlockSize    = 256;
inline constexpr int kMaxBlockSize = 1024;
// 1024 blocks of 256 threads (262,144 concurrent threads) saturates large GPUs
// (e.g. A100/H100) while keeping per-block reduction results small enough
// (~8 KiB) to stay in HostScratch's stack buffer with zero host heap allocation.
inline constexpr int kDefaultMaxBlocks = 1024;
// Max vectors passed by value in a single fused kernel launch (LinearCombination,
// MultiTransform, MultiReduce). 16 fits comfortably inside CUDA's 4 KiB kernel
// parameter limit even for 16-byte complex<double> / CudaReadView entries.
inline constexpr int kSmallMulti = 16;

template<class ExecCtx>
inline SUNContext GetSunCtx(const ExecCtx& ctx,
                            SUNContext fallback = nullptr) noexcept
{
  if constexpr (std::is_same_v<std::decay_t<ExecCtx>, CudaExecContext>)
  {
    return ctx.sunctx ? ctx.sunctx : fallback;
  }
  else
  {
    (void)ctx;
    return fallback;
  }
}

template<class ExecCtx>
inline SUNErrCode ReportError(const ExecCtx& ctx, const char* op,
                              const char* msg,
                              SUNErrCode code     = SUN_ERR_EXT_FAIL,
                              SUNContext fallback = nullptr) noexcept
{
  return blas::RejectCtx(GetSunCtx(ctx, fallback), op, msg, code);
}

template<class ExecCtx>
inline SUNErrCode ReportCudaError(const ExecCtx& ctx, const char* op,
                                  cudaError_t err,
                                  SUNContext fallback = nullptr) noexcept
{
  return ReportError(ctx, op,
                     err != cudaSuccess ? cudaGetErrorString(err)
                                        : "CUDA operation failed",
                     SUN_ERR_EXT_FAIL, fallback);
}

template<class ExecCtx>
inline cudaStream_t GetStream(const ExecCtx& ctx)
{
  if constexpr (std::is_same_v<std::decay_t<ExecCtx>, CudaExecContext>)
  {
    return ctx.stream;
  }
  else
  {
    (void)ctx;
    return nullptr;
  }
}

template<class ExecCtx>
inline cudaStream_t GetReduceStream(const ExecCtx& ctx)
{
  if constexpr (std::is_same_v<std::decay_t<ExecCtx>, CudaExecContext>)
  {
    return ctx.has_reduce_stream ? ctx.reduce_stream : ctx.stream;
  }
  else
  {
    (void)ctx;
    return nullptr;
  }
}

template<class ExecCtx>
inline int GetBlockSize(const ExecCtx& ctx)
{
  if constexpr (std::is_same_v<std::decay_t<ExecCtx>, CudaExecContext>)
  {
    return (ctx.block_size > 0 && ctx.block_size <= kMaxBlockSize)
             ? ctx.block_size
             : kBlockSize;
  }
  else
  {
    (void)ctx;
    return kBlockSize;
  }
}

template<class ExecCtx>
inline int GetMaxBlocks(const ExecCtx& ctx)
{
  if constexpr (std::is_same_v<std::decay_t<ExecCtx>, CudaExecContext>)
  {
    return ctx.max_blocks > 0 ? ctx.max_blocks : kDefaultMaxBlocks;
  }
  else
  {
    (void)ctx;
    return kDefaultMaxBlocks;
  }
}

template<class ExecCtx>
inline int GetReduceBlockSize(const ExecCtx& ctx)
{
  if constexpr (std::is_same_v<std::decay_t<ExecCtx>, CudaExecContext>)
  {
    return (ctx.reduce_block_size > 0 && ctx.reduce_block_size <= kMaxBlockSize)
             ? ctx.reduce_block_size
             : kBlockSize;
  }
  else
  {
    (void)ctx;
    return kBlockSize;
  }
}

template<class ExecCtx>
inline int GetReduceMaxBlocks(const ExecCtx& ctx)
{
  if constexpr (std::is_same_v<std::decay_t<ExecCtx>, CudaExecContext>)
  {
    return ctx.reduce_max_blocks > 0 ? ctx.reduce_max_blocks
                                     : kDefaultMaxBlocks;
  }
  else
  {
    (void)ctx;
    return kDefaultMaxBlocks;
  }
}

template<class ExecCtx>
inline bool UseThrustReductions(const ExecCtx& ctx)
{
  if constexpr (std::is_same_v<std::decay_t<ExecCtx>, CudaExecContext>)
  {
    return ctx.use_thrust_reductions;
  }
  else
  {
    (void)ctx;
    return false;
  }
}

inline int GridFor(sunindextype n, int block_size = kBlockSize,
                   int max_blocks = kDefaultMaxBlocks) noexcept
{
  if (n <= 0) { return 0; }
  const int blk =
    (block_size > 0 && block_size <= kMaxBlockSize) ? block_size : kBlockSize;
  const int cap             = max_blocks > 0 ? max_blocks : kDefaultMaxBlocks;
  const sunindextype blocks = (n - 1) / blk + 1;
  return blocks < static_cast<sunindextype>(cap) ? static_cast<int>(blocks)
                                                 : cap;
}

template<class T>
inline size_t ReduceShmemBytes(int block_size) noexcept
{
  const size_t n = static_cast<size_t>(block_size);
  return n * sizeof(T) + n * sizeof(unsigned char);
}

inline cudaError_t CheckKernelLaunch() noexcept
{
#ifdef SUNDIALS_DEBUG_CUDA_LASTERROR
  const cudaError_t sync_err = cudaDeviceSynchronize();
  if (sync_err != cudaSuccess) { return sync_err; }
#endif
  return cudaGetLastError();
}

inline bool CheckedByteSize(sunindextype len, size_t elem_bytes,
                            size_t& out_bytes) noexcept
{
  if (len < 0 || elem_bytes == 0) { return false; }
  const auto ulen = static_cast<std::uintmax_t>(len);
  const auto max_elems =
    static_cast<std::uintmax_t>(std::numeric_limits<size_t>::max() /
                                elem_bytes);
  if (ulen > max_elems) { return false; }
  out_bytes = static_cast<size_t>(ulen) * elem_bytes;
  return true;
}

inline bool RangesOverlap(const void* a_ptr, size_t a_bytes, const void* b_ptr,
                          size_t b_bytes) noexcept
{
  if (a_bytes == 0 || b_bytes == 0) { return false; }
  const auto a = reinterpret_cast<std::uintptr_t>(a_ptr);
  const auto b = reinterpret_cast<std::uintptr_t>(b_ptr);
  return a <= b ? (b - a < a_bytes) : (a - b < b_bytes);
}

// RAII device buffer wrapper preventing GPU memory leaks on any exit path.
template<class T>
struct CudaBuf
{
  T* ptr = nullptr;

  CudaBuf() = default;
  ~CudaBuf() noexcept { Reset(); }

  CudaBuf(const CudaBuf&)            = delete;
  CudaBuf& operator=(const CudaBuf&) = delete;

  cudaError_t Alloc(size_t count) noexcept
  {
    Reset();
    if (count == 0) { return cudaSuccess; }
    if (count > std::numeric_limits<size_t>::max() / sizeof(T))
    {
      return cudaErrorMemoryAllocation;
    }
    void* raw             = nullptr;
    const cudaError_t err = cudaMalloc(&raw, count * sizeof(T));
    if (err == cudaSuccess) { ptr = static_cast<T*>(raw); }
    return err;
  }

  void Reset() noexcept
  {
    if (ptr)
    {
      (void)cudaFree(ptr);
      ptr = nullptr;
    }
  }

  T* get() const noexcept { return ptr; }
};

// Device scratch buffer that reuses caller-provided persistent scratch memory
// via CudaExecContext::scratch when available, falling back to an RAII
// cudaMalloc/cudaFree allocation otherwise.
//
// Why: Per-call cudaMalloc/cudaFree adds host/device synchronization and breaks
// memory-pool reuse via SUNMemoryHelper. Every reduction/LinearCombination path
// that acquires persistent scratch synchronizes its stream before returning, so
// slots are never overwritten while a kernel is still reading/writing them.
// When ctx.scratch is supplied and returns NULL (e.g., OOM or injected failure),
// Acquire fails immediately rather than silently bypassing SUNMemoryHelper with
// raw cudaMalloc.
template<class T>
struct CudaScratchBuf
{
  T* ptr = nullptr;
  CudaBuf<T> owned_;

  template<class ExecCtx>
  cudaError_t Acquire(const ExecCtx& ctx, int slot, size_t count) noexcept
  {
    ptr = nullptr;
    owned_.Reset();
    if (count == 0) { return cudaSuccess; }
    if (count > std::numeric_limits<size_t>::max() / sizeof(T))
    {
      return cudaErrorMemoryAllocation;
    }
    const size_t nbytes = count * sizeof(T);
    if constexpr (std::is_same_v<std::decay_t<ExecCtx>, CudaExecContext>)
    {
      if (ctx.scratch)
      {
        void* raw = ctx.scratch(ctx.scratch_owner, slot, nbytes);
        if (!raw) { return cudaErrorMemoryAllocation; }
        ptr = static_cast<T*>(raw);
        return cudaSuccess;
      }
    }
    const cudaError_t err = owned_.Alloc(count);
    if (err == cudaSuccess) { ptr = owned_.get(); }
    return err;
  }

  T* get() const noexcept { return ptr; }
};

// No-throw host scratch buffer: uses fixed stack storage up to kStackCap
// elements, falling back to std::vector with exception catching if larger.
template<class T, size_t kStackCap = 1024>
struct HostScratch
{
  std::array<T, kStackCap> stack_{};
  std::vector<T> heap_;
  T* ptr_ = nullptr;

  bool Init(size_t count) noexcept
  {
    if (count <= kStackCap)
    {
      ptr_ = stack_.data();
      return true;
    }
    try
    {
      heap_.resize(count);
      ptr_ = heap_.data();
      return true;
    }
    catch (const std::bad_alloc&)
    {
      ptr_ = nullptr;
      return false;
    }
    catch (...)
    {
      ptr_ = nullptr;
      return false;
    }
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  T& operator[](size_t i) noexcept { return ptr_[i]; }
  const T& operator[](size_t i) const noexcept { return ptr_[i]; }
};

template<class Acc>
inline Acc ErrorNan() noexcept
{
  if constexpr (sp::detail::is_complex<Acc>::value)
  {
    using Part      = typename Acc::value_type;
    const Part qnan = std::numeric_limits<Part>::quiet_NaN();
    return Acc{qnan, qnan};
  }
  else if constexpr (std::is_floating_point_v<Acc>)
  {
    return std::numeric_limits<Acc>::quiet_NaN();
  }
  else { return Acc{}; }
}

// Trivially-copyable device-safe tuple for passing prepared kernel arguments
// by value into __global__ kernels (avoids host-only std::tuple).
template<class... Ts>
struct DevicePack;

template<>
struct DevicePack<>
{};

template<class Head, class... Tail>
struct DevicePack<Head, Tail...>
{
  Head head;
  DevicePack<Tail...> tail;
};

template<class... Ts>
__host__ __device__ inline DevicePack<std::decay_t<Ts>...> MakePack(Ts... args)
{
  return DevicePack<std::decay_t<Ts>...>{args...};
}

template<std::size_t I, class Head, class... Tail>
__host__ __device__ inline const auto& PackGet(
  const DevicePack<Head, Tail...>& pack)
{
  if constexpr (I == 0) { return pack.head; }
  else { return PackGet<I - 1>(pack.tail); }
}

template<class T>
struct LoadVisitor
{
  const void* ptr;
  sunindextype idx;
  T* out;

  template<SUNPrecision Id>
  __host__ __device__ SUNErrCode
  operator()(std::integral_constant<SUNPrecision, Id>) const
  {
    using Traits = sp::format_traits<Id>;
    using ST     = typename Traits::storage_type;
    if constexpr (sp::detail::is_complex<T>::value ||
                  Traits::domain == SUN_PRECISION_DOMAIN_REAL)
    {
      *out = Traits::template load<T>(static_cast<const ST*>(ptr) + idx);
    }
    return SUN_SUCCESS;
  }
};

template<class OutT>
struct StoreVisitor
{
  void* ptr;
  sunindextype idx;
  OutT val;

  template<SUNPrecision Id>
  __host__ __device__ SUNErrCode
  operator()(std::integral_constant<SUNPrecision, Id>) const
  {
    using Traits = sp::format_traits<Id>;
    using ST     = typename Traits::storage_type;
    if constexpr (Traits::domain == SUN_PRECISION_DOMAIN_COMPLEX ||
                  !sp::detail::is_complex<OutT>::value)
    {
      Traits::store(static_cast<ST*>(ptr) + idx, val);
    }
    return SUN_SUCCESS;
  }
};

// Trivially-copyable tagged device views for mixed-precision kernels.
template<class T, class Formats>
struct CudaReadView
{
  const void* ptr   = nullptr;
  SUNPrecision prec = SUN_PRECISION_NONE;

  template<class Index>
  __host__ __device__ T Load(Index i) const
  {
    T out{};
    sp::dispatch_known<Formats>(
      prec, LoadVisitor<T>{ptr, static_cast<sunindextype>(i), &out});
    return out;
  }
};

template<class Formats>
struct CudaWriteView
{
  void* ptr         = nullptr;
  SUNPrecision prec = SUN_PRECISION_NONE;

  template<class Index, class OutT>
  __host__ __device__ void Store(Index i, OutT val) const
  {
    sp::dispatch_known<Formats>(
      prec, StoreVisitor<OutT>{ptr, static_cast<sunindextype>(i), val});
  }
};

template<class Storage, class Arg>
inline auto PrepareArg(Arg arg)
{
  if constexpr (std::is_same_v<Arg, typename Storage::Handle>)
  {
    if constexpr (Storage::mixed) { return Storage::MakeReadView(arg); }
    else { return Storage::Ptr(arg); }
  }
  else { return blas::detail::ConvertScalar<typename Storage::Value>(arg); }
}

template<class Storage, class Prepared>
__host__ __device__ inline auto LoadElem(const Prepared& p, sunindextype i)
{
  if constexpr (Storage::mixed)
  {
    if constexpr (std::is_same_v<Prepared, typename Storage::ReadView>)
    {
      return p.Load(i);
    }
    else { return p; }
  }
  else
  {
    if constexpr (std::is_pointer_v<Prepared>) { return Storage::LoadAt(p, i); }
    else { return p; }
  }
}

template<class T, int Cap = kSmallMulti>
struct SmallArray
{
  T data[Cap];

  __host__ __device__ const T& operator[](int k) const { return data[k]; }
  __host__ __device__ T& operator[](int k) { return data[k]; }
};

template<class T>
struct IsArrayArg : std::false_type
{};

template<class T>
struct IsArrayArg<blas::detail::ArrayArg<T>> : std::true_type
{};

template<class T>
struct IsSmallArray : std::false_type
{};

template<class T, int Cap>
struct IsSmallArray<SmallArray<T, Cap>> : std::true_type
{};

template<class Storage>
inline auto PrepareDst(typename Storage::Handle h)
{
  if constexpr (Storage::mixed) { return Storage::MakeWriteView(h); }
  else { return Storage::Ptr(h); }
}

template<class Storage, class Arg>
inline auto PrepareBatchArg(Arg arg, int base, int batch)
{
  if constexpr (IsArrayArg<Arg>::value)
  {
    using Elem         = std::decay_t<decltype(arg.data[0])>;
    using PreparedElem = decltype(PrepareArg<Storage>(std::declval<Elem>()));
    SmallArray<PreparedElem, kSmallMulti> arr{};
    for (int k = 0; k < batch; ++k)
    {
      arr[k] = PrepareArg<Storage>(arg.data[base + k]);
    }
    return arr;
  }
  else
  {
    (void)base;
    (void)batch;
    return PrepareArg<Storage>(arg);
  }
}

// NOTE on SmallArray indexing (DO NOT replace with runtime-indexed loops):
// Kernel arguments passed by value live in PTX parameter space (ld.param),
// which requires compile-time constant byte offsets on all SM architectures.
// Indexing a by-value SmallArray with a runtime loop variable (e.g. a[k] for
// k < batch) forces ptxas to copy the entire struct into per-thread local
// memory (STL/LDL spills to DRAM), causing 3x-9x slowdowns on memory-bound
// vector ops across GPUs.
//
// LoadBatchElemConst<K> (called via integer_sequence fold expansion) and
// SelectSmallArray (explicit switch hoisted outside the element loop) ensure
// every SmallArray subscript is a compile-time constant, keeping lmem at 0 bytes
// (verifiable with `nvcc --ptxas-options=-v`).
template<class Storage, int K, class Prepared>
__device__ __forceinline__ auto LoadBatchElemConst(const Prepared& p,
                                                   sunindextype i)
{
  if constexpr (IsSmallArray<Prepared>::value)
  {
    return LoadElem<Storage>(p.data[K], i);
  }
  else { return LoadElem<Storage>(p, i); }
}

template<class T>
__device__ __forceinline__ T SelectSmallArray(
  const SmallArray<T, kSmallMulti>& a, int k)
{
  switch (k)
  {
  case 0: return a.data[0];
  case 1: return a.data[1];
  case 2: return a.data[2];
  case 3: return a.data[3];
  case 4: return a.data[4];
  case 5: return a.data[5];
  case 6: return a.data[6];
  case 7: return a.data[7];
  case 8: return a.data[8];
  case 9: return a.data[9];
  case 10: return a.data[10];
  case 11: return a.data[11];
  case 12: return a.data[12];
  case 13: return a.data[13];
  case 14: return a.data[14];
  case 15: return a.data[15];
  default: return a.data[0];
  }
}

template<class Prepared>
__device__ __forceinline__ auto SelectBatchElem(const Prepared& p, int k)
{
  if constexpr (IsSmallArray<Prepared>::value)
  {
    return SelectSmallArray(p, k);
  }
  else
  {
    (void)k;
    return p;
  }
}

#ifdef SUNDIALS_ENABLE_THRUST_REDUCTIONS
template<class Storage, class DevAcc, class MapFn, class Pack, std::size_t... I>
struct ThrustMapFunctor
{
  MapFn map_fn;
  Pack args;

  __host__ __device__ DevAcc operator()(sunindextype i) const
  {
#ifdef __CUDA_ARCH__
    return static_cast<DevAcc>(
      map_fn(LoadElem<Storage>(PackGet<I>(args), i)...));
#else
    (void)i;
    return DevAcc{};
#endif
  }
};

template<class Part>
struct ThrustOptionalVal
{
  Part val{};
  unsigned char has = 0;
};

template<class Part, class Combine>
struct ThrustOptionalCombine
{
  Combine combine;

  __host__ __device__ ThrustOptionalVal<Part> operator()(
    const ThrustOptionalVal<Part>& a, const ThrustOptionalVal<Part>& b) const
  {
    if (!a.has) { return b; }
    if (!b.has) { return a; }
    return ThrustOptionalVal<Part>{combine(a.val, b.val), 1};
  }
};

template<class Storage, class Part, class MapIfFn, class Pack, std::size_t... I>
struct ThrustMapIfFunctor
{
  MapIfFn map_if_fn;
  Pack args;

  __host__ __device__ ThrustOptionalVal<Part> operator()(sunindextype i) const
  {
#ifdef __CUDA_ARCH__
    Part v{};
    if (map_if_fn(LoadElem<Storage>(PackGet<I>(args), i)..., v))
    {
      return ThrustOptionalVal<Part>{v, 1};
    }
#else
    (void)i;
#endif
    return ThrustOptionalVal<Part>{Part{}, 0};
  }
};

template<class Storage, class Dst, class Fn, class Pack, std::size_t... I>
struct ThrustTransformAndReduceFunctor
{
  Dst dst;
  Fn fn;
  Pack args;

  __host__ __device__ sunbooleantype operator()(sunindextype i) const
  {
#ifdef __CUDA_ARCH__
    const auto res = fn(LoadElem<Storage>(PackGet<I>(args), i)...);
    if constexpr (Storage::mixed) { dst.Store(i, res.first); }
    else { Storage::StoreAt(dst, i, res.first); }
    return res.second;
#else
    (void)i;
    return SUNTRUE;
#endif
  }
};
#endif

// ---- CUDA __global__ kernels ----

template<class Storage, class Dst, class Fn, class Pack, std::size_t... I>
__global__ void TransformKernel(sunindextype N, Dst dst, Fn fn, Pack args)
{
  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;
  for (sunindextype i = tid; i < N; i += stride)
  {
    const auto out = fn(LoadElem<Storage>(PackGet<I>(args), i)...);
    if constexpr (Storage::mixed) { dst.Store(i, out); }
    else { Storage::StoreAt(dst, i, out); }
  }
}

template<SUNPrecision Id, class Fn>
__global__ void TransformStridedKernel(void* raw_ptr, sunindextype start,
                                       sunindextype count, sunindextype stride,
                                       Fn fn)
{
  using Traits      = sp::format_traits<Id>;
  using StorageType = DeviceScalar_t<typename Traits::storage_type>;
  using Compute =
    DeviceScalar_t<sp::compute_type<sp::compute_for<sp::op_kind::scalar_carrying, Id>>>;
  constexpr bool direct_native = std::is_same_v<StorageType, Compute>;
  auto* ptr                    = static_cast<StorageType*>(raw_ptr);

  const size_t tid =
    static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
    static_cast<size_t>(threadIdx.x);
  const size_t gstride =
    static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  const size_t ucount  = static_cast<size_t>(count);
  const size_t ustart  = static_cast<size_t>(start);
  const size_t ustride = static_cast<size_t>(stride);
  for (size_t k = tid; k < ucount; k += gstride)
  {
    const size_t idx = ustart + k * ustride;
    Compute cur{};
    if constexpr (direct_native) { cur = ptr[idx]; }
    else { cur = Traits::template load<Compute>(ptr + idx); }
    const auto out = fn(cur);
    if constexpr (direct_native && std::is_same_v<decltype(out), StorageType>)
    {
      ptr[idx] = out;
    }
    else { Traits::store(ptr + idx, out); }
  }
}

template<class Storage, class Dst, class Fn, class Pack, std::size_t... I>
__global__ void TransformIfKernel(sunindextype N, Dst dst, int* all_ok, Fn fn,
                                  Pack args)
{
  using T = typename Storage::Value;
  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;
  int local_ok              = 1;
  for (sunindextype i = tid; i < N; i += stride)
  {
    T val{};
    if (fn(LoadElem<Storage>(PackGet<I>(args), i)..., val))
    {
      if constexpr (Storage::mixed) { dst.Store(i, val); }
      else { Storage::StoreAt(dst, i, val); }
    }
    else { local_ok = 0; }
  }
  if (!local_ok) { atomicAnd(all_ok, 0); }
}

template<class Storage, class Dst, class Combine, class Fn, class Pack,
         std::size_t... I>
__global__ void TransformAndReduceKernel(sunindextype N, Dst dst,
                                         Combine combine, Fn fn, Pack args,
                                         sunbooleantype* block_vals,
                                         unsigned char* block_has)
{
  extern __shared__ unsigned char smem[];
  auto* s_val = reinterpret_cast<sunbooleantype*>(smem);
  unsigned char* s_has =
    smem + static_cast<size_t>(blockDim.x) * sizeof(sunbooleantype);

  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;

  sunbooleantype acc = SUNTRUE;
  unsigned char has  = 0;
  for (sunindextype i = tid; i < N; i += stride)
  {
    const auto res = fn(LoadElem<Storage>(PackGet<I>(args), i)...);
    if constexpr (Storage::mixed) { dst.Store(i, res.first); }
    else { Storage::StoreAt(dst, i, res.first); }
    acc = has ? combine(acc, res.second) : res.second;
    has = 1;
  }

  const int t = threadIdx.x;
  s_val[t]    = acc;
  s_has[t]    = has;
  __syncthreads();

  int offset = 1;
  while ((offset << 1) < static_cast<int>(blockDim.x)) { offset <<= 1; }
  for (; offset > 0; offset >>= 1)
  {
    if (t < offset && (t + offset) < static_cast<int>(blockDim.x) &&
        s_has[t + offset])
    {
      s_val[t] = s_has[t] ? combine(s_val[t], s_val[t + offset])
                          : s_val[t + offset];
      s_has[t] = 1;
    }
    __syncthreads();
  }

  if (t == 0)
  {
    block_vals[blockIdx.x] = s_val[0];
    block_has[blockIdx.x]  = s_has[0];
  }
}

template<class Storage, class Acc, class Combine, class MapFn, class Pack,
         std::size_t... I>
__global__ void ReduceKernel(sunindextype N, Combine combine, MapFn map_fn,
                             Pack args, Acc* block_vals,
                             unsigned char* block_has)
{
  extern __shared__ unsigned char smem[];
  Acc* s_val           = reinterpret_cast<Acc*>(smem);
  unsigned char* s_has = smem + static_cast<size_t>(blockDim.x) * sizeof(Acc);

  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;

  Acc local{};
  unsigned char has = 0;
  for (sunindextype i = tid; i < N; i += stride)
  {
    const Acc v =
      static_cast<Acc>(map_fn(LoadElem<Storage>(PackGet<I>(args), i)...));
    local = has ? combine(local, v) : v;
    has   = 1;
  }

  const int t = threadIdx.x;
  s_val[t]    = local;
  s_has[t]    = has;
  __syncthreads();

  int offset = 1;
  while ((offset << 1) < static_cast<int>(blockDim.x)) { offset <<= 1; }
  for (; offset > 0; offset >>= 1)
  {
    if (t < offset && (t + offset) < static_cast<int>(blockDim.x) &&
        s_has[t + offset])
    {
      s_val[t] = s_has[t] ? combine(s_val[t], s_val[t + offset])
                          : s_val[t + offset];
      s_has[t] = 1;
    }
    __syncthreads();
  }

  if (t == 0)
  {
    block_vals[blockIdx.x] = s_val[0];
    block_has[blockIdx.x]  = s_has[0];
  }
}

template<class Storage, class Part, class Combine, class MapIfFn, class Pack,
         std::size_t... I>
__global__ void ReduceIfKernel(sunindextype N, Combine combine,
                               MapIfFn map_if_fn, Pack args, Part* block_vals,
                               unsigned char* block_has)
{
  extern __shared__ unsigned char smem[];
  Part* s_val          = reinterpret_cast<Part*>(smem);
  unsigned char* s_has = smem + static_cast<size_t>(blockDim.x) * sizeof(Part);

  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;

  Part local{};
  unsigned char has = 0;
  for (sunindextype i = tid; i < N; i += stride)
  {
    Part v{};
    if (map_if_fn(LoadElem<Storage>(PackGet<I>(args), i)..., v))
    {
      local = has ? combine(local, v) : v;
      has   = 1;
    }
  }

  const int t = threadIdx.x;
  s_val[t]    = local;
  s_has[t]    = has;
  __syncthreads();

  int offset = 1;
  while ((offset << 1) < static_cast<int>(blockDim.x)) { offset <<= 1; }
  for (; offset > 0; offset >>= 1)
  {
    if (t < offset && (t + offset) < static_cast<int>(blockDim.x) &&
        s_has[t + offset])
    {
      s_val[t] = s_has[t] ? combine(s_val[t], s_val[t + offset])
                          : s_val[t + offset];
      s_has[t] = 1;
    }
    __syncthreads();
  }

  if (t == 0)
  {
    block_vals[blockIdx.x] = s_val[0];
    block_has[blockIdx.x]  = s_has[0];
  }
}

template<class Storage, class Dst, class SrcView, class T>
__global__ void LinearCombinationKernel(sunindextype N, int nterms, const T* c,
                                        const SrcView* srcs, Dst dst)
{
  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;
  for (sunindextype i = tid; i < N; i += stride)
  {
    T sum = c[0] * LoadElem<Storage>(srcs[0], i);
    for (int j = 1; j < nterms; ++j)
    {
      sum += c[j] * LoadElem<Storage>(srcs[j], i);
    }
    if constexpr (Storage::mixed) { dst.Store(i, sum); }
    else { Storage::StoreAt(dst, i, sum); }
  }
}

// Compile-time unrolled body for LinearCombinationSmallKernel. Using an
// integer_sequence fold instead of `for (int j = 1; j < nterms; ++j)` makes
// every c.data[J] / srcs.data[J] subscript a compile-time constant, preventing
// ptxas from spilling the by-value SmallArray parameters to local memory (see
// note above LoadBatchElemConst). Each `J < nterms` guard is warp-uniform.
template<class Storage, class Dst, class SrcView, class T, int... J>
__device__ __forceinline__ void LinearCombinationSmallBody(
  sunindextype i, int nterms, const SmallArray<T, kSmallMulti>& c,
  const SmallArray<SrcView, kSmallMulti>& srcs, const Dst& dst,
  std::integer_sequence<int, J...>)
{
  T sum = c.data[0] * LoadElem<Storage>(srcs.data[0], i);
  ((J > 0 && J < nterms
      ? (void)(sum += c.data[J] * LoadElem<Storage>(srcs.data[J], i))
      : (void)0),
   ...);
  if constexpr (Storage::mixed) { dst.Store(i, sum); }
  else { Storage::StoreAt(dst, i, sum); }
}

template<class Storage, class Dst, class SrcView, class T>
__global__ void LinearCombinationSmallKernel(
  sunindextype N, int nterms, SmallArray<T, kSmallMulti> c,
  SmallArray<SrcView, kSmallMulti> srcs, Dst dst)
{
  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;
  for (sunindextype i = tid; i < N; i += stride)
  {
    LinearCombinationSmallBody<Storage>(
      i, nterms, c, srcs, dst, std::make_integer_sequence<int, kSmallMulti>{});
  }
}

// Compile-time unrolled per-vector step for MultiTransformKernel.
// Two invariants are maintained here:
// 1. Subscripting dsts.data[K] and SmallArray args with compile-time K avoids
//    local-memory spills of the by-value SmallArray parameters (0 bytes lmem).
// 2. Folding K = 0..kSmallMulti-1 inside the element loop processes outputs in
//    sequential k order for each index i, preserving aliasing semantics (e.g.,
//    Z[0] == x in ScaleAddMulti) while keeping broadcast inputs (like x[i]) in
//    registers/L1 across all k.
template<int K, class Storage, class DstElem, class Fn, class Pack,
         std::size_t... I>
__device__ __forceinline__ void MultiTransformOne(
  sunindextype i, int batch, const SmallArray<DstElem, kSmallMulti>& dsts,
  const Fn& fn, const Pack& args, std::index_sequence<I...>)
{
  if (K < batch)
  {
    const auto out =
      fn(LoadBatchElemConst<Storage, K>(PackGet<I>(args), i)...);
    if constexpr (Storage::mixed) { dsts.data[K].Store(i, out); }
    else { Storage::StoreAt(dsts.data[K], i, out); }
  }
}

template<class Storage, class DstElem, class Fn, class Pack, std::size_t... I,
         int... K>
__device__ __forceinline__ void MultiTransformBody(
  sunindextype i, int batch, const SmallArray<DstElem, kSmallMulti>& dsts,
  const Fn& fn, const Pack& args, std::index_sequence<I...> iseq,
  std::integer_sequence<int, K...>)
{
  (MultiTransformOne<K, Storage>(i, batch, dsts, fn, args, iseq), ...);
}

template<class Storage, class DstElem, class Fn, class Pack, std::size_t... I>
__global__ void MultiTransformKernel(sunindextype N, int batch,
                                     SmallArray<DstElem, kSmallMulti> dsts,
                                     Fn fn, Pack args)
{
  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;
  for (sunindextype i = tid; i < N; i += stride)
  {
    MultiTransformBody<Storage>(
      i, batch, dsts, fn, args, std::index_sequence<I...>{},
      std::make_integer_sequence<int, kSmallMulti>{});
  }
}

template<class Storage, class Acc, class Combine, class MapFn, class Pack,
         std::size_t... I>
__global__ void MultiReduceKernel(sunindextype N, int batch, Combine combine,
                                  MapFn map_fn, Pack args, Acc* block_vals,
                                  unsigned char* block_has)
{
  extern __shared__ unsigned char smem[];
  Acc* s_val           = reinterpret_cast<Acc*>(smem);
  unsigned char* s_has = smem + static_cast<size_t>(blockDim.x) * sizeof(Acc);

  const int k = static_cast<int>(blockIdx.y);
  if (k >= batch) { return; }

  const auto selected = MakePack(SelectBatchElem(PackGet<I>(args), k)...);

  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;

  Acc local{};
  unsigned char has = 0;
  for (sunindextype i = tid; i < N; i += stride)
  {
    const Acc v = static_cast<Acc>(
      map_fn(LoadElem<Storage>(PackGet<I>(selected), i)...));
    local = has ? combine(local, v) : v;
    has   = 1;
  }

  const int t = threadIdx.x;
  s_val[t]    = local;
  s_has[t]    = has;
  __syncthreads();

  int offset = 1;
  while ((offset << 1) < static_cast<int>(blockDim.x)) { offset <<= 1; }
  for (; offset > 0; offset >>= 1)
  {
    if (t < offset && (t + offset) < static_cast<int>(blockDim.x) &&
        s_has[t + offset])
    {
      s_val[t] = s_has[t] ? combine(s_val[t], s_val[t + offset])
                          : s_val[t + offset];
      s_has[t] = 1;
    }
    __syncthreads();
  }

  if (t == 0)
  {
    const size_t out_idx =
      static_cast<size_t>(k) * static_cast<size_t>(gridDim.x) +
      static_cast<size_t>(blockIdx.x);
    block_vals[out_idx] = s_val[0];
    block_has[out_idx]  = s_has[0];
  }
}

template<class Formats, class T>
__global__ void ConvertKernel(sunindextype len,
                              CudaReadView<T, Formats> src,
                              CudaWriteView<Formats> dst)
{
  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;
  for (sunindextype i = tid; i < len; i += stride)
  {
    dst.Store(i, src.Load(i));
  }
}

template<SUNPrecision Id, bool Transpose, class MacFn>
__global__ void MatvecDirectKernel(sunindextype M, sunindextype N,
                                   const void* ad, const void* xd, void* yd,
                                   MacFn mac_fn)
{
  using Traits   = sp::format_traits<Id>;
  using StorageT = DeviceScalar_t<typename Traits::storage_type>;
  using T =
    DeviceScalar_t<sp::compute_type<sp::compute_for<sp::op_kind::scalar_carrying, Id>>>;
  constexpr bool dn = std::is_same_v<StorageT, T>;

  const auto* ap = static_cast<const StorageT*>(ad);
  const auto* xp = static_cast<const StorageT*>(xd);
  auto* yp       = static_cast<StorageT*>(yd);

  auto load = [](const StorageT* p, size_t idx) -> T
  {
    if constexpr (dn) { return p[idx]; }
    else { return Traits::template load<T>(p + idx); }
  };
  auto store = [](StorageT* p, size_t idx, T v)
  {
    if constexpr (dn) { p[idx] = v; }
    else { Traits::store(p + idx, v); }
  };

  const size_t M_sz = static_cast<size_t>(M);
  const size_t N_sz = static_cast<size_t>(N);
  const size_t tid =
    static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
    static_cast<size_t>(threadIdx.x);
  const size_t stride =
    static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);

  if constexpr (!Transpose)
  {
    // Consecutive threads read consecutive rows in column-major A (coalesced).
    for (size_t i = tid; i < M_sz; i += stride)
    {
      T sum{0};
      for (size_t j = 0; j < N_sz; ++j)
      {
        sum = mac_fn(sum, load(ap, j * M_sz + i), load(xp, j));
      }
      store(yp, i, sum);
    }
  }
  else
  {
    for (size_t j = tid; j < N_sz; j += stride)
    {
      T sum{0};
      for (size_t i = 0; i < M_sz; ++i)
      {
        sum = mac_fn(sum, load(ap, j * M_sz + i), load(xp, i));
      }
      store(yp, j, sum);
    }
  }
}

template<class FormatsA, class FormatsVec, class T, bool Transpose, class MacFn>
__global__ void MatvecMixedKernel(sunindextype M, sunindextype N,
                                  CudaReadView<T, FormatsA> A,
                                  CudaReadView<T, FormatsVec> x,
                                  CudaWriteView<FormatsVec> y, MacFn mac_fn)
{
  const size_t M_sz = static_cast<size_t>(M);
  const size_t N_sz = static_cast<size_t>(N);
  const size_t tid =
    static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
    static_cast<size_t>(threadIdx.x);
  const size_t stride =
    static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);

  if constexpr (!Transpose)
  {
    for (size_t i = tid; i < M_sz; i += stride)
    {
      T sum{0};
      for (size_t j = 0; j < N_sz; ++j)
      {
        sum = mac_fn(sum, A.Load(j * M_sz + i), x.Load(j));
      }
      y.Store(i, sum);
    }
  }
  else
  {
    for (size_t j = tid; j < N_sz; j += stride)
    {
      T sum{0};
      for (size_t i = 0; i < M_sz; ++i)
      {
        sum = mac_fn(sum, A.Load(j * M_sz + i), x.Load(i));
      }
      y.Store(j, sum);
    }
  }
}

} // namespace cuda_detail

// ---- Storage adapters for exec::Cuda ----

template<class Policy, SUNPrecision Id,
         class Compute = typename sp::format_traits<Id>::storage_type>
struct CudaDirectStorage
{
  using Handle      = typename Policy::Handle;
  using Traits      = sp::format_traits<Id>;
  using StorageType = cuda_detail::DeviceScalar_t<typename Traits::storage_type>;
  using Value       = cuda_detail::DeviceScalar_t<Compute>;
  static constexpr bool complex = Traits::domain == SUN_PRECISION_DOMAIN_COMPLEX;
  static constexpr bool mixed   = false;
  static constexpr bool direct_native = std::is_same_v<StorageType, Value>;

  static StorageType* Ptr(Handle h)
  {
    return static_cast<StorageType*>(Policy::Data(h));
  }

  __host__ __device__ static Value LoadAt(const StorageType* ptr,
                                          sunindextype i)
  {
    if constexpr (direct_native) { return ptr[i]; }
    else { return Traits::template load<Value>(ptr + i); }
  }

  template<class U>
  __host__ __device__ static void StoreAt(StorageType* ptr, sunindextype i, U x)
  {
    if constexpr (!sp::detail::is_complex<U>::value || complex)
    {
      if constexpr (direct_native && std::is_same_v<U, StorageType>)
      {
        ptr[i] = x;
      }
      else { Traits::store(ptr + i, x); }
    }
  }
};

template<class Policy, SUNPrecision Id>
struct CudaMixedStorage
{
  using Handle    = typename Policy::Handle;
  using Formats   = typename Policy::Formats;
  using Value     = cuda_detail::DeviceScalar_t<sp::compute_type<Id>>;
  using ReadView  = cuda_detail::CudaReadView<Value, Formats>;
  using WriteView = cuda_detail::CudaWriteView<Formats>;
  static constexpr bool complex = sp::format_traits<Id>::domain ==
                                  SUN_PRECISION_DOMAIN_COMPLEX;
  static constexpr bool mixed         = true;
  static constexpr bool direct_native = false;

  static ReadView MakeReadView(Handle h)
  {
    return ReadView{Policy::Data(h), Policy::Precision(h)};
  }

  static WriteView MakeWriteView(Handle h)
  {
    return WriteView{Policy::Data(h), Policy::Precision(h)};
  }
};

// ---- exec::Cuda: NVIDIA CUDA GPU execution policy ----

struct Cuda
{
  static constexpr bool kHasFusedMultiHooks = true;

  template<class Policy, SUNPrecision Id,
           class Compute = typename sp::format_traits<Id>::storage_type>
  using DirectStorage =
    CudaDirectStorage<Policy, Id, cuda_detail::DeviceScalar_t<Compute>>;

  template<class Policy, SUNPrecision Id>
  using MixedStorage = CudaMixedStorage<Policy, Id>;

  // ---- BLAS-1 execution hooks ----

  template<class Policy, class Storage, class ExecCtx, class Fn, class... Args,
           std::size_t... I>
  static void Transform(const ExecCtx& ctx, typename Policy::Handle z, Fn&& fn,
                        std::index_sequence<I...>, Args... args)
  {
    const sunindextype N = Policy::Length(z);
    if (N <= 0) { return; }
    const int block     = cuda_detail::GetBlockSize(ctx);
    const int grid      = cuda_detail::GridFor(N, block, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);
    const auto pack =
      cuda_detail::MakePack(cuda_detail::PrepareArg<Storage>(args)...);
    if constexpr (Storage::mixed)
    {
      const auto dst = Storage::MakeWriteView(z);
      cuda_detail::TransformKernel<Storage, decltype(dst), std::decay_t<Fn>,
                                   decltype(pack), I...>
        <<<grid, block, 0, stream>>>(N, dst, fn, pack);
    }
    else
    {
      auto* zd = Storage::Ptr(z);
      cuda_detail::TransformKernel<Storage, decltype(zd), std::decay_t<Fn>,
                                   decltype(pack), I...>
        <<<grid, block, 0, stream>>>(N, zd, fn, pack);
    }
    const cudaError_t err = cuda_detail::CheckKernelLaunch();
    if (err != cudaSuccess)
    {
      blas::RejectCtx(Policy::Context(z), "exec::Cuda::Transform",
                      cudaGetErrorString(err), SUN_ERR_EXT_FAIL);
    }
  }

  template<class Policy, SUNPrecision Id, class ExecCtx, class Fn>
  static void TransformStrided(const ExecCtx& ctx, typename Policy::Handle z,
                               sunindextype start, sunindextype count,
                               sunindextype stride, Fn&& fn)
  {
    if (count <= 0) { return; }
    const sunindextype len = Policy::Length(z);
    void* raw_ptr          = Policy::Data(z);
    if (!raw_ptr || len <= 0 || start < 0 || start >= len || stride < 0 ||
        (count > 1 &&
         (stride == 0 || stride > (len - 1 - start) / (count - 1))))
    {
      return;
    }
    const int block = cuda_detail::GetBlockSize(ctx);
    const int grid =
      cuda_detail::GridFor(count, block, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);
    cuda_detail::TransformStridedKernel<Id, std::decay_t<Fn>>
      <<<grid, block, 0, stream>>>(raw_ptr, start, count, stride, fn);
    const cudaError_t err = cuda_detail::CheckKernelLaunch();
    if (err != cudaSuccess)
    {
      blas::RejectCtx(Policy::Context(z), "exec::Cuda::TransformStrided",
                      cudaGetErrorString(err), SUN_ERR_EXT_FAIL);
    }
  }

  template<class Policy, class Storage, class ExecCtx, class Fn, class... Args,
           std::size_t... I>
  static sunbooleantype TransformIf(const ExecCtx& ctx,
                                    typename Policy::Handle z, Fn&& fn,
                                    std::index_sequence<I...>, Args... args)
  {
    const sunindextype N = Policy::Length(z);
    if (N <= 0) { return SUNTRUE; }
    const int block = cuda_detail::GetBlockSize(ctx);
    const int grid =
      cuda_detail::GridFor(N, block, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);
    const auto pack =
      cuda_detail::MakePack(cuda_detail::PrepareArg<Storage>(args)...);

    cuda_detail::CudaScratchBuf<int> d_ok;
    int h_ok        = 1;
    cudaError_t err = d_ok.Acquire(ctx, 0, 1);
    if (err == cudaSuccess)
    {
      err = cudaMemcpyAsync(d_ok.get(), &h_ok, sizeof(int),
                            cudaMemcpyHostToDevice, stream);
    }
    if (err != cudaSuccess)
    {
      cuda_detail::ReportCudaError(ctx, "exec::Cuda::TransformIf", err,
                                   Policy::Context(z));
      return SUNFALSE;
    }

    if constexpr (Storage::mixed)
    {
      const auto dst = Storage::MakeWriteView(z);
      cuda_detail::TransformIfKernel<Storage, decltype(dst), std::decay_t<Fn>,
                                     decltype(pack), I...>
        <<<grid, block, 0, stream>>>(N, dst, d_ok.get(), fn, pack);
    }
    else
    {
      auto* zd = Storage::Ptr(z);
      cuda_detail::TransformIfKernel<Storage, decltype(zd), std::decay_t<Fn>,
                                     decltype(pack), I...>
        <<<grid, block, 0, stream>>>(N, zd, d_ok.get(), fn, pack);
    }

    err = cuda_detail::CheckKernelLaunch();
    if (err == cudaSuccess)
    {
      err = cudaMemcpyAsync(&h_ok, d_ok.get(), sizeof(int),
                            cudaMemcpyDeviceToHost, stream);
    }
    if (err == cudaSuccess) { err = cudaStreamSynchronize(stream); }
    if (err != cudaSuccess)
    {
      cuda_detail::ReportCudaError(ctx, "exec::Cuda::TransformIf", err,
                                   Policy::Context(z));
      return SUNFALSE;
    }
    return h_ok ? SUNTRUE : SUNFALSE;
  }

  template<class Policy, class Storage, class ExecCtx, class Combine, class Fn,
           class... Args, std::size_t... I>
  static sunbooleantype TransformAndReduce(const ExecCtx& ctx,
                                           typename Policy::Handle z,
                                           sunbooleantype init,
                                           Combine combine, Fn&& fn,
                                           std::index_sequence<I...>,
                                           Args... args)
  {
    const sunindextype N = Policy::Length(z);
    if (N <= 0) { return init; }
    cudaStream_t stream = cuda_detail::GetReduceStream(ctx);
    const auto pack =
      cuda_detail::MakePack(cuda_detail::PrepareArg<Storage>(args)...);

#ifdef SUNDIALS_ENABLE_THRUST_REDUCTIONS
    // Restrict Thrust to uniform-precision Storage (!Storage::mixed).
    // Instantiating CUB's 16x-unrolled thrust::transform_reduce on
    // CudaMixedStorage embeds multi-format dispatch switches inside the
    // unrolled loop, causing severe NVCC compile-time/RAM growth without a
    // runtime speedup; mixed reductions use the shared-memory block kernel
    // on the same stream instead.
    if constexpr (!Storage::mixed)
    {
      if (cuda_detail::UseThrustReductions(ctx))
      {
        try
        {
          auto* zd = Storage::Ptr(z);
          using Functor =
            cuda_detail::ThrustTransformAndReduceFunctor<Storage, decltype(zd),
                                                         std::decay_t<Fn>,
                                                         decltype(pack), I...>;
          return thrust::transform_reduce(
            thrust::cuda::par.on(stream),
            thrust::counting_iterator<sunindextype>(0),
            thrust::counting_iterator<sunindextype>(N), Functor{zd, fn, pack},
            init, combine);
        }
        catch (...)
        {
          cuda_detail::ReportError(ctx, "exec::Cuda::TransformAndReduce",
                                   "Thrust reduction failed", SUN_ERR_EXT_FAIL,
                                   Policy::Context(z));
          return SUNFALSE;
        }
      }
    }
#endif

    const int block = cuda_detail::GetReduceBlockSize(ctx);
    const int grid =
      cuda_detail::GridFor(N, block, cuda_detail::GetReduceMaxBlocks(ctx));
    const size_t ngrid = static_cast<size_t>(grid);
    const size_t shmem = cuda_detail::ReduceShmemBytes<sunbooleantype>(block);

    cuda_detail::HostScratch<sunbooleantype> h_vals;
    cuda_detail::HostScratch<unsigned char> h_has;
    if (!h_vals.Init(ngrid) || !h_has.Init(ngrid))
    {
      cuda_detail::ReportError(ctx, "exec::Cuda::TransformAndReduce",
                               "Host scratch allocation failed",
                               SUN_ERR_MALLOC_FAIL, Policy::Context(z));
      return SUNFALSE;
    }

    cuda_detail::CudaScratchBuf<sunbooleantype> d_vals;
    cuda_detail::CudaScratchBuf<unsigned char> d_has;
    cudaError_t err = d_vals.Acquire(ctx, 0, ngrid);
    if (err == cudaSuccess) { err = d_has.Acquire(ctx, 1, ngrid); }
    if (err != cudaSuccess)
    {
      cuda_detail::ReportCudaError(ctx, "exec::Cuda::TransformAndReduce", err,
                                   Policy::Context(z));
      return SUNFALSE;
    }

    if constexpr (Storage::mixed)
    {
      const auto dst = Storage::MakeWriteView(z);
      cuda_detail::TransformAndReduceKernel<Storage, decltype(dst), Combine,
                                            std::decay_t<Fn>, decltype(pack),
                                            I...>
        <<<grid, block, shmem, stream>>>(N, dst, combine, fn, pack,
                                         d_vals.get(), d_has.get());
    }
    else
    {
      auto* zd = Storage::Ptr(z);
      cuda_detail::TransformAndReduceKernel<Storage, decltype(zd), Combine,
                                            std::decay_t<Fn>, decltype(pack),
                                            I...>
        <<<grid, block, shmem, stream>>>(N, zd, combine, fn, pack,
                                         d_vals.get(), d_has.get());
    }

    err = cuda_detail::CheckKernelLaunch();
    if (err == cudaSuccess)
    {
      err = cudaMemcpyAsync(h_vals.data(), d_vals.get(),
                            ngrid * sizeof(sunbooleantype),
                            cudaMemcpyDeviceToHost, stream);
    }
    if (err == cudaSuccess)
    {
      err = cudaMemcpyAsync(h_has.data(), d_has.get(),
                            ngrid * sizeof(unsigned char),
                            cudaMemcpyDeviceToHost, stream);
    }
    if (err == cudaSuccess) { err = cudaStreamSynchronize(stream); }
    if (err != cudaSuccess)
    {
      cuda_detail::ReportCudaError(ctx, "exec::Cuda::TransformAndReduce", err,
                                   Policy::Context(z));
      return SUNFALSE;
    }

    sunbooleantype acc = init;
    for (size_t b = 0; b < ngrid; ++b)
    {
      if (h_has[b]) { acc = combine(acc, h_vals[b]); }
    }
    return acc;
  }

  template<class Policy, class Storage, class ExecCtx, class Acc, class Combine,
           class MapFn, class... Args, std::size_t... I>
  static Acc Reduce(const ExecCtx& ctx, sunindextype N, Acc init,
                    Combine combine, MapFn&& map_fn, std::index_sequence<I...>,
                    Args... args)
  {
    if (N <= 0) { return init; }
    using DevAcc        = cuda_detail::DeviceScalar_t<Acc>;
    cudaStream_t stream = cuda_detail::GetReduceStream(ctx);
    const auto pack =
      cuda_detail::MakePack(cuda_detail::PrepareArg<Storage>(args)...);

    const DevAcc dev_init = [&]()
    {
      if constexpr (sp::detail::is_complex<Acc>::value)
      {
        return DevAcc{init.real(), init.imag()};
      }
      else { return static_cast<DevAcc>(init); }
    }();

    const auto to_host_acc = [](DevAcc acc) -> Acc
    {
      if constexpr (std::is_same_v<Acc, DevAcc>) { return acc; }
      else if constexpr (sp::detail::is_complex<Acc>::value)
      {
        return Acc{acc.real(), acc.imag()};
      }
      else { return static_cast<Acc>(acc); }
    };

#ifdef SUNDIALS_ENABLE_THRUST_REDUCTIONS
    // Restrict Thrust to uniform-precision Storage (!Storage::mixed).
    // Instantiating CUB's 16x-unrolled thrust::transform_reduce on
    // CudaMixedStorage embeds multi-format dispatch switches inside the
    // unrolled loop, causing severe NVCC compile-time/RAM growth without a
    // runtime speedup; mixed reductions use the shared-memory block kernel
    // on the same stream instead.
    if constexpr (!Storage::mixed)
    {
      if (cuda_detail::UseThrustReductions(ctx))
      {
        try
        {
          using Functor =
            cuda_detail::ThrustMapFunctor<Storage, DevAcc, std::decay_t<MapFn>,
                                          decltype(pack), I...>;
          const DevAcc acc = thrust::transform_reduce(
            thrust::cuda::par.on(stream),
            thrust::counting_iterator<sunindextype>(0),
            thrust::counting_iterator<sunindextype>(N), Functor{map_fn, pack},
            dev_init, combine);
          return to_host_acc(acc);
        }
        catch (...)
        {
          cuda_detail::ReportError(ctx, "exec::Cuda::Reduce",
                                   "Thrust reduction failed");
          return cuda_detail::ErrorNan<Acc>();
        }
      }
    }
#endif

    const int block = cuda_detail::GetReduceBlockSize(ctx);
    const int grid =
      cuda_detail::GridFor(N, block, cuda_detail::GetReduceMaxBlocks(ctx));
    const size_t ngrid = static_cast<size_t>(grid);
    const size_t shmem = cuda_detail::ReduceShmemBytes<DevAcc>(block);

    cuda_detail::HostScratch<DevAcc> h_vals;
    cuda_detail::HostScratch<unsigned char> h_has;
    if (!h_vals.Init(ngrid) || !h_has.Init(ngrid))
    {
      cuda_detail::ReportError(ctx, "exec::Cuda::Reduce",
                               "Host scratch allocation failed",
                               SUN_ERR_MALLOC_FAIL);
      return cuda_detail::ErrorNan<Acc>();
    }

    cuda_detail::CudaScratchBuf<DevAcc> d_vals;
    cuda_detail::CudaScratchBuf<unsigned char> d_has;
    cudaError_t err = d_vals.Acquire(ctx, 0, ngrid);
    if (err == cudaSuccess) { err = d_has.Acquire(ctx, 1, ngrid); }
    if (err != cudaSuccess)
    {
      cuda_detail::ReportCudaError(ctx, "exec::Cuda::Reduce", err);
      return cuda_detail::ErrorNan<Acc>();
    }

    cuda_detail::ReduceKernel<Storage, DevAcc, Combine, std::decay_t<MapFn>,
                              decltype(pack), I...>
      <<<grid, block, shmem, stream>>>(N, combine, map_fn, pack, d_vals.get(),
                                       d_has.get());

    err = cuda_detail::CheckKernelLaunch();
    if (err == cudaSuccess)
    {
      err = cudaMemcpyAsync(h_vals.data(), d_vals.get(),
                            ngrid * sizeof(DevAcc), cudaMemcpyDeviceToHost,
                            stream);
    }
    if (err == cudaSuccess)
    {
      err = cudaMemcpyAsync(h_has.data(), d_has.get(),
                            ngrid * sizeof(unsigned char),
                            cudaMemcpyDeviceToHost, stream);
    }
    if (err == cudaSuccess) { err = cudaStreamSynchronize(stream); }
    if (err != cudaSuccess)
    {
      cuda_detail::ReportCudaError(ctx, "exec::Cuda::Reduce", err);
      return cuda_detail::ErrorNan<Acc>();
    }

    DevAcc acc = dev_init;
    for (size_t b = 0; b < ngrid; ++b)
    {
      if (h_has[b]) { acc = combine(acc, h_vals[b]); }
    }
    return to_host_acc(acc);
  }

  template<class Policy, class Storage, class ExecCtx, class Combine,
           class MapIfFn, class... Args, std::size_t... I>
  static sunrealtype ReduceIf(const ExecCtx& ctx, sunindextype N,
                              sunrealtype empty_val, Combine combine,
                              MapIfFn&& map_if_fn, std::index_sequence<I...>,
                              Args... args)
  {
    if (N <= 0) { return empty_val; }
    using Part             = decltype(blas::real(typename Storage::Value{}));
    const sunrealtype qnan = std::numeric_limits<sunrealtype>::quiet_NaN();
    cudaStream_t stream    = cuda_detail::GetReduceStream(ctx);
    const auto pack =
      cuda_detail::MakePack(cuda_detail::PrepareArg<Storage>(args)...);

#ifdef SUNDIALS_ENABLE_THRUST_REDUCTIONS
    // Restrict Thrust to uniform-precision Storage (!Storage::mixed).
    // Instantiating CUB's 16x-unrolled thrust::transform_reduce on
    // CudaMixedStorage embeds multi-format dispatch switches inside the
    // unrolled loop, causing severe NVCC compile-time/RAM growth without a
    // runtime speedup; mixed reductions use the shared-memory block kernel
    // on the same stream instead.
    if constexpr (!Storage::mixed)
    {
      if (cuda_detail::UseThrustReductions(ctx))
      {
        try
        {
          using OptVal = cuda_detail::ThrustOptionalVal<Part>;
          using Functor =
            cuda_detail::ThrustMapIfFunctor<Storage, Part,
                                            std::decay_t<MapIfFn>,
                                            decltype(pack), I...>;
          using OptCombine = cuda_detail::ThrustOptionalCombine<Part, Combine>;
          const OptVal res = thrust::transform_reduce(
            thrust::cuda::par.on(stream),
            thrust::counting_iterator<sunindextype>(0),
            thrust::counting_iterator<sunindextype>(N),
            Functor{map_if_fn, pack}, OptVal{Part{}, 0}, OptCombine{combine});
          return res.has ? static_cast<sunrealtype>(res.val) : empty_val;
        }
        catch (...)
        {
          cuda_detail::ReportError(ctx, "exec::Cuda::ReduceIf",
                                   "Thrust reduction failed");
          return qnan;
        }
      }
    }
#endif

    const int block = cuda_detail::GetReduceBlockSize(ctx);
    const int grid =
      cuda_detail::GridFor(N, block, cuda_detail::GetReduceMaxBlocks(ctx));
    const size_t ngrid = static_cast<size_t>(grid);
    const size_t shmem = cuda_detail::ReduceShmemBytes<Part>(block);

    cuda_detail::HostScratch<Part> h_vals;
    cuda_detail::HostScratch<unsigned char> h_has;
    if (!h_vals.Init(ngrid) || !h_has.Init(ngrid))
    {
      cuda_detail::ReportError(ctx, "exec::Cuda::ReduceIf",
                               "Host scratch allocation failed",
                               SUN_ERR_MALLOC_FAIL);
      return qnan;
    }

    cuda_detail::CudaScratchBuf<Part> d_vals;
    cuda_detail::CudaScratchBuf<unsigned char> d_has;
    cudaError_t err = d_vals.Acquire(ctx, 0, ngrid);
    if (err == cudaSuccess) { err = d_has.Acquire(ctx, 1, ngrid); }
    if (err != cudaSuccess)
    {
      cuda_detail::ReportCudaError(ctx, "exec::Cuda::ReduceIf", err);
      return qnan;
    }

    cuda_detail::ReduceIfKernel<Storage, Part, Combine, std::decay_t<MapIfFn>,
                                decltype(pack), I...>
      <<<grid, block, shmem, stream>>>(N, combine, map_if_fn, pack,
                                       d_vals.get(), d_has.get());

    err = cuda_detail::CheckKernelLaunch();
    if (err == cudaSuccess)
    {
      err = cudaMemcpyAsync(h_vals.data(), d_vals.get(), ngrid * sizeof(Part),
                            cudaMemcpyDeviceToHost, stream);
    }
    if (err == cudaSuccess)
    {
      err = cudaMemcpyAsync(h_has.data(), d_has.get(),
                            ngrid * sizeof(unsigned char),
                            cudaMemcpyDeviceToHost, stream);
    }
    if (err == cudaSuccess) { err = cudaStreamSynchronize(stream); }
    if (err != cudaSuccess)
    {
      cuda_detail::ReportCudaError(ctx, "exec::Cuda::ReduceIf", err);
      return qnan;
    }

    Part acc{};
    bool found = false;
    for (size_t b = 0; b < ngrid; ++b)
    {
      if (h_has[b])
      {
        acc   = found ? combine(acc, h_vals[b]) : h_vals[b];
        found = true;
      }
    }
    return found ? static_cast<sunrealtype>(acc) : empty_val;
  }

  template<class Policy, class Storage, class ExecCtx, class C>
  static void LinearCombination(const ExecCtx& ctx, int n, const C* c,
                                typename Policy::Handle* x,
                                typename Policy::Handle** array, int column,
                                typename Policy::Handle z)
  {
    using T              = typename Storage::Value;
    const sunindextype N = Policy::Length(z);
    if (N <= 0 || n <= 0) { return; }

    const size_t nterms = static_cast<size_t>(n);
    const auto term     = [&](int j) { return x ? x[j] : array[j][column]; };
    const int block     = cuda_detail::GetBlockSize(ctx);
    const int grid =
      cuda_detail::GridFor(N, block, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);
    auto fail = [&](const char* msg, SUNErrCode code = SUN_ERR_EXT_FAIL)
    {
      cuda_detail::ReportError(ctx, "exec::Cuda::LinearCombination", msg, code,
                               Policy::Context(z));
    };

    if (n <= cuda_detail::kSmallMulti)
    {
      cuda_detail::SmallArray<T, cuda_detail::kSmallMulti> sc{};
      for (int j = 0; j < n; ++j)
      {
        sc[j] = blas::detail::ConvertScalar<T>(c[j]);
      }
      if constexpr (Storage::mixed)
      {
        using View = typename Storage::ReadView;
        cuda_detail::SmallArray<View, cuda_detail::kSmallMulti> sviews{};
        for (int j = 0; j < n; ++j)
        {
          sviews[j] = Storage::MakeReadView(term(j));
        }
        const auto dst = Storage::MakeWriteView(z);
        cuda_detail::LinearCombinationSmallKernel<Storage, decltype(dst), View,
                                                  T>
          <<<grid, block, 0, stream>>>(N, n, sc, sviews, dst);
      }
      else
      {
        using Ptr = const typename Storage::StorageType*;
        cuda_detail::SmallArray<Ptr, cuda_detail::kSmallMulti> sptrs{};
        for (int j = 0; j < n; ++j) { sptrs[j] = Storage::Ptr(term(j)); }
        auto* zd = Storage::Ptr(z);
        cuda_detail::LinearCombinationSmallKernel<Storage, decltype(zd), Ptr, T>
          <<<grid, block, 0, stream>>>(N, n, sc, sptrs, zd);
      }
      const cudaError_t err = cuda_detail::CheckKernelLaunch();
      if (err != cudaSuccess) { fail(cudaGetErrorString(err)); }
      return;
    }

    cuda_detail::HostScratch<T, 64> h_c;
    if (!h_c.Init(nterms))
    {
      fail("Host allocation failed for LinearCombination coefficients",
           SUN_ERR_MALLOC_FAIL);
      return;
    }
    for (int j = 0; j < n; ++j)
    {
      h_c[static_cast<size_t>(j)] = blas::detail::ConvertScalar<T>(c[j]);
    }

    if constexpr (Storage::mixed)
    {
      using View = typename Storage::ReadView;
      cuda_detail::HostScratch<View, 64> h_views;
      if (!h_views.Init(nterms))
      {
        fail("Host allocation failed for LinearCombination operand views",
             SUN_ERR_MALLOC_FAIL);
        return;
      }
      for (int j = 0; j < n; ++j)
      {
        h_views[static_cast<size_t>(j)] = Storage::MakeReadView(term(j));
      }

      cuda_detail::CudaScratchBuf<T> d_c;
      cuda_detail::CudaScratchBuf<View> d_views;
      cudaError_t err = d_c.Acquire(ctx, 0, nterms);
      if (err == cudaSuccess) { err = d_views.Acquire(ctx, 1, nterms); }
      if (err == cudaSuccess)
      {
        err = cudaMemcpyAsync(d_c.get(), h_c.data(), nterms * sizeof(T),
                              cudaMemcpyHostToDevice, stream);
      }
      if (err == cudaSuccess)
      {
        err = cudaMemcpyAsync(d_views.get(), h_views.data(),
                              nterms * sizeof(View), cudaMemcpyHostToDevice,
                              stream);
      }
      if (err != cudaSuccess)
      {
        fail(cudaGetErrorString(err));
        return;
      }

      const auto dst = Storage::MakeWriteView(z);
      cuda_detail::LinearCombinationKernel<Storage, decltype(dst), View, T>
        <<<grid, block, 0, stream>>>(N, n, d_c.get(), d_views.get(), dst);
      err = cuda_detail::CheckKernelLaunch();
      if (err == cudaSuccess) { err = cudaStreamSynchronize(stream); }
      if (err != cudaSuccess) { fail(cudaGetErrorString(err)); }
    }
    else
    {
      using Ptr = const typename Storage::StorageType*;
      cuda_detail::HostScratch<Ptr, 64> h_ptrs;
      if (!h_ptrs.Init(nterms))
      {
        fail("Host allocation failed for LinearCombination operand pointers",
             SUN_ERR_MALLOC_FAIL);
        return;
      }
      for (int j = 0; j < n; ++j)
      {
        h_ptrs[static_cast<size_t>(j)] = Storage::Ptr(term(j));
      }

      cuda_detail::CudaScratchBuf<T> d_c;
      cuda_detail::CudaScratchBuf<Ptr> d_ptrs;
      cudaError_t err = d_c.Acquire(ctx, 0, nterms);
      if (err == cudaSuccess) { err = d_ptrs.Acquire(ctx, 1, nterms); }
      if (err == cudaSuccess)
      {
        err = cudaMemcpyAsync(d_c.get(), h_c.data(), nterms * sizeof(T),
                              cudaMemcpyHostToDevice, stream);
      }
      if (err == cudaSuccess)
      {
        err = cudaMemcpyAsync(d_ptrs.get(), h_ptrs.data(), nterms * sizeof(Ptr),
                              cudaMemcpyHostToDevice, stream);
      }
      if (err != cudaSuccess)
      {
        fail(cudaGetErrorString(err));
        return;
      }

      auto* zd = Storage::Ptr(z);
      cuda_detail::LinearCombinationKernel<Storage, decltype(zd), Ptr, T>
        <<<grid, block, 0, stream>>>(N, n, d_c.get(), d_ptrs.get(), zd);
      err = cuda_detail::CheckKernelLaunch();
      if (err == cudaSuccess) { err = cudaStreamSynchronize(stream); }
      if (err != cudaSuccess) { fail(cudaGetErrorString(err)); }
    }
  }

  template<class Policy, class Storage, class ExecCtx, class Fn, class... Args,
           std::size_t... I>
  static SUNErrCode MultiTransform(const ExecCtx& ctx, int nvec,
                                   typename Policy::Handle* Z, Fn&& fn,
                                   std::index_sequence<I...>, Args... args)
  {
    if (nvec <= 0) { return SUN_SUCCESS; }
    const sunindextype N = Policy::Length(Z[0]);
    if (N <= 0) { return SUN_SUCCESS; }

    using DstElem   = decltype(cuda_detail::PrepareDst<Storage>(Z[0]));
    const int block = cuda_detail::GetBlockSize(ctx);
    const int grid =
      cuda_detail::GridFor(N, block, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);

    for (int base = 0; base < nvec; base += cuda_detail::kSmallMulti)
    {
      const int batch = std::min(cuda_detail::kSmallMulti, nvec - base);
      cuda_detail::SmallArray<DstElem, cuda_detail::kSmallMulti> dsts{};
      for (int k = 0; k < batch; ++k)
      {
        dsts[k] = cuda_detail::PrepareDst<Storage>(Z[base + k]);
      }
      const auto pack = cuda_detail::MakePack(
        cuda_detail::PrepareBatchArg<Storage>(args, base, batch)...);
      cuda_detail::MultiTransformKernel<Storage, DstElem, std::decay_t<Fn>,
                                        decltype(pack), I...>
        <<<grid, block, 0, stream>>>(N, batch, dsts, fn, pack);
      const cudaError_t err = cuda_detail::CheckKernelLaunch();
      if (err != cudaSuccess)
      {
        return cuda_detail::ReportCudaError(ctx, "exec::Cuda::MultiTransform",
                                            err, Policy::Context(Z[0]));
      }
    }
    return SUN_SUCCESS;
  }

  template<class Policy, class Storage, class ExecCtx, class OutT, class Acc,
           class Combine, class MapFn, class Finalize, class... Args,
           std::size_t... I>
  static SUNErrCode MultiReduce(const ExecCtx& ctx, int nvec, sunindextype N,
                                OutT* out, Acc init, Combine combine,
                                MapFn&& map_fn, Finalize&& finalize,
                                std::index_sequence<I...>, Args... args)
  {
    if (nvec <= 0) { return SUN_SUCCESS; }
    using DevAcc = cuda_detail::DeviceScalar_t<Acc>;

    const DevAcc dev_init = [&]()
    {
      if constexpr (sp::detail::is_complex<Acc>::value)
      {
        return DevAcc{init.real(), init.imag()};
      }
      else { return static_cast<DevAcc>(init); }
    }();

    const auto to_host_acc = [](DevAcc acc) -> Acc
    {
      if constexpr (std::is_same_v<Acc, DevAcc>) { return acc; }
      else if constexpr (sp::detail::is_complex<Acc>::value)
      {
        return Acc{acc.real(), acc.imag()};
      }
      else { return static_cast<Acc>(acc); }
    };

    const auto store_out = [&](int idx, DevAcc acc)
    {
      const auto val = finalize(to_host_acc(acc), N);
      if constexpr (std::is_same_v<OutT, suncomplextype>)
      {
        out[idx] = suncomplextype(static_cast<sunrealtype>(blas::real(val)),
                                  static_cast<sunrealtype>(blas::imag(val)));
      }
      else { out[idx] = static_cast<OutT>(blas::real(val)); }
    };

    if (N <= 0)
    {
      for (int j = 0; j < nvec; ++j) { store_out(j, dev_init); }
      return SUN_SUCCESS;
    }

    cudaStream_t stream = cuda_detail::GetReduceStream(ctx);
    const int block     = cuda_detail::GetReduceBlockSize(ctx);
    const int max_total = cuda_detail::GetReduceMaxBlocks(ctx);
    const size_t shmem  = cuda_detail::ReduceShmemBytes<DevAcc>(block);

    for (int base = 0; base < nvec; base += cuda_detail::kSmallMulti)
    {
      const int batch = std::min(cuda_detail::kSmallMulti, nvec - base);
      // Scale x-blocks inversely with batch size so total blocks (batch*grid_x)
      // stay near max_total (~1024): enough blocks to saturate GPU SMs while
      // fitting the partial-reduction array inside HostScratch's 1024-element
      // stack buffer (zero host heap allocation and small D2H copy).
      const int max_per_vec =
        std::min(max_total, std::max(64, max_total / batch));
      const int grid_x = cuda_detail::GridFor(N, block, max_per_vec);
      const size_t ngrid =
        static_cast<size_t>(batch) * static_cast<size_t>(grid_x);

      cuda_detail::HostScratch<DevAcc> h_vals;
      cuda_detail::HostScratch<unsigned char> h_has;
      if (!h_vals.Init(ngrid) || !h_has.Init(ngrid))
      {
        return cuda_detail::ReportError(ctx, "exec::Cuda::MultiReduce",
                                        "Host scratch allocation failed",
                                        SUN_ERR_MALLOC_FAIL);
      }

      cuda_detail::CudaScratchBuf<DevAcc> d_vals;
      cuda_detail::CudaScratchBuf<unsigned char> d_has;
      cudaError_t err = d_vals.Acquire(ctx, 0, ngrid);
      if (err == cudaSuccess) { err = d_has.Acquire(ctx, 1, ngrid); }
      if (err != cudaSuccess)
      {
        return cuda_detail::ReportCudaError(ctx, "exec::Cuda::MultiReduce",
                                            err);
      }

      const auto pack = cuda_detail::MakePack(
        cuda_detail::PrepareBatchArg<Storage>(args, base, batch)...);
      const dim3 grid(static_cast<unsigned int>(grid_x),
                      static_cast<unsigned int>(batch));
      cuda_detail::MultiReduceKernel<Storage, DevAcc, Combine,
                                     std::decay_t<MapFn>, decltype(pack), I...>
        <<<grid, block, shmem, stream>>>(N, batch, combine, map_fn, pack,
                                         d_vals.get(), d_has.get());

      err = cuda_detail::CheckKernelLaunch();
      if (err == cudaSuccess)
      {
        err = cudaMemcpyAsync(h_vals.data(), d_vals.get(),
                              ngrid * sizeof(DevAcc), cudaMemcpyDeviceToHost,
                              stream);
      }
      if (err == cudaSuccess)
      {
        err = cudaMemcpyAsync(h_has.data(), d_has.get(),
                              ngrid * sizeof(unsigned char),
                              cudaMemcpyDeviceToHost, stream);
      }
      if (err == cudaSuccess) { err = cudaStreamSynchronize(stream); }
      if (err != cudaSuccess)
      {
        return cuda_detail::ReportCudaError(ctx, "exec::Cuda::MultiReduce",
                                            err);
      }

      for (int k = 0; k < batch; ++k)
      {
        DevAcc acc          = dev_init;
        const size_t offset = static_cast<size_t>(k) * static_cast<size_t>(grid_x);
        for (int b = 0; b < grid_x; ++b)
        {
          if (h_has[offset + static_cast<size_t>(b)])
          {
            acc = combine(acc, h_vals[offset + static_cast<size_t>(b)]);
          }
        }
        store_out(base + k, acc);
      }
    }
    return SUN_SUCCESS;
  }

  template<class Policy, class ExecCtx>
  static SUNErrCode Convert(const ExecCtx& ctx, sunindextype len,
                            const void* src_data, SUNPrecision src_prec,
                            void* dst_data, SUNPrecision dst_prec)
  {
    if (len < 0) { return SUN_ERR_ARG_CORRUPT; }
    const auto known_src = sp::dispatch<typename Policy::Formats>(
      src_prec, [](auto) { return SUN_SUCCESS; });
    const auto known_dst = sp::dispatch<typename Policy::Formats>(
      dst_prec, [](auto) { return SUN_SUCCESS; });
    if (known_src != SUN_SUCCESS || known_dst != SUN_SUCCESS)
    {
      return SUN_ERR_ARG_INCOMPATIBLE;
    }
    if (blas::IsComplexPrecision(src_prec) &&
        !blas::IsComplexPrecision(dst_prec))
    {
      return SUN_ERR_ARG_INCOMPATIBLE;
    }
    if (len == 0) { return SUN_SUCCESS; }
    if (!src_data || !dst_data) { return SUN_ERR_ARG_CORRUPT; }

    cudaStream_t stream = cuda_detail::GetStream(ctx);
    if (src_prec == dst_prec)
    {
      size_t elem_bytes = 0;
      sp::dispatch_known<typename Policy::Formats>(
        src_prec,
        [&](auto tag)
        {
          elem_bytes = sp::format_traits<tag.value>::bytes;
          return SUN_SUCCESS;
        });
      size_t nbytes = 0;
      if (!cuda_detail::CheckedByteSize(len, elem_bytes, nbytes))
      {
        return SUN_ERR_ARG_OUTOFRANGE;
      }
      if (src_data == dst_data) { return SUN_SUCCESS; }
      if (cuda_detail::RangesOverlap(src_data, nbytes, dst_data, nbytes))
      {
        return SUN_ERR_ARG_INCOMPATIBLE;
      }
      const cudaError_t cerr =
        cudaMemcpyAsync(dst_data, src_data, nbytes, cudaMemcpyDeviceToDevice,
                        stream);
      return cerr == cudaSuccess ? SUN_SUCCESS : SUN_ERR_MEM_FAIL;
    }

    size_t src_bytes     = 0;
    size_t dst_bytes     = 0;
    auto resolve_compute = [](SUNPrecision p, size_t& elem_bytes) -> SUNPrecision
    {
      SUNPrecision out = SUN_PRECISION_NONE;
      sp::dispatch_known<typename Policy::Formats>(
        p,
        [&](auto tag)
        {
          elem_bytes = sp::format_traits<tag.value>::bytes;
          out        = sp::compute_for<sp::op_kind::scalar_free, tag.value>;
          return SUN_SUCCESS;
        });
      return out;
    };
    const SUNPrecision src_c = resolve_compute(src_prec, src_bytes);
    const SUNPrecision dst_c = resolve_compute(dst_prec, dst_bytes);
    size_t src_nbytes        = 0;
    size_t dst_nbytes        = 0;
    if (!cuda_detail::CheckedByteSize(len, src_bytes, src_nbytes) ||
        !cuda_detail::CheckedByteSize(len, dst_bytes, dst_nbytes))
    {
      return SUN_ERR_ARG_OUTOFRANGE;
    }
    if (cuda_detail::RangesOverlap(src_data, src_nbytes, dst_data, dst_nbytes))
    {
      return SUN_ERR_ARG_INCOMPATIBLE;
    }

    const SUNPrecision compute = sp::join(src_c, dst_c);
    return sp::dispatch<blas::ComputeFormats>(
      compute,
      [&](auto id)
      {
        using T = cuda_detail::DeviceScalar_t<sp::compute_type<id.value>>;
        const cuda_detail::CudaReadView<T, typename Policy::Formats> src{
          src_data, src_prec};
        const cuda_detail::CudaWriteView<typename Policy::Formats> dst{
          dst_data, dst_prec};
        const int block = cuda_detail::GetBlockSize(ctx);
        const int grid =
          cuda_detail::GridFor(len, block, cuda_detail::GetMaxBlocks(ctx));
        cuda_detail::ConvertKernel<typename Policy::Formats, T>
          <<<grid, block, 0, stream>>>(len, src, dst);
        return cuda_detail::CheckKernelLaunch() == cudaSuccess
                 ? SUN_SUCCESS
                 : SUN_ERR_MEM_FAIL;
      });
  }

  // ---- BLAS-2 execution hooks ----

  template<class Vec>
  static bool HasVectorData(Vec v)
  {
    return v && v->ops &&
           (v->ops->nvgetdevicearraypointerraw ||
            v->ops->nvgetdevicearraypointer);
  }

  template<class Vec>
  static void* VectorData(Vec v)
  {
    return N_VGetDeviceArrayPointerRaw(v);
  }

  template<class Policy, bool Transpose, class ExecCtx, class MacFn>
  static SUNErrCode ColMajorMatvec(const ExecCtx& ctx, sunindextype M,
                                   sunindextype N, const void* ad,
                                   SUNPrecision prec_A, const void* xd,
                                   SUNPrecision prec_x, void* yd,
                                   SUNPrecision prec_y, MacFn&& mac_fn)
  {
    if (M < 0 || N < 0) { return SUN_ERR_ARG_DIMSMISMATCH; }
    if (M > 0 && N > std::numeric_limits<sunindextype>::max() / M)
    {
      return SUN_ERR_ARG_OUTOFRANGE;
    }
    const sunindextype out_len = Transpose ? N : M;
    if (out_len <= 0) { return SUN_SUCCESS; }
    const int block = cuda_detail::GetBlockSize(ctx);
    const int grid =
      cuda_detail::GridFor(out_len, block, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);

    if (prec_A == SUN_PRECISION_WORKING && prec_x == SUN_PRECISION_WORKING &&
        prec_y == SUN_PRECISION_WORKING)
    {
      cuda_detail::MatvecDirectKernel<SUN_PRECISION_WORKING, Transpose,
                                      std::decay_t<MacFn>>
        <<<grid, block, 0, stream>>>(M, N, ad, xd, yd, mac_fn);
      return cuda_detail::CheckKernelLaunch() == cudaSuccess ? SUN_SUCCESS
                                                             : SUN_ERR_MEM_FAIL;
    }

    if (prec_A == prec_x && prec_x == prec_y)
    {
      return sp::dispatch_known<typename Policy::Formats>(
        prec_A,
        [&](auto tag)
        {
          cuda_detail::MatvecDirectKernel<tag.value, Transpose,
                                          std::decay_t<MacFn>>
            <<<grid, block, 0, stream>>>(M, N, ad, xd, yd, mac_fn);
          return cuda_detail::CheckKernelLaunch() == cudaSuccess
                   ? SUN_SUCCESS
                   : SUN_ERR_MEM_FAIL;
        });
    }

    auto resolve_compute = [](SUNPrecision p) -> SUNPrecision
    {
      SUNPrecision out = SUN_PRECISION_NONE;
      sp::dispatch<blas::AllBuiltinStorageFormats>(
        p,
        [&](auto tag)
        {
          out = sp::compute_for<sp::op_kind::scalar_free, tag.value>;
          return SUN_SUCCESS;
        });
      return out;
    };
    const SUNPrecision compute =
      sp::join(resolve_compute(prec_A),
               sp::join(resolve_compute(prec_x), resolve_compute(prec_y)));
    return sp::dispatch_known<blas::ComputeFormats>(
      compute,
      [&](auto id)
      {
        using T = cuda_detail::DeviceScalar_t<sp::compute_type<id.value>>;
        const cuda_detail::CudaReadView<T, typename Policy::Formats> A{ad,
                                                                       prec_A};
        const cuda_detail::CudaReadView<T, blas::AllBuiltinStorageFormats> x{
          xd, prec_x};
        const cuda_detail::CudaWriteView<blas::AllBuiltinStorageFormats> y{
          yd, prec_y};
        cuda_detail::MatvecMixedKernel<typename Policy::Formats,
                                       blas::AllBuiltinStorageFormats, T,
                                       Transpose, std::decay_t<MacFn>>
          <<<grid, block, 0, stream>>>(M, N, A, x, y, mac_fn);
        return cuda_detail::CheckKernelLaunch() == cudaSuccess
                 ? SUN_SUCCESS
                 : SUN_ERR_MEM_FAIL;
      });
  }
};

} // namespace sundials::precision::exec

#endif // SUNDIALS_BLAS_EXEC_CUDA_CUH
