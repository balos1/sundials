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
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cuda/std/complex>
#include <cuda_runtime.h>
#include <type_traits>
#include <utility>
#include <vector>

#include <sundials/sundials_nvector.h>

#include "sundials_blas_types.hpp"

namespace sundials::precision::exec {

namespace sp   = sundials::precision;
namespace blas = sundials::precision::blas;

// Optional execution context returned by Policy::ExecContext(Handle).
struct CudaExecContext
{
  cudaStream_t stream = nullptr;
  int block_size      = 256;
  int max_blocks      = 256;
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
  using type = cuda::std::complex<T>;
};

#if defined(SUNDIALS_HOST_HAVE_NATIVE_HALF)
template<>
struct DeviceScalar<_Float16>
{
  using type = float;
};
#endif

#if defined(SUNDIALS_HOST_HAVE_NATIVE_BFLOAT16)
template<>
struct DeviceScalar<__bf16>
{
  using type = float;
};
#endif

template<class T>
using DeviceScalar_t = typename DeviceScalar<T>::type;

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
inline int GetMaxBlocks(const ExecCtx& ctx)
{
  if constexpr (std::is_same_v<std::decay_t<ExecCtx>, CudaExecContext>)
  {
    return ctx.max_blocks > 0 ? ctx.max_blocks : 256;
  }
  else
  {
    (void)ctx;
    return 256;
  }
}

inline constexpr int kBlockSize = 256;

inline int GridFor(sunindextype n, int max_blocks = 256)
{
  if (n <= 0) { return 0; }
  const sunindextype blocks = (n + kBlockSize - 1) / kBlockSize;
  return static_cast<int>(
    blocks < static_cast<sunindextype>(max_blocks) ? blocks : max_blocks);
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
inline DevicePack<std::decay_t<Ts>...> MakePack(Ts... args)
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

// Trivially-copyable tagged device views for mixed-precision kernels.
template<class T, class Formats>
struct CudaReadView
{
  const void* ptr   = nullptr;
  SUNPrecision prec = SUN_PRECISION_NONE;

  __device__ T Load(sunindextype i) const
  {
    T out{};
    sp::dispatch_known<Formats>(
      prec,
      [&](auto tag)
      {
        using Traits = sp::format_traits<tag.value>;
        using ST     = typename Traits::storage_type;
        if constexpr (sp::detail::is_complex<T>::value ||
                      Traits::domain == SUN_PRECISION_DOMAIN_REAL)
        {
          out = Traits::template load<T>(static_cast<const ST*>(ptr) + i);
        }
        return SUN_SUCCESS;
      });
    return out;
  }
};

template<class Formats>
struct CudaWriteView
{
  void* ptr         = nullptr;
  SUNPrecision prec = SUN_PRECISION_NONE;

  template<class OutT>
  __device__ void Store(sunindextype i, OutT val) const
  {
    sp::dispatch_known<Formats>(
      prec,
      [&](auto tag)
      {
        using Traits = sp::format_traits<tag.value>;
        using ST     = typename Traits::storage_type;
        if constexpr (Traits::domain == SUN_PRECISION_DOMAIN_COMPLEX ||
                      !sp::detail::is_complex<OutT>::value)
        {
          Traits::store(static_cast<ST*>(ptr) + i, val);
        }
        return SUN_SUCCESS;
      });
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
__device__ inline auto LoadElem(const Prepared& p, sunindextype i)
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

  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype gstride =
    static_cast<sunindextype>(gridDim.x) * blockDim.x;
  for (sunindextype k = tid; k < count; k += gstride)
  {
    const sunindextype idx = start + k * stride;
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
  __shared__ sunbooleantype s_val[kBlockSize];
  __shared__ unsigned char s_has[kBlockSize];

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

  for (int offset = kBlockSize / 2; offset > 0; offset >>= 1)
  {
    if (t < offset && s_has[t + offset])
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
  __shared__ Acc s_val[kBlockSize];
  __shared__ unsigned char s_has[kBlockSize];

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

  for (int offset = kBlockSize / 2; offset > 0; offset >>= 1)
  {
    if (t < offset && s_has[t + offset])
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
  __shared__ Part s_val[kBlockSize];
  __shared__ unsigned char s_has[kBlockSize];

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

  for (int offset = kBlockSize / 2; offset > 0; offset >>= 1)
  {
    if (t < offset && s_has[t + offset])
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

template<SUNPrecision Id, bool Transpose, class ProdFn>
__global__ void MatvecDirectKernel(sunindextype M, sunindextype N,
                                   const void* ad, const void* xd, void* yd,
                                   ProdFn prod_fn)
{
  using Traits   = sp::format_traits<Id>;
  using StorageT = DeviceScalar_t<typename Traits::storage_type>;
  using T =
    DeviceScalar_t<sp::compute_type<sp::compute_for<sp::op_kind::scalar_carrying, Id>>>;
  constexpr bool dn = std::is_same_v<StorageT, T>;

  const auto* ap = static_cast<const StorageT*>(ad);
  const auto* xp = static_cast<const StorageT*>(xd);
  auto* yp       = static_cast<StorageT*>(yd);

  auto load = [](const StorageT* p, sunindextype idx) -> T
  {
    if constexpr (dn) { return p[idx]; }
    else { return Traits::template load<T>(p + idx); }
  };
  auto store = [](StorageT* p, sunindextype idx, T v)
  {
    if constexpr (dn) { p[idx] = v; }
    else { Traits::store(p + idx, v); }
  };

  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;

  if constexpr (!Transpose)
  {
    // Consecutive threads read consecutive rows in column-major A (coalesced).
    for (sunindextype i = tid; i < M; i += stride)
    {
      T sum{0};
      for (sunindextype j = 0; j < N; ++j)
      {
        sum += prod_fn(load(ap, j * M + i), load(xp, j));
      }
      store(yp, i, sum);
    }
  }
  else
  {
    for (sunindextype j = tid; j < N; j += stride)
    {
      T sum{0};
      for (sunindextype i = 0; i < M; ++i)
      {
        sum += prod_fn(load(ap, j * M + i), load(xp, i));
      }
      store(yp, j, sum);
    }
  }
}

template<class FormatsA, class FormatsVec, class T, bool Transpose, class ProdFn>
__global__ void MatvecMixedKernel(sunindextype M, sunindextype N,
                                  CudaReadView<T, FormatsA> A,
                                  CudaReadView<T, FormatsVec> x,
                                  CudaWriteView<FormatsVec> y, ProdFn prod_fn)
{
  const sunindextype tid =
    static_cast<sunindextype>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sunindextype stride = static_cast<sunindextype>(gridDim.x) * blockDim.x;

  if constexpr (!Transpose)
  {
    for (sunindextype i = tid; i < M; i += stride)
    {
      T sum{0};
      for (sunindextype j = 0; j < N; ++j)
      {
        sum += prod_fn(A.Load(j * M + i), x.Load(j));
      }
      y.Store(i, sum);
    }
  }
  else
  {
    for (sunindextype j = tid; j < N; j += stride)
    {
      T sum{0};
      for (sunindextype i = 0; i < M; ++i)
      {
        sum += prod_fn(A.Load(j * M + i), x.Load(i));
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

  __device__ static Value LoadAt(const StorageType* ptr, sunindextype i)
  {
    if constexpr (direct_native) { return ptr[i]; }
    else { return Traits::template load<Value>(ptr + i); }
  }

  template<class U>
  __device__ static void StoreAt(StorageType* ptr, sunindextype i, U x)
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
    const int grid      = cuda_detail::GridFor(N, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);
    const auto pack =
      cuda_detail::MakePack(cuda_detail::PrepareArg<Storage>(args)...);
    if constexpr (Storage::mixed)
    {
      const auto dst = Storage::MakeWriteView(z);
      cuda_detail::TransformKernel<Storage, decltype(dst), std::decay_t<Fn>,
                                   decltype(pack), I...>
        <<<grid, cuda_detail::kBlockSize, 0, stream>>>(N, dst, fn, pack);
    }
    else
    {
      auto* zd = Storage::Ptr(z);
      cuda_detail::TransformKernel<Storage, decltype(zd), std::decay_t<Fn>,
                                   decltype(pack), I...>
        <<<grid, cuda_detail::kBlockSize, 0, stream>>>(N, zd, fn, pack);
    }
  }

  template<class Policy, SUNPrecision Id, class ExecCtx, class Fn>
  static void TransformStrided(const ExecCtx& ctx, typename Policy::Handle z,
                               sunindextype start, sunindextype count,
                               sunindextype stride, Fn&& fn)
  {
    if (count <= 0) { return; }
    const int grid =
      cuda_detail::GridFor(count, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);
    cuda_detail::TransformStridedKernel<Id, std::decay_t<Fn>>
      <<<grid, cuda_detail::kBlockSize, 0, stream>>>(Policy::Data(z), start,
                                                     count, stride, fn);
  }

  template<class Policy, class Storage, class ExecCtx, class Fn, class... Args,
           std::size_t... I>
  static sunbooleantype TransformIf(const ExecCtx& ctx,
                                    typename Policy::Handle z, Fn&& fn,
                                    std::index_sequence<I...>, Args... args)
  {
    const sunindextype N = Policy::Length(z);
    if (N <= 0) { return SUNTRUE; }
    const int grid      = cuda_detail::GridFor(N, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);
    const auto pack =
      cuda_detail::MakePack(cuda_detail::PrepareArg<Storage>(args)...);

    int* d_ok = nullptr;
    int h_ok  = 1;
    cudaMalloc(&d_ok, sizeof(int));
    cudaMemcpyAsync(d_ok, &h_ok, sizeof(int), cudaMemcpyHostToDevice, stream);

    if constexpr (Storage::mixed)
    {
      const auto dst = Storage::MakeWriteView(z);
      cuda_detail::TransformIfKernel<Storage, decltype(dst), std::decay_t<Fn>,
                                     decltype(pack), I...>
        <<<grid, cuda_detail::kBlockSize, 0, stream>>>(N, dst, d_ok, fn, pack);
    }
    else
    {
      auto* zd = Storage::Ptr(z);
      cuda_detail::TransformIfKernel<Storage, decltype(zd), std::decay_t<Fn>,
                                     decltype(pack), I...>
        <<<grid, cuda_detail::kBlockSize, 0, stream>>>(N, zd, d_ok, fn, pack);
    }

    cudaMemcpyAsync(&h_ok, d_ok, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_ok);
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
    const int grid      = cuda_detail::GridFor(N, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);
    const auto pack =
      cuda_detail::MakePack(cuda_detail::PrepareArg<Storage>(args)...);

    sunbooleantype* d_vals = nullptr;
    unsigned char* d_has   = nullptr;
    cudaMalloc(&d_vals, static_cast<size_t>(grid) * sizeof(sunbooleantype));
    cudaMalloc(&d_has, static_cast<size_t>(grid) * sizeof(unsigned char));

    if constexpr (Storage::mixed)
    {
      const auto dst = Storage::MakeWriteView(z);
      cuda_detail::TransformAndReduceKernel<Storage, decltype(dst), Combine,
                                            std::decay_t<Fn>, decltype(pack),
                                            I...>
        <<<grid, cuda_detail::kBlockSize, 0, stream>>>(N, dst, combine, fn,
                                                       pack, d_vals, d_has);
    }
    else
    {
      auto* zd = Storage::Ptr(z);
      cuda_detail::TransformAndReduceKernel<Storage, decltype(zd), Combine,
                                            std::decay_t<Fn>, decltype(pack),
                                            I...>
        <<<grid, cuda_detail::kBlockSize, 0, stream>>>(N, zd, combine, fn, pack,
                                                       d_vals, d_has);
    }

    std::vector<sunbooleantype> h_vals(static_cast<size_t>(grid));
    std::vector<unsigned char> h_has(static_cast<size_t>(grid));
    cudaMemcpyAsync(h_vals.data(), d_vals,
                    static_cast<size_t>(grid) * sizeof(sunbooleantype),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_has.data(), d_has,
                    static_cast<size_t>(grid) * sizeof(unsigned char),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_vals);
    cudaFree(d_has);

    sunbooleantype acc = init;
    for (int b = 0; b < grid; ++b)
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
    using DevAcc = cuda_detail::DeviceScalar_t<Acc>;
    const int grid      = cuda_detail::GridFor(N, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);
    const auto pack =
      cuda_detail::MakePack(cuda_detail::PrepareArg<Storage>(args)...);

    DevAcc* d_vals       = nullptr;
    unsigned char* d_has = nullptr;
    cudaMalloc(&d_vals, static_cast<size_t>(grid) * sizeof(DevAcc));
    cudaMalloc(&d_has, static_cast<size_t>(grid) * sizeof(unsigned char));

    cuda_detail::ReduceKernel<Storage, DevAcc, Combine, std::decay_t<MapFn>,
                              decltype(pack), I...>
      <<<grid, cuda_detail::kBlockSize, 0, stream>>>(N, combine, map_fn, pack,
                                                     d_vals, d_has);

    std::vector<DevAcc> h_vals(static_cast<size_t>(grid));
    std::vector<unsigned char> h_has(static_cast<size_t>(grid));
    cudaMemcpyAsync(h_vals.data(), d_vals,
                    static_cast<size_t>(grid) * sizeof(DevAcc),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_has.data(), d_has,
                    static_cast<size_t>(grid) * sizeof(unsigned char),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_vals);
    cudaFree(d_has);

    DevAcc acc = static_cast<DevAcc>(init);
    for (int b = 0; b < grid; ++b)
    {
      if (h_has[b]) { acc = combine(acc, h_vals[b]); }
    }
    if constexpr (std::is_same_v<Acc, DevAcc>) { return acc; }
    else { return Acc{acc.real(), acc.imag()}; }
  }

  template<class Policy, class Storage, class ExecCtx, class Combine,
           class MapIfFn, class... Args, std::size_t... I>
  static sunrealtype ReduceIf(const ExecCtx& ctx, sunindextype N,
                              sunrealtype empty_val, Combine combine,
                              MapIfFn&& map_if_fn, std::index_sequence<I...>,
                              Args... args)
  {
    if (N <= 0) { return empty_val; }
    using Part          = decltype(blas::real(typename Storage::Value{}));
    const int grid      = cuda_detail::GridFor(N, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);
    const auto pack =
      cuda_detail::MakePack(cuda_detail::PrepareArg<Storage>(args)...);

    Part* d_vals         = nullptr;
    unsigned char* d_has = nullptr;
    cudaMalloc(&d_vals, static_cast<size_t>(grid) * sizeof(Part));
    cudaMalloc(&d_has, static_cast<size_t>(grid) * sizeof(unsigned char));

    cuda_detail::ReduceIfKernel<Storage, Part, Combine, std::decay_t<MapIfFn>,
                                decltype(pack), I...>
      <<<grid, cuda_detail::kBlockSize, 0, stream>>>(N, combine, map_if_fn,
                                                     pack, d_vals, d_has);

    std::vector<Part> h_vals(static_cast<size_t>(grid));
    std::vector<unsigned char> h_has(static_cast<size_t>(grid));
    cudaMemcpyAsync(h_vals.data(), d_vals,
                    static_cast<size_t>(grid) * sizeof(Part),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_has.data(), d_has,
                    static_cast<size_t>(grid) * sizeof(unsigned char),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_vals);
    cudaFree(d_has);

    Part acc{};
    bool found = false;
    for (int b = 0; b < grid; ++b)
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

    const auto term     = [&](int j) { return x ? x[j] : array[j][column]; };
    const int grid      = cuda_detail::GridFor(N, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);

    std::vector<T> h_c(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j)
    {
      h_c[j] = blas::detail::ConvertScalar<T>(c[j]);
    }
    T* d_c = nullptr;
    cudaMalloc(&d_c, static_cast<size_t>(n) * sizeof(T));
    cudaMemcpyAsync(d_c, h_c.data(), static_cast<size_t>(n) * sizeof(T),
                    cudaMemcpyHostToDevice, stream);

    if constexpr (Storage::mixed)
    {
      using View = typename Storage::ReadView;
      std::vector<View> h_views(static_cast<size_t>(n));
      for (int j = 0; j < n; ++j)
      {
        h_views[j] = Storage::MakeReadView(term(j));
      }
      View* d_views = nullptr;
      cudaMalloc(&d_views, static_cast<size_t>(n) * sizeof(View));
      cudaMemcpyAsync(d_views, h_views.data(),
                      static_cast<size_t>(n) * sizeof(View),
                      cudaMemcpyHostToDevice, stream);

      const auto dst = Storage::MakeWriteView(z);
      cuda_detail::LinearCombinationKernel<Storage, decltype(dst), View, T>
        <<<grid, cuda_detail::kBlockSize, 0, stream>>>(N, n, d_c, d_views, dst);
      cudaStreamSynchronize(stream);
      cudaFree(d_views);
    }
    else
    {
      using Ptr = const typename Storage::StorageType*;
      std::vector<Ptr> h_ptrs(static_cast<size_t>(n));
      for (int j = 0; j < n; ++j) { h_ptrs[j] = Storage::Ptr(term(j)); }
      Ptr* d_ptrs = nullptr;
      cudaMalloc(&d_ptrs, static_cast<size_t>(n) * sizeof(Ptr));
      cudaMemcpyAsync(d_ptrs, h_ptrs.data(),
                      static_cast<size_t>(n) * sizeof(Ptr),
                      cudaMemcpyHostToDevice, stream);

      auto* zd = Storage::Ptr(z);
      cuda_detail::LinearCombinationKernel<Storage, decltype(zd), Ptr, T>
        <<<grid, cuda_detail::kBlockSize, 0, stream>>>(N, n, d_c, d_ptrs, zd);
      cudaStreamSynchronize(stream);
      cudaFree(d_ptrs);
    }

    cudaFree(d_c);
  }

  template<class Policy, class ExecCtx>
  static SUNErrCode Convert(const ExecCtx& ctx, sunindextype len,
                            const void* src_data, SUNPrecision src_prec,
                            void* dst_data, SUNPrecision dst_prec)
  {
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
      const cudaError_t cerr = cudaMemcpyAsync(
        dst_data, src_data, static_cast<size_t>(len) * elem_bytes,
        cudaMemcpyDeviceToDevice, stream);
      return cerr == cudaSuccess ? SUN_SUCCESS : SUN_ERR_MEM_FAIL;
    }

    const SUNPrecision compute = sp::join(src_prec, dst_prec);
    return sp::dispatch<blas::ComputeFormats>(
      compute,
      [&](auto id)
      {
        using T = cuda_detail::DeviceScalar_t<sp::compute_type<id.value>>;
        const cuda_detail::CudaReadView<T, typename Policy::Formats> src{
          src_data, src_prec};
        const cuda_detail::CudaWriteView<typename Policy::Formats> dst{
          dst_data, dst_prec};
        const int grid =
          cuda_detail::GridFor(len, cuda_detail::GetMaxBlocks(ctx));
        cuda_detail::ConvertKernel<typename Policy::Formats, T>
          <<<grid, cuda_detail::kBlockSize, 0, stream>>>(len, src, dst);
        return SUN_SUCCESS;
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

  template<class Policy, bool Transpose, class ExecCtx, class ProdFn>
  static SUNErrCode ColMajorMatvec(const ExecCtx& ctx, sunindextype M,
                                   sunindextype N, const void* ad,
                                   SUNPrecision prec_A, const void* xd,
                                   SUNPrecision prec_x, void* yd,
                                   SUNPrecision prec_y, ProdFn&& prod_fn)
  {
    const sunindextype out_len = Transpose ? N : M;
    if (out_len <= 0) { return SUN_SUCCESS; }
    const int grid =
      cuda_detail::GridFor(out_len, cuda_detail::GetMaxBlocks(ctx));
    cudaStream_t stream = cuda_detail::GetStream(ctx);

    if (prec_A == SUN_PRECISION_WORKING && prec_x == SUN_PRECISION_WORKING &&
        prec_y == SUN_PRECISION_WORKING)
    {
      cuda_detail::MatvecDirectKernel<SUN_PRECISION_WORKING, Transpose,
                                      std::decay_t<ProdFn>>
        <<<grid, cuda_detail::kBlockSize, 0, stream>>>(M, N, ad, xd, yd,
                                                       prod_fn);
      return SUN_SUCCESS;
    }

    if (prec_A == prec_x && prec_x == prec_y)
    {
      return sp::dispatch_known<typename Policy::Formats>(
        prec_A,
        [&](auto tag)
        {
          cuda_detail::MatvecDirectKernel<tag.value, Transpose,
                                          std::decay_t<ProdFn>>
            <<<grid, cuda_detail::kBlockSize, 0, stream>>>(M, N, ad, xd, yd,
                                                           prod_fn);
          return SUN_SUCCESS;
        });
    }

    const SUNPrecision compute = sp::join(prec_A, sp::join(prec_x, prec_y));
    return sp::dispatch_known<blas::ComputeFormats>(
      compute,
      [&](auto id)
      {
        using T = cuda_detail::DeviceScalar_t<sp::compute_type<id.value>>;
        const cuda_detail::CudaReadView<T, typename Policy::Formats> A{ad,
                                                                       prec_A};
        const cuda_detail::CudaReadView<T, blas::ComputeFormats> x{xd, prec_x};
        const cuda_detail::CudaWriteView<blas::ComputeFormats> y{yd, prec_y};
        cuda_detail::MatvecMixedKernel<typename Policy::Formats,
                                       blas::ComputeFormats, T, Transpose,
                                       std::decay_t<ProdFn>>
          <<<grid, cuda_detail::kBlockSize, 0, stream>>>(M, N, A, x, y,
                                                         prod_fn);
        return SUN_SUCCESS;
      });
  }
};

} // namespace sundials::precision::exec

#endif // SUNDIALS_BLAS_EXEC_CUDA_CUH
