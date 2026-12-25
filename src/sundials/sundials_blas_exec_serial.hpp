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
 * Sequential CPU execution backend (exec::Serial) for SUNDIALS BLAS-1
 * and BLAS-2 runtime mixed-precision engines.
 *
 * Uses hoisted typed pointers for same-format execution and once-per-call
 * Reader/Writer function pointers with 256-element L1 stack tiles for
 * mixed-format execution. Other backends (OpenMP, CUDA, HIP, SYCL, etc.)
 * provide their own Exec struct implementing the same hooks.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_BLAS_EXEC_SERIAL_HPP
#define SUNDIALS_BLAS_EXEC_SERIAL_HPP

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>

#include <sundials/sundials_nvector.h>

#include "sundials_blas_types.hpp"

namespace sundials::precision::exec {

namespace sp   = sundials::precision;
namespace blas = sundials::precision::blas;

inline constexpr sunindextype Tile = 256;

// ---- Tiled raw-pointer Reader / Writer (reused by BLAS-1 and BLAS-2) ----

template<class Value>
struct RawReader
{
  using ReadFn = void (*)(const void* base, sunindextype offset, Value* out,
                          sunindextype count);
  const void* base = nullptr;
  ReadFn fn        = nullptr; // nullptr means direct const Value* read

  const Value* ReadTile(sunindextype offset, Value* scratch,
                        sunindextype count) const
  {
    if (!fn) { return static_cast<const Value*>(base) + offset; }
    fn(base, offset, scratch, count);
    return scratch;
  }
};

template<class Value, class Formats = blas::ComputeFormats>
inline RawReader<Value> MakeRawReader(const void* data, SUNPrecision prec)
{
  constexpr bool target_complex = sp::detail::is_complex<Value>::value;
  RawReader<Value> r{data, nullptr};
  const auto resolve = [&](auto tag) -> SUNErrCode
  {
    using S  = sp::format_traits<decltype(tag)::value>;
    using ST = typename S::storage_type;
    if constexpr (std::is_same_v<ST, Value>)
    {
      r.fn = nullptr;
      return SUN_SUCCESS;
    }
    else if constexpr (target_complex || S::domain == SUN_PRECISION_DOMAIN_REAL)
    {
      r.fn = [](const void* base, sunindextype offset, Value* out,
                sunindextype count)
      {
        const auto* src = static_cast<const ST*>(base) + offset;
        for (sunindextype i = 0; i < count; ++i)
        {
          out[i] = S::template load<Value>(src + i);
        }
      };
      return SUN_SUCCESS;
    }
    else { return SUN_ERR_ARG_INCOMPATIBLE; }
  };
  [[maybe_unused]] const auto err = sp::dispatch_known<Formats>(prec, resolve);
  assert(err == SUN_SUCCESS);
  return r;
}

template<class OutT>
struct RawWriter
{
  using WriteFn = void (*)(void* base, sunindextype offset, const OutT* in,
                           sunindextype count);
  void* base = nullptr;
  WriteFn fn = nullptr; // nullptr means direct OutT* write

  OutT* WritePtr(sunindextype offset, OutT* scratch) const
  {
    return fn ? scratch : static_cast<OutT*>(base) + offset;
  }

  void CommitTile(sunindextype offset, const OutT* in, sunindextype count) const
  {
    if (fn) { fn(base, offset, in, count); }
  }

  void WriteTile(sunindextype offset, const OutT* in, sunindextype count) const
  {
    if (fn) { fn(base, offset, in, count); }
    else
    {
      auto* dst = static_cast<OutT*>(base) + offset;
      if (dst != in) { std::memcpy(dst, in, static_cast<size_t>(count) * sizeof(OutT)); }
    }
  }
};

template<class OutT, class Formats = blas::ComputeFormats>
inline RawWriter<OutT> MakeRawWriter(void* data, SUNPrecision prec)
{
  RawWriter<OutT> w{data, nullptr};
  const auto resolve = [&](auto tag) -> SUNErrCode
  {
    using S  = sp::format_traits<decltype(tag)::value>;
    using ST = typename S::storage_type;
    if constexpr (std::is_same_v<ST, OutT>)
    {
      w.fn = nullptr;
      return SUN_SUCCESS;
    }
    else if constexpr (S::domain == SUN_PRECISION_DOMAIN_COMPLEX ||
                       !sp::detail::is_complex<OutT>::value)
    {
      w.fn = [](void* base, sunindextype offset, const OutT* in,
                sunindextype count)
      {
        auto* dst = static_cast<ST*>(base) + offset;
        for (sunindextype i = 0; i < count; ++i) { S::store(dst + i, in[i]); }
      };
      return SUN_SUCCESS;
    }
    else { return SUN_ERR_ARG_INCOMPATIBLE; }
  };
  [[maybe_unused]] const auto err = sp::dispatch_known<Formats>(prec, resolve);
  assert(err == SUN_SUCCESS);
  return w;
}

// ---- Storage adapters for exec::Serial ----

template<class Policy, SUNPrecision Id,
         class Compute = typename sp::format_traits<Id>::storage_type>
struct SerialDirectStorage
{
  using Handle                  = typename Policy::Handle;
  using Traits                  = sp::format_traits<Id>;
  using StorageType             = typename Traits::storage_type;
  using Value                   = Compute;
  static constexpr bool complex = Traits::domain == SUN_PRECISION_DOMAIN_COMPLEX;
  static constexpr bool mixed   = false;
  static constexpr bool direct_native = std::is_same_v<StorageType, Value>;

  static StorageType* Ptr(Handle h)
  {
    return static_cast<StorageType*>(Policy::Data(h));
  }

  static Value LoadAt(const StorageType* ptr, sunindextype i)
  {
    if constexpr (direct_native) { return ptr[i]; }
    else { return Traits::template load<Value>(ptr + i); }
  }

  template<class U>
  static void StoreAt(StorageType* ptr, sunindextype i, U x)
  {
    if constexpr (direct_native && std::is_same_v<U, StorageType>)
    {
      ptr[i] = x;
    }
    else { Traits::store(ptr + i, x); }
  }
};

template<class Policy, SUNPrecision Id>
struct SerialMixedStorage
{
  using Handle                  = typename Policy::Handle;
  using Value                   = sp::compute_type<Id>;
  using Reader                  = RawReader<Value>;
  static constexpr bool complex = sp::format_traits<Id>::domain ==
                                  SUN_PRECISION_DOMAIN_COMPLEX;
  static constexpr bool mixed         = true;
  static constexpr bool direct_native = false;

  static Reader MakeReader(Handle h)
  {
    return MakeRawReader<Value, typename Policy::Formats>(Policy::Data(h),
                                                          Policy::Precision(h));
  }

  template<class OutT>
  static RawWriter<OutT> MakeWriter(Handle z)
  {
    return MakeRawWriter<OutT, typename Policy::Formats>(Policy::Data(z),
                                                         Policy::Precision(z));
  }
};

namespace serial_detail {

template<class Storage, class Arg>
inline auto PrepareDirect(Arg arg)
{
  if constexpr (std::is_same_v<Arg, typename Storage::Handle>)
  {
    return Storage::Ptr(arg);
  }
  else { return blas::detail::ConvertScalar<typename Storage::Value>(arg); }
}

template<class Storage, class Prepared>
inline auto LoadDirect(Prepared p, sunindextype i)
{
  if constexpr (std::is_pointer_v<Prepared>) { return Storage::LoadAt(p, i); }
  else { return p; }
}

template<class Storage, class Arg>
inline auto PrepareMixed(Arg arg)
{
  if constexpr (std::is_same_v<Arg, typename Storage::Handle>)
  {
    return Storage::MakeReader(arg);
  }
  else { return blas::detail::ConvertScalar<typename Storage::Value>(arg); }
}

template<class Storage, class Prepared, class Buf>
inline auto ReadMixedTile(const Prepared& p, Buf& buf, sunindextype offset,
                          sunindextype n)
{
  if constexpr (std::is_same_v<Prepared, typename Storage::Reader>)
  {
    return p.ReadTile(offset, buf.data(), n);
  }
  else
  {
    (void)buf;
    (void)offset;
    (void)n;
    return p;
  }
}

template<class TileVal>
inline auto LoadTile(TileVal v, sunindextype i)
{
  if constexpr (std::is_pointer_v<TileVal>) { return v[i]; }
  else { return v; }
}

} // namespace serial_detail

// ---- exec::Serial: sequential CPU execution policy ----

struct Serial
{
  template<class Policy, SUNPrecision Id,
           class Compute = typename sp::format_traits<Id>::storage_type>
  using DirectStorage = SerialDirectStorage<Policy, Id, Compute>;

  template<class Policy, SUNPrecision Id>
  using MixedStorage = SerialMixedStorage<Policy, Id>;

  // ---- BLAS-1 execution hooks ----

  template<class Policy, class Storage, class ExecCtx, class Fn, class... Args,
           std::size_t... I>
  static void Transform(const ExecCtx&, typename Policy::Handle z, Fn&& fn,
                        std::index_sequence<I...>, Args... args)
  {
    using Handle = typename Policy::Handle;
    using T      = typename Storage::Value;
    using OutVal = decltype(fn(blas::detail::SampleArg<Handle, T>(args)...));

    const sunindextype N = Policy::Length(z);
    if constexpr (Storage::mixed)
    {
      if constexpr (!sp::detail::is_complex<OutVal>::value || Storage::complex)
      {
        const auto prepared =
          std::make_tuple(serial_detail::PrepareMixed<Storage>(args)...);
        const auto writer = Storage::template MakeWriter<OutVal>(z);
        std::tuple<std::conditional_t<std::is_same_v<Args, Handle>,
                                      std::array<T, Tile>, char>...>
          bufs;
        std::array<OutVal, Tile> out;
        for (sunindextype offset = 0; offset < N;)
        {
          const auto n    = std::min(Tile, N - offset);
          const auto tile = std::make_tuple(
            serial_detail::ReadMixedTile<Storage>(std::get<I>(prepared),
                                                  std::get<I>(bufs), offset,
                                                  n)...);
          OutVal* dst = writer.WritePtr(offset, out.data());
          for (sunindextype i = 0; i < n; ++i)
          {
            dst[i] = fn(serial_detail::LoadTile(std::get<I>(tile), i)...);
          }
          writer.CommitTile(offset, dst, n);
          offset += n;
        }
      }
    }
    else
    {
      if constexpr (!sp::detail::is_complex<OutVal>::value || Storage::complex)
      {
        auto* zd = Storage::Ptr(z);
        const auto prepared =
          std::make_tuple(serial_detail::PrepareDirect<Storage>(args)...);
        for (sunindextype i = 0; i < N; ++i)
        {
          Storage::StoreAt(
            zd, i,
            fn(serial_detail::LoadDirect<Storage>(std::get<I>(prepared), i)...));
        }
      }
    }
  }

  template<class Policy, SUNPrecision Id, class ExecCtx, class Fn>
  static void TransformStrided(const ExecCtx&, typename Policy::Handle z,
                               sunindextype start, sunindextype count,
                               sunindextype stride, Fn&& fn)
  {
    using Traits      = sp::format_traits<Id>;
    using StorageType = typename Traits::storage_type;
    using Compute =
      sp::compute_type<sp::compute_for<sp::op_kind::scalar_carrying, Id>>;
    auto* ptr         = static_cast<StorageType*>(Policy::Data(z));
    for (sunindextype k = 0; k < count; ++k)
    {
      const sunindextype idx = start + k * stride;
      const auto cur         = Traits::template load<Compute>(ptr + idx);
      Traits::store(ptr + idx, fn(cur));
    }
  }

  template<class Policy, class Storage, class ExecCtx, class Fn, class... Args,
           std::size_t... I>
  static sunbooleantype TransformIf(const ExecCtx&, typename Policy::Handle z,
                                    Fn&& fn, std::index_sequence<I...>,
                                    Args... args)
  {
    using Handle         = typename Policy::Handle;
    using T              = typename Storage::Value;
    sunbooleantype ok    = SUNTRUE;
    const sunindextype N = Policy::Length(z);
    if constexpr (Storage::mixed)
    {
      const auto prepared =
        std::make_tuple(serial_detail::PrepareMixed<Storage>(args)...);
      const auto writer = Storage::template MakeWriter<T>(z);
      std::tuple<std::conditional_t<std::is_same_v<Args, Handle>,
                                    std::array<T, Tile>, char>...>
        bufs;
      std::array<T, Tile> out_buf;
      std::array<bool, Tile> keep;
      for (sunindextype offset = 0; offset < N;)
      {
        const auto n    = std::min(Tile, N - offset);
        const auto tile = std::make_tuple(
          serial_detail::ReadMixedTile<Storage>(std::get<I>(prepared),
                                                std::get<I>(bufs), offset,
                                                n)...);
        bool any_skipped = false;
        for (sunindextype i = 0; i < n; ++i)
        {
          T val{};
          if (fn(serial_detail::LoadTile(std::get<I>(tile), i)..., val))
          {
            out_buf[i] = val;
            keep[i]    = true;
          }
          else
          {
            keep[i]     = false;
            any_skipped = true;
            ok          = SUNFALSE;
          }
        }
        if (!any_skipped) { writer.WriteTile(offset, out_buf.data(), n); }
        else
        {
          const auto z_reader = Storage::MakeReader(z);
          std::array<T, Tile> cur_buf;
          const T* cur = z_reader.ReadTile(offset, cur_buf.data(), n);
          for (sunindextype i = 0; i < n; ++i)
          {
            if (!keep[i]) { out_buf[i] = cur[i]; }
          }
          writer.WriteTile(offset, out_buf.data(), n);
        }
        offset += n;
      }
    }
    else
    {
      auto* zd = Storage::Ptr(z);
      const auto prepared =
        std::make_tuple(serial_detail::PrepareDirect<Storage>(args)...);
      for (sunindextype i = 0; i < N; ++i)
      {
        T val{};
        if (fn(serial_detail::LoadDirect<Storage>(std::get<I>(prepared), i)...,
               val))
        {
          Storage::StoreAt(zd, i, val);
        }
        else { ok = SUNFALSE; }
      }
    }
    return ok;
  }

  template<class Policy, class Storage, class ExecCtx, class Combine, class Fn,
           class... Args, std::size_t... I>
  static sunbooleantype TransformAndReduce(const ExecCtx&,
                                           typename Policy::Handle z,
                                           sunbooleantype init,
                                           Combine combine, Fn&& fn,
                                           std::index_sequence<I...>,
                                           Args... args)
  {
    using Handle         = typename Policy::Handle;
    using T              = typename Storage::Value;
    using Pair           = decltype(fn(blas::detail::SampleArg<Handle, T>(args)...));
    using OutVal         = typename Pair::first_type;
    sunbooleantype acc   = init;
    const sunindextype N = Policy::Length(z);
    if constexpr (Storage::mixed)
    {
      if constexpr (!sp::detail::is_complex<OutVal>::value || Storage::complex)
      {
        const auto prepared =
          std::make_tuple(serial_detail::PrepareMixed<Storage>(args)...);
        const auto writer = Storage::template MakeWriter<OutVal>(z);
        std::tuple<std::conditional_t<std::is_same_v<Args, Handle>,
                                      std::array<T, Tile>, char>...>
          bufs;
        std::array<OutVal, Tile> out;
        for (sunindextype offset = 0; offset < N;)
        {
          const auto n    = std::min(Tile, N - offset);
          const auto tile = std::make_tuple(
            serial_detail::ReadMixedTile<Storage>(std::get<I>(prepared),
                                                  std::get<I>(bufs), offset,
                                                  n)...);
          OutVal* dst = writer.WritePtr(offset, out.data());
          for (sunindextype i = 0; i < n; ++i)
          {
            const auto res = fn(serial_detail::LoadTile(std::get<I>(tile), i)...);
            dst[i]         = res.first;
            acc            = combine(acc, res.second);
          }
          writer.CommitTile(offset, dst, n);
          offset += n;
        }
      }
    }
    else
    {
      if constexpr (!sp::detail::is_complex<OutVal>::value || Storage::complex)
      {
        auto* zd = Storage::Ptr(z);
        const auto prepared =
          std::make_tuple(serial_detail::PrepareDirect<Storage>(args)...);
        for (sunindextype i = 0; i < N; ++i)
        {
          const auto res = fn(
            serial_detail::LoadDirect<Storage>(std::get<I>(prepared), i)...);
          Storage::StoreAt(zd, i, res.first);
          acc = combine(acc, res.second);
        }
      }
    }
    return acc;
  }

  template<class Policy, class Storage, class ExecCtx, class Acc, class Combine,
           class MapFn, class... Args, std::size_t... I>
  static Acc Reduce(const ExecCtx&, sunindextype N, Acc init, Combine combine,
                    MapFn&& map_fn, std::index_sequence<I...>, Args... args)
  {
    using Handle = typename Policy::Handle;
    using T      = typename Storage::Value;
    Acc acc      = init;
    if constexpr (Storage::mixed)
    {
      const auto prepared =
        std::make_tuple(serial_detail::PrepareMixed<Storage>(args)...);
      std::tuple<std::conditional_t<std::is_same_v<Args, Handle>,
                                    std::array<T, Tile>, char>...>
        bufs;
      for (sunindextype offset = 0; offset < N;)
      {
        const auto n    = std::min(Tile, N - offset);
        const auto tile = std::make_tuple(
          serial_detail::ReadMixedTile<Storage>(std::get<I>(prepared),
                                                std::get<I>(bufs), offset,
                                                n)...);
        for (sunindextype i = 0; i < n; ++i)
        {
          acc = combine(acc,
                        map_fn(serial_detail::LoadTile(std::get<I>(tile), i)...));
        }
        offset += n;
      }
    }
    else
    {
      const auto prepared =
        std::make_tuple(serial_detail::PrepareDirect<Storage>(args)...);
      for (sunindextype i = 0; i < N; ++i)
      {
        acc = combine(
          acc,
          map_fn(serial_detail::LoadDirect<Storage>(std::get<I>(prepared), i)...));
      }
    }
    return acc;
  }

  template<class Policy, class Storage, class ExecCtx, class Combine,
           class MapIfFn, class... Args, std::size_t... I>
  static sunrealtype ReduceIf(const ExecCtx&, sunindextype N,
                              sunrealtype empty_val, Combine combine,
                              MapIfFn&& map_if_fn, std::index_sequence<I...>,
                              Args... args)
  {
    using Handle = typename Policy::Handle;
    using T      = typename Storage::Value;
    using Part   = decltype(std::real(T{}));
    Part acc{};
    bool found = false;

    auto step = [&](auto... vals)
    {
      Part v{};
      if (map_if_fn(vals..., v))
      {
        acc   = found ? combine(acc, v) : v;
        found = true;
      }
    };

    if constexpr (Storage::mixed)
    {
      const auto prepared =
        std::make_tuple(serial_detail::PrepareMixed<Storage>(args)...);
      std::tuple<std::conditional_t<std::is_same_v<Args, Handle>,
                                    std::array<T, Tile>, char>...>
        bufs;
      for (sunindextype offset = 0; offset < N;)
      {
        const auto n    = std::min(Tile, N - offset);
        const auto tile = std::make_tuple(
          serial_detail::ReadMixedTile<Storage>(std::get<I>(prepared),
                                                std::get<I>(bufs), offset,
                                                n)...);
        for (sunindextype i = 0; i < n; ++i)
        {
          step(serial_detail::LoadTile(std::get<I>(tile), i)...);
        }
        offset += n;
      }
    }
    else
    {
      const auto prepared =
        std::make_tuple(serial_detail::PrepareDirect<Storage>(args)...);
      for (sunindextype i = 0; i < N; ++i)
      {
        step(serial_detail::LoadDirect<Storage>(std::get<I>(prepared), i)...);
      }
    }
    return found ? static_cast<sunrealtype>(acc) : empty_val;
  }

  template<class Policy, class Storage, class ExecCtx, class C>
  static void LinearCombination(const ExecCtx&, int n, const C* c,
                                typename Policy::Handle* x,
                                typename Policy::Handle** array, int column,
                                typename Policy::Handle z)
  {
    using T              = typename Storage::Value;
    const auto term      = [&](int j) { return x ? x[j] : array[j][column]; };
    const sunindextype N = Policy::Length(z);
    if constexpr (Storage::mixed)
    {
      const auto writer = Storage::template MakeWriter<T>(z);
      std::array<T, Tile> val_buf;
      std::array<T, Tile> sum;
      for (sunindextype offset = 0; offset < N;)
      {
        const auto count = std::min(Tile, N - offset);
        T* dst           = writer.WritePtr(offset, sum.data());
        const auto r0    = Storage::MakeReader(term(0));
        const T* v0      = r0.ReadTile(offset, val_buf.data(), count);
        const T first    = blas::detail::ConvertScalar<T>(c[0]);
        for (sunindextype i = 0; i < count; ++i) { dst[i] = first * v0[i]; }
        for (int j = 1; j < n; ++j)
        {
          const auto rj = Storage::MakeReader(term(j));
          const T* vj   = rj.ReadTile(offset, val_buf.data(), count);
          const T coeff = blas::detail::ConvertScalar<T>(c[j]);
          for (sunindextype i = 0; i < count; ++i) { dst[i] += coeff * vj[i]; }
        }
        writer.CommitTile(offset, dst, count);
        offset += count;
      }
    }
    else
    {
      auto* zd = Storage::Ptr(z);
      if (term(0) == z)
      {
        const auto c0 = blas::detail::ConvertScalar<T>(c[0]);
        if (c[0] != SUN_RCONST(1.0))
        {
          for (sunindextype i = 0; i < N; ++i)
          {
            Storage::StoreAt(zd, i, c0 * Storage::LoadAt(zd, i));
          }
        }
        for (int j = 1; j < n; ++j)
        {
          const auto cj  = blas::detail::ConvertScalar<T>(c[j]);
          const auto* xj = Storage::Ptr(term(j));
          for (sunindextype i = 0; i < N; ++i)
          {
            Storage::StoreAt(zd, i,
                             Storage::LoadAt(zd, i) +
                               cj * Storage::LoadAt(xj, i));
          }
        }
      }
      else
      {
        const auto c0  = blas::detail::ConvertScalar<T>(c[0]);
        const auto* x0 = Storage::Ptr(term(0));
        for (sunindextype i = 0; i < N; ++i)
        {
          Storage::StoreAt(zd, i, c0 * Storage::LoadAt(x0, i));
        }
        for (int j = 1; j < n; ++j)
        {
          const auto cj  = blas::detail::ConvertScalar<T>(c[j]);
          const auto* xj = Storage::Ptr(term(j));
          for (sunindextype i = 0; i < N; ++i)
          {
            Storage::StoreAt(zd, i,
                             Storage::LoadAt(zd, i) +
                               cj * Storage::LoadAt(xj, i));
          }
        }
      }
    }
  }

  template<class Policy, class ExecCtx>
  static SUNErrCode Convert(const ExecCtx&, sunindextype len,
                            const void* src_data, SUNPrecision src_prec,
                            void* dst_data, SUNPrecision dst_prec)
  {
    const auto convertFrom = [&](auto from)
    {
      using FromT          = sp::format_traits<from.value>;
      using FromStorage    = typename FromT::storage_type;
      const auto convertTo = [&](auto to) -> SUNErrCode
      {
        using ToT       = sp::format_traits<to.value>;
        using ToStorage = typename ToT::storage_type;
        if constexpr (FromT::domain == SUN_PRECISION_DOMAIN_COMPLEX &&
                      ToT::domain == SUN_PRECISION_DOMAIN_REAL)
        {
          return SUN_ERR_ARG_INCOMPATIBLE;
        }
        else if (len == 0) { return SUN_SUCCESS; }
        else if constexpr (from.value == to.value)
        {
          std::memmove(dst_data, src_data,
                       static_cast<size_t>(len) * FromT::bytes);
          return SUN_SUCCESS;
        }
        else
        {
          const auto a = reinterpret_cast<std::uintptr_t>(src_data);
          const auto b = reinterpret_cast<std::uintptr_t>(dst_data);
          if (a <= b ? b - a < static_cast<size_t>(len) * FromT::bytes
                     : a - b < static_cast<size_t>(len) * ToT::bytes)
          {
            return SUN_ERR_ARG_INCOMPATIBLE;
          }
          const auto* src_ptr = static_cast<const FromStorage*>(src_data);
          auto* dst_ptr       = static_cast<ToStorage*>(dst_data);
          for (sunindextype i = 0; i < len; ++i)
          {
            if constexpr (ToT::domain == SUN_PRECISION_DOMAIN_COMPLEX &&
                          FromT::domain == SUN_PRECISION_DOMAIN_REAL &&
                          sp::detail::is_complex<ToStorage>::value)
            {
              using Part = typename ToStorage::value_type;
              dst_ptr[i] = ToStorage{
                sp::detail::component_cast<Part>(src_ptr[i]), Part{0}};
            }
            else if constexpr (FromT::domain == ToT::domain &&
                               !std::is_same_v<FromStorage, sp::binary16> &&
                               !std::is_same_v<FromStorage, sp::bfloat16> &&
                               !std::is_same_v<ToStorage, sp::binary16> &&
                               !std::is_same_v<ToStorage, sp::bfloat16>)
            {
              if constexpr (sp::detail::is_complex<ToStorage>::value &&
                            sp::detail::is_complex<FromStorage>::value)
              {
                using Part = typename ToStorage::value_type;
                dst_ptr[i] =
                  ToStorage{static_cast<Part>(std::real(src_ptr[i])),
                            static_cast<Part>(std::imag(src_ptr[i]))};
              }
              else if constexpr (!sp::detail::is_complex<ToStorage>::value &&
                                 !sp::detail::is_complex<FromStorage>::value)
              {
                dst_ptr[i] = static_cast<ToStorage>(src_ptr[i]);
              }
            }
            else
            {
              ToT::store(dst_ptr + i,
                         FromT::template load<FromStorage>(src_ptr + i));
            }
          }
          return SUN_SUCCESS;
        }
      };
      return sp::dispatch<typename Policy::Formats>(dst_prec, convertTo);
    };
    return sp::dispatch<typename Policy::Formats>(src_prec, convertFrom);
  }

  // ---- BLAS-2 execution hooks ----

  template<class Vec>
  static bool HasVectorData(Vec v)
  {
    return v && v->ops &&
           (v->ops->nvgetarraypointerraw || v->ops->nvgetarraypointer);
  }

  template<class Vec>
  static void* VectorData(Vec v)
  {
    return N_VGetArrayPointerRaw(v);
  }

  template<class Policy, bool Transpose, class ExecCtx, class ProdFn>
  static SUNErrCode ColMajorMatvec(const ExecCtx&, sunindextype M,
                                   sunindextype N, const void* ad,
                                   SUNPrecision prec_A, const void* xd,
                                   SUNPrecision prec_x, void* yd,
                                   SUNPrecision prec_y, ProdFn&& prod_fn)
  {
    auto run_direct = [&](auto tag)
    {
      using Traits   = sp::format_traits<tag.value>;
      using StorageT = typename Traits::storage_type;
      using T =
        sp::compute_type<sp::compute_for<sp::op_kind::scalar_carrying, tag.value>>;
      constexpr bool direct_native        = std::is_same_v<StorageT, T>;
      const auto* ap                      = static_cast<const StorageT*>(ad);
      const auto* xp                      = static_cast<const StorageT*>(xd);
      auto* yp                            = static_cast<StorageT*>(yd);
      auto load = [](const StorageT* p, sunindextype idx) -> T
      {
        if constexpr (direct_native) { return p[idx]; }
        else { return Traits::template load<T>(p + idx); }
      };
      auto store = [](StorageT* p, sunindextype idx, T v)
      {
        if constexpr (direct_native) { p[idx] = v; }
        else { Traits::store(p + idx, v); }
      };
      if constexpr (!Transpose)
      {
        for (sunindextype i = 0; i < M; ++i) { store(yp, i, T{0}); }
        for (sunindextype j = 0; j < N; ++j)
        {
          const StorageT* col_j = ap + j * M;
          const T xj            = load(xp, j);
          for (sunindextype i = 0; i < M; ++i)
          {
            store(yp, i, load(yp, i) + prod_fn(load(col_j, i), xj));
          }
        }
      }
      else
      {
        for (sunindextype j = 0; j < N; ++j)
        {
          const StorageT* col_j = ap + j * M;
          T sum{0};
          for (sunindextype i = 0; i < M; ++i)
          {
            sum += prod_fn(load(col_j, i), load(xp, i));
          }
          store(yp, j, sum);
        }
      }
      return SUN_SUCCESS;
    };

    if (prec_A == SUN_PRECISION_WORKING && prec_x == SUN_PRECISION_WORKING &&
        prec_y == SUN_PRECISION_WORKING)
    {
      return run_direct(
        std::integral_constant<SUNPrecision, SUN_PRECISION_WORKING>{});
    }

    if (prec_A == prec_x && prec_x == prec_y)
    {
      return sp::dispatch_known<typename Policy::Formats>(prec_A, run_direct);
    }

    const SUNPrecision compute = sp::join(prec_A, sp::join(prec_x, prec_y));
    return sp::dispatch_known<blas::ComputeFormats>(
      compute,
      [&](auto id)
      {
        using T             = sp::compute_type<decltype(id)::value>;
        const auto x_reader = MakeRawReader<T>(xd, prec_x);
        const auto y_writer = MakeRawWriter<T>(yd, prec_y);

        // 1D dispatch on A's storage format so the O(M*N) inner loop avoids
        // indirect RawReader calls and stack-tile copies of A's columns.
        return sp::dispatch_known<typename Policy::Formats>(
          prec_A,
          [&](auto a_tag) -> SUNErrCode
          {
            using TraitsA = sp::format_traits<decltype(a_tag)::value>;
            using STA     = typename TraitsA::storage_type;
            if constexpr (sp::detail::is_complex<T>::value ||
                          TraitsA::domain == SUN_PRECISION_DOMAIN_REAL)
            {
              constexpr bool direct_a = std::is_same_v<STA, T>;
              const auto* ap          = static_cast<const STA*>(ad);
              auto load_a = [](const STA* p, sunindextype idx) -> T
              {
                if constexpr (direct_a) { return p[idx]; }
                else { return TraitsA::template load<T>(p + idx); }
              };

              if constexpr (!Transpose)
              {
                std::array<T, Tile> x_buf;
                std::array<T, Tile> y_buf;
                for (sunindextype row_off = 0; row_off < M; row_off += Tile)
                {
                  const sunindextype rows = std::min(Tile, M - row_off);
                  T* y_dst                = y_writer.WritePtr(row_off, y_buf.data());
                  for (sunindextype i = 0; i < rows; ++i) { y_dst[i] = T{0}; }
                  for (sunindextype col_off = 0; col_off < N; col_off += Tile)
                  {
                    const sunindextype cols = std::min(Tile, N - col_off);
                    const T* x_tile =
                      x_reader.ReadTile(col_off, x_buf.data(), cols);
                    for (sunindextype jj = 0; jj < cols; ++jj)
                    {
                      const sunindextype j = col_off + jj;
                      const T xj           = x_tile[jj];
                      const STA* a_col     = ap + j * M + row_off;
                      for (sunindextype i = 0; i < rows; ++i)
                      {
                        y_dst[i] += prod_fn(load_a(a_col, i), xj);
                      }
                    }
                  }
                  y_writer.CommitTile(row_off, y_dst, rows);
                }
              }
              else
              {
                std::array<T, Tile> x_buf;
                std::array<T, Tile> y_buf;
                for (sunindextype col_off = 0; col_off < N; col_off += Tile)
                {
                  const sunindextype cols = std::min(Tile, N - col_off);
                  T* y_dst                = y_writer.WritePtr(col_off, y_buf.data());
                  for (sunindextype jj = 0; jj < cols; ++jj)
                  {
                    const sunindextype j = col_off + jj;
                    T sum{0};
                    for (sunindextype row_off = 0; row_off < M; row_off += Tile)
                    {
                      const sunindextype rows = std::min(Tile, M - row_off);
                      const STA* a_col        = ap + j * M + row_off;
                      const T* x_tile =
                        x_reader.ReadTile(row_off, x_buf.data(), rows);
                      for (sunindextype i = 0; i < rows; ++i)
                      {
                        sum += prod_fn(load_a(a_col, i), x_tile[i]);
                      }
                    }
                    y_dst[jj] = sum;
                  }
                  y_writer.CommitTile(col_off, y_dst, cols);
                }
              }
              return SUN_SUCCESS;
            }
            else { return SUN_ERR_ARG_INCOMPATIBLE; }
          });
      });
  }
};

} // namespace sundials::precision::exec

#endif // SUNDIALS_BLAS_EXEC_SERIAL_HPP
