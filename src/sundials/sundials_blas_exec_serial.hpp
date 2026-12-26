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
#include <cstdlib>
#include <cstring>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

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
  const auto err = sp::dispatch_known<Formats>(prec, resolve);
  if (err != SUN_SUCCESS)
  {
    r.fn = [](const void*, sunindextype, Value*, sunindextype)
    { std::abort(); };
  }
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
  const auto err = sp::dispatch_known<Formats>(prec, resolve);
  if (err != SUN_SUCCESS)
  {
    w.fn = [](void*, sunindextype, const OutT*, sunindextype)
    { std::abort(); };
  }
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
    static_assert(!sp::detail::is_complex<OutVal>::value || Storage::complex,
                  "Complex return value cannot be stored into real Storage");

    const sunindextype N = Policy::Length(z);
    if constexpr (Storage::mixed)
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
    else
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

  template<class Policy, SUNPrecision Id, class ExecCtx, class Fn>
  static void TransformStrided(const ExecCtx&, typename Policy::Handle z,
                               sunindextype start, sunindextype count,
                               sunindextype stride, Fn&& fn)
  {
    using Traits      = sp::format_traits<Id>;
    using StorageType = typename Traits::storage_type;
    using Compute =
      sp::compute_type<sp::compute_for<sp::op_kind::scalar_carrying, Id>>;
    if (count <= 0) { return; }
    const sunindextype len = Policy::Length(z);
    auto* ptr              = static_cast<StorageType*>(Policy::Data(z));
    if (!ptr || len <= 0 || start < 0 || start >= len || stride < 0 ||
        (count > 1 &&
         (stride == 0 || stride > (len - 1 - start) / (count - 1))))
    {
      return;
    }
    for (sunindextype k = 0; k < count; ++k)
    {
      const size_t idx = static_cast<size_t>(start) +
                         static_cast<size_t>(k) * static_cast<size_t>(stride);
      const auto cur = Traits::template load<Compute>(ptr + idx);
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
          sunindextype i = 0;
          while (i < n)
          {
            while (i < n && !keep[i]) { ++i; }
            const sunindextype run_start = i;
            while (i < n && keep[i]) { ++i; }
            if (i > run_start)
            {
              writer.WriteTile(offset + run_start, out_buf.data() + run_start,
                               i - run_start);
            }
          }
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
    static_assert(!sp::detail::is_complex<OutVal>::value || Storage::complex,
                  "Complex return value cannot be stored into real Storage");
    sunbooleantype acc   = init;
    const sunindextype N = Policy::Length(z);
    if constexpr (Storage::mixed)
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
    else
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
    using Part   = decltype(blas::real(T{}));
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
        const auto r0    = Storage::MakeReader(term(0));
        const T* v0      = r0.ReadTile(offset, val_buf.data(), count);
        const T first    = blas::detail::ConvertScalar<T>(c[0]);
        for (sunindextype i = 0; i < count; ++i) { sum[i] = first * v0[i]; }
        for (int j = 1; j < n; ++j)
        {
          const auto rj = Storage::MakeReader(term(j));
          const T* vj   = rj.ReadTile(offset, val_buf.data(), count);
          const T coeff = blas::detail::ConvertScalar<T>(c[j]);
          for (sunindextype i = 0; i < count; ++i) { sum[i] += coeff * vj[i]; }
        }
        writer.WriteTile(offset, sum.data(), count);
        offset += count;
      }
    }
    else
    {
      // Classify destination aliasing once before choosing the accumulation
      // strategy:
      // - No overlap (or exact z == X[0]): write straight into z in L1 tiles,
      //   skipping the first pass when z == X[0] and c[0] == 1, and unrolling
      //   2 terms per pass to halve load/store traffic on z (~1.3x-1.5x faster
      //   than term-by-term or tile-buffer accumulation).
      // - Exact alias z == X[j] (j >= 1): safe to accumulate into a 256-element
      //   stack tile before writing z, since tile k never touches tile k+1.
      // - Partial byte-range overlap (e.g. shifted borrowed slices): writing
      //   tile k could overwrite unread elements at the start of tile k+1, so
      //   fall back to a full temporary buffer.
      auto* zd      = Storage::Ptr(z);
      size_t nbytes = 0;
      const bool size_ok =
        blas::detail::CheckedByteSize(N, sizeof(typename Storage::StorageType),
                                      nbytes);
      bool partial_overlap = !size_ok;
      bool exact_alias_gt0 = false;
      const auto* x0       = Storage::Ptr(term(0));
      if (!partial_overlap && x0 != zd &&
          blas::detail::RangesOverlap(zd, nbytes, x0, nbytes))
      {
        partial_overlap = true;
      }
      for (int j = 1; !partial_overlap && j < n; ++j)
      {
        const auto* xj = Storage::Ptr(term(j));
        if (xj == zd) { exact_alias_gt0 = true; }
        else if (blas::detail::RangesOverlap(zd, nbytes, xj, nbytes))
        {
          partial_overlap = true;
        }
      }

      if constexpr (Storage::direct_native)
      {
        if (!partial_overlap && !exact_alias_gt0)
        {
          const auto c0 = blas::detail::ConvertScalar<T>(c[0]);
          const bool skip_first =
            (x0 == zd) &&
            (blas::coeff_real(c[0]) == SUN_RCONST(1.0) &&
             blas::coeff_imag(c[0]) == SUN_RCONST(0.0));
          for (sunindextype offset = 0; offset < N;)
          {
            const auto count = std::min(Tile, N - offset);
            T* zt            = zd + offset;
            if (!skip_first)
            {
              const T* x0t = x0 + offset;
              for (sunindextype i = 0; i < count; ++i) { zt[i] = c0 * x0t[i]; }
            }
            int j = 1;
            for (; j + 1 < n; j += 2)
            {
              const T* xa   = Storage::Ptr(term(j)) + offset;
              const T* xb   = Storage::Ptr(term(j + 1)) + offset;
              const auto ca = blas::detail::ConvertScalar<T>(c[j]);
              const auto cb = blas::detail::ConvertScalar<T>(c[j + 1]);
              for (sunindextype i = 0; i < count; ++i)
              {
                zt[i] = (zt[i] + ca * xa[i]) + cb * xb[i];
              }
            }
            if (j < n)
            {
              const T* xa   = Storage::Ptr(term(j)) + offset;
              const auto ca = blas::detail::ConvertScalar<T>(c[j]);
              for (sunindextype i = 0; i < count; ++i) { zt[i] += ca * xa[i]; }
            }
            offset += count;
          }
          return;
        }
      }

      // Partial byte-range overlap (e.g. shifted borrowed slices) can span
      // tile boundaries; accumulate into a full temporary buffer before writing.
      if (partial_overlap)
      {
        std::vector<T> full(static_cast<size_t>(N));
        const auto c0 = blas::detail::ConvertScalar<T>(c[0]);
        for (sunindextype i = 0; i < N; ++i)
        {
          full[static_cast<size_t>(i)] = c0 * Storage::LoadAt(x0, i);
        }
        for (int j = 1; j < n; ++j)
        {
          const auto cj  = blas::detail::ConvertScalar<T>(c[j]);
          const auto* xj = Storage::Ptr(term(j));
          for (sunindextype i = 0; i < N; ++i)
          {
            full[static_cast<size_t>(i)] += cj * Storage::LoadAt(xj, i);
          }
        }
        for (sunindextype i = 0; i < N; ++i)
        {
          Storage::StoreAt(zd, i, full[static_cast<size_t>(i)]);
        }
        return;
      }

      // Accumulate in compute precision per tile so narrow storage formats do
      // not round per term and exact aliasing z == X[j] (j >= 1) never
      // clobbers unread inputs.
      std::array<T, Tile> sum;
      for (sunindextype offset = 0; offset < N;)
      {
        const auto count = std::min(Tile, N - offset);
        const auto c0    = blas::detail::ConvertScalar<T>(c[0]);
        for (sunindextype i = 0; i < count; ++i)
        {
          sum[i] = c0 * Storage::LoadAt(x0, offset + i);
        }
        for (int j = 1; j < n; ++j)
        {
          const auto cj  = blas::detail::ConvertScalar<T>(c[j]);
          const auto* xj = Storage::Ptr(term(j));
          for (sunindextype i = 0; i < count; ++i)
          {
            sum[i] += cj * Storage::LoadAt(xj, offset + i);
          }
        }
        for (sunindextype i = 0; i < count; ++i)
        {
          Storage::StoreAt(zd, offset + i, sum[i]);
        }
        offset += count;
      }
    }
  }

  template<class Policy, class ExecCtx>
  static SUNErrCode Convert(const ExecCtx&, sunindextype len,
                            const void* src_data, SUNPrecision src_prec,
                            void* dst_data, SUNPrecision dst_prec)
  {
    if (len < 0) { return SUN_ERR_ARG_CORRUPT; }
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
        else if (!src_data || !dst_data) { return SUN_ERR_ARG_CORRUPT; }
        else if constexpr (from.value == to.value)
        {
          size_t nbytes = 0;
          if (!blas::detail::CheckedByteSize(len, FromT::bytes, nbytes))
          {
            return SUN_ERR_ARG_OUTOFRANGE;
          }
          if (dst_data != src_data) { std::memmove(dst_data, src_data, nbytes); }
          return SUN_SUCCESS;
        }
        else
        {
          size_t src_bytes = 0;
          size_t dst_bytes = 0;
          if (!blas::detail::CheckedByteSize(len, FromT::bytes, src_bytes) ||
              !blas::detail::CheckedByteSize(len, ToT::bytes, dst_bytes))
          {
            return SUN_ERR_ARG_OUTOFRANGE;
          }
          if (blas::detail::RangesOverlap(src_data, src_bytes, dst_data,
                                          dst_bytes))
          {
            return SUN_ERR_ARG_INCOMPATIBLE;
          }
          constexpr SUNPrecision mid_id =
            sp::join(sp::compute_for<sp::op_kind::scalar_free, from.value>,
                     sp::compute_for<sp::op_kind::scalar_free, to.value>);
          using MidT          = sp::compute_type<mid_id>;
          const auto* src_ptr = static_cast<const FromStorage*>(src_data);
          auto* dst_ptr       = static_cast<ToStorage*>(dst_data);
          for (sunindextype i = 0; i < len; ++i)
          {
            ToT::store(dst_ptr + i, FromT::template load<MidT>(src_ptr + i));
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
  SUNDIALS_BLAS_NOINLINE static void* VectorDataFallback(Vec v)
  {
    if (!v || !v->ops || !v->ops->nvgetarraypointer) { return nullptr; }
    const SUNPrecision p =
      !v->sunctx
        ? SUN_PRECISION_NONE
        : (v->ops->nvgetprecision ? v->ops->nvgetprecision(v)
                                  : SUN_PRECISION_WORKING);
    return p == SUN_PRECISION_WORKING ? v->ops->nvgetarraypointer(v) : nullptr;
  }

  template<class Vec>
  static void* VectorData(Vec v)
  {
    if (SUNDIALS_BLAS_LIKELY(v && v->ops && v->ops->nvgetarraypointerraw))
    {
      return v->ops->nvgetarraypointerraw(v);
    }
    return VectorDataFallback(v);
  }

  template<class Policy, bool Transpose, class ExecCtx, class MacFn>
  static SUNErrCode ColMajorMatvec(const ExecCtx&, sunindextype M,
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
    const size_t M_sz = static_cast<size_t>(M);
    auto run_direct   = [&](auto tag)
    {
      constexpr SUNPrecision Id = decltype(tag)::value;
      using Traits              = sp::format_traits<Id>;
      using StorageT            = typename Traits::storage_type;
      using T =
        sp::compute_type<sp::compute_for<sp::op_kind::scalar_carrying, Id>>;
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
        if constexpr (!direct_native)
        {
          // Tile-accumulate in compute precision T so narrow storage formats
          // do not round to StorageT on every column.
          std::array<T, Tile> y_tile;
          for (sunindextype row_off = 0; row_off < M; row_off += Tile)
          {
            const sunindextype rows = std::min(Tile, M - row_off);
            for (sunindextype i = 0; i < rows; ++i) { y_tile[i] = T{0}; }
            for (sunindextype j = 0; j < N; ++j)
            {
              const StorageT* col_j = ap + static_cast<size_t>(j) * M_sz +
                                      static_cast<size_t>(row_off);
              const T xj = load(xp, j);
              for (sunindextype i = 0; i < rows; ++i)
              {
                y_tile[i] = mac_fn(y_tile[i], load(col_j, i), xj);
              }
            }
            for (sunindextype i = 0; i < rows; ++i)
            {
              store(yp, row_off + i, y_tile[i]);
            }
          }
        }
        else
        {
          for (sunindextype i = 0; i < M; ++i) { store(yp, i, T{0}); }
          for (sunindextype j = 0; j < N; ++j)
          {
            const StorageT* col_j = ap + static_cast<size_t>(j) * M_sz;
            const T xj            = load(xp, j);
            for (sunindextype i = 0; i < M; ++i)
            {
              store(yp, i, mac_fn(load(yp, i), load(col_j, i), xj));
            }
          }
        }
      }
      else
      {
        for (sunindextype j = 0; j < N; ++j)
        {
          const StorageT* col_j = ap + static_cast<size_t>(j) * M_sz;
          T sum{0};
          for (sunindextype i = 0; i < M; ++i)
          {
            sum = mac_fn(sum, load(col_j, i), load(xp, i));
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

    if constexpr (!Policy::MultiFormat) { return SUN_ERR_ARG_INCOMPATIBLE; }
    else
    {
      if (prec_A == prec_x && prec_x == prec_y)
      {
        return sp::dispatch_known<typename Policy::Formats>(prec_A, run_direct);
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
          using T = sp::compute_type<decltype(id)::value>;
          const auto x_reader =
            MakeRawReader<T, blas::AllBuiltinStorageFormats>(xd, prec_x);
          const auto y_writer =
            MakeRawWriter<T, blas::AllBuiltinStorageFormats>(yd, prec_y);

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
                    T* y_dst = y_writer.WritePtr(row_off, y_buf.data());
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
                        const STA* a_col     = ap +
                                           static_cast<size_t>(j) * M_sz +
                                           static_cast<size_t>(row_off);
                        for (sunindextype i = 0; i < rows; ++i)
                        {
                          y_dst[i] = mac_fn(y_dst[i], load_a(a_col, i), xj);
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
                    T* y_dst = y_writer.WritePtr(col_off, y_buf.data());
                    for (sunindextype jj = 0; jj < cols; ++jj)
                    {
                      const sunindextype j = col_off + jj;
                      T sum{0};
                      for (sunindextype row_off = 0; row_off < M;
                           row_off += Tile)
                      {
                        const sunindextype rows = std::min(Tile, M - row_off);
                        const STA* a_col        = ap +
                                           static_cast<size_t>(j) * M_sz +
                                           static_cast<size_t>(row_off);
                        const T* x_tile =
                          x_reader.ReadTile(row_off, x_buf.data(), rows);
                        for (sunindextype i = 0; i < rows; ++i)
                        {
                          sum = mac_fn(sum, load_a(a_col, i), x_tile[i]);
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
  }
};

} // namespace sundials::precision::exec

#endif // SUNDIALS_BLAS_EXEC_SERIAL_HPP
