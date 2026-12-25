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
 * Dual-Exec unit test for sundials_blas1.hpp and sundials_blas2.hpp.
 *
 * Verifies that the device-agnostic BLAS-1 and BLAS-2 engines produce
 * identical results when instantiated with:
 *   1. exec::Serial (tiled host Reader/Writer backend), and
 *   2. TaggedDeviceExec (a GPU-style backend with no host function
 *      pointers and no stack tiles, using trivially-copyable
 *      { ptr, SUNPrecision } per-element tagged accessors and a custom
 *      Policy::ExecContext).
 * Both backends execute the exact same SUNDIALS_LAMBDA lambdas across
 * uniform working, uniform non-working, and mixed real/complex formats.
 * -----------------------------------------------------------------*/

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <sundials/sundials_context.h>
#include <sundials/sundials_nvector.h>

#include "sundials_blas2.hpp"

namespace sp    = sundials::precision;
namespace blas  = sundials::precision::blas;
namespace blas1 = sundials::precision::blas1;
namespace blas2 = sundials::precision::blas2;
namespace exec  = sundials::precision::exec;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
  do                                                                         \
  {                                                                          \
    if (!(cond))                                                             \
    {                                                                        \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      ++g_failures;                                                          \
    }                                                                        \
  }                                                                          \
  while (0)

bool NearReal(double a, double b, double tol = 1e-5)
{
  const double scale = std::max(1.0, std::max(std::abs(a), std::abs(b)));
  return std::abs(a - b) <= tol * scale;
}

bool NearComplex(std::complex<double> a, std::complex<double> b,
                 double tol = 1e-5)
{
  return NearReal(a.real(), b.real(), tol) && NearReal(a.imag(), b.imag(), tol);
}

// ---- Custom execution context counters ----

struct ExecCounters
{
  int transform            = 0;
  int transform_strided    = 0;
  int transform_if         = 0;
  int transform_and_reduce = 0;
  int reduce               = 0;
  int reduce_if            = 0;
  int linear_combination   = 0;
  int convert              = 0;
  int matvec               = 0;
};

struct MockExecCtx
{
  ExecCounters* counters = nullptr;
};

// ---- Test handle (supports both 1D BLAS-1 and 2D column-major BLAS-2) ----

struct DummyOps
{
  int unused = 0;
};

struct TestBuffer
{
  DummyOps* ops          = nullptr;
  SUNContext sunctx      = nullptr;
  ExecCounters* counters = nullptr;
  sunindextype rows      = 0;
  sunindextype cols      = 1;
  SUNPrecision prec      = SUN_PRECISION_WORKING;
  std::vector<unsigned char> storage;

  TestBuffer(SUNContext ctx, ExecCounters* ctr, sunindextype r, sunindextype c,
             SUNPrecision p)
    : sunctx(ctx), counters(ctr), rows(r), cols(c), prec(p)
  {
    static DummyOps dummy_ops{};
    ops = &dummy_ops;
    size_t elem_bytes = 0;
    sp::dispatch_known<blas::ComputeFormats>(
      p,
      [&](auto tag)
      {
        elem_bytes = sp::format_traits<tag.value>::bytes;
        return SUN_SUCCESS;
      });
    storage.assign(static_cast<size_t>(r * c) * elem_bytes, 0);
  }

  void* Data() { return storage.data(); }
  const void* Data() const { return storage.data(); }
  sunindextype Length() const { return rows * cols; }
};

struct TestPolicy
{
  using Handle                                = TestBuffer*;
  using Formats                               = blas::ComputeFormats;
  static constexpr bool MultiFormat           = true;
  static constexpr bool ValidateInSingleFormat = true;
  static constexpr SUNErrCode ShapeMismatchErr = SUN_ERR_ARG_DIMSMISMATCH;

  static bool IsMine(Handle h) { return h != nullptr; }
  static bool IsMineFastWorking(Handle h)
  {
    return h != nullptr && h->prec == SUN_PRECISION_WORKING;
  }
  static bool ShapesMatch(Handle a, Handle b)
  {
    return a->rows == b->rows && a->cols == b->cols;
  }
  static sunindextype Length(Handle h) { return h->Length(); }
  static sunindextype Rows(Handle h) { return h->rows; }
  static sunindextype Cols(Handle h) { return h->cols; }
  static void* Data(Handle h) { return h->Data(); }
  static SUNPrecision Precision(Handle h) { return h->prec; }
  static SUNPrecision QueryPrecision(Handle h) { return h->prec; }
  static SUNContext Context(Handle h) { return h ? h->sunctx : nullptr; }
  static MockExecCtx ExecContext(Handle h)
  {
    return MockExecCtx{h ? h->counters : nullptr};
  }
};

// ---- GPU-style TaggedDeviceExec ----
// No host function pointers, no 256-element stack tiles: every mixed-format
// operand is passed as a trivially-copyable { ptr, SUNPrecision } tagged view
// that switches per element inside the kernel loop (exact CUDA/HIP/SYCL model).

template<class T, class Formats>
struct TaggedReadView
{
  const void* ptr   = nullptr;
  SUNPrecision prec = SUN_PRECISION_NONE;

  SUNDIALS_HOST_DEVICE T Load(sunindextype i) const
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

template<class OutT, class Formats>
struct TaggedWriteView
{
  void* ptr         = nullptr;
  SUNPrecision prec = SUN_PRECISION_NONE;

  SUNDIALS_HOST_DEVICE void Store(sunindextype i, OutT val) const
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

template<class Policy, SUNPrecision Id,
         class Compute = typename sp::format_traits<Id>::storage_type>
struct TaggedDirectStorage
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

  SUNDIALS_HOST_DEVICE static Value LoadAt(const StorageType* p, sunindextype i)
  {
    if constexpr (direct_native) { return p[i]; }
    else { return Traits::template load<Value>(p + i); }
  }

  template<class U>
  SUNDIALS_HOST_DEVICE static void StoreAt(StorageType* p, sunindextype i, U x)
  {
    if constexpr (direct_native && std::is_same_v<U, StorageType>) { p[i] = x; }
    else { Traits::store(p + i, x); }
  }
};

template<class Policy, SUNPrecision Id>
struct TaggedMixedStorage
{
  using Handle                  = typename Policy::Handle;
  using Formats                 = typename Policy::Formats;
  using Value                   = sp::compute_type<Id>;
  using ReadView                = TaggedReadView<Value, Formats>;
  static constexpr bool complex = sp::format_traits<Id>::domain ==
                                  SUN_PRECISION_DOMAIN_COMPLEX;
  static constexpr bool mixed = true;

  static ReadView MakeReadView(Handle h)
  {
    return ReadView{Policy::Data(h), Policy::Precision(h)};
  }

  template<class OutT>
  static TaggedWriteView<OutT, Formats> MakeWriteView(Handle h)
  {
    return TaggedWriteView<OutT, Formats>{Policy::Data(h), Policy::Precision(h)};
  }
};

// Verify that tagged views are trivially copyable (safe to pass by value to
// CUDA/HIP/SYCL kernels).
static_assert(
  std::is_trivially_copyable_v<TaggedReadView<double, blas::ComputeFormats>>);
static_assert(
  std::is_trivially_copyable_v<TaggedWriteView<double, blas::ComputeFormats>>);

namespace device_detail {

template<class Storage, class Arg>
auto PrepareArg(Arg arg)
{
  if constexpr (std::is_same_v<Arg, typename Storage::Handle>)
  {
    if constexpr (Storage::mixed) { return Storage::MakeReadView(arg); }
    else { return Storage::Ptr(arg); }
  }
  else { return blas::detail::ConvertScalar<typename Storage::Value>(arg); }
}

template<class Storage, class Prepared>
auto LoadElem(const Prepared& p, sunindextype i)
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

} // namespace device_detail

struct TaggedDeviceExec
{
  template<class Policy, SUNPrecision Id,
           class Compute = typename sp::format_traits<Id>::storage_type>
  using DirectStorage = TaggedDirectStorage<Policy, Id, Compute>;

  template<class Policy, SUNPrecision Id>
  using MixedStorage = TaggedMixedStorage<Policy, Id>;

  template<class Policy, class Storage, class ExecCtx, class Fn, class... Args,
           std::size_t... I>
  static void Transform(const ExecCtx& ctx, typename Policy::Handle z, Fn&& fn,
                        std::index_sequence<I...>, Args... args)
  {
    if (ctx.counters) { ++ctx.counters->transform; }
    using Handle = typename Policy::Handle;
    using T      = typename Storage::Value;
    using OutVal = decltype(fn(blas::detail::SampleArg<Handle, T>(args)...));
    if constexpr (!sp::detail::is_complex<OutVal>::value || Storage::complex)
    {
      const sunindextype N = Policy::Length(z);
      const auto prepared =
        std::make_tuple(device_detail::PrepareArg<Storage>(args)...);
      if constexpr (Storage::mixed)
      {
        const auto dst = Storage::template MakeWriteView<OutVal>(z);
        for (sunindextype i = 0; i < N; ++i)
        {
          dst.Store(
            i, fn(device_detail::LoadElem<Storage>(std::get<I>(prepared), i)...));
        }
      }
      else
      {
        auto* zd = Storage::Ptr(z);
        for (sunindextype i = 0; i < N; ++i)
        {
          Storage::StoreAt(
            zd, i,
            fn(device_detail::LoadElem<Storage>(std::get<I>(prepared), i)...));
        }
      }
    }
  }

  template<class Policy, SUNPrecision Id, class ExecCtx, class Fn>
  static void TransformStrided(const ExecCtx& ctx, typename Policy::Handle z,
                               sunindextype start, sunindextype count,
                               sunindextype stride, Fn&& fn)
  {
    if (ctx.counters) { ++ctx.counters->transform_strided; }
    using Traits      = sp::format_traits<Id>;
    using StorageType = typename Traits::storage_type;
    using Compute     = sp::compute_type<Id>;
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
  static sunbooleantype TransformIf(const ExecCtx& ctx,
                                    typename Policy::Handle z, Fn&& fn,
                                    std::index_sequence<I...>, Args... args)
  {
    if (ctx.counters) { ++ctx.counters->transform_if; }
    using T              = typename Storage::Value;
    const sunindextype N = Policy::Length(z);
    const auto prepared =
      std::make_tuple(device_detail::PrepareArg<Storage>(args)...);
    sunbooleantype ok = SUNTRUE;
    if constexpr (Storage::mixed)
    {
      const auto dst = Storage::template MakeWriteView<T>(z);
      for (sunindextype i = 0; i < N; ++i)
      {
        T val{};
        if (fn(device_detail::LoadElem<Storage>(std::get<I>(prepared), i)...,
               val))
        {
          dst.Store(i, val);
        }
        else { ok = SUNFALSE; }
      }
    }
    else
    {
      auto* zd = Storage::Ptr(z);
      for (sunindextype i = 0; i < N; ++i)
      {
        T val{};
        if (fn(device_detail::LoadElem<Storage>(std::get<I>(prepared), i)...,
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
  static sunbooleantype TransformAndReduce(const ExecCtx& ctx,
                                           typename Policy::Handle z,
                                           sunbooleantype init,
                                           Combine combine, Fn&& fn,
                                           std::index_sequence<I...>,
                                           Args... args)
  {
    if (ctx.counters) { ++ctx.counters->transform_and_reduce; }
    using Handle         = typename Policy::Handle;
    using T              = typename Storage::Value;
    using Pair           = decltype(fn(blas::detail::SampleArg<Handle, T>(args)...));
    using OutVal         = typename Pair::first_type;
    sunbooleantype acc   = init;
    const sunindextype N = Policy::Length(z);
    if constexpr (!sp::detail::is_complex<OutVal>::value || Storage::complex)
    {
      const auto prepared =
        std::make_tuple(device_detail::PrepareArg<Storage>(args)...);
      if constexpr (Storage::mixed)
      {
        const auto dst = Storage::template MakeWriteView<OutVal>(z);
        for (sunindextype i = 0; i < N; ++i)
        {
          const auto res =
            fn(device_detail::LoadElem<Storage>(std::get<I>(prepared), i)...);
          dst.Store(i, res.first);
          acc = combine(acc, res.second);
        }
      }
      else
      {
        auto* zd = Storage::Ptr(z);
        for (sunindextype i = 0; i < N; ++i)
        {
          const auto res =
            fn(device_detail::LoadElem<Storage>(std::get<I>(prepared), i)...);
          Storage::StoreAt(zd, i, res.first);
          acc = combine(acc, res.second);
        }
      }
    }
    return acc;
  }

  template<class Policy, class Storage, class ExecCtx, class Acc, class Combine,
           class MapFn, class... Args, std::size_t... I>
  static Acc Reduce(const ExecCtx& ctx, sunindextype N, Acc init,
                    Combine combine, MapFn&& map_fn, std::index_sequence<I...>,
                    Args... args)
  {
    if (ctx.counters) { ++ctx.counters->reduce; }
    Acc acc = init;
    const auto prepared =
      std::make_tuple(device_detail::PrepareArg<Storage>(args)...);
    for (sunindextype i = 0; i < N; ++i)
    {
      acc = combine(
        acc,
        map_fn(device_detail::LoadElem<Storage>(std::get<I>(prepared), i)...));
    }
    return acc;
  }

  template<class Policy, class Storage, class ExecCtx, class Combine,
           class MapIfFn, class... Args, std::size_t... I>
  static sunrealtype ReduceIf(const ExecCtx& ctx, sunindextype N,
                              sunrealtype empty_val, Combine combine,
                              MapIfFn&& map_if_fn, std::index_sequence<I...>,
                              Args... args)
  {
    if (ctx.counters) { ++ctx.counters->reduce_if; }
    using T    = typename Storage::Value;
    using Part = decltype(std::real(T{}));
    Part acc{};
    bool found = false;
    const auto prepared =
      std::make_tuple(device_detail::PrepareArg<Storage>(args)...);
    for (sunindextype i = 0; i < N; ++i)
    {
      Part v{};
      if (map_if_fn(
            device_detail::LoadElem<Storage>(std::get<I>(prepared), i)..., v))
      {
        acc   = found ? combine(acc, v) : v;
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
    if (ctx.counters) { ++ctx.counters->linear_combination; }
    using T              = typename Storage::Value;
    const auto term      = [&](int j) { return x ? x[j] : array[j][column]; };
    const sunindextype N = Policy::Length(z);
    if constexpr (Storage::mixed)
    {
      const auto dst = Storage::template MakeWriteView<T>(z);
      for (sunindextype i = 0; i < N; ++i)
      {
        T sum = blas::detail::ConvertScalar<T>(c[0]) *
                Storage::MakeReadView(term(0)).Load(i);
        for (int j = 1; j < n; ++j)
        {
          sum += blas::detail::ConvertScalar<T>(c[j]) *
                 Storage::MakeReadView(term(j)).Load(i);
        }
        dst.Store(i, sum);
      }
    }
    else
    {
      auto* zd = Storage::Ptr(z);
      for (sunindextype i = 0; i < N; ++i)
      {
        T sum = blas::detail::ConvertScalar<T>(c[0]) *
                Storage::LoadAt(Storage::Ptr(term(0)), i);
        for (int j = 1; j < n; ++j)
        {
          sum += blas::detail::ConvertScalar<T>(c[j]) *
                 Storage::LoadAt(Storage::Ptr(term(j)), i);
        }
        Storage::StoreAt(zd, i, sum);
      }
    }
  }

  template<class Policy, class ExecCtx>
  static SUNErrCode Convert(const ExecCtx& ctx, sunindextype len,
                            const void* src_data, SUNPrecision src_prec,
                            void* dst_data, SUNPrecision dst_prec)
  {
    if (ctx.counters) { ++ctx.counters->convert; }
    if (blas::IsComplexPrecision(src_prec) &&
        !blas::IsComplexPrecision(dst_prec))
    {
      return SUN_ERR_ARG_INCOMPATIBLE;
    }
    const SUNPrecision compute = sp::join(src_prec, dst_prec);
    return sp::dispatch<blas::ComputeFormats>(
      compute,
      [&](auto id)
      {
        using T = sp::compute_type<id.value>;
        const TaggedReadView<T, typename Policy::Formats> src{src_data,
                                                              src_prec};
        const TaggedWriteView<T, typename Policy::Formats> dst{dst_data,
                                                               dst_prec};
        for (sunindextype i = 0; i < len; ++i) { dst.Store(i, src.Load(i)); }
        return SUN_SUCCESS;
      });
  }

  template<class Vec>
  static bool HasVectorData(Vec v)
  {
    return v && v->ops && v->ops->nvgetarraypointerraw;
  }

  template<class Vec>
  static void* VectorData(Vec v)
  {
    return N_VGetArrayPointerRaw(v);
  }

  template<class Policy, bool Transpose, class ExecCtx, class ProdFn>
  static SUNErrCode ColMajorMatvec(const ExecCtx& ctx, sunindextype M,
                                   sunindextype N, const void* ad,
                                   SUNPrecision prec_A, const void* xd,
                                   SUNPrecision prec_x, void* yd,
                                   SUNPrecision prec_y, ProdFn&& prod_fn)
  {
    if (ctx.counters) { ++ctx.counters->matvec; }
    const SUNPrecision compute = sp::join(prec_A, sp::join(prec_x, prec_y));
    return sp::dispatch_known<blas::ComputeFormats>(
      compute,
      [&](auto id)
      {
        using T = sp::compute_type<id.value>;
        const TaggedReadView<T, blas::ComputeFormats> A{ad, prec_A};
        const TaggedReadView<T, blas::ComputeFormats> x{xd, prec_x};
        const TaggedWriteView<T, blas::ComputeFormats> y{yd, prec_y};
        if constexpr (!Transpose)
        {
          for (sunindextype i = 0; i < M; ++i)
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
          for (sunindextype j = 0; j < N; ++j)
          {
            T sum{0};
            for (sunindextype i = 0; i < M; ++i)
            {
              sum += prod_fn(A.Load(j * M + i), x.Load(i));
            }
            y.Store(j, sum);
          }
        }
        return SUN_SUCCESS;
      });
  }
};

// ---- Helpers to populate and read TestBuffer in double/complex<double> ----

void WriteElem(TestBuffer& buf, sunindextype i, std::complex<double> val)
{
  sp::dispatch_known<blas::ComputeFormats>(
    buf.prec,
    [&](auto tag)
    {
      using Traits = sp::format_traits<tag.value>;
      using ST     = typename Traits::storage_type;
      auto* p      = static_cast<ST*>(buf.Data());
      if constexpr (Traits::domain == SUN_PRECISION_DOMAIN_COMPLEX)
      {
        Traits::store(p + i, val);
      }
      else { Traits::store(p + i, val.real()); }
      return SUN_SUCCESS;
    });
}

std::complex<double> ReadElem(const TestBuffer& buf, sunindextype i)
{
  std::complex<double> out{0.0, 0.0};
  sp::dispatch_known<blas::ComputeFormats>(
    buf.prec,
    [&](auto tag)
    {
      using Traits = sp::format_traits<tag.value>;
      using ST     = typename Traits::storage_type;
      const auto* p = static_cast<const ST*>(buf.Data());
      out = Traits::template load<std::complex<double>>(p + i);
      return SUN_SUCCESS;
    });
  return out;
}

// ---- Lightweight mock N_Vector wrapping a TestBuffer for BLAS-2 tests ----

struct MockVecContent
{
  TestBuffer* buf = nullptr;
};

sunindextype MockGetLength(N_Vector v)
{
  return static_cast<MockVecContent*>(v->content)->buf->Length();
}

SUNPrecision MockGetPrecision(N_Vector v)
{
  return static_cast<MockVecContent*>(v->content)->buf->prec;
}

void* MockGetArrayPointerRaw(N_Vector v)
{
  return static_cast<MockVecContent*>(v->content)->buf->Data();
}

N_Vector MakeMockVector(TestBuffer* buf, SUNContext ctx)
{
  N_Vector v = N_VNewEmpty(ctx);
  auto* c    = new MockVecContent{buf};
  v->content = c;
  v->ops->nvgetlength          = MockGetLength;
  v->ops->nvgetprecision       = MockGetPrecision;
  v->ops->nvgetarraypointerraw = MockGetArrayPointerRaw;
  return v;
}

void FreeMockVector(N_Vector v)
{
  delete static_cast<MockVecContent*>(v->content);
  v->content = nullptr;
  N_VFreeEmpty(v);
}

// ---- Shared test suite parameterized ONLY on Exec ----

struct SuiteResults
{
  std::vector<std::complex<double>> transform_out;
  std::vector<std::complex<double>> strided_out;
  std::vector<std::complex<double>> transform_if_out;
  sunbooleantype transform_if_ok = SUNFALSE;
  std::vector<std::complex<double>> transform_and_reduce_out;
  sunbooleantype transform_and_reduce_ok = SUNFALSE;
  sunrealtype sum_norm                   = 0;
  sunrealtype rms_norm                   = 0;
  sunrealtype min_pos                    = 0;
  suncomplextype dot_complex             = suncomplextype(0, 0);
  sunrealtype dot_real                   = 0;
  SUNErrCode dot_real_status             = SUN_SUCCESS;
  std::vector<std::complex<double>> lincomb_out;
  std::vector<std::complex<double>> lincomb_arr_out;
  std::vector<std::complex<double>> convert_out;
  SUNErrCode convert_bad_status = SUN_SUCCESS;
  std::vector<std::complex<double>> matvec_out;
  std::vector<std::complex<double>> matvec_t_out;
};

template<class Exec>
SuiteResults RunSuite(SUNContext ctx, ExecCounters* ctr, SUNPrecision prec_x,
                      SUNPrecision prec_y, SUNPrecision prec_z)
{
  using B1 = blas1::Engine<TestPolicy, Exec>;
  using B2 = blas2::Engine<TestPolicy, Exec>;

  const sunindextype N = 300; // > Tile (256) to exercise multi-tile serial path
  TestBuffer x(ctx, ctr, N, 1, prec_x);
  TestBuffer y(ctx, ctr, N, 1, prec_y);
  TestBuffer z(ctx, ctr, N, 1, prec_z);

  const bool z_complex = blas::IsComplexPrecision(prec_z);
  const bool x_complex = blas::IsComplexPrecision(prec_x);
  const bool y_complex = blas::IsComplexPrecision(prec_y);

  for (sunindextype i = 0; i < N; ++i)
  {
    const double r1 = 0.25 * static_cast<double>(i % 13) - 1.5;
    const double i1 = x_complex ? 0.5 * static_cast<double>((i % 7) - 3) : 0.0;
    const double r2 = 0.5 * static_cast<double>((i % 9) + 1);
    const double i2 = y_complex ? -0.25 * static_cast<double>(i % 5) : 0.0;
    WriteElem(x, i, {r1, i1});
    WriteElem(y, i, {r2, i2});
    WriteElem(z, i, {10.0 + static_cast<double>(i % 4), z_complex ? 1.0 : 0.0});
  }

  SuiteResults res;

  // 1. transform: z = a * x + b * y (same SUNDIALS_LAMBDA on both Execs)
  const SUNComplexCoefficient a_coeff =
    z_complex ? SUNComplexCoeff(SUN_RCONST(1.5), SUN_RCONST(-0.5))
              : SUNComplexCoeff(SUN_RCONST(1.5), SUN_RCONST(0.0));
  const sunrealtype b_coeff = SUN_RCONST(-0.75);
  CHECK(B1::transform(&z, SUNDIALS_LAMBDA(auto a, auto xv, auto b, auto yv)
                          { return a * xv + b * yv; },
                      a_coeff, &x, b_coeff, &y) == SUN_SUCCESS);
  res.transform_out.resize(N);
  for (sunindextype i = 0; i < N; ++i) { res.transform_out[i] = ReadElem(z, i); }

  // 2. transform_strided: add 2.0 to every 3rd element starting at 1
  CHECK(B1::transform_strided(&z, 1, (N - 1) / 3, 3,
                              SUNDIALS_LAMBDA(auto v)
                              {
                                using Part = decltype(std::real(v));
                                return v + static_cast<Part>(2.0);
                              }) == SUN_SUCCESS);
  res.strided_out.resize(N);
  for (sunindextype i = 0; i < N; ++i) { res.strided_out[i] = ReadElem(z, i); }

  // 3. transform_if: write x/y when |y| > 2.0, leave z untouched otherwise
  TestBuffer z_if(ctx, ctr, N, 1, prec_z);
  for (sunindextype i = 0; i < N; ++i) { WriteElem(z_if, i, {-9.0, 0.0}); }
  res.transform_if_ok = B1::transform_if(
    &z_if,
    SUNDIALS_LAMBDA(auto xv, auto yv, auto& out)
    {
      using Part = decltype(std::real(xv));
      if (std::abs(yv) <= static_cast<Part>(2.0)) { return false; }
      out = xv / yv;
      return true;
    },
    &x, &y);
  res.transform_if_out.resize(N);
  for (sunindextype i = 0; i < N; ++i)
  {
    res.transform_if_out[i] = ReadElem(z_if, i);
  }

  // 4. transform_and_reduce: z_ar = x + y and check |x + y| > 0.1
  TestBuffer z_ar(ctx, ctr, N, 1, prec_z);
  res.transform_and_reduce_ok = B1::transform_and_reduce(
    &z_ar, SUNTRUE, blas1::logical_and{},
    SUNDIALS_LAMBDA(auto xv, auto yv)
    {
      using Part = decltype(std::real(xv));
      const auto s = xv + yv;
      const sunbooleantype ok =
        std::abs(s) > static_cast<Part>(0.1) ? SUNTRUE : SUNFALSE;
      return std::pair{s, ok};
    },
    &x, &y);
  res.transform_and_reduce_out.resize(N);
  for (sunindextype i = 0; i < N; ++i)
  {
    res.transform_and_reduce_out[i] = ReadElem(z_ar, i);
  }

  // 5. transform_reduce (real sum, finalized RMS norm, conditional min)
  res.sum_norm = B1::transform_reduce(
    SUN_RCONST(0.0), blas1::sum_op{},
    SUNDIALS_LAMBDA(auto xv) { return std::abs(xv); }, &x);
  res.rms_norm = B1::transform_reduce_final(
    SUN_RCONST(0.0), blas1::sum_op{},
    SUNDIALS_LAMBDA(auto xv) { return std::norm(xv); },
    [](auto acc, sunindextype n)
    { return std::sqrt(acc / static_cast<decltype(acc)>(n)); },
    &x);
  res.min_pos = B1::transform_reduce_if(
    SUN_BIG_REAL, blas1::min_op{},
    SUNDIALS_LAMBDA(auto xv, auto yv, auto& out)
    {
      using Part = decltype(std::real(xv));
      if (std::abs(xv) <= static_cast<Part>(0.5)) { return false; }
      out = std::abs(yv) / std::abs(xv);
      return true;
    },
    &x, &y);

  // 6. transform_reduce (scalar/complex pointer Hermitian dot product)
  CHECK(B1::transform_reduce(&res.dot_complex,
                             SUNDIALS_LAMBDA(auto xv, auto yv)
                             { return blas1::conj(xv) * yv; },
                             &x, &y) == SUN_SUCCESS);
  res.dot_real_status = B1::transform_reduce(&res.dot_real,
                                             SUNDIALS_LAMBDA(auto xv, auto yv)
                                             { return blas1::conj(xv) * yv; },
                                             &x, &y);

  // 7. linear_combination & linear_combination_array
  TestBuffer lc_z(ctx, ctr, N, 1, prec_z);
  TestBuffer* lc_x[2] = {&x, &y};
  const sunrealtype lc_c[2] = {SUN_RCONST(0.5), SUN_RCONST(-1.25)};
  CHECK(B1::linear_combination(2, lc_c, lc_x, &lc_z) == SUN_SUCCESS);
  res.lincomb_out.resize(N);
  for (sunindextype i = 0; i < N; ++i) { res.lincomb_out[i] = ReadElem(lc_z, i); }

  TestBuffer lca_z(ctx, ctr, N, 1, prec_z);
  TestBuffer* row0[1]  = {&x};
  TestBuffer* row1[1]  = {&y};
  TestBuffer** lca_x[2] = {row0, row1};
  TestBuffer* lca_zs[1] = {&lca_z};
  CHECK(B1::linear_combination_array(1, 2, lc_c, lca_x, lca_zs) == SUN_SUCCESS);
  res.lincomb_arr_out.resize(N);
  for (sunindextype i = 0; i < N; ++i)
  {
    res.lincomb_arr_out[i] = ReadElem(lca_z, i);
  }

  // 8. convert (valid + complex->real rejection)
  TestBuffer conv_dst(ctx, ctr, N, 1, prec_z);
  CHECK(B1::convert(&x, &conv_dst) == SUN_SUCCESS);
  res.convert_out.resize(N);
  for (sunindextype i = 0; i < N; ++i)
  {
    res.convert_out[i] = ReadElem(conv_dst, i);
  }
  TestBuffer c_src(ctx, ctr, 4, 1, SUN_PRECISION_COMPLEX_DOUBLE);
  TestBuffer r_dst(ctx, ctr, 4, 1, SUN_PRECISION_DOUBLE);
  res.convert_bad_status = B1::convert(&c_src, &r_dst);

  // 9. BLAS-2 col_major_matvec & col_major_matvec_t (same SUNDIALS_LAMBDA)
  const sunindextype M = 11;
  const sunindextype K = 7;
  TestBuffer A(ctx, ctr, M, K, prec_x);
  TestBuffer mx(ctx, ctr, K, 1, prec_y);
  TestBuffer my(ctx, ctr, M, 1, prec_z);
  for (sunindextype j = 0; j < K; ++j)
  {
    WriteElem(mx, j, {0.5 * static_cast<double>(j + 1), y_complex ? -0.25 : 0.0});
    for (sunindextype i = 0; i < M; ++i)
    {
      WriteElem(A, j * M + i,
                {0.1 * static_cast<double>(i + 2 * j + 1),
                 x_complex ? 0.2 * static_cast<double>(i - j) : 0.0});
    }
  }
  N_Vector vx = MakeMockVector(&mx, ctx);
  N_Vector vy = MakeMockVector(&my, ctx);
  CHECK(B2::col_major_matvec(&A, vx, vy,
                             SUNDIALS_LAMBDA(auto aij, auto xj)
                             { return aij * xj; }) == SUN_SUCCESS);
  res.matvec_out.resize(M);
  for (sunindextype i = 0; i < M; ++i) { res.matvec_out[i] = ReadElem(my, i); }

  TestBuffer mtx(ctx, ctr, M, 1, prec_y);
  TestBuffer mty(ctx, ctr, K, 1, prec_z);
  for (sunindextype i = 0; i < M; ++i)
  {
    WriteElem(mtx, i,
              {0.3 * static_cast<double>(i + 1), y_complex ? 0.1 * i : 0.0});
  }
  N_Vector vtx = MakeMockVector(&mtx, ctx);
  N_Vector vty = MakeMockVector(&mty, ctx);
  CHECK(B2::col_major_matvec_t(&A, vtx, vty,
                               SUNDIALS_LAMBDA(auto aij, auto xi)
                               { return blas1::conj(aij) * xi; }) ==
        SUN_SUCCESS);
  res.matvec_t_out.resize(K);
  for (sunindextype j = 0; j < K; ++j)
  {
    res.matvec_t_out[j] = ReadElem(mty, j);
  }

  FreeMockVector(vx);
  FreeMockVector(vy);
  FreeMockVector(vtx);
  FreeMockVector(vty);
  return res;
}

void CompareResults(const char* label, const SuiteResults& a,
                    const SuiteResults& b, double tol)
{
  auto check_vec = [&](const char* name,
                       const std::vector<std::complex<double>>& va,
                       const std::vector<std::complex<double>>& vb)
  {
    if (va.size() != vb.size())
    {
      std::fprintf(stderr, "FAIL [%s] %s: size mismatch %zu vs %zu\n", label,
                   name, va.size(), vb.size());
      ++g_failures;
      return;
    }
    for (size_t i = 0; i < va.size(); ++i)
    {
      if (!NearComplex(va[i], vb[i], tol))
      {
        std::fprintf(stderr,
                     "FAIL [%s] %s[%zu]: (%g,%g) vs (%g,%g)\n", label, name, i,
                     va[i].real(), va[i].imag(), vb[i].real(), vb[i].imag());
        ++g_failures;
        return;
      }
    }
  };

  check_vec("transform", a.transform_out, b.transform_out);
  check_vec("transform_strided", a.strided_out, b.strided_out);
  CHECK(a.transform_if_ok == b.transform_if_ok);
  check_vec("transform_if", a.transform_if_out, b.transform_if_out);
  CHECK(a.transform_and_reduce_ok == b.transform_and_reduce_ok);
  check_vec("transform_and_reduce", a.transform_and_reduce_out,
            b.transform_and_reduce_out);
  CHECK(NearReal(a.sum_norm, b.sum_norm, tol));
  CHECK(NearReal(a.rms_norm, b.rms_norm, tol));
  CHECK(NearReal(a.min_pos, b.min_pos, tol));
  CHECK(NearComplex(std::complex<double>(std::real(a.dot_complex),
                                         std::imag(a.dot_complex)),
                    std::complex<double>(std::real(b.dot_complex),
                                         std::imag(b.dot_complex)),
                    tol));
  CHECK(a.dot_real_status == b.dot_real_status);
  if (a.dot_real_status == SUN_SUCCESS)
  {
    CHECK(NearReal(a.dot_real, b.dot_real, tol));
  }
  check_vec("linear_combination", a.lincomb_out, b.lincomb_out);
  check_vec("linear_combination_array", a.lincomb_arr_out, b.lincomb_arr_out);
  check_vec("convert", a.convert_out, b.convert_out);
  CHECK(a.convert_bad_status == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(b.convert_bad_status == SUN_ERR_ARG_INCOMPATIBLE);
  check_vec("col_major_matvec", a.matvec_out, b.matvec_out);
  check_vec("col_major_matvec_t", a.matvec_t_out, b.matvec_t_out);
}

} // namespace

int main()
{
  SUNContext ctx = nullptr;
  CHECK(SUNContext_Create(SUN_COMM_NULL, &ctx) == SUN_SUCCESS);

  ExecCounters dev_ctr{};

  struct Combo
  {
    const char* name;
    SUNPrecision px;
    SUNPrecision py;
    SUNPrecision pz;
    double tol;
  };

  const Combo combos[] = {
    {"uniform_working", SUN_PRECISION_WORKING, SUN_PRECISION_WORKING,
     SUN_PRECISION_WORKING, 1e-5},
    {"uniform_single", SUN_PRECISION_SINGLE, SUN_PRECISION_SINGLE,
     SUN_PRECISION_SINGLE, 1e-4},
    {"uniform_double", SUN_PRECISION_DOUBLE, SUN_PRECISION_DOUBLE,
     SUN_PRECISION_DOUBLE, 1e-11},
    {"uniform_complex_single", SUN_PRECISION_COMPLEX_SINGLE,
     SUN_PRECISION_COMPLEX_SINGLE, SUN_PRECISION_COMPLEX_SINGLE, 1e-4},
    {"uniform_complex_double", SUN_PRECISION_COMPLEX_DOUBLE,
     SUN_PRECISION_COMPLEX_DOUBLE, SUN_PRECISION_COMPLEX_DOUBLE, 1e-11},
    {"mixed_real_f32_f64_to_f32", SUN_PRECISION_SINGLE, SUN_PRECISION_DOUBLE,
     SUN_PRECISION_SINGLE, 1e-4},
    {"mixed_real_f32_f64_to_f64", SUN_PRECISION_SINGLE, SUN_PRECISION_DOUBLE,
     SUN_PRECISION_DOUBLE, 1e-5},
    {"mixed_real_complex_to_c32", SUN_PRECISION_SINGLE,
     SUN_PRECISION_COMPLEX_DOUBLE, SUN_PRECISION_COMPLEX_SINGLE, 1e-4},
    {"mixed_complex_real_to_c64", SUN_PRECISION_COMPLEX_SINGLE,
     SUN_PRECISION_DOUBLE, SUN_PRECISION_COMPLEX_DOUBLE, 1e-5},
  };

  const int ncombos = static_cast<int>(sizeof(combos) / sizeof(combos[0]));
  for (int i = 0; i < ncombos; ++i)
  {
    const auto& c   = combos[i];
    const auto sres = RunSuite<exec::Serial>(ctx, nullptr, c.px, c.py, c.pz);
    const auto dres = RunSuite<TaggedDeviceExec>(ctx, &dev_ctr, c.px, c.py, c.pz);
    CompareResults(c.name, sres, dres, c.tol);
  }

  // Verify Policy::ExecContext propagated into every single BLAS-1/BLAS-2 hook.
  CHECK(dev_ctr.transform == ncombos);
  CHECK(dev_ctr.transform_strided == ncombos);
  CHECK(dev_ctr.transform_if == ncombos);
  CHECK(dev_ctr.transform_and_reduce == ncombos);
  CHECK(dev_ctr.reduce >= 3 * ncombos);
  CHECK(dev_ctr.reduce_if == ncombos);
  CHECK(dev_ctr.linear_combination == 2 * ncombos);
  CHECK(dev_ctr.convert == 2 * ncombos);
  CHECK(dev_ctr.matvec == 2 * ncombos);

  SUNContext_Free(&ctx);

  if (g_failures > 0)
  {
    std::fprintf(stderr, "test_sundials_blas_exec: %d failures\n", g_failures);
    return 1;
  }
  std::printf("test_sundials_blas_exec: PASSED (%d precision combinations)\n",
              ncombos);
  return 0;
}
