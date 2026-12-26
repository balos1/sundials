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
#include "sundials_nvector_blas1_ops.hpp"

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
  void* raw_override     = nullptr;
  bool valid_backend     = true;

  TestBuffer() = default;

  TestBuffer(SUNContext ctx, ExecCounters* ctr, sunindextype r, sunindextype c,
             SUNPrecision p)
    : sunctx(ctx), counters(ctr), rows(r), cols(c), prec(p)
  {
    static DummyOps dummy_ops{};
    ops               = &dummy_ops;
    size_t elem_bytes = 0;
    sp::dispatch_known<blas::AllBuiltinStorageFormats>(
      p,
      [&](auto tag)
      {
        elem_bytes = sp::format_traits<tag.value>::bytes;
        return SUN_SUCCESS;
      });
    storage.assign(static_cast<size_t>(r * c) * elem_bytes, 0);
  }

  static TestBuffer MakeBorrowed(SUNContext ctx, sunindextype r, sunindextype c,
                                 SUNPrecision p, void* ptr, bool mine = true)
  {
    static DummyOps dummy_ops{};
    TestBuffer b;
    b.ops           = &dummy_ops;
    b.sunctx        = ctx;
    b.rows          = r;
    b.cols          = c;
    b.prec          = p;
    b.raw_override  = ptr;
    b.valid_backend = mine;
    return b;
  }

  void* Data() { return raw_override ? raw_override : storage.data(); }
  const void* Data() const
  {
    return raw_override ? raw_override : storage.data();
  }
  sunindextype Length() const { return rows * cols; }
};

struct TestPolicy
{
  using Handle                                = TestBuffer*;
  using Formats                               = blas::ComputeFormats;
  static constexpr bool MultiFormat           = true;
  static constexpr bool ValidateInSingleFormat = true;
  static constexpr SUNErrCode ShapeMismatchErr = SUN_ERR_ARG_DIMSMISMATCH;

  static bool IsMine(Handle h) { return h != nullptr && h->valid_backend; }
  static bool IsMineFastWorking(Handle h)
  {
    return h != nullptr && h->valid_backend && h->prec == SUN_PRECISION_WORKING;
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

  template<class Policy, bool Transpose, class ExecCtx, class MacFn>
  static SUNErrCode ColMajorMatvec(const ExecCtx& ctx, sunindextype M,
                                   sunindextype N, const void* ad,
                                   SUNPrecision prec_A, const void* xd,
                                   SUNPrecision prec_x, void* yd,
                                   SUNPrecision prec_y, MacFn&& mac_fn)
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
              sum = mac_fn(sum, A.Load(j * M + i), x.Load(j));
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
              sum = mac_fn(sum, A.Load(j * M + i), x.Load(i));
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
                             SUNDIALS_LAMBDA(auto acc, auto aij, auto xj)
                             { return acc + aij * xj; }) == SUN_SUCCESS);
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
                               SUNDIALS_LAMBDA(auto acc, auto aij, auto xi)
                               { return acc + blas1::conj(aij) * xi; }) ==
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

struct NarrowTestPolicy : TestPolicy
{
  using Formats = blas::AllBuiltinStorageFormats;
};

struct SingleFormatPolicy : TestPolicy
{
  using Formats                      = sp::format_list<SUN_PRECISION_WORKING>;
  static constexpr bool MultiFormat  = false;
};

void WriteElemAny(TestBuffer& buf, sunindextype idx, std::complex<double> val)
{
  sp::dispatch_known<blas::AllBuiltinStorageFormats>(
    buf.prec,
    [&](auto tag)
    {
      using Traits = sp::format_traits<tag.value>;
      auto* dst =
        static_cast<typename Traits::storage_type*>(buf.Data()) + idx;
      if constexpr (Traits::domain == SUN_PRECISION_DOMAIN_COMPLEX)
      {
        Traits::store(dst, val);
      }
      else { Traits::store(dst, val.real()); }
      return SUN_SUCCESS;
    });
}

std::complex<double> ReadElemAny(const TestBuffer& buf, sunindextype idx)
{
  std::complex<double> out{};
  sp::dispatch_known<blas::AllBuiltinStorageFormats>(
    buf.prec,
    [&](auto tag)
    {
      using Traits = sp::format_traits<tag.value>;
      const auto* src =
        static_cast<const typename Traits::storage_type*>(buf.Data()) + idx;
      out = Traits::template load<std::complex<double>>(src);
      return SUN_SUCCESS;
    });
  return out;
}

void RunRegressionTests(SUNContext ctx)
{
  // 1. HALF / BFLOAT16 / COMPLEX_HALF conversions & narrow-format BLAS-1/BLAS-2
  {
    using NB1 = blas1::Engine<NarrowTestPolicy, exec::Serial>;
    using NB2 = blas2::Engine<NarrowTestPolicy, exec::Serial>;

    const SUNPrecision narrow_src[] = {
      SUN_PRECISION_HALF, SUN_PRECISION_BFLOAT16, SUN_PRECISION_SINGLE,
      SUN_PRECISION_DOUBLE, SUN_PRECISION_COMPLEX_HALF};
    const SUNPrecision narrow_dst[] = {
      SUN_PRECISION_HALF, SUN_PRECISION_BFLOAT16, SUN_PRECISION_SINGLE,
      SUN_PRECISION_DOUBLE, SUN_PRECISION_COMPLEX_HALF,
      SUN_PRECISION_COMPLEX_SINGLE};

    for (SUNPrecision ps : narrow_src)
    {
      for (SUNPrecision pd : narrow_dst)
      {
        TestBuffer src(ctx, nullptr, 8, 1, ps);
        TestBuffer dst(ctx, nullptr, 8, 1, pd);
        const bool src_c = blas::IsComplexPrecision(ps);
        const bool dst_c = blas::IsComplexPrecision(pd);
        for (sunindextype i = 0; i < 8; ++i)
        {
          WriteElemAny(src, i, {static_cast<double>(i - 3) * 0.5, src_c ? 1.25 : 0.0});
        }
        const SUNErrCode err = NB1::convert(&src, &dst);
        if (src_c && !dst_c)
        {
          CHECK(err == SUN_ERR_ARG_INCOMPATIBLE);
        }
        else
        {
          CHECK(err == SUN_SUCCESS);
          for (sunindextype i = 0; i < 8; ++i)
          {
            const auto expected = ReadElemAny(src, i);
            const auto actual   = ReadElemAny(dst, i);
            CHECK(NearComplex(actual, expected, 2e-2));
          }
        }
      }
    }

    // Narrow-format LinearCombination (tiled accumulation in compute precision)
    TestBuffer h0(ctx, nullptr, 6, 1, SUN_PRECISION_HALF);
    TestBuffer h1(ctx, nullptr, 6, 1, SUN_PRECISION_HALF);
    TestBuffer hz(ctx, nullptr, 6, 1, SUN_PRECISION_HALF);
    for (sunindextype i = 0; i < 6; ++i)
    {
      WriteElemAny(h0, i, {1.0 + 0.25 * i, 0.0});
      WriteElemAny(h1, i, {2.0 - 0.5 * i, 0.0});
    }
    TestBuffer* hs[]    = {&h0, &h1};
    sunrealtype cs[]    = {SUN_RCONST(1.5), SUN_RCONST(-0.5)};
    CHECK(NB1::linear_combination(2, cs, hs, &hz) == SUN_SUCCESS);
    for (sunindextype i = 0; i < 6; ++i)
    {
      const double expected = 1.5 * (1.0 + 0.25 * i) - 0.5 * (2.0 - 0.5 * i);
      CHECK(NearReal(ReadElemAny(hz, i).real(), expected, 1e-2));
    }

    // Narrow-format ColMajorMatvec (HALF A, BFLOAT16 x, SINGLE y)
    TestBuffer hA(ctx, nullptr, 3, 2, SUN_PRECISION_HALF);
    TestBuffer bx(ctx, nullptr, 2, 1, SUN_PRECISION_BFLOAT16);
    TestBuffer sy(ctx, nullptr, 3, 1, SUN_PRECISION_SINGLE);
    for (sunindextype j = 0; j < 2; ++j)
    {
      WriteElemAny(bx, j, {static_cast<double>(j + 1), 0.0});
      for (sunindextype i = 0; i < 3; ++i)
      {
        WriteElemAny(hA, j * 3 + i, {static_cast<double>(i + 2 * j + 1), 0.0});
      }
    }
    N_Vector vbx = MakeMockVector(&bx, ctx);
    N_Vector vsy = MakeMockVector(&sy, ctx);
    CHECK(NB2::col_major_matvec(&hA, vbx, vsy,
                                SUNDIALS_LAMBDA(auto acc, auto aij, auto xj)
                                { return acc + aij * xj; }) == SUN_SUCCESS);
    for (sunindextype i = 0; i < 3; ++i)
    {
      const double expected = (i + 1) * 1.0 + (i + 3) * 2.0;
      CHECK(NearReal(ReadElemAny(sy, i).real(), expected, 2e-2));
    }
    FreeMockVector(vbx);
    FreeMockVector(vsy);
  }

  // 2. Symmetric NaN / Inf propagation in max_op and min_op
  {
    using B1 = blas1::Engine<TestPolicy, exec::Serial>;
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();

    TestBuffer nan_first(ctx, nullptr, 2, 1, SUN_PRECISION_DOUBLE);
    WriteElemAny(nan_first, 0, {qnan, 0.0});
    WriteElemAny(nan_first, 1, {5.0, 0.0});
    TestBuffer nan_second(ctx, nullptr, 2, 1, SUN_PRECISION_DOUBLE);
    WriteElemAny(nan_second, 0, {5.0, 0.0});
    WriteElemAny(nan_second, 1, {qnan, 0.0});

    const sunrealtype max1 = B1::transform_reduce(
      sunrealtype{0}, blas::max_op{},
      SUNDIALS_LAMBDA(auto x) { return blas::abs(x); }, &nan_first);
    const sunrealtype max2 = B1::transform_reduce(
      sunrealtype{0}, blas::max_op{},
      SUNDIALS_LAMBDA(auto x) { return blas::abs(x); }, &nan_second);
    CHECK(std::isnan(max1) && std::isnan(max2));

    const sunrealtype min1 = B1::transform_reduce_if(
      SUN_BIG_REAL, blas::min_op{},
      SUNDIALS_LAMBDA(auto x, auto& out)
      {
        out = blas::real(x);
        return true;
      },
      &nan_first);
    const sunrealtype min2 = B1::transform_reduce_if(
      SUN_BIG_REAL, blas::min_op{},
      SUNDIALS_LAMBDA(auto x, auto& out)
      {
        out = blas::real(x);
        return true;
      },
      &nan_second);
    CHECK(std::isnan(min1) && std::isnan(min2));

    TestBuffer inf_buf(ctx, nullptr, 2, 1, SUN_PRECISION_DOUBLE);
    WriteElemAny(inf_buf, 0, {pinf, 0.0});
    WriteElemAny(inf_buf, 1, {1.0, 0.0});
    const sunrealtype max_inf = B1::transform_reduce(
      sunrealtype{0}, blas::max_op{},
      SUNDIALS_LAMBDA(auto x) { return blas::abs(x); }, &inf_buf);
    CHECK(std::isinf(max_inf));
  }

  // 3. Zero-length BLAS-1 and M==0 / N==0 BLAS-2
  {
    using B1 = blas1::Engine<TestPolicy, exec::Serial>;
    using B2 = blas2::Engine<TestPolicy, exec::Serial>;

    TestBuffer z0(ctx, nullptr, 0, 1, SUN_PRECISION_DOUBLE);
    CHECK(B1::transform(&z0, SUNDIALS_LAMBDA(auto x) { return x; }, &z0) ==
          SUN_SUCCESS);
    sunrealtype dot0 = SUN_RCONST(99.0);
    CHECK(B1::transform_reduce(&dot0,
                               SUNDIALS_LAMBDA(auto a, auto b)
                               { return blas::conj(a) * b; },
                               &z0, &z0) == SUN_SUCCESS);
    CHECK(dot0 == SUN_RCONST(0.0));

    // M == 0, N == 2
    TestBuffer A02(ctx, nullptr, 0, 2, SUN_PRECISION_DOUBLE);
    TestBuffer x2(ctx, nullptr, 2, 1, SUN_PRECISION_DOUBLE);
    TestBuffer y0(ctx, nullptr, 0, 1, SUN_PRECISION_DOUBLE);
    N_Vector vx2 = MakeMockVector(&x2, ctx);
    N_Vector vy0 = MakeMockVector(&y0, ctx);
    CHECK(B2::col_major_matvec(&A02, vx2, vy0,
                               SUNDIALS_LAMBDA(auto acc, auto aij, auto xj)
                               { return acc + aij * xj; }) == SUN_SUCCESS);
    FreeMockVector(vx2);
    FreeMockVector(vy0);

    // M == 3, N == 0 -> y should be zeroed (needs nvconst on mock vector)
    TestBuffer A30(ctx, nullptr, 3, 0, SUN_PRECISION_DOUBLE);
    TestBuffer x0(ctx, nullptr, 0, 1, SUN_PRECISION_DOUBLE);
    TestBuffer y3(ctx, nullptr, 3, 1, SUN_PRECISION_DOUBLE);
    for (sunindextype i = 0; i < 3; ++i) { WriteElemAny(y3, i, {7.0, 0.0}); }
    N_Vector vx0 = MakeMockVector(&x0, ctx);
    N_Vector vy3 = MakeMockVector(&y3, ctx);
    vy3->ops->nvconst = [](sunscalartype c, N_Vector v)
    {
      auto* b = static_cast<MockVecContent*>(v->content)->buf;
      for (sunindextype i = 0; i < b->Length(); ++i)
      {
        WriteElemAny(*b, i, {SUN_REAL(c), SUN_IMAG(c)});
      }
    };
    CHECK(B2::col_major_matvec(&A30, vx0, vy3,
                               SUNDIALS_LAMBDA(auto acc, auto aij, auto xj)
                               { return acc + aij * xj; }) == SUN_SUCCESS);
    for (sunindextype i = 0; i < 3; ++i)
    {
      CHECK(ReadElemAny(y3, i).real() == 0.0);
    }
    FreeMockVector(vx0);
    FreeMockVector(vy3);
  }

  // 4. Aliasing (x == y == z) and !MultiFormat policy + shared nvector ops
  {
    using SB1    = blas1::Engine<SingleFormatPolicy, exec::Serial>;
    using NVEOps = sundials::precision::nvector_ops::Ops<TestPolicy, exec::Serial>;

    TestBuffer w1(ctx, nullptr, 4, 1, SUN_PRECISION_WORKING);
    TestBuffer w2(ctx, nullptr, 3, 1, SUN_PRECISION_WORKING);
    for (sunindextype i = 0; i < 4; ++i)
    {
      WriteElemAny(w1, i, {static_cast<double>(i + 1), 0.0});
    }
    CHECK(SB1::transform(&w1, SUNDIALS_LAMBDA(auto a, auto b) { return a + b; },
                         &w1, &w1) == SUN_SUCCESS);
    for (sunindextype i = 0; i < 4; ++i)
    {
      CHECK(NearReal(ReadElemAny(w1, i).real(), 2.0 * (i + 1), 1e-5));
    }
    // Single-format validation reports error on shape mismatch.
    (void)SUNContext_GetLastError(ctx);
    CHECK(SB1::transform(&w1, SUNDIALS_LAMBDA(auto a) { return a; }, &w2) ==
          SUN_ERR_ARG_DIMSMISMATCH);
    CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_DIMSMISMATCH);

    // Smoke test shared nvector_ops::Ops (including DotProdReal returning SUNErrCode)
    TestBuffer a(ctx, nullptr, 4, 1, SUN_PRECISION_DOUBLE);
    TestBuffer b(ctx, nullptr, 4, 1, SUN_PRECISION_DOUBLE);
    for (sunindextype i = 0; i < 4; ++i)
    {
      WriteElemAny(a, i, {static_cast<double>(i + 1), 0.0});
      WriteElemAny(b, i, {2.0, 0.0});
    }
    sunrealtype rdot = 0;
    CHECK(NVEOps::DotProdReal(&a, &b, &rdot) == SUN_SUCCESS);
    CHECK(NearReal(rdot, 20.0, 1e-12));
    CHECK(NVEOps::LinearSum(SUN_RCONST(2.0), &a, SUN_RCONST(-1.0), &b, &a) ==
          SUN_SUCCESS);
    CHECK(NearReal(NVEOps::L1Norm(&a), 0.0 + 2.0 + 4.0 + 6.0, 1e-12));
  }
}

void RunSecurityRegressionTests(SUNContext ctx)
{
  using B1  = blas1::Engine<TestPolicy, exec::Serial>;
  using B2  = blas2::Engine<TestPolicy, exec::Serial>;
  using NB1 = blas1::Engine<NarrowTestPolicy, exec::Serial>;
  using SB1 = blas1::Engine<SingleFormatPolicy, exec::Serial>;
  using SNVOps =
    sundials::precision::nvector_ops::Ops<SingleFormatPolicy, exec::Serial>;

  const sunindextype max_idx = std::numeric_limits<sunindextype>::max();

  // 1. H8: exec::Serial::Convert negative length & size_t byte-size overflow
  {
    double dummy_src[4] = {1.0, 2.0, 3.0, 4.0};
    double dummy_dst[4] = {0.0, 0.0, 0.0, 0.0};
    const blas::EmptyExecContext ectx{};

    CHECK(exec::Serial::Convert<TestPolicy>(ectx, -1, dummy_src,
                                            SUN_PRECISION_DOUBLE, dummy_dst,
                                            SUN_PRECISION_DOUBLE) ==
          SUN_ERR_ARG_CORRUPT);

    // Overflow SIZE_MAX / elem_bytes for both same-precision and mixed-precision
    const size_t max_double_elems =
      std::numeric_limits<size_t>::max() / sizeof(double);
    if (static_cast<std::uintmax_t>(max_idx) > max_double_elems)
    {
      const sunindextype overflow_len =
        static_cast<sunindextype>(max_double_elems) + 1;
      CHECK(exec::Serial::Convert<TestPolicy>(
              ectx, overflow_len, dummy_src, SUN_PRECISION_DOUBLE, dummy_dst,
              SUN_PRECISION_DOUBLE) == SUN_ERR_ARG_OUTOFRANGE);
      CHECK(exec::Serial::Convert<TestPolicy>(
              ectx, overflow_len, dummy_src, SUN_PRECISION_SINGLE, dummy_dst,
              SUN_PRECISION_DOUBLE) == SUN_ERR_ARG_OUTOFRANGE);
      CHECK(exec::Serial::Convert<TestPolicy>(
              ectx, overflow_len, dummy_src, SUN_PRECISION_DOUBLE, dummy_dst,
              SUN_PRECISION_SINGLE) == SUN_ERR_ARG_OUTOFRANGE);
    }
    const size_t max_c64_elems =
      std::numeric_limits<size_t>::max() / (2 * sizeof(double));
    if (static_cast<std::uintmax_t>(max_idx) > max_c64_elems)
    {
      const sunindextype overflow_c64 =
        static_cast<sunindextype>(max_c64_elems) + 1;
      CHECK(exec::Serial::Convert<TestPolicy>(
              ectx, overflow_c64, dummy_src, SUN_PRECISION_COMPLEX_DOUBLE,
              dummy_dst, SUN_PRECISION_COMPLEX_DOUBLE) ==
            SUN_ERR_ARG_OUTOFRANGE);
    }

    // Same-precision overlapping buffer uses memmove cleanly; mixed overlap fails
    double overlap_buf[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    CHECK(exec::Serial::Convert<TestPolicy>(ectx, 4, overlap_buf,
                                            SUN_PRECISION_DOUBLE,
                                            overlap_buf + 2,
                                            SUN_PRECISION_DOUBLE) ==
          SUN_SUCCESS);
    CHECK(overlap_buf[2] == 1.0 && overlap_buf[3] == 2.0 &&
          overlap_buf[4] == 3.0 && overlap_buf[5] == 4.0);
    CHECK(exec::Serial::Convert<TestPolicy>(ectx, 4, overlap_buf,
                                            SUN_PRECISION_SINGLE,
                                            overlap_buf + 1,
                                            SUN_PRECISION_DOUBLE) ==
          SUN_ERR_ARG_INCOMPATIBLE);
  }

  // 2. H10: transform_strided negative count, zero stride, OOB, and overflow
  {
    TestBuffer v(ctx, nullptr, 16, 1, SUN_PRECISION_DOUBLE);
    for (sunindextype i = 0; i < 16; ++i)
    {
      WriteElem(v, i, {static_cast<double>(i), 0.0});
    }
    auto add_one = SUNDIALS_LAMBDA(auto x) { return x + decltype(x){1}; };

    CHECK(B1::transform_strided(&v, 0, -1, 1, add_one) ==
          SUN_ERR_ARG_OUTOFRANGE);
    CHECK(B1::transform_strided(&v, 0, 0, 1, add_one) == SUN_SUCCESS);
    CHECK(B1::transform_strided(&v, -1, 1, 1, add_one) ==
          SUN_ERR_ARG_OUTOFRANGE);
    CHECK(B1::transform_strided(&v, 16, 1, 1, add_one) ==
          SUN_ERR_ARG_OUTOFRANGE);
    CHECK(B1::transform_strided(&v, 0, 2, 0, add_one) ==
          SUN_ERR_ARG_OUTOFRANGE);
    CHECK(B1::transform_strided(&v, 0, 2, -1, add_one) ==
          SUN_ERR_ARG_OUTOFRANGE);
    // Overflow cases where (count - 1) * stride would wrap signed sunindextype
    CHECK(B1::transform_strided(&v, 0, 65537, 65536, add_one) ==
          SUN_ERR_ARG_OUTOFRANGE);
    CHECK(B1::transform_strided(&v, 0, max_idx / 2 + 2, 4, add_one) ==
          SUN_ERR_ARG_OUTOFRANGE);
    CHECK(B1::transform_strided(&v, 0, 2, max_idx, add_one) ==
          SUN_ERR_ARG_OUTOFRANGE);

    // count == 1 with stride == 0 is valid and touches exactly v[start]
    CHECK(B1::transform_strided(&v, 5, 1, 0, add_one) == SUN_SUCCESS);
    CHECK(NearReal(ReadElem(v, 5).real(), 6.0, 1e-12));
    CHECK(NearReal(ReadElem(v, 4).real(), 4.0, 1e-12));

    // Empty vector with count == 1 must fail
    TestBuffer v0(ctx, nullptr, 0, 1, SUN_PRECISION_DOUBLE);
    CHECK(B1::transform_strided(&v0, 0, 1, 1, add_one) ==
          SUN_ERR_ARG_OUTOFRANGE);
  }

  // 3. M5 & M6: BLAS-2 negative M/N, NULL nvgetlength, M*N overflow, and overlap
  {
    auto mac = SUNDIALS_LAMBDA(auto acc, auto aij, auto xj)
    {
      return acc + aij * xj;
    };

    double backing[32] = {};
    for (int i = 0; i < 32; ++i) { backing[i] = static_cast<double>(i + 1); }

    // Negative M matching -1 sentinel with NULL nvgetlength MUST be rejected
    TestBuffer A_neg =
      TestBuffer::MakeBorrowed(ctx, -1, 4, SUN_PRECISION_DOUBLE, backing);
    TestBuffer x_dummy =
      TestBuffer::MakeBorrowed(ctx, 4, 1, SUN_PRECISION_DOUBLE, backing + 8);
    TestBuffer y_dummy =
      TestBuffer::MakeBorrowed(ctx, 4, 1, SUN_PRECISION_DOUBLE, backing + 16);
    N_Vector vx_null_len = MakeMockVector(&x_dummy, ctx);
    N_Vector vy_ok       = MakeMockVector(&y_dummy, ctx);
    vx_null_len->ops->nvgetlength = nullptr;
    CHECK(B2::col_major_matvec_t(&A_neg, vx_null_len, vy_ok, mac) ==
          SUN_ERR_ARG_DIMSMISMATCH);
    CHECK(B2::col_major_matvec(&A_neg, vx_null_len, vy_ok, mac) ==
          SUN_ERR_ARG_DIMSMISMATCH);

    // Valid M, N but NULL nvgetlength on x or y MUST be rejected
    TestBuffer A_valid =
      TestBuffer::MakeBorrowed(ctx, 4, 4, SUN_PRECISION_DOUBLE, backing);
    CHECK(B2::col_major_matvec(&A_valid, vx_null_len, vy_ok, mac) ==
          SUN_ERR_ARG_DIMSMISMATCH);
    FreeMockVector(vx_null_len);
    FreeMockVector(vy_ok);

    // M * N overflow rejected
    const sunindextype big_m = max_idx / 2 + 2;
    TestBuffer A_ovf =
      TestBuffer::MakeBorrowed(ctx, big_m, 2, SUN_PRECISION_DOUBLE, backing);
    TestBuffer x_2 =
      TestBuffer::MakeBorrowed(ctx, 2, 1, SUN_PRECISION_DOUBLE, backing + 4);
    TestBuffer y_big = TestBuffer::MakeBorrowed(ctx, big_m, 1,
                                                SUN_PRECISION_DOUBLE,
                                                backing + 8);
    N_Vector vx2   = MakeMockVector(&x_2, ctx);
    N_Vector vybig = MakeMockVector(&y_big, ctx);
    CHECK(B2::col_major_matvec(&A_ovf, vx2, vybig, mac) ==
          SUN_ERR_ARG_OUTOFRANGE);
    FreeMockVector(vx2);
    FreeMockVector(vybig);

    // Partial byte-range overlap between x and y (xd != yd) MUST be rejected
    TestBuffer A44 =
      TestBuffer::MakeBorrowed(ctx, 4, 4, SUN_PRECISION_DOUBLE, backing);
    TestBuffer x_ov =
      TestBuffer::MakeBorrowed(ctx, 4, 1, SUN_PRECISION_DOUBLE, backing + 16);
    TestBuffer y_ov =
      TestBuffer::MakeBorrowed(ctx, 4, 1, SUN_PRECISION_DOUBLE, backing + 18);
    N_Vector vx_ov = MakeMockVector(&x_ov, ctx);
    N_Vector vy_ov = MakeMockVector(&y_ov, ctx);
    CHECK(B2::col_major_matvec(&A44, vx_ov, vy_ov, mac) ==
          SUN_ERR_ARG_INCOMPATIBLE);
    FreeMockVector(vx_ov);
    FreeMockVector(vy_ov);

    // Partial byte-range overlap between A and y MUST be rejected
    TestBuffer x_disj =
      TestBuffer::MakeBorrowed(ctx, 4, 1, SUN_PRECISION_DOUBLE, backing + 20);
    TestBuffer y_ov_a =
      TestBuffer::MakeBorrowed(ctx, 4, 1, SUN_PRECISION_DOUBLE, backing + 12);
    N_Vector vx_disj = MakeMockVector(&x_disj, ctx);
    N_Vector vy_ov_a = MakeMockVector(&y_ov_a, ctx);
    CHECK(B2::col_major_matvec(&A44, vx_disj, vy_ov_a, mac) ==
          SUN_ERR_ARG_INCOMPATIBLE);
    FreeMockVector(vy_ov_a);

    // Non-overlapping adjacent slices in the same backing array MUST succeed
    TestBuffer y_adj =
      TestBuffer::MakeBorrowed(ctx, 4, 1, SUN_PRECISION_DOUBLE, backing + 16);
    N_Vector vy_adj = MakeMockVector(&y_adj, ctx);
    CHECK(B2::col_major_matvec(&A44, vx_disj, vy_adj, mac) == SUN_SUCCESS);
    FreeMockVector(vx_disj);
    FreeMockVector(vy_adj);
  }

  // 4. M8: !Policy::MultiFormat preflight_array inner validation
  {
    TestBuffer w0(ctx, nullptr, 4, 1, SUN_PRECISION_WORKING);
    TestBuffer w1(ctx, nullptr, 4, 1, SUN_PRECISION_WORKING);
    TestBuffer w_bad_shape(ctx, nullptr, 3, 1, SUN_PRECISION_WORKING);
    TestBuffer w_wrong_be =
      TestBuffer::MakeBorrowed(ctx, 4, 1, SUN_PRECISION_WORKING, w0.Data(),
                               /*mine=*/false);
    const sunrealtype coeffs[2] = {SUN_RCONST(1.0), SUN_RCONST(2.0)};

    // NULL inner element X[1]
    TestBuffer* x_null_elem[2] = {&w0, nullptr};
    CHECK(SB1::linear_combination(2, coeffs, x_null_elem, &w1) ==
          SUN_ERR_ARG_CORRUPT);

    // Shape mismatch in X[1]
    TestBuffer* x_bad_shape[2] = {&w0, &w_bad_shape};
    CHECK(SB1::linear_combination(2, coeffs, x_bad_shape, &w1) ==
          SUN_ERR_ARG_DIMSMISMATCH);

    // Wrong backend in X[1]
    TestBuffer* x_wrong_be[2] = {&w0, &w_wrong_be};
    CHECK(SB1::linear_combination(2, coeffs, x_wrong_be, &w1) ==
          SUN_ERR_ARG_INCOMPATIBLE);

    // linear_combination_array: NULL row X[1] and NULL cell X[1][0]
    TestBuffer* good_row[1] = {&w0};
    TestBuffer* null_cell[1] = {nullptr};
    TestBuffer** x_null_row[2]  = {good_row, nullptr};
    TestBuffer** x_null_cell[2] = {good_row, null_cell};
    TestBuffer* z_arr[1]        = {&w1};
    CHECK(SB1::linear_combination_array(1, 2, coeffs, x_null_row, z_arr) ==
          SUN_ERR_ARG_CORRUPT);
    CHECK(SB1::linear_combination_array(1, 2, coeffs, x_null_cell, z_arr) ==
          SUN_ERR_ARG_CORRUPT);

    // Single-format vector-array op with NULL inner vector
    CHECK(SNVOps::ScaleVectorArray(2, coeffs, x_null_elem, x_null_elem) ==
          SUN_ERR_ARG_CORRUPT);
  }

  // 5. M15 (a): Mixed-precision TransformIf must not read/touch skipped elements
  {
    const sunindextype N = 300;
    TestBuffer x(ctx, nullptr, N, 1, SUN_PRECISION_SINGLE);
    TestBuffer z(ctx, nullptr, N, 1, SUN_PRECISION_DOUBLE);

    // Fill z with a distinctive non-canonical raw NaN payload pattern on every
    // element so any read-modify-write / format roundtrip would be detectable.
    const std::uint64_t sentinel_bits = 0x7ff8123456789abcULL;
    auto* z_u64 = reinterpret_cast<std::uint64_t*>(z.Data());
    for (sunindextype i = 0; i < N; ++i)
    {
      // Mix of skipped runs, kept runs, singletons across tile boundary 256
      const bool keep = (i % 5 == 0) || (i >= 254 && i <= 258);
      WriteElem(x, i, {keep ? static_cast<double>(i + 1) : 0.0, 0.0});
      z_u64[i] = sentinel_bits ^ static_cast<std::uint64_t>(i);
    }

    const sunbooleantype ok = B1::transform_if(
      &z,
      SUNDIALS_LAMBDA(auto xi, auto& out)
      {
        if (xi == decltype(xi){0}) { return false; }
        out = decltype(xi){1} / xi;
        return true;
      },
      &x);
    CHECK(ok == SUNFALSE);

    for (sunindextype i = 0; i < N; ++i)
    {
      const bool keep = (i % 5 == 0) || (i >= 254 && i <= 258);
      if (keep)
      {
        CHECK(NearReal(ReadElem(z, i).real(), 1.0 / static_cast<double>(i + 1),
                       1e-5));
      }
      else
      {
        // Skipped slot MUST remain bit-for-bit untouched
        CHECK(z_u64[i] == (sentinel_bits ^ static_cast<std::uint64_t>(i)));
      }
    }
  }

  // 6. M15 (b): LinearCombination aliasing z == X[j] (j >= 1) and shared buffers
  {
    const sunindextype N = 300; // > Tile (256)
    const sunrealtype c[3] = {SUN_RCONST(1.5), SUN_RCONST(-0.75),
                              SUN_RCONST(0.5)};

    // 6a. Direct native (DOUBLE): z == X[1] and borrowed-handle alias to X[2]
    {
      TestBuffer x0(ctx, nullptr, N, 1, SUN_PRECISION_DOUBLE);
      TestBuffer x1(ctx, nullptr, N, 1, SUN_PRECISION_DOUBLE);
      TestBuffer x2(ctx, nullptr, N, 1, SUN_PRECISION_DOUBLE);
      for (sunindextype i = 0; i < N; ++i)
      {
        WriteElem(x0, i, {static_cast<double>(i + 1), 0.0});
        WriteElem(x1, i, {static_cast<double>(2 * i - 5), 0.0});
        WriteElem(x2, i, {static_cast<double>(3 - i), 0.0});
      }
      TestBuffer* xs[3] = {&x0, &x1, &x2};
      CHECK(B1::linear_combination(3, c, xs, &x1) == SUN_SUCCESS);
      for (sunindextype i = 0; i < N; ++i)
      {
        const double expected = 1.5 * static_cast<double>(i + 1) -
                                0.75 * static_cast<double>(2 * i - 5) +
                                0.5 * static_cast<double>(3 - i);
        CHECK(NearReal(ReadElem(x1, i).real(), expected, 1e-12));
      }

      // Distinct handle sharing x2's backing buffer
      TestBuffer x2_alias = TestBuffer::MakeBorrowed(ctx, N, 1,
                                                     SUN_PRECISION_DOUBLE,
                                                     x2.Data());
      for (sunindextype i = 0; i < N; ++i)
      {
        WriteElem(x1, i, {static_cast<double>(2 * i - 5), 0.0});
      }
      CHECK(B1::linear_combination(3, c, xs, &x2_alias) == SUN_SUCCESS);
      for (sunindextype i = 0; i < N; ++i)
      {
        const double expected = 1.5 * static_cast<double>(i + 1) -
                                0.75 * static_cast<double>(2 * i - 5) +
                                0.5 * static_cast<double>(3 - i);
        CHECK(NearReal(ReadElem(x2, i).real(), expected, 1e-12));
      }
    }

    // 6b. Mixed precision (SINGLE X[0], DOUBLE X[1], DOUBLE z == X[1] & alias)
    {
      TestBuffer x0(ctx, nullptr, N, 1, SUN_PRECISION_SINGLE);
      TestBuffer x1(ctx, nullptr, N, 1, SUN_PRECISION_DOUBLE);
      TestBuffer x2(ctx, nullptr, N, 1, SUN_PRECISION_DOUBLE);
      for (sunindextype i = 0; i < N; ++i)
      {
        WriteElem(x0, i, {static_cast<double>(i + 1), 0.0});
        WriteElem(x1, i, {static_cast<double>(2 * i - 5), 0.0});
        WriteElem(x2, i, {static_cast<double>(3 - i), 0.0});
      }
      TestBuffer* xs[3] = {&x0, &x1, &x2};
      CHECK(B1::linear_combination(3, c, xs, &x1) == SUN_SUCCESS);
      for (sunindextype i = 0; i < N; ++i)
      {
        const double expected = 1.5 * static_cast<double>(i + 1) -
                                0.75 * static_cast<double>(2 * i - 5) +
                                0.5 * static_cast<double>(3 - i);
        CHECK(NearReal(ReadElem(x1, i).real(), expected, 1e-5));
      }

      TestBuffer x2_alias = TestBuffer::MakeBorrowed(ctx, N, 1,
                                                     SUN_PRECISION_DOUBLE,
                                                     x2.Data());
      for (sunindextype i = 0; i < N; ++i)
      {
        WriteElem(x1, i, {static_cast<double>(2 * i - 5), 0.0});
      }
      CHECK(B1::linear_combination(3, c, xs, &x2_alias) == SUN_SUCCESS);
      for (sunindextype i = 0; i < N; ++i)
      {
        const double expected = 1.5 * static_cast<double>(i + 1) -
                                0.75 * static_cast<double>(2 * i - 5) +
                                0.5 * static_cast<double>(3 - i);
        CHECK(NearReal(ReadElem(x2, i).real(), expected, 1e-5));
      }
    }

    // 6c. Narrow direct (HALF): z == X[1]
    {
      TestBuffer h0(ctx, nullptr, 16, 1, SUN_PRECISION_HALF);
      TestBuffer h1(ctx, nullptr, 16, 1, SUN_PRECISION_HALF);
      for (sunindextype i = 0; i < 16; ++i)
      {
        WriteElemAny(h0, i, {1.0 + 0.25 * i, 0.0});
        WriteElemAny(h1, i, {2.0 - 0.125 * i, 0.0});
      }
      TestBuffer* hs[2] = {&h0, &h1};
      const sunrealtype hc[2] = {SUN_RCONST(1.5), SUN_RCONST(-0.5)};
      CHECK(NB1::linear_combination(2, hc, hs, &h1) == SUN_SUCCESS);
      for (sunindextype i = 0; i < 16; ++i)
      {
        const double expected =
          1.5 * (1.0 + 0.25 * i) - 0.5 * (2.0 - 0.125 * i);
        CHECK(NearReal(ReadElemAny(h1, i).real(), expected, 2e-2));
      }
    }
  }
}

void RunLinearCombinationAliasingTests(SUNContext ctx)
{
  using Eng = blas1::Engine<TestPolicy, exec::Serial>;
  const sunindextype lengths[] = {10, 600};
  for (sunindextype N : lengths)
  {
    for (int n = 1; n <= 7; ++n)
    {
      for (int alias_idx = -1; alias_idx < n; ++alias_idx)
      {
        for (int c0_mode = 0; c0_mode < 2; ++c0_mode)
        {
          std::vector<std::unique_ptr<TestBuffer>> bufs;
          std::vector<TestBuffer*> X;
          std::vector<sunscalartype> c(static_cast<size_t>(n));
          std::vector<std::vector<sunscalartype>> init_vals(
            static_cast<size_t>(n),
            std::vector<sunscalartype>(static_cast<size_t>(N)));
          for (int j = 0; j < n; ++j)
          {
            c[static_cast<size_t>(j)] =
              (j == 0 && c0_mode == 0)
                ? sunscalartype(SUN_RCONST(1.0))
                : sunscalartype(SUN_RCONST(0.5) * static_cast<sunrealtype>(j + 2) *
                                ((j % 2 == 0) ? SUN_RCONST(1.0)
                                              : SUN_RCONST(-1.0)));
            bufs.emplace_back(std::make_unique<TestBuffer>(
              ctx, nullptr, N, 1, SUN_PRECISION_WORKING));
            auto* p = static_cast<sunscalartype*>(bufs.back()->Data());
            for (sunindextype i = 0; i < N; ++i)
            {
              const sunscalartype v = sunscalartype(
                SUN_RCONST(0.1) * static_cast<sunrealtype>((i + 3 * j) % 19 - 9));
              p[i] = v;
              init_vals[static_cast<size_t>(j)][static_cast<size_t>(i)] = v;
            }
            X.push_back(bufs.back().get());
          }
          TestBuffer z_owned(ctx, nullptr, N, 1, SUN_PRECISION_WORKING);
          TestBuffer* z =
            (alias_idx < 0) ? &z_owned : X[static_cast<size_t>(alias_idx)];
          CHECK(Eng::linear_combination(n, c.data(), X.data(), z) == SUN_SUCCESS);
          const auto* zp = static_cast<const sunscalartype*>(z->Data());
          for (sunindextype i = 0; i < N; ++i)
          {
            sunscalartype expected{0};
            for (int j = 0; j < n; ++j)
            {
              expected += c[static_cast<size_t>(j)] *
                          init_vals[static_cast<size_t>(j)][static_cast<size_t>(i)];
            }
            CHECK(NearReal(static_cast<double>(blas::real(zp[i])),
                           static_cast<double>(blas::real(expected)), 1e-10));
          }
        }
      }
    }

    // Partial byte-range overlap: z starts 1 element after x0 in shared storage
    std::vector<sunscalartype> shared(static_cast<size_t>(N + 2));
    for (sunindextype i = 0; i < N + 2; ++i)
    {
      shared[static_cast<size_t>(i)] = sunscalartype(
        SUN_RCONST(1.0) + SUN_RCONST(0.25) * static_cast<sunrealtype>(i));
    }
    const auto orig = shared;
    TestBuffer x0 = TestBuffer::MakeBorrowed(ctx, N, 1, SUN_PRECISION_WORKING,
                                             shared.data());
    TestBuffer x1(ctx, nullptr, N, 1, SUN_PRECISION_WORKING);
    auto* x1p = static_cast<sunscalartype*>(x1.Data());
    for (sunindextype i = 0; i < N; ++i)
    {
      x1p[i] = sunscalartype(SUN_RCONST(-0.5) * static_cast<sunrealtype>(i % 7));
    }
    TestBuffer z = TestBuffer::MakeBorrowed(ctx, N, 1, SUN_PRECISION_WORKING,
                                            shared.data() + 1);
    TestBuffer* X[2]      = {&x0, &x1};
    const sunscalartype c[2] = {sunscalartype(SUN_RCONST(2.0)),
                                sunscalartype(SUN_RCONST(3.0))};
    CHECK(Eng::linear_combination(2, c, X, &z) == SUN_SUCCESS);
    for (sunindextype i = 0; i < N; ++i)
    {
      const sunscalartype expected =
        c[0] * orig[static_cast<size_t>(i)] + c[1] * x1p[i];
      CHECK(NearReal(static_cast<double>(blas::real(shared[static_cast<size_t>(i + 1)])),
                     static_cast<double>(blas::real(expected)), 1e-10));
    }
  }
}

} // namespace

int main()
{
  SUNContext ctx = nullptr;
  CHECK(SUNContext_Create(SUN_COMM_NULL, &ctx) == SUN_SUCCESS);
  CHECK(SUNContext_ClearErrHandlers(ctx) == SUN_SUCCESS);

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

  RunRegressionTests(ctx);
  RunSecurityRegressionTests(ctx);
  RunLinearCombinationAliasingTests(ctx);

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
