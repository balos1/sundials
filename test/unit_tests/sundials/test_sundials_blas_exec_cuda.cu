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
 * NVIDIA CUDA GPU verification test for sundials_blas1.hpp,
 * sundials_blas2.hpp, and sundials_blas_exec_cuda.cuh (exec::Cuda).
 *
 * Exercises every BLAS-1 and BLAS-2 primitive using SUNDIALS_LAMBDA
 * on real CUDA device memory with a non-default cudaStream_t across
 * uniform working, uniform non-working (including half/bfloat16),
 * and mixed real/complex precision combinations, checking every GPU
 * result against a host reference.
 * -----------------------------------------------------------------*/

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <limits>
#include <vector>

#include <sundials/sundials_context.h>
#include <sundials/sundials_nvector.h>

#include "sundials_blas2.hpp"
#include "sundials_blas_exec_cuda.cuh"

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

#define CUDA_CHECK(call)                                                      \
  do                                                                          \
  {                                                                           \
    cudaError_t _err = (call);                                                \
    if (_err != cudaSuccess)                                                  \
    {                                                                         \
      std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                   cudaGetErrorString(_err));                                 \
      ++g_failures;                                                           \
    }                                                                         \
  }                                                                           \
  while (0)

using TestFormats = sp::format_list<
  SUN_PRECISION_WORKING
#if !(defined(SUNDIALS_SINGLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_REAL))
  , SUN_PRECISION_SINGLE
#endif
#if !(defined(SUNDIALS_DOUBLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_REAL))
  , SUN_PRECISION_DOUBLE
#endif
#if !(defined(SUNDIALS_SINGLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_COMPLEX))
  , SUN_PRECISION_COMPLEX_SINGLE
#endif
#if !(defined(SUNDIALS_DOUBLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_COMPLEX))
  , SUN_PRECISION_COMPLEX_DOUBLE
#endif
  , SUN_PRECISION_HALF
  , SUN_PRECISION_BFLOAT16
  >;

size_t ElemBytes(SUNPrecision p)
{
  size_t b = 0;
  sp::dispatch_known<TestFormats>(
    p,
    [&](auto tag)
    {
      b = sp::format_traits<tag.value>::bytes;
      return SUN_SUCCESS;
    });
  return b;
}

bool NearReal(double a, double b, double tol)
{
  const double scale = std::max(1.0, std::max(std::abs(a), std::abs(b)));
  return std::abs(a - b) <= tol * scale;
}

bool NearComplex(std::complex<double> a, std::complex<double> b, double tol)
{
  return NearReal(a.real(), b.real(), tol) && NearReal(a.imag(), b.imag(), tol);
}

struct DummyOps
{
  int unused = 0;
};

struct DeviceBuffer
{
  DummyOps* ops       = nullptr;
  SUNContext sunctx   = nullptr;
  cudaStream_t stream = nullptr;
  sunindextype rows   = 0;
  sunindextype cols   = 1;
  SUNPrecision prec   = SUN_PRECISION_WORKING;
  void* d_ptr         = nullptr;
  size_t nbytes       = 0;

  DeviceBuffer(SUNContext ctx, cudaStream_t s, sunindextype r, sunindextype c,
               SUNPrecision p)
    : sunctx(ctx), stream(s), rows(r), cols(c), prec(p)
  {
    static DummyOps dummy_ops{};
    ops    = &dummy_ops;
    nbytes = static_cast<size_t>(r * c) * ElemBytes(p);
    if (nbytes > 0)
    {
      CUDA_CHECK(cudaMalloc(&d_ptr, nbytes));
      CUDA_CHECK(cudaMemsetAsync(d_ptr, 0, nbytes, stream));
    }
  }

  ~DeviceBuffer()
  {
    if (d_ptr) { cudaFree(d_ptr); }
  }

  DeviceBuffer(const DeviceBuffer&)            = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  sunindextype Length() const { return rows * cols; }

  void Upload(const std::vector<std::complex<double>>& vals)
  {
    std::vector<unsigned char> h_raw(nbytes, 0);
    sp::dispatch_known<TestFormats>(
      prec,
      [&](auto tag)
      {
        using Traits = sp::format_traits<tag.value>;
        using ST     = typename Traits::storage_type;
        auto* p      = reinterpret_cast<ST*>(h_raw.data());
        for (sunindextype i = 0; i < Length(); ++i)
        {
          if constexpr (Traits::domain == SUN_PRECISION_DOMAIN_COMPLEX)
          {
            Traits::store(p + i, vals[static_cast<size_t>(i)]);
          }
          else { Traits::store(p + i, vals[static_cast<size_t>(i)].real()); }
        }
        return SUN_SUCCESS;
      });
    if (nbytes > 0)
    {
      CUDA_CHECK(cudaMemcpyAsync(d_ptr, h_raw.data(), nbytes,
                                 cudaMemcpyHostToDevice, stream));
    }
  }

  std::vector<std::complex<double>> Download() const
  {
    std::vector<unsigned char> h_raw(nbytes, 0);
    if (nbytes > 0)
    {
      CUDA_CHECK(cudaMemcpyAsync(h_raw.data(), d_ptr, nbytes,
                                 cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::complex<double>> out(static_cast<size_t>(Length()));
    sp::dispatch_known<TestFormats>(
      prec,
      [&](auto tag)
      {
        using Traits  = sp::format_traits<tag.value>;
        using ST      = typename Traits::storage_type;
        const auto* p = reinterpret_cast<const ST*>(h_raw.data());
        for (sunindextype i = 0; i < Length(); ++i)
        {
          out[static_cast<size_t>(i)] =
            Traits::template load<std::complex<double>>(p + i);
        }
        return SUN_SUCCESS;
      });
    return out;
  }
};

struct CudaTestPolicy
{
  using Handle                                = DeviceBuffer*;
  using Formats                               = TestFormats;
  static constexpr bool MultiFormat           = true;
  static constexpr bool ValidateInSingleFormat = true;
  static_assert(ValidateInSingleFormat || !ValidateInSingleFormat);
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
  static void* Data(Handle h) { return h->d_ptr; }
  static SUNPrecision Precision(Handle h) { return h->prec; }
  static SUNPrecision QueryPrecision(Handle h) { return h->prec; }
  static SUNContext Context(Handle h) { return h ? h->sunctx : nullptr; }
  static bool g_use_thrust_reductions;

  static exec::CudaExecContext ExecContext(Handle h)
  {
    exec::CudaExecContext ctx{};
    ctx.stream                = h ? h->stream : nullptr;
    ctx.block_size            = 256;
    ctx.max_blocks            = 256;
    ctx.use_thrust_reductions = g_use_thrust_reductions;
    return ctx;
  }
};

bool CudaTestPolicy::g_use_thrust_reductions = false;

// Lightweight mock N_Vector exposing device pointer for BLAS-2 GPU tests.
struct MockDevVec
{
  DeviceBuffer* buf = nullptr;
};

sunindextype MockGetLength(N_Vector v)
{
  return static_cast<MockDevVec*>(v->content)->buf->Length();
}

SUNPrecision MockGetPrecision(N_Vector v)
{
  return static_cast<MockDevVec*>(v->content)->buf->prec;
}

void* MockGetDeviceArrayPointerRaw(N_Vector v)
{
  return static_cast<MockDevVec*>(v->content)->buf->d_ptr;
}

N_Vector MakeMockDeviceVector(DeviceBuffer* buf, SUNContext ctx)
{
  N_Vector v = N_VNewEmpty(ctx);
  v->content = new MockDevVec{buf};
  v->ops->nvgetlength                = MockGetLength;
  v->ops->nvgetprecision             = MockGetPrecision;
  v->ops->nvgetdevicearraypointerraw = MockGetDeviceArrayPointerRaw;
  return v;
}

void FreeMockDeviceVector(N_Vector v)
{
  delete static_cast<MockDevVec*>(v->content);
  v->content = nullptr;
  N_VFreeEmpty(v);
}

void CheckVec(const char* label, const char* op,
              const std::vector<std::complex<double>>& got,
              const std::vector<std::complex<double>>& want, double tol)
{
  if (got.size() != want.size())
  {
    std::fprintf(stderr, "FAIL [%s] %s: size mismatch %zu vs %zu\n", label, op,
                 got.size(), want.size());
    ++g_failures;
    return;
  }
  for (size_t i = 0; i < got.size(); ++i)
  {
    if (!NearComplex(got[i], want[i], tol))
    {
      std::fprintf(stderr, "FAIL [%s] %s[%zu]: got (%g,%g) want (%g,%g)\n",
                   label, op, i, got[i].real(), got[i].imag(), want[i].real(),
                   want[i].imag());
      ++g_failures;
      return;
    }
  }
}

void RunCombo(const char* label, SUNContext ctx, cudaStream_t stream,
              SUNPrecision px, SUNPrecision py, SUNPrecision pz, double tol,
              bool test_matvec)
{
  using B1 = blas1::Engine<CudaTestPolicy, exec::Cuda>;
  using B2 = blas2::Engine<CudaTestPolicy, exec::Cuda>;

  const sunindextype N = 1024;
  DeviceBuffer x(ctx, stream, N, 1, px);
  DeviceBuffer y(ctx, stream, N, 1, py);
  DeviceBuffer z(ctx, stream, N, 1, pz);

  const bool xc = blas::IsComplexPrecision(px);
  const bool yc = blas::IsComplexPrecision(py);
  const bool zc = blas::IsComplexPrecision(pz);

  std::vector<std::complex<double>> hx(N), hy(N), hz(N);
  for (sunindextype i = 0; i < N; ++i)
  {
    const double r1 = 0.25 * static_cast<double>(i % 13) - 1.5;
    const double i1 = xc ? 0.5 * static_cast<double>((i % 7) - 3) : 0.0;
    const double r2 = 0.5 * static_cast<double>((i % 9) + 1);
    const double i2 = yc ? -0.25 * static_cast<double>(i % 5) : 0.0;
    hx[i]           = {r1, i1};
    hy[i]           = {r2, i2};
    hz[i]           = {10.0 + static_cast<double>(i % 4), zc ? 1.0 : 0.0};
  }
  x.Upload(hx);
  y.Upload(hy);
  z.Upload(hz);
  // Read back quantized inputs so host reference matches exact stored values.
  hx = x.Download();
  hy = y.Download();

  // 1. transform: z = a * x + b * y
  const SUNComplexCoefficient a_coeff =
    zc ? SUNComplexCoeff(SUN_RCONST(1.5), SUN_RCONST(-0.5))
       : SUNComplexCoeff(SUN_RCONST(1.5), SUN_RCONST(0.0));
  const sunrealtype b_coeff = SUN_RCONST(-0.75);
  CHECK(B1::transform(&z, SUNDIALS_LAMBDA(auto a, auto xv, auto b, auto yv)
                          { return a * xv + b * yv; },
                      a_coeff, &x, b_coeff, &y) == SUN_SUCCESS);
  const auto got_tr = z.Download();
  std::vector<std::complex<double>> want_tr(N);
  const std::complex<double> ac(a_coeff.re, a_coeff.im);
  for (sunindextype i = 0; i < N; ++i)
  {
    want_tr[i] = ac * hx[i] + static_cast<double>(b_coeff) * hy[i];
  }
  CheckVec(label, "transform", got_tr, want_tr, tol);

  // 1b. transform_real: real output from potentially complex input (N_VAbs)
  DeviceBuffer z_abs(ctx, stream, N, 1, SUN_PRECISION_DOUBLE);
  CHECK(B1::transform_real(&z_abs,
                           SUNDIALS_LAMBDA(auto xv) { return blas1::abs(xv); },
                           &x) == SUN_SUCCESS);
  const auto got_abs = z_abs.Download();
  std::vector<std::complex<double>> want_abs(N);
  for (sunindextype i = 0; i < N; ++i) { want_abs[i] = {std::abs(hx[i]), 0.0}; }
  CheckVec(label, "transform_real(abs)", got_abs, want_abs, tol);

  // 2. transform_strided: add 2.0 to every 3rd element starting at 1
  CHECK(B1::transform_strided(&z, 1, (N - 1) / 3, 3,
                              SUNDIALS_LAMBDA(auto v)
                              {
                                using Part = decltype(blas1::real(v));
                                return v + static_cast<Part>(2.0);
                              }) == SUN_SUCCESS);
  const auto got_str = z.Download();
  auto want_str      = got_tr;
  for (sunindextype k = 0; k < (N - 1) / 3; ++k) { want_str[1 + k * 3] += 2.0; }
  CheckVec(label, "transform_strided", got_str, want_str, tol);

  // 3. transform_if: write x/y when |y| > 2.0, leave untouched otherwise
  DeviceBuffer z_if(ctx, stream, N, 1, pz);
  std::vector<std::complex<double>> init_if(N, {-9.0, 0.0});
  z_if.Upload(init_if);
  const sunbooleantype got_if_ok = B1::transform_if(
    &z_if,
    SUNDIALS_LAMBDA(auto xv, auto yv, auto& out)
    {
      using Part = decltype(blas1::real(xv));
      if (blas1::abs(yv) <= static_cast<Part>(2.0)) { return false; }
      out = xv / yv;
      return true;
    },
    &x, &y);
  const auto got_if     = z_if.Download();
  sunbooleantype want_ok = SUNTRUE;
  std::vector<std::complex<double>> want_if = init_if;
  for (sunindextype i = 0; i < N; ++i)
  {
    if (std::abs(hy[i]) > 2.0) { want_if[i] = hx[i] / hy[i]; }
    else { want_ok = SUNFALSE; }
  }
  CHECK(got_if_ok == want_ok);
  CheckVec(label, "transform_if", got_if, want_if, tol);

  // 4. transform_and_reduce: z_ar = x + y and check |x + y| > 0.1
  DeviceBuffer z_ar(ctx, stream, N, 1, pz);
  const sunbooleantype got_ar_ok = B1::transform_and_reduce(
    &z_ar, SUNTRUE, blas1::logical_and{},
    SUNDIALS_LAMBDA(auto xv, auto yv)
    {
      using Part = decltype(blas1::real(xv));
      const auto s = xv + yv;
      const sunbooleantype ok =
        blas1::abs(s) > static_cast<Part>(0.1) ? SUNTRUE : SUNFALSE;
      return blas1::make_pair(s, ok);
    },
    &x, &y);
  const auto got_ar      = z_ar.Download();
  sunbooleantype want_ar_ok = SUNTRUE;
  std::vector<std::complex<double>> want_ar(N);
  for (sunindextype i = 0; i < N; ++i)
  {
    want_ar[i] = hx[i] + hy[i];
    if (std::abs(want_ar[i]) <= 0.1) { want_ar_ok = SUNFALSE; }
  }
  CHECK(got_ar_ok == want_ar_ok);
  CheckVec(label, "transform_and_reduce", got_ar, want_ar, tol);

  // 5. transform_reduce (sum, finalized RMS norm, conditional min)
  const sunrealtype got_l1 = B1::transform_reduce(
    SUN_RCONST(0.0), blas1::sum_op{},
    SUNDIALS_LAMBDA(auto xv) { return blas1::abs(xv); }, &x);
  const sunrealtype got_rms = B1::transform_reduce_final(
    SUN_RCONST(0.0), blas1::sum_op{},
    SUNDIALS_LAMBDA(auto xv) { return blas1::norm(xv); },
    [](auto acc, sunindextype n)
    { return std::sqrt(acc / static_cast<decltype(acc)>(n)); },
    &x);
  const sunrealtype got_min = B1::transform_reduce_if(
    SUN_BIG_REAL, blas1::min_op{},
    SUNDIALS_LAMBDA(auto xv, auto yv, auto& out)
    {
      using Part = decltype(blas1::real(xv));
      if (blas1::abs(xv) <= static_cast<Part>(0.5)) { return false; }
      out = blas1::abs(yv) / blas1::abs(xv);
      return true;
    },
    &x, &y);

  double want_l1 = 0.0, want_sq = 0.0, want_min = SUN_BIG_REAL;
  for (sunindextype i = 0; i < N; ++i)
  {
    const double ax = std::abs(hx[i]);
    want_l1 += ax;
    want_sq += std::norm(hx[i]);
    if (ax > 0.5) { want_min = std::min(want_min, std::abs(hy[i]) / ax); }
  }
  CHECK(NearReal(got_l1, want_l1, tol));
  CHECK(NearReal(got_rms, std::sqrt(want_sq / static_cast<double>(N)), tol));
  CHECK(NearReal(got_min, want_min, tol));

  // 6. transform_reduce (complex pointer Hermitian dot product)
  suncomplextype got_dot(0, 0);
  CHECK(B1::transform_reduce(&got_dot,
                             SUNDIALS_LAMBDA(auto xv, auto yv)
                             { return blas1::conj(xv) * yv; },
                             &x, &y) == SUN_SUCCESS);
  std::complex<double> want_dot(0.0, 0.0);
  for (sunindextype i = 0; i < N; ++i) { want_dot += std::conj(hx[i]) * hy[i]; }
  CHECK(NearComplex(std::complex<double>(got_dot.real(), got_dot.imag()),
                    want_dot, tol));

  // 7. linear_combination
  DeviceBuffer lc_z(ctx, stream, N, 1, pz);
  DeviceBuffer* lc_x[2]     = {&x, &y};
  const sunrealtype lc_c[2] = {SUN_RCONST(0.5), SUN_RCONST(-1.25)};
  CHECK(B1::linear_combination(2, lc_c, lc_x, &lc_z) == SUN_SUCCESS);
  const auto got_lc = lc_z.Download();
  std::vector<std::complex<double>> want_lc(N);
  for (sunindextype i = 0; i < N; ++i)
  {
    want_lc[i] = 0.5 * hx[i] - 1.25 * hy[i];
  }
  CheckVec(label, "linear_combination", got_lc, want_lc, tol);

  // 8. convert (valid + complex->real rejection)
  DeviceBuffer conv_dst(ctx, stream, N, 1, pz);
  CHECK(B1::convert(&x, &conv_dst) == SUN_SUCCESS);
  CheckVec(label, "convert", conv_dst.Download(), hx, tol);
  DeviceBuffer c_src(ctx, stream, 4, 1, SUN_PRECISION_COMPLEX_DOUBLE);
  DeviceBuffer r_dst(ctx, stream, 4, 1, SUN_PRECISION_DOUBLE);
  CHECK(B1::convert(&c_src, &r_dst) == SUN_ERR_ARG_INCOMPATIBLE);

  // 9. BLAS-2 col_major_matvec & col_major_matvec_t (for ComputeFormats vecs)
  if (test_matvec)
  {
    const sunindextype M = 17;
    const sunindextype K = 11;
    DeviceBuffer A(ctx, stream, M, K, px);
    DeviceBuffer mx(ctx, stream, K, 1, py);
    DeviceBuffer my(ctx, stream, M, 1, pz);

    std::vector<std::complex<double>> hA(M * K), hmx(K);
    for (sunindextype j = 0; j < K; ++j)
    {
      hmx[j] = {0.5 * static_cast<double>(j + 1), yc ? -0.25 : 0.0};
      for (sunindextype i = 0; i < M; ++i)
      {
        hA[j * M + i] = {0.1 * static_cast<double>(i + 2 * j + 1),
                         xc ? 0.2 * static_cast<double>(i - j) : 0.0};
      }
    }
    A.Upload(hA);
    mx.Upload(hmx);
    hA  = A.Download();
    hmx = mx.Download();

    N_Vector vx = MakeMockDeviceVector(&mx, ctx);
    N_Vector vy = MakeMockDeviceVector(&my, ctx);
    CHECK(B2::col_major_matvec(&A, vx, vy,
                               SUNDIALS_LAMBDA(auto acc, auto aij, auto xj)
                               { return acc + aij * xj; }) == SUN_SUCCESS);
    const auto got_mv = my.Download();
    std::vector<std::complex<double>> want_mv(M, {0.0, 0.0});
    for (sunindextype j = 0; j < K; ++j)
    {
      for (sunindextype i = 0; i < M; ++i)
      {
        want_mv[i] += hA[j * M + i] * hmx[j];
      }
    }
    CheckVec(label, "col_major_matvec", got_mv, want_mv, tol);

    DeviceBuffer mtx(ctx, stream, M, 1, py);
    DeviceBuffer mty(ctx, stream, K, 1, pz);
    std::vector<std::complex<double>> hmtx(M);
    for (sunindextype i = 0; i < M; ++i)
    {
      hmtx[i] = {0.3 * static_cast<double>(i + 1), yc ? 0.1 * i : 0.0};
    }
    mtx.Upload(hmtx);
    hmtx = mtx.Download();

    N_Vector vtx = MakeMockDeviceVector(&mtx, ctx);
    N_Vector vty = MakeMockDeviceVector(&mty, ctx);
    CHECK(B2::col_major_matvec_t(&A, vtx, vty,
                                 SUNDIALS_LAMBDA(auto acc, auto aij, auto xi)
                                 { return acc + blas1::conj(aij) * xi; }) ==
          SUN_SUCCESS);
    const auto got_mvt = mty.Download();
    std::vector<std::complex<double>> want_mvt(K, {0.0, 0.0});
    for (sunindextype j = 0; j < K; ++j)
    {
      for (sunindextype i = 0; i < M; ++i)
      {
        want_mvt[j] += std::conj(hA[j * M + i]) * hmtx[i];
      }
    }
    CheckVec(label, "col_major_matvec_t", got_mvt, want_mvt, tol);

    FreeMockDeviceVector(vx);
    FreeMockDeviceVector(vy);
    FreeMockDeviceVector(vtx);
    FreeMockDeviceVector(vty);
  }

  CUDA_CHECK(cudaGetLastError());
}

void RunSecurityRegressionTests(SUNContext ctx, cudaStream_t stream)
{
  const exec::CudaExecContext ectx{stream, 256, 256};
  const sunindextype max_idx = std::numeric_limits<sunindextype>::max();

  // 1. H10: GridFor overflow & clamping
  CHECK(exec::cuda_detail::GridFor(0, 256) == 0);
  CHECK(exec::cuda_detail::GridFor(-5, 256) == 0);
  CHECK(exec::cuda_detail::GridFor(1, 256) == 1);
  CHECK(exec::cuda_detail::GridFor(256, 256) == 1);
  CHECK(exec::cuda_detail::GridFor(257, 256) == 2);
  CHECK(exec::cuda_detail::GridFor(max_idx, 256) ==
        exec::cuda_detail::kDefaultMaxBlocks);
  CHECK(exec::cuda_detail::GridFor(max_idx, 0) ==
        exec::cuda_detail::kDefaultMaxBlocks);

  // 2. H8 & M7: exec::Cuda::Convert negative len, byte overflow, and overlap
  DeviceBuffer dev_buf(ctx, stream, 8, 1, SUN_PRECISION_DOUBLE);
  auto* base = static_cast<double*>(dev_buf.d_ptr);

  CHECK(exec::Cuda::Convert<CudaTestPolicy>(ectx, -1, base,
                                            SUN_PRECISION_DOUBLE, base,
                                            SUN_PRECISION_DOUBLE) ==
        SUN_ERR_ARG_CORRUPT);

  const size_t max_double_elems =
    std::numeric_limits<size_t>::max() / sizeof(double);
  if (static_cast<std::uintmax_t>(max_idx) > max_double_elems)
  {
    const sunindextype overflow_len =
      static_cast<sunindextype>(max_double_elems) + 1;
    CHECK(exec::Cuda::Convert<CudaTestPolicy>(
            ectx, overflow_len, base, SUN_PRECISION_DOUBLE, base,
            SUN_PRECISION_DOUBLE) == SUN_ERR_ARG_OUTOFRANGE);
    CHECK(exec::Cuda::Convert<CudaTestPolicy>(
            ectx, overflow_len, base, SUN_PRECISION_SINGLE, base,
            SUN_PRECISION_DOUBLE) == SUN_ERR_ARG_OUTOFRANGE);
  }

  // Same-precision exact alias is a valid no-op; partial overlap is rejected
  CHECK(exec::Cuda::Convert<CudaTestPolicy>(ectx, 4, base,
                                            SUN_PRECISION_DOUBLE, base,
                                            SUN_PRECISION_DOUBLE) ==
        SUN_SUCCESS);
  CHECK(exec::Cuda::Convert<CudaTestPolicy>(ectx, 4, base,
                                            SUN_PRECISION_DOUBLE, base + 2,
                                            SUN_PRECISION_DOUBLE) ==
        SUN_ERR_ARG_INCOMPATIBLE);
  // Disjoint sub-ranges of the same device buffer succeed
  CHECK(exec::Cuda::Convert<CudaTestPolicy>(ectx, 4, base,
                                            SUN_PRECISION_DOUBLE, base + 4,
                                            SUN_PRECISION_DOUBLE) ==
        SUN_SUCCESS);
  // Mixed-precision partial overlap is rejected
  CHECK(exec::Cuda::Convert<CudaTestPolicy>(ectx, 4, base,
                                            SUN_PRECISION_SINGLE, base + 1,
                                            SUN_PRECISION_DOUBLE) ==
        SUN_ERR_ARG_INCOMPATIBLE);

  // 3. M5: ColMajorMatvec negative dimensions and M * N overflow
  auto mac = SUNDIALS_LAMBDA(auto acc, auto aij, auto xj)
  {
    return acc + aij * xj;
  };
  CHECK((exec::Cuda::ColMajorMatvec<CudaTestPolicy, false>(
           ectx, -1, 4, base, SUN_PRECISION_DOUBLE, base, SUN_PRECISION_DOUBLE,
           base, SUN_PRECISION_DOUBLE, mac)) == SUN_ERR_ARG_DIMSMISMATCH);
  CHECK((exec::Cuda::ColMajorMatvec<CudaTestPolicy, false>(
           ectx, max_idx / 2 + 2, 2, base, SUN_PRECISION_DOUBLE, base,
           SUN_PRECISION_DOUBLE, base, SUN_PRECISION_DOUBLE, mac)) ==
        SUN_ERR_ARG_OUTOFRANGE);

  CUDA_CHECK(cudaGetLastError());
}

} // namespace

int main()
{
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  CHECK(device_count > 0);
  if (device_count <= 0) { return 1; }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("Running test_sundials_blas_exec_cuda on GPU: %s (sm_%d%d)\n",
              prop.name, prop.major, prop.minor);

  SUNContext ctx = nullptr;
  CHECK(SUNContext_Create(SUN_COMM_NULL, &ctx) == SUN_SUCCESS);

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  struct Combo
  {
    const char* name;
    SUNPrecision px;
    SUNPrecision py;
    SUNPrecision pz;
    double tol;
    bool test_matvec;
  };

  const Combo combos[] = {
    {"uniform_working", SUN_PRECISION_WORKING, SUN_PRECISION_WORKING,
     SUN_PRECISION_WORKING, 1e-5, true},
    {"uniform_single", SUN_PRECISION_SINGLE, SUN_PRECISION_SINGLE,
     SUN_PRECISION_SINGLE, 1e-4, true},
    {"uniform_double", SUN_PRECISION_DOUBLE, SUN_PRECISION_DOUBLE,
     SUN_PRECISION_DOUBLE, 1e-11, true},
    {"uniform_complex_single", SUN_PRECISION_COMPLEX_SINGLE,
     SUN_PRECISION_COMPLEX_SINGLE, SUN_PRECISION_COMPLEX_SINGLE, 1e-4, true},
    {"uniform_complex_double", SUN_PRECISION_COMPLEX_DOUBLE,
     SUN_PRECISION_COMPLEX_DOUBLE, SUN_PRECISION_COMPLEX_DOUBLE, 1e-11, true},
    {"mixed_real_f32_f64_to_f32", SUN_PRECISION_SINGLE, SUN_PRECISION_DOUBLE,
     SUN_PRECISION_SINGLE, 1e-4, true},
    {"mixed_real_f32_f64_to_f64", SUN_PRECISION_SINGLE, SUN_PRECISION_DOUBLE,
     SUN_PRECISION_DOUBLE, 1e-5, true},
    {"mixed_real_complex_to_c32", SUN_PRECISION_SINGLE,
     SUN_PRECISION_COMPLEX_DOUBLE, SUN_PRECISION_COMPLEX_SINGLE, 1e-4, true},
    {"mixed_complex_real_to_c64", SUN_PRECISION_COMPLEX_SINGLE,
     SUN_PRECISION_DOUBLE, SUN_PRECISION_COMPLEX_DOUBLE, 1e-5, true},
    {"mixed_fp16_f32_to_f32", SUN_PRECISION_HALF, SUN_PRECISION_SINGLE,
     SUN_PRECISION_SINGLE, 1e-3, true},
    {"mixed_bf16_f64_to_f64", SUN_PRECISION_BFLOAT16, SUN_PRECISION_DOUBLE,
     SUN_PRECISION_DOUBLE, 1e-2, true},
  };

  const int ncombos = static_cast<int>(sizeof(combos) / sizeof(combos[0]));
  for (int i = 0; i < ncombos; ++i)
  {
    const auto& c = combos[i];
    RunCombo(c.name, ctx, stream, c.px, c.py, c.pz, c.tol, c.test_matvec);
  }

#ifdef SUNDIALS_ENABLE_THRUST_REDUCTIONS
  CudaTestPolicy::g_use_thrust_reductions = true;
  for (int i = 0; i < ncombos; ++i)
  {
    const auto& c = combos[i];
    RunCombo(c.name, ctx, stream, c.px, c.py, c.pz, c.tol, false);
  }
  CudaTestPolicy::g_use_thrust_reductions = false;
#endif

  RunSecurityRegressionTests(ctx, stream);

  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaStreamDestroy(stream));
  SUNContext_Free(&ctx);

  if (g_failures > 0)
  {
    std::fprintf(stderr, "test_sundials_blas_exec_cuda: %d failures\n",
                 g_failures);
    return 1;
  }
  std::printf(
    "test_sundials_blas_exec_cuda: PASSED (%d precision combinations on %s)\n",
    ncombos, prop.name);
  return 0;
}
