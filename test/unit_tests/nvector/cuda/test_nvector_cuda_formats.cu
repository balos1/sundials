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
 * Unit tests for multi-precision NVECTOR_CUDA storage, constructors,
 * conversions, BLAS-1/fused/vector-array kernels, always-complex ops,
 * custom streams, and format guard rejections.
 * -----------------------------------------------------------------*/

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <limits>
#include <vector>

#include <nvector/nvector_cuda.h>
#include <nvector/nvector_cuda_deprecated.h>
#include <sundials/sundials_config.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_nvector.h>
#include <sundials/sundials_precision.h>
#include <sunmemory/sunmemory_cuda.h>

static int g_failures = 0;

static void check(bool cond, const char* msg, int line)
{
  if (!cond)
  {
    std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
    ++g_failures;
  }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

static bool approx(double a, double b, double tol = 1e-5)
{
  return std::fabs(a - b) <= tol * (1.0 + std::fabs(b));
}

#if defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_COMPLEX_SINGLE) && \
  defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_COMPLEX_DOUBLE)
static bool approx_c(suncomplextype a, double re, double im, double tol = 1e-5)
{
  return approx(static_cast<double>(std::real(a)), re, tol) &&
         approx(static_cast<double>(std::imag(a)), im, tol);
}
#endif

static void silent_err_handler(int /*line*/, const char* /*func*/,
                               const char* /*file*/, const char* /*msg*/,
                               SUNErrCode /*err_code*/, void* /*err_user_data*/,
                               SUNContext /*sunctx*/)
{}

static void test_constructors_and_guards(SUNContext ctx)
{
  const sunindextype N = 16;

  // Working precision vector always works
  N_Vector vw = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_WORKING, ctx);
  CHECK(vw != nullptr);
  CHECK(N_VGetPrecision(vw) == SUN_PRECISION_WORKING);
  CHECK(N_VSupportsPrecision(vw, SUN_PRECISION_WORKING) == SUNTRUE);
  CHECK(N_VSupportsPrecision(vw, SUN_PRECISION_HALF) == SUNFALSE);
  CHECK(N_VSupportsPrecision(vw, SUN_PRECISION_COMPOSITE) == SUNFALSE);
  CHECK(N_VGetLength(vw) == N);
  CHECK(N_VGetArrayPointer(vw) != nullptr);
  CHECK(N_VGetDeviceArrayPointer(vw) != nullptr);

  // Managed working precision vector
  N_Vector vm = N_VNewManagedWithPrecision_Cuda(N, SUN_PRECISION_WORKING, ctx);
  CHECK(vm != nullptr);
  CHECK(N_VIsManagedMemory_Cuda(vm) == SUNTRUE);
  CHECK(N_VGetPrecision(vm) == SUN_PRECISION_WORKING);

  // Uncompiled precision (HALF) must be rejected
  N_Vector vhalf = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_HALF, ctx);
  CHECK(vhalf == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);

  // MemHelper constructor
  SUNMemoryHelper helper = SUNMemoryHelper_Cuda(ctx);
  CHECK(helper != nullptr);
  N_Vector vmh = N_VNewWithMemHelpAndPrecision_Cuda(N, SUN_PRECISION_WORKING,
                                                    SUNFALSE, helper, ctx);
  CHECK(vmh != nullptr);
  CHECK(N_VGetPrecision(vmh) == SUN_PRECISION_WORKING);
  N_VDestroy(vmh);
  SUNMemoryHelper_Destroy(helper);

#if defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_SINGLE) && \
  defined(SUNDIALS_DOUBLE_PRECISION)
  // Non-working SINGLE vector in a DOUBLE build
  CHECK(N_VSupportsPrecision(vw, SUN_PRECISION_SINGLE) == SUNTRUE);
  N_Vector vs = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_SINGLE, ctx);
  CHECK(vs != nullptr);
  CHECK(N_VGetPrecision(vs) == SUN_PRECISION_SINGLE);

  // Legacy working-precision getters/setters must reject SINGLE in DOUBLE build
  CHECK(N_VGetArrayPointer(vs) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VGetDeviceArrayPointer(vs) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);

  sunrealtype dummy[16] = {};
  CHECK(N_VCopyFromArray_Cuda(dummy, SUNMEMTYPE_HOST, vs) ==
        SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VReplaceArrayPointer_Cuda(dummy, nullptr, vs) ==
        SUN_ERR_ARG_INCOMPATIBLE);

  // Precision-checked getters succeed for SINGLE and fail for DOUBLE
  void* hs = nullptr;
  void* ds = nullptr;
  CHECK(N_VGetArrayPointerForPrecision(vs, SUN_PRECISION_SINGLE, &hs) ==
        SUN_SUCCESS);
  CHECK(hs != nullptr);
  CHECK(N_VGetDeviceArrayPointerForPrecision(vs, SUN_PRECISION_SINGLE, &ds) ==
        SUN_SUCCESS);
  CHECK(ds != nullptr);
  void* bad = nullptr;
  CHECK(N_VGetDeviceArrayPointerForPrecision(vs, SUN_PRECISION_DOUBLE, &bad) ==
        SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(bad == nullptr);
  (void)SUNContext_GetLastError(ctx);

  // CloneWithPrecision across formats
  N_Vector vc = N_VCloneWithPrecision(vw, SUN_PRECISION_SINGLE);
  CHECK(vc != nullptr);
  CHECK(N_VGetPrecision(vc) == SUN_PRECISION_SINGLE);
  CHECK(N_VGetLength(vc) == N);
  N_VDestroy(vc);

  // Borrowed host/device pointers with N_VMakeWithPrecision_Cuda
  std::vector<float> hbuf(static_cast<size_t>(N), 3.25f);
  float* dbuf = nullptr;
  CHECK(cudaMalloc(&dbuf, static_cast<size_t>(N) * sizeof(float)) ==
        cudaSuccess);
  N_Vector vmake =
    N_VMakeWithPrecision_Cuda(N, SUN_PRECISION_SINGLE, hbuf.data(), dbuf, ctx);
  CHECK(vmake != nullptr);
  CHECK(N_VGetPrecision(vmake) == SUN_PRECISION_SINGLE);
  N_VCopyToDevice_Cuda(vmake);
  N_VScale(SUN_RCONST(2.0), vmake, vmake);
  N_VCopyFromDevice_Cuda(vmake);
  CHECK(approx(hbuf[0], 6.5));
  CHECK(approx(hbuf[N - 1], 6.5));
  N_VDestroy(vmake);
  cudaFree(dbuf);

  // Borrowed managed pointer with N_VMakeManagedWithPrecision_Cuda
  float* uvm_buf = nullptr;
  CHECK(cudaMallocManaged(&uvm_buf, static_cast<size_t>(N) * sizeof(float)) ==
        cudaSuccess);
  for (sunindextype i = 0; i < N; ++i) { uvm_buf[i] = static_cast<float>(i); }
  N_Vector vm_make =
    N_VMakeManagedWithPrecision_Cuda(N, SUN_PRECISION_SINGLE, uvm_buf, ctx);
  CHECK(vm_make != nullptr);
  CHECK(N_VIsManagedMemory_Cuda(vm_make) == SUNTRUE);
  N_VAddConst(vm_make, SUN_RCONST(1.0), vm_make);
  cudaDeviceSynchronize();
  CHECK(approx(uvm_buf[0], 1.0));
  CHECK(approx(uvm_buf[N - 1], static_cast<double>(N)));
  N_VDestroy(vm_make);
  cudaFree(uvm_buf);

  N_VDestroy(vs);
#endif

  N_VDestroy(vm);
  N_VDestroy(vw);
}

#if defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_SINGLE) && \
  defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_DOUBLE)
static void test_mixed_real_ops(SUNContext ctx)
{
  // Use N > 256 to exercise multi-block grid-stride loops and reductions
  const sunindextype N = 1025;

  N_Vector xf = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_SINGLE, ctx);
  N_Vector yd = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_DOUBLE, ctx);
  N_Vector zd = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_DOUBLE, ctx);
  N_Vector zf = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_SINGLE, ctx);
  N_Vector wd = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_DOUBLE, ctx);
  N_Vector id = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_SINGLE, ctx);
  CHECK(xf && yd && zd && zf && wd && id);

  void* hxf_raw = nullptr;
  void* hyd_raw = nullptr;
  void* hwd_raw = nullptr;
  void* hid_raw = nullptr;
  CHECK(N_VGetArrayPointerForPrecision(xf, SUN_PRECISION_SINGLE, &hxf_raw) ==
        SUN_SUCCESS);
  CHECK(N_VGetArrayPointerForPrecision(yd, SUN_PRECISION_DOUBLE, &hyd_raw) ==
        SUN_SUCCESS);
  CHECK(N_VGetArrayPointerForPrecision(wd, SUN_PRECISION_DOUBLE, &hwd_raw) ==
        SUN_SUCCESS);
  CHECK(N_VGetArrayPointerForPrecision(id, SUN_PRECISION_SINGLE, &hid_raw) ==
        SUN_SUCCESS);
  auto* hxf = static_cast<float*>(hxf_raw);
  auto* hyd = static_cast<double*>(hyd_raw);
  auto* hwd = static_cast<double*>(hwd_raw);
  auto* hid = static_cast<float*>(hid_raw);

  double expected_dot = 0.0;
  double expected_l1  = 0.0;
  for (sunindextype i = 0; i < N; ++i)
  {
    hxf[i] = static_cast<float>((i % 7) - 3); // values in [-3, 3]
    hyd[i] = 0.5 * static_cast<double>((i % 5) + 1);
    hwd[i] = 2.0;
    hid[i] = (i % 2 == 0) ? 1.0f : 0.0f;
    expected_dot += static_cast<double>(hxf[i]) * hyd[i];
    expected_l1 += std::fabs(static_cast<double>(hxf[i]));
  }
  N_VCopyToDevice_Cuda(xf);
  N_VCopyToDevice_Cuda(yd);
  N_VCopyToDevice_Cuda(wd);
  N_VCopyToDevice_Cuda(id);

  // Mixed LinearSum: zd = 2.0 * xf + (-3.0) * yd
  N_VLinearSum(SUN_RCONST(2.0), xf, SUN_RCONST(-3.0), yd, zd);
  N_VCopyFromDevice_Cuda(zd);
  void* hzd_raw = nullptr;
  CHECK(N_VGetArrayPointerForPrecision(zd, SUN_PRECISION_DOUBLE, &hzd_raw) ==
        SUN_SUCCESS);
  auto* hzd = static_cast<double*>(hzd_raw);
  for (sunindextype i = 0; i < N; ++i)
  {
    CHECK(approx(hzd[i], 2.0 * hxf[i] - 3.0 * hyd[i], 1e-6));
  }

  // Convert DOUBLE -> SINGLE and SINGLE -> DOUBLE
  CHECK(N_VConvert(zd, zf) == SUN_SUCCESS);
  N_VCopyFromDevice_Cuda(zf);
  void* hzf_raw = nullptr;
  CHECK(N_VGetArrayPointerForPrecision(zf, SUN_PRECISION_SINGLE, &hzf_raw) ==
        SUN_SUCCESS);
  auto* hzf = static_cast<float*>(hzf_raw);
  CHECK(approx(hzf[0], hzd[0], 1e-5));
  CHECK(approx(hzf[N - 1], hzd[N - 1], 1e-5));

  // Mixed DotProdReal: dot(xf, yd)
  sunrealtype dot = SUN_RCONST(0.0);
  CHECK(N_VDotProdReal(xf, yd, &dot) == SUN_SUCCESS);
  CHECK(approx(static_cast<double>(dot), expected_dot, 1e-5));

  // Norms & reductions on SINGLE and mixed inputs
  CHECK(approx(static_cast<double>(N_VMaxNorm(xf)), 3.0, 1e-6));
  CHECK(approx(static_cast<double>(N_VMin(xf)), -3.0, 1e-6));
  CHECK(approx(static_cast<double>(N_VL1Norm(xf)), expected_l1, 1e-4));

  double sum_sq = 0.0;
  double sum_sq_mask = 0.0;
  for (sunindextype i = 0; i < N; ++i)
  {
    const double t = static_cast<double>(hxf[i]) * hwd[i];
    sum_sq += t * t;
    if (hid[i] > 0.0f) { sum_sq_mask += t * t; }
  }
  CHECK(approx(static_cast<double>(N_VWrmsNorm(xf, wd)),
               std::sqrt(sum_sq / static_cast<double>(N)), 1e-5));
  CHECK(approx(static_cast<double>(N_VWrmsNormMask(xf, wd, id)),
               std::sqrt(sum_sq_mask / static_cast<double>(N)), 1e-5));
  CHECK(approx(static_cast<double>(N_VWL2Norm(xf, wd)), std::sqrt(sum_sq),
               1e-5));

  // Prod, Div, Abs, Inv, Compare, InvTest, MinQuotient
  N_VProd(xf, yd, zd);
  N_VCopyFromDevice_Cuda(zd);
  CHECK(approx(hzd[10], static_cast<double>(hxf[10]) * hyd[10], 1e-6));

  N_VDiv(xf, yd, zd);
  N_VCopyFromDevice_Cuda(zd);
  CHECK(approx(hzd[10], static_cast<double>(hxf[10]) / hyd[10], 1e-6));

  N_VAbs(xf, zf);
  N_VCopyFromDevice_Cuda(zf);
  CHECK(approx(hzf[0], std::fabs(static_cast<double>(hxf[0])), 1e-6));

  CHECK(N_VInvTest(yd, zf) == SUNTRUE);
  N_VCopyFromDevice_Cuda(zf);
  CHECK(approx(hzf[0], 1.0 / hyd[0], 1e-5));

  CHECK(N_VInvTest(xf, zd) == SUNFALSE); // xf contains 0

  CHECK(approx(static_cast<double>(N_VMinQuotient(yd, wd)), 0.25, 1e-6));

  N_VCompare(SUN_RCONST(2.0), xf, zf);
  N_VCopyFromDevice_Cuda(zf);
  CHECK(approx(hzf[0], 1.0)); // |-3| >= 2
  CHECK(approx(hzf[3], 0.0)); // |0| < 2

  // Fused & vector-array ops
  CHECK(N_VEnableFusedOps_Cuda(zd, SUNTRUE) == SUN_SUCCESS);
  CHECK(N_VEnableFusedOps_Cuda(xf, SUNTRUE) == SUN_SUCCESS);
  sunscalartype coeffs[2] = {SUN_RCONST(1.5), SUN_RCONST(-2.5)};
  N_Vector vecs[2]        = {xf, yd};
  CHECK(N_VLinearCombination(2, coeffs, vecs, zd) == SUN_SUCCESS);
  N_VCopyFromDevice_Cuda(zd);
  CHECK(approx(hzd[7], 1.5 * hxf[7] - 2.5 * hyd[7], 1e-6));

  sunscalartype dots[2] = {};
  CHECK(N_VDotProdMulti(2, xf, vecs, dots) == SUN_SUCCESS);
  CHECK(approx(static_cast<double>(std::real(dots[1])), expected_dot, 1e-5));

  N_Vector Zarr[2] = {zd, zf};
  CHECK(N_VScaleAddMulti(2, coeffs, xf, vecs, Zarr) == SUN_SUCCESS);
  N_VCopyFromDevice_Cuda(zd);
  N_VCopyFromDevice_Cuda(zf);
  CHECK(approx(hzd[4], 1.5 * hxf[4] + hxf[4], 1e-5));
  CHECK(approx(hzf[4], -2.5 * hxf[4] + hyd[4], 1e-5));

  // Non-default CUDA stream via SUNCudaThreadDirectExecPolicy
  cudaStream_t custom_stream = nullptr;
  CHECK(cudaStreamCreate(&custom_stream) == cudaSuccess);
  SUNCudaThreadDirectExecPolicy stream_policy(128, custom_stream);
  CHECK(N_VSetKernelExecPolicy_Cuda(zd, &stream_policy, nullptr) ==
        SUN_SUCCESS);
  N_VLinearSum(SUN_RCONST(3.0), xf, SUN_RCONST(4.0), yd, zd);
  CHECK(cudaStreamSynchronize(custom_stream) == cudaSuccess);
  N_VCopyFromDevice_Cuda(zd);
  CHECK(approx(hzd[12], 3.0 * hxf[12] + 4.0 * hyd[12], 1e-6));
  // Reset policy before destroying stream
  CHECK(N_VSetKernelExecPolicy_Cuda(zd, nullptr, nullptr) == SUN_SUCCESS);
  CHECK(cudaStreamDestroy(custom_stream) == cudaSuccess);

  N_VDestroy(id);
  N_VDestroy(wd);
  N_VDestroy(zf);
  N_VDestroy(zd);
  N_VDestroy(yd);
  N_VDestroy(xf);
}
#endif

#if defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_COMPLEX_SINGLE) && \
  defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_COMPLEX_DOUBLE)
static void test_complex_ops(SUNContext ctx)
{
  const sunindextype N = 513;

  N_Vector xc = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_COMPLEX_SINGLE, ctx);
  N_Vector yc = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_COMPLEX_DOUBLE, ctx);
  N_Vector zc = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_COMPLEX_DOUBLE, ctx);
  N_Vector xr = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_WORKING, ctx);
  CHECK(xc && yc && zc && xr);

  void* hxc_raw = nullptr;
  void* hyc_raw = nullptr;
  CHECK(N_VGetArrayPointerForPrecision(xc, SUN_PRECISION_COMPLEX_SINGLE,
                                       &hxc_raw) == SUN_SUCCESS);
  CHECK(N_VGetArrayPointerForPrecision(yc, SUN_PRECISION_COMPLEX_DOUBLE,
                                       &hyc_raw) == SUN_SUCCESS);
  auto* hxc = static_cast<std::complex<float>*>(hxc_raw);
  auto* hyc = static_cast<std::complex<double>*>(hyc_raw);

  std::complex<double> expected_dot{0.0, 0.0};
  for (sunindextype i = 0; i < N; ++i)
  {
    const float re_x  = static_cast<float>((i % 5) + 1);
    const float im_x  = static_cast<float>((i % 3) - 1);
    const double re_y = 0.5 * static_cast<double>((i % 4) + 1);
    const double im_y = -0.25 * static_cast<double>((i % 3));
    hxc[i]            = std::complex<float>(re_x, im_x);
    hyc[i]            = std::complex<double>(re_y, im_y);
    // SUNDIALS complex dot product is Hermitian: sum(conj(x_i) * y_i)
    expected_dot += std::conj(std::complex<double>(re_x, im_x)) * hyc[i];
  }
  N_VCopyToDevice_Cuda(xc);
  N_VCopyToDevice_Cuda(yc);

  // N_VLinearSumComplex: zc = (2 - i)*xc + (0.5 + 3i)*yc
  const SUNComplexCoefficient a = SUNComplexCoeff(SUN_RCONST(2.0),
                                                  SUN_RCONST(-1.0));
  const SUNComplexCoefficient b = SUNComplexCoeff(SUN_RCONST(0.5),
                                                  SUN_RCONST(3.0));
  CHECK(N_VLinearSumComplex(a, xc, b, yc, zc) == SUN_SUCCESS);
  N_VCopyFromDevice_Cuda(zc);

  void* hzc_raw = nullptr;
  CHECK(N_VGetArrayPointerForPrecision(zc, SUN_PRECISION_COMPLEX_DOUBLE,
                                       &hzc_raw) == SUN_SUCCESS);
  auto* hzc = static_cast<std::complex<double>*>(hzc_raw);
  const std::complex<double> ac(2.0, -1.0);
  const std::complex<double> bc(0.5, 3.0);
  for (sunindextype i = 0; i < N; ++i)
  {
    const std::complex<double> ref =
      ac * std::complex<double>(hxc[i].real(), hxc[i].imag()) + bc * hyc[i];
    CHECK(approx(hzc[i].real(), ref.real(), 1e-5));
    CHECK(approx(hzc[i].imag(), ref.imag(), 1e-5));
  }

  // N_VDotProdComplex (Hermitian) across COMPLEX_SINGLE and COMPLEX_DOUBLE
  suncomplextype cdot{0.0, 0.0};
  CHECK(N_VDotProdComplex(xc, yc, &cdot) == SUN_SUCCESS);
  CHECK(approx_c(cdot, expected_dot.real(), expected_dot.imag(), 1e-4));

  // N_VScaleComplex & N_VAddConstComplex
  CHECK(N_VScaleComplex(SUNComplexCoeff(SUN_RCONST(0.0), SUN_RCONST(1.0)), xc,
                        zc) == SUN_SUCCESS);
  N_VCopyFromDevice_Cuda(zc);
  CHECK(approx(hzc[2].real(), -static_cast<double>(hxc[2].imag()), 1e-5));
  CHECK(approx(hzc[2].imag(), static_cast<double>(hxc[2].real()), 1e-5));

  // Real -> Complex conversion succeeds; Complex -> Real is rejected
  N_VConst(SUN_RCONST(4.25), xr);
  CHECK(N_VConvert(xr, zc) == SUN_SUCCESS);
  N_VCopyFromDevice_Cuda(zc);
  CHECK(approx(hzc[0].real(), 4.25, 1e-6));
  CHECK(approx(hzc[0].imag(), 0.0, 1e-6));

  CHECK(N_VConvert(xc, xr) == SUN_ERR_ARG_INCOMPATIBLE);
  N_VCopyFromDevice_Cuda(xr);
  CHECK(approx(static_cast<double>(N_VGetArrayPointer(xr)[0]), 4.25, 1e-6));

  // Nonzero imaginary scalar on real vector must be rejected without modifying xr
  CHECK(N_VScaleComplex(SUNComplexCoeff(SUN_RCONST(1.0), SUN_RCONST(2.0)), xr,
                        xr) == SUN_ERR_ARG_INCOMPATIBLE);
  N_VCopyFromDevice_Cuda(xr);
  CHECK(approx(static_cast<double>(N_VGetArrayPointer(xr)[0]), 4.25, 1e-6));

  // Fused always-complex ops
  suncomplextype ccoeffs[2] = {suncomplextype(1.0, 1.0),
                               suncomplextype(0.0, -2.0)};
  N_Vector cvecs[2]         = {xc, yc};
  CHECK(N_VLinearCombinationComplex(2, ccoeffs, cvecs, zc) == SUN_SUCCESS);
  N_VCopyFromDevice_Cuda(zc);
  const std::complex<double> ref0 =
    std::complex<double>(1.0, 1.0) *
      std::complex<double>(hxc[0].real(), hxc[0].imag()) +
    std::complex<double>(0.0, -2.0) * hyc[0];
  CHECK(approx(hzc[0].real(), ref0.real(), 1e-5));
  CHECK(approx(hzc[0].imag(), ref0.imag(), 1e-5));

  // N_VDotProdMultiComplex conjugates Y[j] rather than x: sum(conj(Y[j]) * x)
  suncomplextype cdots[2] = {};
  CHECK(N_VDotProdMultiComplex(2, xc, cvecs, cdots) == SUN_SUCCESS);
  CHECK(approx_c(cdots[1], expected_dot.real(), -expected_dot.imag(), 1e-4));

  N_VDestroy(xr);
  N_VDestroy(zc);
  N_VDestroy(yc);
  N_VDestroy(xc);
}
#endif

static SUNMemoryHelper_Ops_ g_sec_base_ops;
static int g_sec_owned_deallocs = 0;
static int g_sec_fail_alloc_on  = -1;
static int g_sec_alloc_calls    = 0;

static SUNErrCode sec_alloc(SUNMemoryHelper helper, SUNMemory* memptr,
                            size_t mem_size, SUNMemoryType mem_type,
                            void* queue)
{
  const int call_idx = g_sec_alloc_calls++;
  if (g_sec_fail_alloc_on >= 0 && call_idx == g_sec_fail_alloc_on)
  {
    *memptr = nullptr;
    return SUN_ERR_MEM_FAIL;
  }
  return g_sec_base_ops.alloc(helper, memptr, mem_size, mem_type, queue);
}

static SUNErrCode sec_dealloc(SUNMemoryHelper helper, SUNMemory mem,
                              void* queue)
{
  if (mem && mem->own) { ++g_sec_owned_deallocs; }
  return g_sec_base_ops.dealloc(helper, mem, queue);
}

static void test_security_raw_setters_and_guards(SUNContext ctx)
{
  const sunindextype N = 8;

  // H6: Safe raw pointer replacement on owned unmanaged & managed CUDA vectors
  SUNMemoryHelper helper = SUNMemoryHelper_Cuda(ctx);
  CHECK(helper != nullptr);
  g_sec_base_ops        = *helper->ops;
  helper->ops->dealloc  = sec_dealloc;
  g_sec_owned_deallocs  = 0;

  N_Vector vu =
    N_VNewWithMemHelpAndPrecision_Cuda(N, SUN_PRECISION_WORKING, SUNFALSE,
                                       helper, ctx);
  CHECK(vu != nullptr);

  // Self-alias retains ownership without freeing
  void* orig_h = N_VGetArrayPointerRaw(vu);
  void* orig_d = N_VGetDeviceArrayPointerRaw(vu);
  CHECK(orig_h != nullptr && orig_d != nullptr);
  CHECK(N_VSetArrayPointerRaw(orig_h, vu) == SUN_SUCCESS);
  CHECK(N_VSetDeviceArrayPointerRaw(orig_d, vu) == SUN_SUCCESS);
  CHECK(g_sec_owned_deallocs == 0);

  // Replacing host pointer frees owned host buffer and wraps borrowed buffer
  std::vector<sunrealtype> borrowed_h(static_cast<size_t>(N), SUN_RCONST(1.0));
  CHECK(N_VSetArrayPointerRaw(borrowed_h.data(), vu) == SUN_SUCCESS);
  CHECK(g_sec_owned_deallocs == 1);
  CHECK(N_VGetArrayPointerRaw(vu) == borrowed_h.data());
  CHECK(N_VGetDeviceArrayPointerRaw(vu) == orig_d);

  // Replacing device pointer frees owned device buffer and wraps borrowed buffer
  sunrealtype* borrowed_d = nullptr;
  CHECK(cudaMalloc(&borrowed_d, static_cast<size_t>(N) * sizeof(sunrealtype)) ==
        cudaSuccess);
  CHECK(N_VSetDeviceArrayPointerRaw(borrowed_d, vu) == SUN_SUCCESS);
  CHECK(g_sec_owned_deallocs == 2);
  CHECK(N_VGetDeviceArrayPointerRaw(vu) == borrowed_d);

  // Detaching with NULL does not free borrowed buffers
  CHECK(N_VSetArrayPointerRaw(nullptr, vu) == SUN_SUCCESS);
  CHECK(N_VSetDeviceArrayPointerRaw(nullptr, vu) == SUN_SUCCESS);
  CHECK(N_VGetArrayPointerRaw(vu) == nullptr);
  CHECK(N_VGetDeviceArrayPointerRaw(vu) == nullptr);
  CHECK(g_sec_owned_deallocs == 2);

  N_VDestroy(vu);
  CHECK(g_sec_owned_deallocs == 2);
  cudaFree(borrowed_d);

  // Managed vector raw replacement + partially detached peer handling
  g_sec_owned_deallocs = 0;
  N_Vector vm =
    N_VNewWithMemHelpAndPrecision_Cuda(N, SUN_PRECISION_WORKING, SUNTRUE,
                                       helper, ctx);
  CHECK(vm != nullptr);
  sunrealtype* borrowed_uvm = nullptr;
  CHECK(cudaMallocManaged(&borrowed_uvm,
                          static_cast<size_t>(N) * sizeof(sunrealtype)) ==
        cudaSuccess);
  CHECK(N_VSetArrayPointerRaw(borrowed_uvm, vm) == SUN_SUCCESS);
  CHECK(g_sec_owned_deallocs == 1);
  CHECK(N_VGetArrayPointerRaw(vm) == borrowed_uvm);
  CHECK(N_VGetDeviceArrayPointerRaw(vm) == borrowed_uvm);

  // Simulate partially detached managed slot (host_data == NULL, device_data != NULL)
  N_VectorContent_Cuda vmc = (N_VectorContent_Cuda)vm->content;
  SUNMemoryHelper_Dealloc(helper, vmc->host_data, nullptr);
  vmc->host_data = nullptr;
  CHECK(N_VSetArrayPointerRaw(borrowed_uvm, vm) == SUN_SUCCESS);
  CHECK(N_VGetArrayPointerRaw(vm) == borrowed_uvm);
  CHECK(N_VSetDeviceArrayPointerRaw(nullptr, vm) == SUN_SUCCESS);
  CHECK(N_VGetArrayPointerRaw(vm) == nullptr);
  CHECK(N_VGetDeviceArrayPointerRaw(vm) == nullptr);
  N_VDestroy(vm);
  CHECK(g_sec_owned_deallocs == 1);
  cudaFree(borrowed_uvm);

  // Empty vector (mem_helper == NULL) must fail cleanly instead of NULL-deref
  N_Vector vempty = N_VNewEmpty_Cuda(ctx);
  CHECK(vempty != nullptr);
  CHECK(N_VSetArrayPointerRaw(borrowed_h.data(), vempty) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VSetDeviceArrayPointerRaw(borrowed_h.data(), vempty) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VSetArrayPointerRaw(borrowed_h.data(), nullptr) ==
        SUN_ERR_ARG_CORRUPT);
  N_VDestroy(vempty);

  *helper->ops = g_sec_base_ops;
  SUNMemoryHelper_Destroy(helper);
  (void)SUNContext_GetLastError(ctx);

  // H7: Working-precision guards on deprecated inline getters & internal ops
#if defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_SINGLE) && \
  defined(SUNDIALS_DOUBLE_PRECISION)
  N_Vector vs = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_SINGLE, ctx);
  CHECK(vs != nullptr);
  void* vs_h = N_VGetArrayPointerRaw(vs);
  void* vs_d = N_VGetDeviceArrayPointerRaw(vs);
  CHECK(vs_h != nullptr && vs_d != nullptr);

  // Direct internal ops must reject non-working precision
  CHECK(vs->ops->nvgetarraypointer(vs) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(vs->ops->nvgetdevicearraypointer(vs) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);

  sunrealtype dummy[8] = {};
  vs->ops->nvsetarraypointer(dummy, vs);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VGetArrayPointerRaw(vs) == vs_h);
  vs->ops->nvsetdevicearraypointer(dummy, vs);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VGetDeviceArrayPointerRaw(vs) == vs_d);

  // Deprecated inline getters must delegate and enforce working precision
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  CHECK(N_VGetHostArrayPointer_Cuda(vs) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VGetDeviceArrayPointer_Cuda(vs) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

  N_VDestroy(vs);
#endif
}

static void test_security_overflow_and_partial_init(SUNContext ctx)
{
  const sunindextype huge = std::numeric_limits<sunindextype>::max();
  sunrealtype dummy_h[1]  = {SUN_RCONST(0.0)};
  sunrealtype* dummy_d    = nullptr;
  CHECK(cudaMalloc(&dummy_d, sizeof(sunrealtype)) == cudaSuccess);

  // H8: Negative and overflowing lengths rejected across all constructors
  CHECK(N_VNew_Cuda(-1, ctx) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(N_VNewManaged_Cuda(-1, ctx) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(N_VNew_Cuda(huge, ctx) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(N_VNewWithPrecision_Cuda(huge, SUN_PRECISION_WORKING, ctx) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(N_VMake_Cuda(-1, dummy_h, dummy_d, ctx) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(N_VMake_Cuda(huge, dummy_h, dummy_d, ctx) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(N_VMakeManaged_Cuda(-1, dummy_h, ctx) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(N_VMakeManaged_Cuda(huge, dummy_h, ctx) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(N_VMakeWithPrecision_Cuda(huge, SUN_PRECISION_WORKING, dummy_h, dummy_d,
                                  ctx) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  CHECK(N_VMakeManagedWithPrecision_Cuda(huge, SUN_PRECISION_WORKING, dummy_h,
                                         ctx) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_OUTOFRANGE);
  cudaFree(dummy_d);

  // H8: nvBufSize / nvBufPack / nvBufUnpack validation & overflow checks
  N_Vector v = N_VNew_Cuda(4, ctx);
  CHECK(v != nullptr);
  sunindextype sz = -1;
  CHECK(N_VBufSize(v, nullptr) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VBufSize(v, &sz) == SUN_SUCCESS &&
        sz == static_cast<sunindextype>(4 * sizeof(sunrealtype)));

  // Simulate tampered length overflowing sunindextype byte count
  N_VectorContent_Cuda vc = (N_VectorContent_Cuda)v->content;
  vc->length              = huge;
  CHECK(N_VBufSize(v, &sz) == SUN_ERR_ARG_OUTOFRANGE);
  vc->length = 4;

  // Detached storage rejected by BufPack/BufUnpack without NULL deref
  sunrealtype pack_buf[4] = {};
  CHECK(N_VReplaceArrayPointer_Cuda(nullptr, nullptr, v) == SUN_SUCCESS);
  CHECK(N_VBufPack(v, pack_buf) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VBufUnpack(v, pack_buf) == SUN_ERR_ARG_CORRUPT);
  N_VDestroy(v);

  // Zero-length vector BufPack/BufUnpack is a clean noop
  N_Vector v0 = N_VNew_Cuda(0, ctx);
  CHECK(v0 != nullptr);
  CHECK(N_VBufSize(v0, &sz) == SUN_SUCCESS && sz == 0);
  CHECK(N_VBufPack(v0, nullptr) == SUN_SUCCESS);
  CHECK(N_VBufUnpack(v0, nullptr) == SUN_SUCCESS);
  N_VDestroy(v0);

  // H11: Partial init, empty vector clone rejection, and AllocateData failures
  N_Vector vempty = N_VNewEmpty_Cuda(ctx);
  CHECK(vempty != nullptr);
  CHECK(N_VClone(vempty) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_CORRUPT);
#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
  CHECK(N_VCloneWithPrecision(vempty, SUN_PRECISION_WORKING) == nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_CORRUPT);
#endif
  CHECK(N_VBufPack(vempty, pack_buf) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VBufUnpack(vempty, pack_buf) == SUN_ERR_ARG_CORRUPT);
  N_VDestroy(vempty);

  // Host Alloc failure must fail immediately (must not proceed to device Alloc)
  SUNMemoryHelper helper = SUNMemoryHelper_Cuda(ctx);
  CHECK(helper != nullptr);
  g_sec_base_ops     = *helper->ops;
  helper->ops->alloc = sec_alloc;
  g_sec_alloc_calls  = 0;
  g_sec_fail_alloc_on = 0;
  CHECK(N_VNewWithMemHelp_Cuda(8, SUNFALSE, helper, ctx) == nullptr);
  CHECK(g_sec_alloc_calls == 1);

  // UVM Alloc failure must return cleanly without Alias on NULL
  g_sec_alloc_calls   = 0;
  g_sec_fail_alloc_on = 0;
  CHECK(N_VNewWithMemHelp_Cuda(8, SUNTRUE, helper, ctx) == nullptr);
  CHECK(g_sec_alloc_calls == 1);

  // Device Alloc failure (second alloc) cleans up host allocation without leak
  g_sec_alloc_calls   = 0;
  g_sec_fail_alloc_on = 1;
  CHECK(N_VNewWithMemHelp_Cuda(8, SUNFALSE, helper, ctx) == nullptr);
  CHECK(g_sec_alloc_calls == 2);

  g_sec_fail_alloc_on = -1;
  *helper->ops        = g_sec_base_ops;
  SUNMemoryHelper_Destroy(helper);
  (void)SUNContext_GetLastError(ctx);
}

static void test_security_transfer_print_and_fused_defaults(SUNContext ctx)
{
  // M14: CopyToDevice / CopyFromDevice / PrintFile NULL & detached guards
  N_VCopyToDevice_Cuda(nullptr);
  N_VCopyFromDevice_Cuda(nullptr);

  N_Vector v0 = N_VNew_Cuda(0, ctx);
  CHECK(v0 != nullptr);
  (void)SUNContext_GetLastError(ctx);
  N_VCopyToDevice_Cuda(v0);
  CHECK(SUNContext_GetLastError(ctx) == SUN_SUCCESS);
  N_VCopyFromDevice_Cuda(v0);
  CHECK(SUNContext_GetLastError(ctx) == SUN_SUCCESS);

  FILE* tmp = std::tmpfile();
  CHECK(tmp != nullptr);
  N_VPrintFile(v0, tmp);
  CHECK(SUNContext_GetLastError(ctx) == SUN_SUCCESS);
  N_VDestroy(v0);

  N_Vector v = N_VNew_Cuda(4, ctx);
  CHECK(v != nullptr);
  N_VPrintFile(v, nullptr);
  v->ops->nvprintfile(v, nullptr);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_CORRUPT);

  CHECK(N_VReplaceArrayPointer_Cuda(nullptr, nullptr, v) == SUN_SUCCESS);
  N_VCopyToDevice_Cuda(v);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_CORRUPT);
  N_VCopyFromDevice_Cuda(v);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_CORRUPT);
  N_VPrintFile(v, tmp);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_CORRUPT);
  std::fclose(tmp);
  N_VDestroy(v);

  // M9: Multi-format CUDA vectors wire guarded fused/vector-array ops by default
#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
  N_Vector vf = N_VNewWithPrecision_Cuda(8, SUN_PRECISION_WORKING, ctx);
  CHECK(vf != nullptr);
  CHECK(vf->ops->nvlinearcombination != nullptr);
  CHECK(vf->ops->nvscaleaddmulti != nullptr);
  CHECK(vf->ops->nvdotprodmulti != nullptr);
  CHECK(vf->ops->nvlinearsumvectorarray != nullptr);
  CHECK(vf->ops->nvscalevectorarray != nullptr);
  CHECK(vf->ops->nvconstvectorarray != nullptr);
  CHECK(vf->ops->nvwrmsnormvectorarray != nullptr);
  CHECK(vf->ops->nvwrmsnormmaskvectorarray != nullptr);
  CHECK(vf->ops->nvscaleaddmultivectorarray != nullptr);
  CHECK(vf->ops->nvlinearcombinationvectorarray != nullptr);

  auto disabled_lc = vf->ops->nvlinearcombination;
  CHECK(N_VEnableFusedOps_Cuda(vf, SUNTRUE) == SUN_SUCCESS);
  CHECK(vf->ops->nvlinearcombination != nullptr);
  CHECK(vf->ops->nvlinearcombination != disabled_lc);
  CHECK(N_VEnableFusedOps_Cuda(vf, SUNFALSE) == SUN_SUCCESS);
  CHECK(vf->ops->nvlinearcombination == disabled_lc);

#if defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_SINGLE) && \
  defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_COMPLEX_SINGLE)
  // Incompatible complex->real write in ScaleAddMulti must fail even with
  // fused ops disabled (never fall through to generic void fallback loops).
  N_Vector xr = N_VNewWithPrecision_Cuda(8, SUN_PRECISION_SINGLE, ctx);
  N_Vector xc = N_VNewWithPrecision_Cuda(8, SUN_PRECISION_COMPLEX_SINGLE, ctx);
  N_Vector zr = N_VNewWithPrecision_Cuda(8, SUN_PRECISION_SINGLE, ctx);
  CHECK(xr && xc && zr);
  N_VConst(SUN_RCONST(2.0), xr);
  N_VConst(SUN_RCONST(5.0), zr);
  N_VConstComplex(SUNComplexCoeff(SUN_RCONST(1.0), SUN_RCONST(3.0)), xc);

  sunscalartype coeff[2] = {SUN_RCONST(1.0), SUN_RCONST(1.0)};
  N_Vector Yarr[2]       = {xr, xc};
  N_Vector Zarr[2]       = {zr, zr};
  CHECK(N_VScaleAddMulti(2, coeff, xr, Yarr, Zarr) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VEnableFusedOps_Cuda(xr, SUNFALSE) == SUN_SUCCESS);
  CHECK(N_VScaleAddMulti(2, coeff, xr, Yarr, Zarr) == SUN_ERR_ARG_INCOMPATIBLE);
  (void)SUNContext_GetLastError(ctx);

  N_VDestroy(zr);
  N_VDestroy(xc);
  N_VDestroy(xr);
#endif

  N_VDestroy(vf);
#endif
}

#ifdef SUNDIALS_ENABLE_THRUST_REDUCTIONS
static void test_thrust_reductions(SUNContext ctx)
{
  const sunindextype N = 1025;
  cudaStream_t stream  = nullptr;
  CHECK(cudaStreamCreate(&stream) == cudaSuccess);

  SUNCudaThreadDirectExecPolicy stream_policy(128, stream);
  SUNCudaThrustExecPolicy thrust_policy(stream);
  CHECK(!stream_policy.usesThrust());
  CHECK(thrust_policy.usesThrust());

  N_Vector x = N_VNew_Cuda(N, ctx);
  N_Vector y = N_VNew_Cuda(N, ctx);
  N_Vector w = N_VNew_Cuda(N, ctx);
  N_Vector c = N_VNew_Cuda(N, ctx);
  N_Vector m = N_VNew_Cuda(N, ctx);
  CHECK(x && y && w && c && m);

  CHECK(N_VSetKernelExecPolicy_Cuda(x, &stream_policy, &thrust_policy) ==
        SUN_SUCCESS);
  CHECK(N_VSetKernelExecPolicy_Cuda(y, &stream_policy, &thrust_policy) ==
        SUN_SUCCESS);
  CHECK(N_VSetKernelExecPolicy_Cuda(w, &stream_policy, &thrust_policy) ==
        SUN_SUCCESS);
  CHECK(N_VSetKernelExecPolicy_Cuda(c, &stream_policy, &thrust_policy) ==
        SUN_SUCCESS);
  CHECK(N_VSetKernelExecPolicy_Cuda(m, &stream_policy, &thrust_policy) ==
        SUN_SUCCESS);

  sunrealtype* hx = N_VGetArrayPointer(x);
  sunrealtype* hy = N_VGetArrayPointer(y);
  sunrealtype* hw = N_VGetArrayPointer(w);
  sunrealtype* hc = N_VGetArrayPointer(c);

  double expected_dot = 0.0;
  double expected_l1  = 0.0;
  double sum_sq       = 0.0;
  for (sunindextype i = 0; i < N; ++i)
  {
    hx[i] = static_cast<sunrealtype>((i % 7) - 3);
    hy[i] = static_cast<sunrealtype>(0.5 * static_cast<double>((i % 5) + 1));
    hw[i] = SUN_RCONST(2.0);
    hc[i] = SUN_RCONST(1.0); // require >= 0
    expected_dot += static_cast<double>(hx[i]) * static_cast<double>(hy[i]);
    expected_l1 += std::fabs(static_cast<double>(hx[i]));
    const double t = static_cast<double>(hx[i]) * static_cast<double>(hw[i]);
    sum_sq += t * t;
  }
  N_VCopyToDevice_Cuda(x);
  N_VCopyToDevice_Cuda(y);
  N_VCopyToDevice_Cuda(w);
  N_VCopyToDevice_Cuda(c);

  sunrealtype dot = SUN_RCONST(0.0);
  CHECK(N_VDotProdReal(x, y, &dot) == SUN_SUCCESS);
  CHECK(approx(static_cast<double>(dot), expected_dot, 1e-4));
  CHECK(approx(static_cast<double>(N_VMaxNorm(x)), 3.0, 1e-5));
  CHECK(approx(static_cast<double>(N_VMin(x)), -3.0, 1e-5));
  CHECK(approx(static_cast<double>(N_VL1Norm(x)), expected_l1, 1e-4));
  CHECK(approx(static_cast<double>(N_VWrmsNorm(x, w)),
               std::sqrt(sum_sq / static_cast<double>(N)), 1e-4));
  CHECK(approx(static_cast<double>(N_VMinQuotient(y, w)), 0.25, 1e-5));

  // ConstrMask: y > 0 passes >= 0, x has negatives so fails
  CHECK(N_VConstrMask(c, y, m) == SUNTRUE);
  CHECK(N_VConstrMask(c, x, m) == SUNFALSE);

#if defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_SINGLE) && \
  defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_DOUBLE)
  N_Vector xf = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_SINGLE, ctx);
  N_Vector yd = N_VNewWithPrecision_Cuda(N, SUN_PRECISION_DOUBLE, ctx);
  CHECK(xf && yd);
  CHECK(N_VSetKernelExecPolicy_Cuda(xf, &stream_policy, &thrust_policy) ==
        SUN_SUCCESS);
  CHECK(N_VSetKernelExecPolicy_Cuda(yd, &stream_policy, &thrust_policy) ==
        SUN_SUCCESS);
  void* hxf_raw = nullptr;
  void* hyd_raw = nullptr;
  CHECK(N_VGetArrayPointerForPrecision(xf, SUN_PRECISION_SINGLE, &hxf_raw) ==
        SUN_SUCCESS);
  CHECK(N_VGetArrayPointerForPrecision(yd, SUN_PRECISION_DOUBLE, &hyd_raw) ==
        SUN_SUCCESS);
  auto* hxf = static_cast<float*>(hxf_raw);
  auto* hyd = static_cast<double*>(hyd_raw);
  for (sunindextype i = 0; i < N; ++i)
  {
    hxf[i] = static_cast<float>(hx[i]);
    hyd[i] = static_cast<double>(hy[i]);
  }
  N_VCopyToDevice_Cuda(xf);
  N_VCopyToDevice_Cuda(yd);
  sunrealtype mdot = SUN_RCONST(0.0);
  CHECK(N_VDotProdReal(xf, yd, &mdot) == SUN_SUCCESS);
  CHECK(approx(static_cast<double>(mdot), expected_dot, 1e-4));
  CHECK(approx(static_cast<double>(N_VMin(xf)), -3.0, 1e-5));
  CHECK(N_VSetKernelExecPolicy_Cuda(xf, nullptr, nullptr) == SUN_SUCCESS);
  CHECK(N_VSetKernelExecPolicy_Cuda(yd, nullptr, nullptr) == SUN_SUCCESS);
  N_VDestroy(yd);
  N_VDestroy(xf);
#endif

  CHECK(N_VSetKernelExecPolicy_Cuda(x, nullptr, nullptr) == SUN_SUCCESS);
  CHECK(N_VSetKernelExecPolicy_Cuda(y, nullptr, nullptr) == SUN_SUCCESS);
  CHECK(N_VSetKernelExecPolicy_Cuda(w, nullptr, nullptr) == SUN_SUCCESS);
  CHECK(N_VSetKernelExecPolicy_Cuda(c, nullptr, nullptr) == SUN_SUCCESS);
  CHECK(N_VSetKernelExecPolicy_Cuda(m, nullptr, nullptr) == SUN_SUCCESS);
  N_VDestroy(m);
  N_VDestroy(c);
  N_VDestroy(w);
  N_VDestroy(y);
  N_VDestroy(x);
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}
#endif

static void test_scratch_reuse_and_error_reporting(SUNContext ctx)
{
  const sunindextype N   = 1025;
  SUNMemoryHelper helper = SUNMemoryHelper_Cuda(ctx);
  CHECK(helper != nullptr);
  g_sec_base_ops      = *helper->ops;
  helper->ops->alloc  = sec_alloc;
  g_sec_fail_alloc_on = -1;
  g_sec_alloc_calls   = 0;

  N_Vector x = N_VNewWithMemHelp_Cuda(N, SUNFALSE, helper, ctx);
  N_Vector y = N_VNewWithMemHelp_Cuda(N, SUNFALSE, helper, ctx);
  N_Vector w = N_VNewWithMemHelp_Cuda(N, SUNFALSE, helper, ctx);
  N_Vector c = N_VNewWithMemHelp_Cuda(N, SUNFALSE, helper, ctx);
  N_Vector m = N_VNewWithMemHelp_Cuda(N, SUNFALSE, helper, ctx);
  N_Vector z = N_VNewWithMemHelp_Cuda(N, SUNFALSE, helper, ctx);
  CHECK(x && y && w && c && m && z);
  CHECK(N_VEnableFusedOps_Cuda(x, SUNTRUE) == SUN_SUCCESS);
  CHECK(N_VEnableFusedOps_Cuda(z, SUNTRUE) == SUN_SUCCESS);

  sunrealtype* hx = N_VGetArrayPointer(x);
  sunrealtype* hy = N_VGetArrayPointer(y);
  sunrealtype* hw = N_VGetArrayPointer(w);
  sunrealtype* hc = N_VGetArrayPointer(c);
  for (sunindextype i = 0; i < N; ++i)
  {
    hx[i] = static_cast<sunrealtype>((i % 5) + 1);
    hy[i] = static_cast<sunrealtype>((i % 3) + 1);
    hw[i] = SUN_RCONST(2.0);
    hc[i] = SUN_RCONST(1.0);
  }
  N_VCopyToDevice_Cuda(x);
  N_VCopyToDevice_Cuda(y);
  N_VCopyToDevice_Cuda(w);
  N_VCopyToDevice_Cuda(c);

  // Warm up persistent scratch buffers on x, y, m, z
  sunrealtype dot = SUN_RCONST(0.0);
  CHECK(N_VDotProdReal(x, y, &dot) == SUN_SUCCESS);
  (void)N_VMaxNorm(x);
  (void)N_VWrmsNorm(x, w);
  (void)N_VMin(x);
  (void)N_VMinQuotient(x, y);
  CHECK(N_VInvTest(x, z) == SUNTRUE);
  CHECK(N_VConstrMask(c, x, m) == SUNTRUE);

  // Steady-state reductions and small LinearCombination must perform 0 allocs
  g_sec_alloc_calls = 0;
  for (int rep = 0; rep < 3; ++rep)
  {
    CHECK(N_VDotProdReal(x, y, &dot) == SUN_SUCCESS);
    (void)N_VMaxNorm(x);
    (void)N_VWrmsNorm(x, w);
    (void)N_VMin(x);
    (void)N_VMinQuotient(x, y);
    CHECK(N_VInvTest(x, z) == SUNTRUE);
    CHECK(N_VConstrMask(c, x, m) == SUNTRUE);

    sunscalartype lc_c[5] = {SUN_RCONST(1.0), SUN_RCONST(-0.5), SUN_RCONST(0.25),
                             SUN_RCONST(2.0), SUN_RCONST(-1.0)};
    N_Vector lc_v[5]      = {x, y, w, c, x};
    CHECK(N_VLinearCombination(5, lc_c, lc_v, z) == SUN_SUCCESS);
  }
  CHECK(g_sec_alloc_calls == 0);

  // Injected scratch allocation failure must report SUN_ERR_EXT_FAIL on all
  // reductions, InvTest, ConstrMask, and DotProdReal without clobbering output
  N_Vector fx = N_VNewWithMemHelp_Cuda(N, SUNFALSE, helper, ctx);
  N_Vector fy = N_VNewWithMemHelp_Cuda(N, SUNFALSE, helper, ctx);
  N_Vector fc = N_VNewWithMemHelp_Cuda(N, SUNFALSE, helper, ctx);
  N_Vector fm = N_VNewWithMemHelp_Cuda(N, SUNFALSE, helper, ctx);
  CHECK(fx && fy && fc && fm);
  N_VConst(SUN_RCONST(2.0), fx);
  N_VConst(SUN_RCONST(3.0), fy);
  N_VConst(SUN_RCONST(1.0), fc);

  g_sec_alloc_calls   = 0;
  g_sec_fail_alloc_on = 0;
  sunrealtype sentinel = SUN_RCONST(123.5);
  (void)SUNContext_GetLastError(ctx);
  CHECK(N_VDotProdReal(fx, fy, &sentinel) == SUN_ERR_EXT_FAIL);
  CHECK(sentinel == SUN_RCONST(123.5));
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_EXT_FAIL);

  g_sec_alloc_calls   = 0;
  g_sec_fail_alloc_on = 0;
  CHECK(std::isnan(static_cast<double>(N_VMaxNorm(fx))));
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_EXT_FAIL);

  g_sec_alloc_calls   = 0;
  g_sec_fail_alloc_on = 0;
  CHECK(std::isnan(static_cast<double>(N_VMin(fx))));
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_EXT_FAIL);

  g_sec_alloc_calls   = 0;
  g_sec_fail_alloc_on = 0;
  CHECK(std::isnan(static_cast<double>(N_VMinQuotient(fx, fy))));
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_EXT_FAIL);

  g_sec_alloc_calls   = 0;
  g_sec_fail_alloc_on = 0;
  CHECK(N_VInvTest(fx, fm) == SUNFALSE);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_EXT_FAIL);

  g_sec_alloc_calls   = 0;
  g_sec_fail_alloc_on = 0;
  CHECK(N_VConstrMask(fc, fx, fm) == SUNFALSE);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_EXT_FAIL);

  g_sec_fail_alloc_on = -1;
  *helper->ops        = g_sec_base_ops;

  N_VDestroy(fm);
  N_VDestroy(fc);
  N_VDestroy(fy);
  N_VDestroy(fx);
  N_VDestroy(z);
  N_VDestroy(m);
  N_VDestroy(c);
  N_VDestroy(w);
  N_VDestroy(y);
  N_VDestroy(x);
  SUNMemoryHelper_Destroy(helper);
  (void)SUNContext_GetLastError(ctx);
}

static void test_fused_multi_kernels(SUNContext ctx)
{
  const sunindextype N    = 1025;
  const int batch_sizes[] = {5, 20}; // tests <= 16 single-launch and > 16 chunked

  for (int nvec : batch_sizes)
  {
    N_Vector x  = N_VNew_Cuda(N, ctx);
    N_Vector z  = N_VNew_Cuda(N, ctx);
    N_Vector id = N_VNew_Cuda(N, ctx);
    CHECK(x && z && id);
    CHECK(N_VEnableFusedOps_Cuda(x, SUNTRUE) == SUN_SUCCESS);
    CHECK(N_VEnableFusedOps_Cuda(z, SUNTRUE) == SUN_SUCCESS);

    sunrealtype* hx  = N_VGetArrayPointer(x);
    sunrealtype* hid = N_VGetArrayPointer(id);
    for (sunindextype i = 0; i < N; ++i)
    {
      hx[i]  = static_cast<sunrealtype>((i % 7) - 3);
      hid[i] = (i % 2 == 0) ? SUN_RCONST(1.0) : SUN_RCONST(0.0);
    }
    N_VCopyToDevice_Cuda(x);
    N_VCopyToDevice_Cuda(id);

    std::vector<N_Vector> Y(static_cast<size_t>(nvec));
    std::vector<N_Vector> W(static_cast<size_t>(nvec));
    std::vector<N_Vector> Z(static_cast<size_t>(nvec));
    std::vector<sunscalartype> a(static_cast<size_t>(nvec));
    for (int k = 0; k < nvec; ++k)
    {
      Y[k] = N_VClone(x);
      W[k] = N_VClone(x);
      Z[k] = N_VClone(x);
      CHECK(Y[k] && W[k] && Z[k]);
      a[k] = static_cast<sunscalartype>(0.25 * (k + 1));
      sunrealtype* hy = N_VGetArrayPointer(Y[k]);
      sunrealtype* hw = N_VGetArrayPointer(W[k]);
      for (sunindextype i = 0; i < N; ++i)
      {
        hy[i] = static_cast<sunrealtype>((k + 1) + 0.125 * (i % 5));
        hw[i] = static_cast<sunrealtype>(1.5 + 0.1 * k);
      }
      N_VCopyToDevice_Cuda(Y[k]);
      N_VCopyToDevice_Cuda(W[k]);
    }

    // 1. DotProdMulti
    std::vector<sunscalartype> dots(static_cast<size_t>(nvec), SUN_RCONST(0.0));
    CHECK(N_VDotProdMulti(nvec, x, Y.data(), dots.data()) == SUN_SUCCESS);
    for (int k = 0; k < nvec; ++k)
    {
      double ref      = 0.0;
      sunrealtype* hy = N_VGetArrayPointer(Y[k]);
      for (sunindextype i = 0; i < N; ++i)
      {
        ref += static_cast<double>(hy[i]) * static_cast<double>(hx[i]);
      }
      CHECK(approx(static_cast<double>(std::real(dots[k])), ref, 1e-4));
    }

    // 2. ScaleAddMulti
    CHECK(N_VScaleAddMulti(nvec, a.data(), x, Y.data(), Z.data()) ==
          SUN_SUCCESS);
    for (int k = 0; k < nvec; ++k)
    {
      N_VCopyFromDevice_Cuda(Z[k]);
      sunrealtype* hy = N_VGetArrayPointer(Y[k]);
      sunrealtype* hz = N_VGetArrayPointer(Z[k]);
      for (sunindextype i : {sunindextype{0}, sunindextype{17}, N - 1})
      {
        const double ref =
          static_cast<double>(std::real(a[k])) * static_cast<double>(hx[i]) +
          static_cast<double>(hy[i]);
        CHECK(approx(static_cast<double>(hz[i]), ref, 1e-5));
      }
    }

    // 3. LinearCombination (exercises SmallArray for nvec=5, scratch for nvec=20)
    CHECK(N_VLinearCombination(nvec, a.data(), Y.data(), z) == SUN_SUCCESS);
    N_VCopyFromDevice_Cuda(z);
    sunrealtype* hz_lc = N_VGetArrayPointer(z);
    for (sunindextype i : {sunindextype{0}, sunindextype{33}, N - 1})
    {
      double ref = 0.0;
      for (int k = 0; k < nvec; ++k)
      {
        ref += static_cast<double>(std::real(a[k])) *
               static_cast<double>(N_VGetArrayPointer(Y[k])[i]);
      }
      CHECK(approx(static_cast<double>(hz_lc[i]), ref, 1e-4));
    }

    // 4. LinearSumVectorArray
    CHECK(N_VLinearSumVectorArray(nvec, SUN_RCONST(2.0), Y.data(),
                                  SUN_RCONST(-3.0), W.data(), Z.data()) ==
          SUN_SUCCESS);
    for (int k = 0; k < nvec; ++k)
    {
      N_VCopyFromDevice_Cuda(Z[k]);
      const double ref =
        2.0 * static_cast<double>(N_VGetArrayPointer(Y[k])[5]) -
        3.0 * static_cast<double>(N_VGetArrayPointer(W[k])[5]);
      CHECK(approx(static_cast<double>(N_VGetArrayPointer(Z[k])[5]), ref, 1e-5));
    }

    // 5. ScaleVectorArray
    CHECK(N_VScaleVectorArray(nvec, a.data(), Y.data(), Z.data()) ==
          SUN_SUCCESS);
    for (int k = 0; k < nvec; ++k)
    {
      N_VCopyFromDevice_Cuda(Z[k]);
      const double ref =
        static_cast<double>(std::real(a[k])) *
        static_cast<double>(N_VGetArrayPointer(Y[k])[9]);
      CHECK(approx(static_cast<double>(N_VGetArrayPointer(Z[k])[9]), ref, 1e-5));
    }

    // 6. ConstVectorArray
    CHECK(N_VConstVectorArray(nvec, SUN_RCONST(7.25), Z.data()) == SUN_SUCCESS);
    for (int k = 0; k < nvec; ++k)
    {
      N_VCopyFromDevice_Cuda(Z[k]);
      CHECK(approx(static_cast<double>(N_VGetArrayPointer(Z[k])[0]), 7.25, 1e-6));
      CHECK(approx(static_cast<double>(N_VGetArrayPointer(Z[k])[N - 1]), 7.25,
                   1e-6));
    }

    // 7. WrmsNormVectorArray & WrmsNormMaskVectorArray
    std::vector<sunrealtype> nrms(static_cast<size_t>(nvec), SUN_RCONST(0.0));
    std::vector<sunrealtype> mnrms(static_cast<size_t>(nvec), SUN_RCONST(0.0));
    CHECK(N_VWrmsNormVectorArray(nvec, Y.data(), W.data(), nrms.data()) ==
          SUN_SUCCESS);
    CHECK(N_VWrmsNormMaskVectorArray(nvec, Y.data(), W.data(), id,
                                     mnrms.data()) == SUN_SUCCESS);
    for (int k = 0; k < nvec; ++k)
    {
      double sq = 0.0, msq = 0.0;
      sunrealtype* hy = N_VGetArrayPointer(Y[k]);
      sunrealtype* hw = N_VGetArrayPointer(W[k]);
      for (sunindextype i = 0; i < N; ++i)
      {
        const double t = static_cast<double>(hy[i]) * static_cast<double>(hw[i]);
        sq += t * t;
        if (hid[i] > SUN_RCONST(0.0)) { msq += t * t; }
      }
      CHECK(approx(static_cast<double>(nrms[k]),
                   std::sqrt(sq / static_cast<double>(N)), 1e-4));
      CHECK(approx(static_cast<double>(mnrms[k]),
                   std::sqrt(msq / static_cast<double>(N)), 1e-4));
    }

    // 8. ScaleAddMultiVectorArray (nsum = 2)
    sunscalartype a2[2] = {SUN_RCONST(1.5), SUN_RCONST(-0.5)};
    N_Vector* YY[2]     = {W.data(), W.data()};
    N_Vector* ZZ[2]     = {Z.data(), Z.data()};
    CHECK(N_VScaleAddMultiVectorArray(nvec, 2, a2, Y.data(), YY, ZZ) ==
          SUN_SUCCESS);
    N_VCopyFromDevice_Cuda(Z[nvec - 1]);
    const double ref_smva =
      -0.5 * static_cast<double>(N_VGetArrayPointer(Y[nvec - 1])[3]) +
      static_cast<double>(N_VGetArrayPointer(W[nvec - 1])[3]);
    CHECK(approx(static_cast<double>(N_VGetArrayPointer(Z[nvec - 1])[3]),
                 ref_smva, 1e-5));

    for (int k = 0; k < nvec; ++k)
    {
      N_VDestroy(Z[k]);
      N_VDestroy(W[k]);
      N_VDestroy(Y[k]);
    }
    N_VDestroy(id);
    N_VDestroy(z);
    N_VDestroy(x);
  }
}

int main()
{
  SUNContext ctx = nullptr;
  if (SUNContext_Create(SUN_COMM_NULL, &ctx) != SUN_SUCCESS)
  {
    std::fprintf(stderr, "Failed to create SUNContext\n");
    return 1;
  }
  SUNContext_PushErrHandler(ctx, silent_err_handler, nullptr);

  test_constructors_and_guards(ctx);
  test_security_raw_setters_and_guards(ctx);
  test_security_overflow_and_partial_init(ctx);
  test_security_transfer_print_and_fused_defaults(ctx);
  test_scratch_reuse_and_error_reporting(ctx);
  test_fused_multi_kernels(ctx);
#if defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_SINGLE) && \
  defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_DOUBLE)
  test_mixed_real_ops(ctx);
#endif
#if defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_COMPLEX_SINGLE) && \
  defined(SUNDIALS_NVECTOR_CUDA_HAVE_PRECISION_COMPLEX_DOUBLE)
  test_complex_ops(ctx);
#endif
#ifdef SUNDIALS_ENABLE_THRUST_REDUCTIONS
  test_thrust_reductions(ctx);
#endif

  SUNContext_Free(&ctx);
  if (g_failures > 0)
  {
    std::fprintf(stderr, "test_nvector_cuda_formats FAILED (%d failures)\n",
                 g_failures);
    return 1;
  }
  std::printf("test_nvector_cuda_formats PASSED\n");
  return 0;
}
