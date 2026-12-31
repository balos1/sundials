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
 * Google Benchmark Tier 1 N_Vector microbenchmark supporting CPU,
 * OpenMP, composite, MPI, CUDA, HIP, and SYCL vector backends across
 * the full standard, fused, vector-array, split-reduction, and
 * XBraid buffer operation sets.
 * -----------------------------------------------------------------*/

#if defined(NVECTOR_BENCH_CUDA)
#define BENCH_GPU      1
#define BENCH_GPU_CUDA 1
#include "bench_gpu.hpp"
#elif defined(NVECTOR_BENCH_HIP)
#define BENCH_GPU     1
#define BENCH_GPU_HIP 1
#include "bench_gpu.hpp"
#elif defined(NVECTOR_BENCH_SYCL)
#define BENCH_GPU      1
#define BENCH_GPU_SYCL 1
#include "bench_gpu.hpp"
#else
#include <nvector/nvector_serial.h>
#if defined(NVECTOR_BENCH_OPENMP)
#include <nvector/nvector_openmp.h>
#include <omp.h>
#elif defined(NVECTOR_BENCH_PARALLEL)
#include <nvector/nvector_parallel.h>
#define BENCH_MPI 1
#elif defined(NVECTOR_BENCH_MANYVECTOR)
#include <nvector/nvector_manyvector.h>
#elif defined(NVECTOR_BENCH_MPIMANYVECTOR)
#include <nvector/nvector_mpimanyvector.h>
#define BENCH_MPI 1
#elif defined(NVECTOR_BENCH_MPIPLUSX)
#include <nvector/nvector_mpiplusx.h>
#define BENCH_MPI 1
#elif defined(NVECTOR_BENCH_SENSWRAPPER)
#include <sundials/sundials_nvector_senswrapper.h>
#endif
#endif

#include <vector>

#include "bench_gbench.hpp"

namespace {

using sundials_bench::bench_set_scalar_check;
using sundials_bench::BenchContext;

enum class VecOp
{
  /* Standard elementwise */
  LinearSum,
  Const,
  Prod,
  Div,
  Scale,
  Abs,
  Inv,
  AddConst,
  Compare,
  InvTest,
  ConstrMask,
  /* Single-vector reductions */
  DotProd,
  MaxNorm,
  WrmsNorm,
  WrmsNormMask,
  Min,
  WL2Norm,
  L1Norm,
  MinQuotient,
  /* Fused & 1D vector-array */
  DotProdMulti,
  LinearCombination,
  ScaleAddMulti,
  LinearSumVectorArray,
  ScaleVectorArray,
  ConstVectorArray,
  WrmsNormVectorArray,
  WrmsNormMaskVectorArray,
  /* 2D vector-array */
  ScaleAddMultiVectorArray,
  LinearCombinationVectorArray,
#if defined(BENCH_MPI)
  /* Split reductions */
  DotProdLocal,
  DotProdMultiLocal,
  DotProdMultiAllReduce,
#endif
  /* XBraid buffer ops */
  BufPack,
  BufUnpack
};

#if defined(BENCH_GPU)
using sundials_bench::BenchGpuPolicy;
using sundials_bench::BenchGpuStream;
#if defined(BENCH_GPU_SYCL)
constexpr BenchGpuPolicy kDefaultPolicy = BenchGpuPolicy::Block;
#else
constexpr BenchGpuPolicy kDefaultPolicy = BenchGpuPolicy::Atomic;
#endif
#else
enum class BenchGpuPolicy
{
  Default
};
constexpr BenchGpuPolicy kDefaultPolicy = BenchGpuPolicy::Default;
#endif

bool op_is_2d_multi(VecOp op)
{
  return op == VecOp::ScaleAddMultiVectorArray ||
         op == VecOp::LinearCombinationVectorArray;
}

bool op_is_multi(VecOp op)
{
  return op == VecOp::DotProdMulti || op == VecOp::LinearCombination ||
         op == VecOp::ScaleAddMulti || op == VecOp::LinearSumVectorArray ||
         op == VecOp::ScaleVectorArray || op == VecOp::ConstVectorArray ||
         op == VecOp::WrmsNormVectorArray ||
         op == VecOp::WrmsNormMaskVectorArray ||
#if defined(BENCH_MPI)
         op == VecOp::DotProdMultiLocal || op == VecOp::DotProdMultiAllReduce ||
#endif
         op_is_2d_multi(op);
}

bool op_needs_y(VecOp op)
{
  return op == VecOp::LinearSum || op == VecOp::Prod || op == VecOp::Div ||
         op == VecOp::ConstrMask || op == VecOp::DotProd ||
         op == VecOp::WrmsNorm || op == VecOp::WrmsNormMask ||
         op == VecOp::WL2Norm || op == VecOp::MinQuotient ||
#if defined(BENCH_MPI)
         op == VecOp::DotProdLocal ||
#endif
         (op_is_multi(op) && !op_is_2d_multi(op));
}

bool op_needs_z(VecOp op)
{
  return op == VecOp::LinearSum || op == VecOp::Const || op == VecOp::Prod ||
         op == VecOp::Div || op == VecOp::Scale || op == VecOp::Abs ||
         op == VecOp::Inv || op == VecOp::AddConst || op == VecOp::Compare ||
         op == VecOp::InvTest || op == VecOp::ConstrMask ||
         op == VecOp::LinearCombination;
}

bool op_needs_mask(VecOp op)
{ return op == VecOp::WrmsNormMask || op == VecOp::WrmsNormMaskVectorArray; }

bool op_needs_zarr(VecOp op)
{
  return op == VecOp::ScaleAddMulti || op == VecOp::LinearSumVectorArray ||
         op == VecOp::ScaleVectorArray || op == VecOp::ConstVectorArray ||
         op == VecOp::WrmsNormVectorArray ||
         op == VecOp::WrmsNormMaskVectorArray ||
         op == VecOp::LinearCombinationVectorArray;
}

bool op_needs_xarr(VecOp op)
{
  return op == VecOp::LinearSumVectorArray ||
         op == VecOp::ScaleAddMultiVectorArray;
}

bool op_is_buf(VecOp op)
{ return op == VecOp::BufPack || op == VecOp::BufUnpack; }

bool op_uses_vec_check(VecOp op)
{
  return op == VecOp::LinearSum || op == VecOp::Const || op == VecOp::Prod ||
         op == VecOp::Div || op == VecOp::Scale || op == VecOp::Abs ||
         op == VecOp::Inv || op == VecOp::AddConst || op == VecOp::Compare ||
         op == VecOp::LinearCombination || op == VecOp::ScaleAddMulti ||
         op == VecOp::LinearSumVectorArray || op == VecOp::ScaleVectorArray ||
         op == VecOp::ConstVectorArray ||
         op == VecOp::LinearCombinationVectorArray;
}

double bytes_per_call(VecOp op, sunindextype n, int k, int nsum)
{
  const double s   = static_cast<double>(sizeof(sunscalartype));
  const double len = static_cast<double>(n);
  const double kv  = static_cast<double>(k);
  const double sv  = static_cast<double>(nsum);
  switch (op)
  {
  case VecOp::LinearSum:
  case VecOp::Prod:
  case VecOp::Div:
  case VecOp::ConstrMask: return 3.0 * len * s;
  case VecOp::Scale:
  case VecOp::Abs:
  case VecOp::Inv:
  case VecOp::AddConst:
  case VecOp::Compare:
  case VecOp::InvTest:
  case VecOp::DotProd:
  case VecOp::WrmsNorm:
  case VecOp::WL2Norm:
  case VecOp::MinQuotient: return 2.0 * len * s;
  case VecOp::WrmsNormMask: return 3.0 * len * s;
  case VecOp::Const:
  case VecOp::MaxNorm:
  case VecOp::Min:
  case VecOp::L1Norm:
  case VecOp::BufPack:
  case VecOp::BufUnpack: return len * s;
  case VecOp::DotProdMulti:
  case VecOp::LinearCombination: return (kv + 1.0) * len * s;
  case VecOp::ScaleAddMulti: return (2.0 * kv + 1.0) * len * s;
  case VecOp::LinearSumVectorArray: return 3.0 * kv * len * s;
  case VecOp::ScaleVectorArray:
  case VecOp::WrmsNormVectorArray: return 2.0 * kv * len * s;
  case VecOp::ConstVectorArray: return kv * len * s;
  case VecOp::WrmsNormMaskVectorArray: return (2.0 * kv + 1.0) * len * s;
  case VecOp::ScaleAddMultiVectorArray: return (2.0 * sv + 1.0) * kv * len * s;
  case VecOp::LinearCombinationVectorArray: return (sv + 1.0) * kv * len * s;
#if defined(BENCH_MPI)
  case VecOp::DotProdLocal: return 2.0 * len * s;
  case VecOp::DotProdMultiLocal: return (kv + 1.0) * len * s;
  case VecOp::DotProdMultiAllReduce: return kv * s;
#endif
  }
  return 0.0;
}

struct VecFixture
{
  SUNComm comm = SUN_COMM_NULL;
  int ranks    = 1;
  BenchContext ctx;
  N_Vector x         = nullptr;
  N_Vector z         = nullptr;
  N_Vector mask      = nullptr;
  N_Vector local_vec = nullptr;
  std::vector<N_Vector> subvecs;
  std::vector<N_Vector> y;
  std::vector<N_Vector> xarr;
  std::vector<N_Vector> zarr;
  std::vector<N_Vector> mat_y_storage;
  std::vector<N_Vector> mat_z_storage;
  std::vector<N_Vector*> mat_y_ptrs;
  std::vector<N_Vector*> mat_z_ptrs;
  std::vector<sunscalartype> coeffs;
  std::vector<sunscalartype> dots;
  std::vector<sunrealtype> nrms;
  std::vector<unsigned char> buf;
  bool missing_op = false;
#if defined(BENCH_GPU)
  BenchGpuStream gpu;
#endif

  VecFixture(VecOp op, sunindextype length, int k, int nsum, BenchGpuPolicy policy)
    : comm(
#if defined(BENCH_MPI)
        MPI_COMM_WORLD
#else
        SUN_COMM_NULL
#endif
        ),
      ctx(comm),
      y(op_needs_y(op) ? static_cast<std::size_t>(k) : 0U, nullptr),
      xarr(op_needs_xarr(op) ? static_cast<std::size_t>(k) : 0U, nullptr),
      zarr(op_needs_zarr(op) ? static_cast<std::size_t>(k) : 0U, nullptr),
      coeffs(static_cast<std::size_t>(op_is_2d_multi(op) ? nsum : k),
             SUN_RCONST(0.0)),
      dots(static_cast<std::size_t>(k), SUN_RCONST(0.0)),
      nrms(static_cast<std::size_t>(k), SUN_RCONST(0.0))
  {
#if defined(BENCH_MPI)
    MPI_Comm_size(comm, &ranks);
#endif
    (void)policy;
    for (std::size_t i = 0; i < coeffs.size(); ++i)
    {
      coeffs[i] = ((i % 2 == 0) ? SUN_RCONST(1.0) : SUN_RCONST(-0.5)) *
                  (SUN_RCONST(0.25) +
                   SUN_RCONST(0.125) * static_cast<sunrealtype>(i % 5));
    }

    if (!ctx.ok()) { return; }

#if defined(BENCH_GPU)
    if (!gpu.valid) { return; }
    x = sundials_bench::bench_gpu_create_vector(length, policy, SUNTRUE,
                                                gpu.stream, ctx);
#elif defined(NVECTOR_BENCH_OPENMP)
    x = N_VNew_OpenMP(length, omp_get_max_threads(), ctx);
    if (x != nullptr && N_VEnableFusedOps_OpenMP(x, SUNTRUE) != SUN_SUCCESS)
    {
      N_VDestroy(x);
      x = nullptr;
    }
#elif defined(NVECTOR_BENCH_PARALLEL)
    x = N_VNew_Parallel(comm, length, length * static_cast<sunindextype>(ranks),
                        ctx);
    if (x != nullptr && N_VEnableFusedOps_Parallel(x, SUNTRUE) != SUN_SUCCESS)
    {
      N_VDestroy(x);
      x = nullptr;
    }
#elif defined(NVECTOR_BENCH_MANYVECTOR) || defined(NVECTOR_BENCH_MPIMANYVECTOR)
    {
      int nsub = 4;
      if (length < static_cast<sunindextype>(nsub))
      {
        nsub = static_cast<int>(length);
      }
      const sunindextype base = length / nsub;
      const sunindextype rem  = length % nsub;
      subvecs.resize(static_cast<std::size_t>(nsub), nullptr);
      for (int i = 0; i < nsub; ++i)
      {
        const sunindextype slen              = base + ((i < rem) ? 1 : 0);
        subvecs[static_cast<std::size_t>(i)] = N_VNew_Serial(slen, ctx);
        if (subvecs[static_cast<std::size_t>(i)] == nullptr ||
            N_VEnableFusedOps_Serial(subvecs[static_cast<std::size_t>(i)],
                                     SUNTRUE) != SUN_SUCCESS)
        {
          return;
        }
      }
#if defined(NVECTOR_BENCH_MANYVECTOR)
      x = N_VNew_ManyVector(nsub, subvecs.data(), ctx);
      if (x != nullptr && N_VEnableFusedOps_ManyVector(x, SUNTRUE) != SUN_SUCCESS)
      {
        N_VDestroy(x);
        x = nullptr;
      }
#else
      x = N_VMake_MPIManyVector(comm, nsub, subvecs.data(), ctx);
      if (x != nullptr &&
          N_VEnableFusedOps_MPIManyVector(x, SUNTRUE) != SUN_SUCCESS)
      {
        N_VDestroy(x);
        x = nullptr;
      }
#endif
    }
#elif defined(NVECTOR_BENCH_MPIPLUSX)
    local_vec = N_VNew_Serial(length, ctx);
    if (local_vec == nullptr ||
        N_VEnableFusedOps_Serial(local_vec, SUNTRUE) != SUN_SUCCESS)
    {
      return;
    }
    x = N_VMake_MPIPlusX(comm, local_vec, ctx);
    if (x != nullptr && N_VEnableFusedOps_MPIPlusX(x, SUNTRUE) != SUN_SUCCESS)
    {
      N_VDestroy(x);
      x = nullptr;
    }
#elif defined(NVECTOR_BENCH_SENSWRAPPER)
    local_vec = N_VNew_Serial(length, ctx);
    if (local_vec == nullptr ||
        N_VEnableFusedOps_Serial(local_vec, SUNTRUE) != SUN_SUCCESS)
    {
      return;
    }
    x = N_VNew_SensWrapper(4, local_vec);
#else
    x = N_VNew_Serial(length, ctx);
    if (x != nullptr && N_VEnableFusedOps_Serial(x, SUNTRUE) != SUN_SUCCESS)
    {
      N_VDestroy(x);
      x = nullptr;
    }
#endif
    if (x == nullptr || x->ops == nullptr) { return; }

    /* Check optional op slots before allocating auxiliary vectors. */
    if (op_is_buf(op) &&
        (x->ops->nvbufsize == nullptr || x->ops->nvbufpack == nullptr ||
         x->ops->nvbufunpack == nullptr))
    {
      missing_op = true;
      return;
    }
#if defined(BENCH_MPI)
    if ((op == VecOp::DotProdLocal && x->ops->nvdotprodlocal == nullptr) ||
        (op == VecOp::DotProdMultiLocal && x->ops->nvdotprodmultilocal == nullptr) ||
        (op == VecOp::DotProdMultiAllReduce &&
         x->ops->nvdotprodmultiallreduce == nullptr))
    {
      missing_op = true;
      return;
    }
#endif

#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
    N_VConst(SUN_COMPLEX(SUN_RCONST(2.0), SUN_RCONST(1.0)), x);
#else
    N_VConst(SUN_RCONST(2.0), x);
#endif

    for (std::size_t i = 0; i < y.size(); ++i)
    {
      y[i] = N_VClone(x);
      if (y[i] == nullptr) { return; }
      const sunscalartype val =
        (op == VecOp::ConstrMask)
          ? SUN_RCONST(1.0)
          : (SUN_RCONST(3.0) + static_cast<sunrealtype>(i));
      N_VConst(val, y[i]);
    }
    for (std::size_t i = 0; i < xarr.size(); ++i)
    {
      xarr[i] = N_VClone(x);
      if (xarr[i] == nullptr) { return; }
      N_VConst(SUN_RCONST(1.5) + static_cast<sunrealtype>(i), xarr[i]);
    }
    if (op_needs_z(op))
    {
      z = N_VClone(x);
      if (z == nullptr) { return; }
      N_VConst(SUN_RCONST(0.0), z);
    }
    if (op_needs_mask(op))
    {
      /* Uniform 1.0 mask avoids backend-specific H2D copies while exercising
         the full masked reduction path across CPU, MPI, CUDA, HIP, and SYCL. */
      mask = N_VClone(x);
      if (mask == nullptr) { return; }
      N_VConst(SUN_RCONST(1.0), mask);
    }
    for (std::size_t i = 0; i < zarr.size(); ++i)
    {
      zarr[i] = N_VClone(x);
      if (zarr[i] == nullptr) { return; }
      N_VConst(SUN_RCONST(2.0) + static_cast<sunrealtype>(i), zarr[i]);
    }
    if (op_is_2d_multi(op))
    {
      const std::size_t total = static_cast<std::size_t>(nsum) *
                                static_cast<std::size_t>(k);
      mat_y_storage.resize(total, nullptr);
      mat_y_ptrs.resize(static_cast<std::size_t>(nsum), nullptr);
      if (op == VecOp::ScaleAddMultiVectorArray)
      {
        mat_z_storage.resize(total, nullptr);
        mat_z_ptrs.resize(static_cast<std::size_t>(nsum), nullptr);
      }
      for (int s = 0; s < nsum; ++s)
      {
        const std::size_t offset                = static_cast<std::size_t>(s) *
                                                  static_cast<std::size_t>(k);
        mat_y_ptrs[static_cast<std::size_t>(s)] = &mat_y_storage[offset];
        if (op == VecOp::ScaleAddMultiVectorArray)
        {
          mat_z_ptrs[static_cast<std::size_t>(s)] = &mat_z_storage[offset];
        }
        for (int j = 0; j < k; ++j)
        {
          mat_y_storage[offset + static_cast<std::size_t>(j)] = N_VClone(x);
          if (mat_y_storage[offset + static_cast<std::size_t>(j)] == nullptr)
          {
            return;
          }
          N_VConst(SUN_RCONST(1.0) + static_cast<sunrealtype>(s + j),
                   mat_y_storage[offset + static_cast<std::size_t>(j)]);
          if (op == VecOp::ScaleAddMultiVectorArray)
          {
            mat_z_storage[offset + static_cast<std::size_t>(j)] = N_VClone(x);
            if (mat_z_storage[offset + static_cast<std::size_t>(j)] == nullptr)
            {
              return;
            }
            N_VConst(SUN_RCONST(0.0),
                     mat_z_storage[offset + static_cast<std::size_t>(j)]);
          }
        }
      }
    }
    if (op_is_buf(op))
    {
      sunindextype bsize = 0;
      if (N_VBufSize(x, &bsize) != SUN_SUCCESS || bsize <= 0) { return; }
      buf.assign(static_cast<std::size_t>(bsize), 0U);
      if (op == VecOp::BufUnpack && N_VBufPack(x, buf.data()) != SUN_SUCCESS)
      {
        return;
      }
    }
  }

  ~VecFixture()
  {
    for (N_Vector v : mat_z_storage) { N_VDestroy(v); }
    for (N_Vector v : mat_y_storage) { N_VDestroy(v); }
    N_VDestroy(mask);
    N_VDestroy(z);
    for (N_Vector v : zarr) { N_VDestroy(v); }
    for (N_Vector v : xarr) { N_VDestroy(v); }
    for (N_Vector v : y) { N_VDestroy(v); }
    N_VDestroy(x);
    for (N_Vector v : subvecs) { N_VDestroy(v); }
    N_VDestroy(local_vec);
  }

  VecFixture(const VecFixture&)            = delete;
  VecFixture& operator=(const VecFixture&) = delete;

  bool ready() const
  {
    if (missing_op || !ctx.ok() || x == nullptr) { return false; }
#if defined(BENCH_GPU)
    if (!gpu.valid) { return false; }
#endif
    for (N_Vector v : y)
    {
      if (v == nullptr) { return false; }
    }
    for (N_Vector v : xarr)
    {
      if (v == nullptr) { return false; }
    }
    for (N_Vector v : zarr)
    {
      if (v == nullptr) { return false; }
    }
    for (N_Vector v : mat_y_storage)
    {
      if (v == nullptr) { return false; }
    }
    for (N_Vector v : mat_z_storage)
    {
      if (v == nullptr) { return false; }
    }
    if (z == nullptr && !mat_z_storage.empty()) { /* z not needed */ }
    return ctx.last_ok();
  }

  SUNErrCode exec(VecOp op, int k, int nsum, sunscalartype* check_out)
  {
    sunscalartype dsum = SUN_RCONST(0.0);
    sunrealtype rval   = SUN_RCONST(0.0);
    sunbooleantype ok  = SUNTRUE;
    SUNErrCode err     = SUN_SUCCESS;

    switch (op)
    {
    case VecOp::LinearSum:
      N_VLinearSum(SUN_RCONST(2.0), x, SUN_RCONST(3.0), y[0], z);
      break;
    case VecOp::Const: N_VConst(SUN_RCONST(1.75), z); break;
    case VecOp::Prod: N_VProd(x, y[0], z); break;
    case VecOp::Div: N_VDiv(x, y[0], z); break;
    case VecOp::Scale: N_VScale(SUN_RCONST(2.0), x, z); break;
    case VecOp::Abs: N_VAbs(x, z); break;
    case VecOp::Inv: N_VInv(x, z); break;
    case VecOp::AddConst: N_VAddConst(x, SUN_RCONST(0.5), z); break;
    case VecOp::Compare: N_VCompare(SUN_RCONST(1.5), x, z); break;
    case VecOp::InvTest:
      ok         = N_VInvTest(x, z);
      *check_out = ok ? SUN_RCONST(1.0) : SUN_RCONST(0.0);
      break;
    case VecOp::ConstrMask:
      ok         = N_VConstrMask(y[0], x, z);
      *check_out = ok ? SUN_RCONST(1.0) : SUN_RCONST(0.0);
      break;
    case VecOp::DotProd:
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
      err = N_VDotProdComplex(x, y[0], &dsum);
#else
      dsum = N_VDotProd(x, y[0]);
#endif
      *check_out = dsum;
      break;
    case VecOp::MaxNorm:
      rval       = N_VMaxNorm(x);
      *check_out = rval;
      break;
    case VecOp::WrmsNorm:
      rval       = N_VWrmsNorm(x, y[0]);
      *check_out = rval;
      break;
    case VecOp::WrmsNormMask:
      rval       = N_VWrmsNormMask(x, y[0], mask);
      *check_out = rval;
      break;
    case VecOp::Min:
      rval       = N_VMin(x);
      *check_out = rval;
      break;
    case VecOp::WL2Norm:
      rval       = N_VWL2Norm(x, y[0]);
      *check_out = rval;
      break;
    case VecOp::L1Norm:
      rval       = N_VL1Norm(x);
      *check_out = rval;
      break;
    case VecOp::MinQuotient:
      rval       = N_VMinQuotient(x, y[0]);
      *check_out = rval;
      break;
    case VecOp::DotProdMulti:
      err = N_VDotProdMulti(k, x, y.data(), dots.data());
      for (int j = 0; j < k; ++j) { dsum += dots[static_cast<std::size_t>(j)]; }
      *check_out = dsum;
      break;
    case VecOp::LinearCombination:
      err = N_VLinearCombination(k, coeffs.data(), y.data(), z);
      break;
    case VecOp::ScaleAddMulti:
      err = N_VScaleAddMulti(k, coeffs.data(), x, y.data(), zarr.data());
      break;
    case VecOp::LinearSumVectorArray:
      err = N_VLinearSumVectorArray(k, SUN_RCONST(2.0), xarr.data(),
                                    SUN_RCONST(0.5), y.data(), zarr.data());
      break;
    case VecOp::ScaleVectorArray:
      err = N_VScaleVectorArray(k, coeffs.data(), y.data(), zarr.data());
      break;
    case VecOp::ConstVectorArray:
      err = N_VConstVectorArray(k, SUN_RCONST(1.75), zarr.data());
      break;
    case VecOp::WrmsNormVectorArray:
      err = N_VWrmsNormVectorArray(k, y.data(), zarr.data(), nrms.data());
      for (int j = 0; j < k; ++j) { rval += nrms[static_cast<std::size_t>(j)]; }
      *check_out = rval;
      break;
    case VecOp::WrmsNormMaskVectorArray:
      err = N_VWrmsNormMaskVectorArray(k, y.data(), zarr.data(), mask,
                                       nrms.data());
      for (int j = 0; j < k; ++j) { rval += nrms[static_cast<std::size_t>(j)]; }
      *check_out = rval;
      break;
    case VecOp::ScaleAddMultiVectorArray:
      err = N_VScaleAddMultiVectorArray(k, nsum, coeffs.data(), xarr.data(),
                                        mat_y_ptrs.data(), mat_z_ptrs.data());
      break;
    case VecOp::LinearCombinationVectorArray:
      err = N_VLinearCombinationVectorArray(k, nsum, coeffs.data(),
                                            mat_y_ptrs.data(), zarr.data());
      break;
#if defined(BENCH_MPI)
    case VecOp::DotProdLocal:
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
      err = N_VDotProdLocalComplex(x, y[0], &dsum);
#else
      dsum = N_VDotProdLocal(x, y[0]);
#endif
      *check_out = dsum;
      break;
    case VecOp::DotProdMultiLocal:
      err = N_VDotProdMultiLocal(k, x, y.data(), dots.data());
      for (int j = 0; j < k; ++j) { dsum += dots[static_cast<std::size_t>(j)]; }
      *check_out = dsum;
      break;
    case VecOp::DotProdMultiAllReduce:
      err = N_VDotProdMultiAllReduce(k, x, dots.data());
      for (int j = 0; j < k; ++j) { dsum += dots[static_cast<std::size_t>(j)]; }
      *check_out = dsum;
      break;
#endif
    case VecOp::BufPack:
      err        = N_VBufPack(x, buf.data());
      *check_out = static_cast<sunrealtype>(buf.size());
      break;
    case VecOp::BufUnpack: err = N_VBufUnpack(x, buf.data()); break;
    }
    return err;
  }

  bool read_first_elem(N_Vector v, sunscalartype* out) const
  {
#if defined(BENCH_GPU)
    return sundials_bench::bench_gpu_read_first_scalar(v, gpu.stream, out);
#elif defined(NVECTOR_BENCH_MANYVECTOR)
    auto* d =
      static_cast<sunscalartype*>(N_VGetSubvectorArrayPointer_ManyVector(v, 0));
    if (d == nullptr) { return false; }
    *out = d[0];
    return true;
#elif defined(NVECTOR_BENCH_MPIMANYVECTOR)
    auto* d = static_cast<sunscalartype*>(
      N_VGetSubvectorArrayPointer_MPIManyVector(v, 0));
    if (d == nullptr) { return false; }
    *out = d[0];
    return true;
#elif defined(NVECTOR_BENCH_SENSWRAPPER)
    auto* d = static_cast<sunscalartype*>(N_VGetArrayPointer(NV_VEC_SW(v, 0)));
    if (d == nullptr) { return false; }
    *out = d[0];
    return true;
#else
    auto* d = static_cast<sunscalartype*>(N_VGetArrayPointer(v));
    if (d == nullptr) { return false; }
    *out = d[0];
    return true;
#endif
  }
};

template<VecOp Op, BenchGpuPolicy Policy = kDefaultPolicy>
void run_nvector_bench(benchmark::State& state)
{
  const auto length = static_cast<sunindextype>(state.range(0));
  const int k       = op_is_multi(Op) ? static_cast<int>(state.range(1)) : 1;
  const int nsum    = op_is_2d_multi(Op) ? static_cast<int>(state.range(2)) : 1;

  VecFixture fx(Op, length, k, nsum, Policy);
  if (fx.missing_op)
  {
    state.SkipWithError("optional N_Vector operation not implemented");
    return;
  }
  if (!fx.ready())
  {
    state.SkipWithError("vector fixture initialization failed");
    return;
  }

  sunscalartype check = SUN_RCONST(0.0);
  for (int w = 0; w < 3; ++w)
  {
    if (fx.exec(Op, k, nsum, &check) != SUN_SUCCESS || !fx.ctx.last_ok())
    {
      state.SkipWithError("warmup failed");
      return;
    }
  }

#if defined(BENCH_GPU)
  if (!fx.gpu.sync())
  {
    state.SkipWithError("GPU sync before timing failed");
    return;
  }
  if (op_is_buf(Op))
  {
    for (auto _ : state)
    {
      const double t0      = bench_wall_time();
      const SUNErrCode err = fx.exec(Op, k, nsum, &check);
      const double t1      = bench_wall_time();
      if (err != SUN_SUCCESS || t0 < 0.0 || t1 < t0)
      {
        state.SkipWithError("GPU buffer timed iteration failed");
        return;
      }
      state.SetIterationTime(t1 - t0);
    }
  }
  else
  {
    for (auto _ : state)
    {
      double dt = 0.0;
      if (!fx.gpu.record_start() || fx.exec(Op, k, nsum, &check) != SUN_SUCCESS ||
          !fx.gpu.elapsed_seconds(&dt))
      {
        state.SkipWithError("GPU timed iteration failed");
        return;
      }
      state.SetIterationTime(dt);
    }
  }
#elif defined(BENCH_MPI)
  for (auto _ : state)
  {
    MPI_Barrier(fx.comm);
    const double t0      = bench_wall_time();
    const SUNErrCode err = fx.exec(Op, k, nsum, &check);
    const double t1      = bench_wall_time();
    if (err != SUN_SUCCESS || t0 < 0.0 || t1 < t0)
    {
      state.SkipWithError("MPI timed iteration failed");
      return;
    }
    state.SetIterationTime(
      sundials_bench::bench_mpi_max_seconds(fx.comm, t1 - t0));
  }
#else
  for (auto _ : state)
  {
    if (fx.exec(Op, k, nsum, &check) != SUN_SUCCESS)
    {
      state.SkipWithError("operation failed");
      return;
    }
    benchmark::DoNotOptimize(check);
  }
#endif

  if (!fx.ctx.last_ok())
  {
    state.SkipWithError("SUNContext error after benchmark");
    return;
  }

  if (op_uses_vec_check(Op))
  {
    N_Vector chk_vec = fx.z;
    if (Op == VecOp::ScaleAddMulti || Op == VecOp::LinearSumVectorArray ||
        Op == VecOp::ScaleVectorArray || Op == VecOp::ConstVectorArray ||
        Op == VecOp::LinearCombinationVectorArray)
    {
      chk_vec = fx.zarr.back();
    }
    if (!fx.read_first_elem(chk_vec, &check))
    {
      state.SkipWithError("failed reading checksum element");
      return;
    }
  }
  else if (Op == VecOp::ScaleAddMultiVectorArray)
  {
    if (!fx.read_first_elem(fx.mat_z_storage.back(), &check))
    {
      state.SkipWithError("failed reading 2D checksum element");
      return;
    }
  }
  else if (Op == VecOp::BufUnpack)
  {
    if (!fx.read_first_elem(fx.x, &check))
    {
      state.SkipWithError("failed reading unpacked checksum element");
      return;
    }
  }
  else if (Op == VecOp::InvTest || Op == VecOp::ConstrMask)
  {
    sunscalartype elem = SUN_RCONST(0.0);
    if (!fx.read_first_elem(fx.z, &elem))
    {
      state.SkipWithError("failed reading mask checksum element");
      return;
    }
    check += elem;
  }

  if (!bench_set_scalar_check(state, check)) { return; }
  state.SetBytesProcessed(
    static_cast<int64_t>(state.iterations()) *
    static_cast<int64_t>(bytes_per_call(Op, length, k, nsum)));
}

void register_1d(benchmark::internal::Benchmark* b)
{
#if defined(BENCH_GPU)
  b->Arg(1024)->Arg(1000000)->Arg(10000000)->UseManualTime();
#elif defined(BENCH_MPI)
  b->Arg(64)->Arg(10000)->UseManualTime()->Iterations(50);
#elif defined(NVECTOR_BENCH_OPENMP)
  b->Arg(128)->Arg(10000)->Arg(1000000);
#else
  b->Arg(64)->Arg(10)->Arg(1000)->Arg(100000)->Arg(10000000);
#endif
}

void register_multi(benchmark::internal::Benchmark* b)
{
#if defined(BENCH_GPU)
  b->Args({1024, 5})->Args({10000000, 5})->UseManualTime();
#elif defined(BENCH_MPI)
  b->Args({64, 5})->Args({10000, 5})->UseManualTime()->Iterations(50);
#elif defined(NVECTOR_BENCH_OPENMP)
  b->Args({128, 5})->Args({100000, 5});
#else
  b->Args({64, 5})->Args({10, 5})->Args({10000, 5});
#endif
}

void register_vec_array_2d(benchmark::internal::Benchmark* b)
{
#if defined(BENCH_GPU)
  b->Args({1024, 4, 3})->Args({1000000, 4, 3})->UseManualTime();
#elif defined(BENCH_MPI)
  b->Args({64, 4, 3})->Args({10000, 4, 3})->UseManualTime()->Iterations(50);
#elif defined(NVECTOR_BENCH_OPENMP)
  b->Args({128, 4, 3})->Args({100000, 4, 3});
#else
  b->Args({64, 4, 3})->Args({10000, 4, 3});
#endif
}

} // namespace

BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::LinearSum)
  ->Name("BM_LinearSum")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::Const)
  ->Name("BM_Const")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::Prod)->Name("BM_Prod")->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::Div)->Name("BM_Div")->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::Scale)
  ->Name("BM_Scale")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::Abs)->Name("BM_Abs")->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::Inv)->Name("BM_Inv")->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::AddConst)
  ->Name("BM_AddConst")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::Compare)
  ->Name("BM_Compare")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::InvTest)
  ->Name("BM_InvTest")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::ConstrMask)
  ->Name("BM_ConstrMask")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::LinearCombination)
  ->Name("BM_LinearCombination")
  ->Apply(register_multi);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::ScaleAddMulti)
  ->Name("BM_ScaleAddMulti")
  ->Apply(register_multi);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::LinearSumVectorArray)
  ->Name("BM_LinearSumVectorArray")
  ->Apply(register_multi);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::ScaleVectorArray)
  ->Name("BM_ScaleVectorArray")
  ->Apply(register_multi);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::ConstVectorArray)
  ->Name("BM_ConstVectorArray")
  ->Apply(register_multi);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::ScaleAddMultiVectorArray)
  ->Name("BM_ScaleAddMultiVectorArray")
  ->Apply(register_vec_array_2d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::LinearCombinationVectorArray)
  ->Name("BM_LinearCombinationVectorArray")
  ->Apply(register_vec_array_2d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::BufPack)
  ->Name("BM_BufPack")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::BufUnpack)
  ->Name("BM_BufUnpack")
  ->Apply(register_1d);

#if defined(BENCH_MPI)
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::DotProdLocal)
  ->Name("BM_DotProdLocal")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::DotProdMultiLocal)
  ->Name("BM_DotProdMultiLocal")
  ->Apply(register_multi);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::DotProdMultiAllReduce)
  ->Name("BM_DotProdMultiAllReduce")
  ->Apply(register_multi);
#endif

#if defined(BENCH_GPU)
#if defined(BENCH_GPU_SYCL)
#define REGISTER_REDUCE_POLICIES(OP, BASE_NAME, APPLY_FN)          \
  BENCHMARK_TEMPLATE(run_nvector_bench, OP, BenchGpuPolicy::Block) \
    ->Name(BASE_NAME "_Block")                                     \
    ->Apply(APPLY_FN)
#else
#define REGISTER_REDUCE_POLICIES(OP, BASE_NAME, APPLY_FN)           \
  BENCHMARK_TEMPLATE(run_nvector_bench, OP, BenchGpuPolicy::Block)  \
    ->Name(BASE_NAME "_Block")                                      \
    ->Apply(APPLY_FN);                                              \
  BENCHMARK_TEMPLATE(run_nvector_bench, OP, BenchGpuPolicy::Atomic) \
    ->Name(BASE_NAME "_Atomic")                                     \
    ->Apply(APPLY_FN)
#endif

REGISTER_REDUCE_POLICIES(VecOp::DotProd, "BM_DotProd", register_1d);
REGISTER_REDUCE_POLICIES(VecOp::MaxNorm, "BM_MaxNorm", register_1d);
REGISTER_REDUCE_POLICIES(VecOp::WrmsNorm, "BM_WrmsNorm", register_1d);
REGISTER_REDUCE_POLICIES(VecOp::WrmsNormMask, "BM_WrmsNormMask", register_1d);
REGISTER_REDUCE_POLICIES(VecOp::Min, "BM_Min", register_1d);
REGISTER_REDUCE_POLICIES(VecOp::WL2Norm, "BM_WL2Norm", register_1d);
REGISTER_REDUCE_POLICIES(VecOp::L1Norm, "BM_L1Norm", register_1d);
REGISTER_REDUCE_POLICIES(VecOp::MinQuotient, "BM_MinQuotient", register_1d);
REGISTER_REDUCE_POLICIES(VecOp::DotProdMulti, "BM_DotProdMulti", register_multi);
REGISTER_REDUCE_POLICIES(VecOp::WrmsNormVectorArray, "BM_WrmsNormVectorArray",
                         register_multi);
REGISTER_REDUCE_POLICIES(VecOp::WrmsNormMaskVectorArray,
                         "BM_WrmsNormMaskVectorArray", register_multi);

#if defined(BENCH_GPU_HIP) && defined(SUNDIALS_ENABLE_THRUST_REDUCTIONS)
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::DotProd, BenchGpuPolicy::Thrust)
  ->Name("BM_DotProd_Thrust")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::DotProdMulti, BenchGpuPolicy::Thrust)
  ->Name("BM_DotProdMulti_Thrust")
  ->Apply(register_multi);
#endif
#else
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::DotProd)
  ->Name("BM_DotProd")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::MaxNorm)
  ->Name("BM_MaxNorm")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::WrmsNorm)
  ->Name("BM_WrmsNorm")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::WrmsNormMask)
  ->Name("BM_WrmsNormMask")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::Min)->Name("BM_Min")->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::WL2Norm)
  ->Name("BM_WL2Norm")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::L1Norm)
  ->Name("BM_L1Norm")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::MinQuotient)
  ->Name("BM_MinQuotient")
  ->Apply(register_1d);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::DotProdMulti)
  ->Name("BM_DotProdMulti")
  ->Apply(register_multi);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::WrmsNormVectorArray)
  ->Name("BM_WrmsNormVectorArray")
  ->Apply(register_multi);
BENCHMARK_TEMPLATE(run_nvector_bench, VecOp::WrmsNormMaskVectorArray)
  ->Name("BM_WrmsNormMaskVectorArray")
  ->Apply(register_multi);
#endif

BENCH_MAIN()
