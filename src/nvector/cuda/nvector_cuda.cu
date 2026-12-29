/* -----------------------------------------------------------------
 * Programmer(s): Slaven Peles, and Cody J. Balos @ LLNL
 * -----------------------------------------------------------------
 * SUNDIALS Copyright Start
 * Copyright (c) 2025-2026, Lawrence Livermore National Security,
 * University of Maryland Baltimore County, and the SUNDIALS contributors.
 * Copyright (c) 2013-2025, Lawrence Livermore National Security
 * and Southern Methodist University.
 * Copyright (c) 2002-2013, Lawrence Livermore National Security.
 * All rights reserved.
 *
 * See the top-level LICENSE and NOTICE files for details.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * SUNDIALS Copyright End
 * -----------------------------------------------------------------
 * This is the implementation file for a CUDA implementation
 * of the NVECTOR package.
 * -----------------------------------------------------------------*/

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <nvector/nvector_cuda_deprecated.h>
#include <sundials/priv/sundials_context_impl.h>
#include <sundials/priv/sundials_errors_impl.h>
#include <sundials/sundials_core.h>
#include "nvector_cuda_impl.h"
#include "sundials/sundials_errors.h"
#include "sundials_compiled_formats.hpp"
#include "sundials_cuda.h"
#include "sundials_debug.h"
#include "sundials_precision_impl.h"

using namespace sundials;
using namespace sundials::cuda;
/*
 * Private function definitions
 */

// Functions attached to the N_Vector
extern "C" {

static SUNErrCode nvBufPack_Cuda(N_Vector x, void* buf);
static SUNErrCode nvBufSize_Cuda(N_Vector x, sunindextype* size);
static SUNErrCode nvBufUnpack_Cuda(N_Vector x, void* buf);
static N_Vector nvCloneEmpty_Cuda(N_Vector w);
static N_Vector nvClone_Cuda(N_Vector w);
static void nvDestroy_Cuda(N_Vector v);

static inline void* nvGetDeviceArrayPointerRaw_Cuda(N_Vector x)
{
  if (!x || !x->content) { return NULL; }
  N_VectorContent_Cuda content = (N_VectorContent_Cuda)x->content;
  return (content->device_data == NULL ? NULL : content->device_data->ptr);
}

static inline void* nvGetHostArrayPointerRaw_Cuda(N_Vector x)
{
  if (!x || !x->content) { return NULL; }
  N_VectorContent_Cuda content = (N_VectorContent_Cuda)x->content;
  return (content->host_data == NULL ? NULL : content->host_data->ptr);
}

static sunrealtype* nvGetDeviceArrayPointer_Cuda(N_Vector x);
static sunrealtype* nvGetHostArrayPointer_Cuda(N_Vector x);

static inline sunindextype nvGetLength_Cuda(N_Vector x)
{
  if (!x || !x->content) { return 0; }
  N_VectorContent_Cuda content = (N_VectorContent_Cuda)x->content;
  return content->length;
}

N_Vector_ID nvGetVectorID_CudaImpl(N_Vector /*v*/)
{
  return SUNDIALS_NVEC_CUDA;
}

SUNPrecision nvGetPrecision_Cuda(N_Vector v)
{
  if (!v || !v->content || !NVEC_CUDA_CONTENT(v)->priv)
  {
    return SUN_PRECISION_NONE;
  }
  return NVEC_CUDA_PRIVATE(v)->precision;
}

void* nvScratch_CudaImpl(void* owner, int slot, size_t bytes)
{
  if (owner == NULL || slot < 0 || slot >= 2 || bytes == 0) { return NULL; }
  N_Vector v = static_cast<N_Vector>(owner);
  if (v->content == NULL || NVEC_CUDA_CONTENT(v)->priv == NULL) { return NULL; }
  N_VectorContent_Cuda vc         = NVEC_CUDA_CONTENT(v);
  N_PrivateVectorContent_Cuda vcp = NVEC_CUDA_PRIVATE(v);
  if (vc->mem_helper == NULL) { return NULL; }

  if (vcp->scratch[slot] != NULL && vcp->scratch_bytes[slot] >= bytes)
  {
    return vcp->scratch[slot]->ptr;
  }

  void* queue =
    vc->reduce_exec_policy && vc->reduce_exec_policy->stream()
      ? static_cast<void*>(
          const_cast<cudaStream_t*>(vc->reduce_exec_policy->stream()))
      : (vc->stream_exec_policy && vc->stream_exec_policy->stream()
           ? static_cast<void*>(
               const_cast<cudaStream_t*>(vc->stream_exec_policy->stream()))
           : NULL);

  SUNMemory new_buf = NULL;
  if (SUNMemoryHelper_Alloc(vc->mem_helper, &new_buf, bytes, SUNMEMTYPE_DEVICE,
                            queue) != SUN_SUCCESS ||
      new_buf == NULL)
  {
    return NULL;
  }

  if (vcp->scratch[slot] != NULL)
  {
    (void)SUNMemoryHelper_Dealloc(vc->mem_helper, vcp->scratch[slot], queue);
  }
  vcp->scratch[slot]       = new_buf;
  vcp->scratch_bytes[slot] = bytes;
  return new_buf->ptr;
}

static inline bool cudaRequireWorkingPrecision(N_Vector v, const char* func,
                                               bool is_setter)
{
  if (!v || !v->content || !NVEC_CUDA_CONTENT(v)->priv)
  {
    SUNHandleErrWithMsg(__LINE__, func, __FILE__, "Invalid CUDA vector",
                        SUN_ERR_ARG_CORRUPT, v ? v->sunctx : NULL);
    return false;
  }
#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
  const SUNPrecision prec = nvGetPrecision_Cuda(v);
  if (prec != SUN_PRECISION_WORKING)
  {
    char work_buf[32], act_buf[32], msg[256];
    std::snprintf(msg, sizeof(msg),
                  "Legacy CUDA array access requires %s (working) storage, "
                  "but the vector stores %s (use %s)",
                  sunPrecisionName(v->sunctx, SUN_PRECISION_WORKING, work_buf,
                                   sizeof(work_buf)),
                  sunPrecisionName(v->sunctx, prec, act_buf, sizeof(act_buf)),
                  is_setter
                    ? "N_VSetArrayPointerRaw or N_VSetDeviceArrayPointerRaw"
                    : "N_VGetArrayPointerAs, N_VGetArrayPointerRaw, or "
                      "N_VGetDeviceArrayPointerRaw");
    SUNHandleErrWithMsg(__LINE__, func, __FILE__, msg, SUN_ERR_ARG_INCOMPATIBLE,
                        v->sunctx);
    return false;
  }
#else
  (void)func;
  (void)is_setter;
#endif
  return true;
}

static sunrealtype* nvGetDeviceArrayPointer_Cuda(N_Vector x)
{
  if (!cudaRequireWorkingPrecision(x, __func__, false)) { return NULL; }
  return (sunrealtype*)nvGetDeviceArrayPointerRaw_Cuda(x);
}

static sunrealtype* nvGetHostArrayPointer_Cuda(N_Vector x)
{
  if (!cudaRequireWorkingPrecision(x, __func__, false)) { return NULL; }
  return (sunrealtype*)nvGetHostArrayPointerRaw_Cuda(x);
}

static SUNErrCode nvSetHostArrayPointerRaw_Cuda(void* h_vdata, N_Vector v);
static SUNErrCode nvSetDeviceArrayPointerRaw_Cuda(void* d_vdata, N_Vector v);
#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
static N_Vector nvCloneWithPrecision_Cuda(N_Vector w, SUNPrecision precision);
#endif
static void nvPrintFile_Cuda(N_Vector v, FILE* outfile);
static void nvPrint_Cuda(N_Vector v);
static void nvSetDeviceArrayPointer_Cuda(sunrealtype* d_vdata_1d, N_Vector v);
static void nvSetHostArrayPointer_Cuda(sunrealtype* h_vdata_1d, N_Vector v);

} // extern "C"

// Allocate vector data
static int AllocateData(N_Vector v);

/*
 * Macro definitions
 */

// Precision-aware capability and byte-size helpers
static inline bool cudaIsCompiledPrecision(SUNPrecision precision)
{
  return sundials::precision::contains<
    sundials::precision::compiled::nvector_cuda>(precision);
}

static sunbooleantype nvSupportsPrecision_Cuda(N_Vector, SUNPrecision precision)
{
  return cudaIsCompiledPrecision(precision) ? SUNTRUE : SUNFALSE;
}

static void cudaReportUncompiledPrecision(SUNPrecision precision,
                                          const char* func, SUNContext sunctx)
{
  char req_buf[32], msg[256];
  std::snprintf(msg, sizeof(msg),
                "Requested CUDA storage precision %s is not compiled in "
                "(configure with -DSUNDIALS_PRECISIONS=... or "
                "-DSUNDIALS_NVECTOR_CUDA_PRECISIONS=...)",
                sunPrecisionName(sunctx, precision, req_buf, sizeof(req_buf)));
  SUNHandleErrWithMsg(__LINE__, func, __FILE__, msg, SUN_ERR_ARG_INCOMPATIBLE,
                      sunctx);
}

#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
static inline size_t cudaElementBytes(SUNPrecision precision)
{
  switch (precision)
  {
  case SUN_PRECISION_SINGLE: return sizeof(float);
  case SUN_PRECISION_DOUBLE: return sizeof(double);
  case SUN_PRECISION_EXTENDED: return sizeof(long double);
  case SUN_PRECISION_COMPLEX_SINGLE: return 2 * sizeof(float);
  case SUN_PRECISION_COMPLEX_DOUBLE: return 2 * sizeof(double);
  case SUN_PRECISION_COMPLEX_EXTENDED: return 2 * sizeof(long double);
  default: return 0;
  }
}
#endif

static inline SUNErrCode cudaStorageBytes(sunindextype length,
                                          SUNPrecision precision,
                                          size_t* bytes_out)
{
  size_t elem_bytes = sizeof(sunrealtype);
  if (precision != SUN_PRECISION_WORKING)
  {
#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
    if (!cudaIsCompiledPrecision(precision)) { return SUN_ERR_ARG_INCOMPATIBLE; }
    elem_bytes = cudaElementBytes(precision);
    if (elem_bytes == 0) { return SUN_ERR_ARG_INCOMPATIBLE; }
#else
    return SUN_ERR_ARG_INCOMPATIBLE;
#endif
  }

  constexpr auto limit =
    std::min<std::uintmax_t>(std::numeric_limits<sunindextype>::max(),
                             std::numeric_limits<size_t>::max());
  if (length < 0 ||
      static_cast<std::uintmax_t>(length) > limit / elem_bytes)
  {
    return SUN_ERR_ARG_OUTOFRANGE;
  }

  if (bytes_out != NULL)
  {
    *bytes_out = static_cast<size_t>(length) * elem_bytes;
  }
  return SUN_SUCCESS;
}

static inline size_t cudaVectorMemBytes(N_Vector x)
{
  if (!x || !x->content) { return 0; }
  size_t bytes = 0;
  if (cudaStorageBytes(NVEC_CUDA_CONTENT(x)->length, nvGetPrecision_Cuda(x),
                       &bytes) != SUN_SUCCESS)
  {
    return 0;
  }
  return bytes;
}

static inline void* cudaQueueOrNull(N_Vector v)
{
  if (!v || !v->content || !NVEC_CUDA_CONTENT(v)->stream_exec_policy)
  {
    return NULL;
  }
  return (void*)NVEC_CUDA_STREAM(v);
}

// Macros to access vector content
#define NVEC_CUDA_MEMSIZE(x) (cudaVectorMemBytes(x))
#define NVEC_CUDA_MEMHELP(x) (NVEC_CUDA_CONTENT(x)->mem_helper)

/* Default policies to clone */
ThreadDirectExecPolicy DEFAULT_STREAMING_EXECPOLICY(256);
BlockReduceAtomicExecPolicy DEFAULT_REDUCTION_EXECPOLICY(256);

extern "C" {

N_Vector N_VNewEmpty_Cuda(SUNContext sunctx)
{
  N_Vector v;

  /* Create vector */
  v = NULL;
  v = N_VNewEmpty(sunctx);
  if (v == NULL) { return (NULL); }

  /* Attach operations */

  /* constructors, destructors, and utility operations */
  v->ops->nvgetvectorid              = nvGetVectorID_CudaImpl;
  v->ops->nvclone                    = nvClone_Cuda;
  v->ops->nvcloneempty               = nvCloneEmpty_Cuda;
  v->ops->nvdestroy                  = nvDestroy_Cuda;
  v->ops->nvgetlength                = nvGetLength_Cuda;
  v->ops->nvgetlocallength           = nvGetLength_Cuda;
  v->ops->nvgetarraypointer          = nvGetHostArrayPointer_Cuda;
  v->ops->nvgetdevicearraypointer    = nvGetDeviceArrayPointer_Cuda;
  v->ops->nvsetarraypointer          = nvSetHostArrayPointer_Cuda;
  v->ops->nvsetdevicearraypointer    = nvSetDeviceArrayPointer_Cuda;
  v->ops->nvgetarraypointerraw       = nvGetHostArrayPointerRaw_Cuda;
  v->ops->nvgetdevicearraypointerraw = nvGetDeviceArrayPointerRaw_Cuda;
  v->ops->nvsetarraypointerraw       = nvSetHostArrayPointerRaw_Cuda;
  v->ops->nvsetdevicearraypointerraw = nvSetDeviceArrayPointerRaw_Cuda;
  v->ops->nvsupportsprecision        = nvSupportsPrecision_Cuda;

  /* standard vector operations (unified shared BLAS-1 ops via exec::Cuda) */
  v->ops->nvlinearsum     = nvLinearSum_Cuda;
  v->ops->nvconst         = nvConst_Cuda;
  v->ops->nvprod          = nvProd_Cuda;
  v->ops->nvdiv           = nvDiv_Cuda;
  v->ops->nvscale         = nvScale_Cuda;
  v->ops->nvabs           = nvAbs_Cuda;
  v->ops->nvinv           = nvInv_Cuda;
  v->ops->nvaddconst      = nvAddConst_Cuda;
  v->ops->nvdotprodreal   = nvDotProdReal_Cuda;
  v->ops->nvdotprodscalar = nvDotProd_Cuda;
  v->ops->nvmaxnorm       = nvMaxNorm_Cuda;
  v->ops->nvmin           = nvMin_Cuda;
  v->ops->nvl1norm        = nvL1Norm_Cuda;
  v->ops->nvinvtest       = nvInvTest_Cuda;
  v->ops->nvconstrmask    = nvConstrMask_Cuda;
  v->ops->nvminquotient   = nvMinQuotient_Cuda;
  v->ops->nvwrmsnormmask  = nvWrmsNormMask_Cuda;
  v->ops->nvwrmsnorm      = nvWrmsNorm_Cuda;
  v->ops->nvwl2norm       = nvWL2Norm_Cuda;
  v->ops->nvcompare       = nvCompare_Cuda;

  /* local reduction operations */
  v->ops->nvdotprodlocalreal   = nvDotProdReal_Cuda;
  v->ops->nvdotprodlocalscalar = nvDotProd_Cuda;
  v->ops->nvmaxnormlocal       = nvMaxNorm_Cuda;
  v->ops->nvminlocal           = nvMin_Cuda;
  v->ops->nvl1normlocal        = nvL1Norm_Cuda;
  v->ops->nvinvtestlocal       = nvInvTest_Cuda;
  v->ops->nvconstrmasklocal    = nvConstrMask_Cuda;
  v->ops->nvminquotientlocal   = nvMinQuotient_Cuda;
  v->ops->nvwsqrsumlocal       = nvWSqrSumLocal_Cuda;
  v->ops->nvwsqrsummasklocal   = nvWSqrSumMaskLocal_Cuda;

#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
  v->ops->nvgetprecision       = nvGetPrecision_Cuda;
  v->ops->nvclonewithprecision = nvCloneWithPrecision_Cuda;
  v->ops->nvconvert            = nvConvert_Cuda;

  /* Guarded fused and vector-array ops installed by default in multi-format
     builds so mixed-precision arrays never fall into generic void loops. */
  N_VEnableFusedOps_Cuda(v, SUNFALSE);

  /* explicit always-complex operations */
  v->ops->nvlinearsumcomplex            = nvLinearSumComplex_Cuda;
  v->ops->nvscalecomplex                = nvScaleComplex_Cuda;
  v->ops->nvconstcomplex                = nvConstComplex_Cuda;
  v->ops->nvaddconstcomplex             = nvAddConstComplex_Cuda;
  v->ops->nvdotprodcomplex              = nvDotProdComplex_Cuda;
  v->ops->nvdotprodlocalcomplex         = nvDotProdComplex_Cuda;
  v->ops->nvdotprodmulticomplex         = nvDotProdMultiComplex_Cuda;
  v->ops->nvdotprodmultilocalcomplex    = nvDotProdMultiComplex_Cuda;
  v->ops->nvlinearcombinationcomplex    = nvLinearCombinationComplex_Cuda;
  v->ops->nvscaleaddmulticomplex        = nvScaleAddMultiComplex_Cuda;
  v->ops->nvlinearsumvectorarraycomplex = nvLinearSumVectorArrayComplex_Cuda;
  v->ops->nvscalevectorarraycomplex     = nvScaleVectorArrayComplex_Cuda;
  v->ops->nvconstvectorarraycomplex     = nvConstVectorArrayComplex_Cuda;
  v->ops->nvscaleaddmultivectorarraycomplex =
    nvScaleAddMultiVectorArrayComplex_Cuda;
  v->ops->nvlinearcombinationvectorarraycomplex =
    nvLinearCombinationVectorArrayComplex_Cuda;
#else
  /* fused and vector array operations are disabled (NULL) by default */

  /* single buffer reduction operations */
  v->ops->nvdotprodmultilocal = nvDotProdMulti_Cuda;
#endif

  /* XBraid interface operations */
  v->ops->nvbufsize   = nvBufSize_Cuda;
  v->ops->nvbufpack   = nvBufPack_Cuda;
  v->ops->nvbufunpack = nvBufUnpack_Cuda;

  /* print operation for debugging */
  v->ops->nvprint     = nvPrint_Cuda;
  v->ops->nvprintfile = nvPrintFile_Cuda;

  /* Create content (zero-initialized so partial init teardown is safe) */

  v->content = (N_VectorContent_Cuda)calloc(1, sizeof(N_VectorContent_Cuda_));
  if (v->content == NULL)
  {
    N_VDestroy(v);
    return (NULL);
  }

  NVEC_CUDA_CONTENT(v)->priv = calloc(1, sizeof(N_PrivateVectorContent_Cuda_));
  if (NVEC_CUDA_CONTENT(v)->priv == NULL)
  {
    N_VDestroy(v);
    return (NULL);
  }

  // Initialize content
  NVEC_CUDA_CONTENT(v)->length             = 0;
  NVEC_CUDA_CONTENT(v)->host_data          = NULL;
  NVEC_CUDA_CONTENT(v)->device_data        = NULL;
  NVEC_CUDA_CONTENT(v)->stream_exec_policy = NULL;
  NVEC_CUDA_CONTENT(v)->reduce_exec_policy = NULL;
  NVEC_CUDA_CONTENT(v)->mem_helper         = NULL;
  NVEC_CUDA_CONTENT(v)->own_helper         = SUNFALSE;

  // Initialize private content
  NVEC_CUDA_PRIVATE(v)->use_managed_mem = SUNFALSE;
  NVEC_CUDA_PRIVATE(v)->precision       = SUN_PRECISION_WORKING;

  return (v);
}

static N_Vector cudaCreateAllocatingVector(sunindextype length,
                                           SUNPrecision precision,
                                           sunbooleantype use_managed_mem,
                                           sunbooleantype own_helper,
                                           SUNMemoryHelper helper,
                                           const char* func, SUNContext sunctx)
{
  if (!cudaIsCompiledPrecision(precision))
  {
    cudaReportUncompiledPrecision(precision, func, sunctx);
    return NULL;
  }
  SUNErrCode size_err = cudaStorageBytes(length, precision, NULL);
  if (size_err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, func, __FILE__,
                        "Vector length is negative or overflows storage size",
                        size_err, sunctx);
    return NULL;
  }
  if (!own_helper &&
      (helper == NULL || !SUNMemoryHelper_ImplementsRequiredOps(helper)))
  {
    SUNHandleErrWithMsg(__LINE__, func, __FILE__, "Invalid memory helper",
                        SUN_ERR_ARG_CORRUPT, sunctx);
    return NULL;
  }

  N_Vector v = N_VNewEmpty_Cuda(sunctx);
  if (v == NULL) { return NULL; }

  NVEC_CUDA_CONTENT(v)->length = length;
  NVEC_CUDA_CONTENT(v)->mem_helper =
    own_helper ? SUNMemoryHelper_Cuda(sunctx) : helper;
  NVEC_CUDA_CONTENT(v)->own_helper      = own_helper;
  NVEC_CUDA_PRIVATE(v)->use_managed_mem = use_managed_mem;
  NVEC_CUDA_PRIVATE(v)->precision       = precision;

  if (NVEC_CUDA_MEMHELP(v) == NULL)
  {
    SUNDIALS_DEBUG_PRINT("ERROR in cudaCreateAllocatingVector: memory helper is NULL\n");
    N_VDestroy(v);
    return NULL;
  }

  NVEC_CUDA_CONTENT(v)->stream_exec_policy = DEFAULT_STREAMING_EXECPOLICY.clone();
  NVEC_CUDA_CONTENT(v)->reduce_exec_policy = DEFAULT_REDUCTION_EXECPOLICY.clone();
  if (NVEC_CUDA_CONTENT(v)->stream_exec_policy == NULL ||
      NVEC_CUDA_CONTENT(v)->reduce_exec_policy == NULL)
  {
    N_VDestroy(v);
    return NULL;
  }

  if (AllocateData(v))
  {
    SUNDIALS_DEBUG_PRINT(
      "ERROR in cudaCreateAllocatingVector: AllocateData returned nonzero\n");
    N_VDestroy(v);
    return NULL;
  }
  return v;
}

N_Vector N_VNew_Cuda(sunindextype length, SUNContext sunctx)
{
  return cudaCreateAllocatingVector(length, SUN_PRECISION_WORKING, SUNFALSE,
                                    SUNTRUE, NULL, __func__, sunctx);
}

N_Vector N_VNewWithMemHelp_Cuda(sunindextype length,
                                sunbooleantype use_managed_mem,
                                SUNMemoryHelper helper, SUNContext sunctx)
{
  return cudaCreateAllocatingVector(length, SUN_PRECISION_WORKING,
                                    use_managed_mem, SUNFALSE, helper, __func__,
                                    sunctx);
}

N_Vector N_VNewManaged_Cuda(sunindextype length, SUNContext sunctx)
{
  return cudaCreateAllocatingVector(length, SUN_PRECISION_WORKING, SUNTRUE,
                                    SUNTRUE, NULL, __func__, sunctx);
}

N_Vector N_VMake_Cuda(sunindextype length, sunrealtype* h_vdata,
                      sunrealtype* d_vdata, SUNContext sunctx)
{
  N_Vector v;

  SUNErrCode size_err = cudaStorageBytes(length, SUN_PRECISION_WORKING, NULL);
  if (size_err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Vector length is negative or overflows storage size",
                        size_err, sunctx);
    return (NULL);
  }

  if (h_vdata == NULL || d_vdata == NULL) { return (NULL); }

  v = NULL;
  v = N_VNewEmpty_Cuda(sunctx);
  if (v == NULL) { return (NULL); }

  NVEC_CUDA_CONTENT(v)->length          = length;
  NVEC_CUDA_CONTENT(v)->mem_helper      = SUNMemoryHelper_Cuda(sunctx);
  NVEC_CUDA_CONTENT(v)->own_helper      = SUNTRUE;
  NVEC_CUDA_PRIVATE(v)->use_managed_mem = SUNFALSE;

  if (NVEC_CUDA_MEMHELP(v) == NULL)
  {
    SUNDIALS_DEBUG_PRINT("ERROR in N_VMake_Cuda: memory helper is NULL\n");
    N_VDestroy(v);
    return (NULL);
  }

  NVEC_CUDA_CONTENT(v)->stream_exec_policy = DEFAULT_STREAMING_EXECPOLICY.clone();
  NVEC_CUDA_CONTENT(v)->reduce_exec_policy = DEFAULT_REDUCTION_EXECPOLICY.clone();
  if (NVEC_CUDA_CONTENT(v)->stream_exec_policy == NULL ||
      NVEC_CUDA_CONTENT(v)->reduce_exec_policy == NULL)
  {
    N_VDestroy(v);
    return (NULL);
  }

  NVEC_CUDA_CONTENT(v)->host_data =
    SUNMemoryHelper_Wrap(NVEC_CUDA_MEMHELP(v), h_vdata, SUNMEMTYPE_HOST);
  NVEC_CUDA_CONTENT(v)->device_data =
    SUNMemoryHelper_Wrap(NVEC_CUDA_MEMHELP(v), d_vdata, SUNMEMTYPE_DEVICE);

  if (NVEC_CUDA_CONTENT(v)->device_data == NULL ||
      NVEC_CUDA_CONTENT(v)->host_data == NULL)
  {
    SUNDIALS_DEBUG_PRINT(
      "ERROR in N_VMake_Cuda: SUNMemoryHelper_Wrap returned NULL\n");
    N_VDestroy(v);
    return (NULL);
  }

  return (v);
}

N_Vector N_VMakeManaged_Cuda(sunindextype length, sunrealtype* vdata,
                             SUNContext sunctx)
{
  N_Vector v;

  SUNErrCode size_err = cudaStorageBytes(length, SUN_PRECISION_WORKING, NULL);
  if (size_err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Vector length is negative or overflows storage size",
                        size_err, sunctx);
    return (NULL);
  }

  if (vdata == NULL) { return (NULL); }

  v = NULL;
  v = N_VNewEmpty_Cuda(sunctx);
  if (v == NULL) { return (NULL); }

  NVEC_CUDA_CONTENT(v)->length          = length;
  NVEC_CUDA_CONTENT(v)->mem_helper      = SUNMemoryHelper_Cuda(sunctx);
  NVEC_CUDA_CONTENT(v)->own_helper      = SUNTRUE;
  NVEC_CUDA_PRIVATE(v)->use_managed_mem = SUNTRUE;

  if (NVEC_CUDA_MEMHELP(v) == NULL)
  {
    SUNDIALS_DEBUG_PRINT(
      "ERROR in N_VMakeManaged_Cuda: memory helper is NULL\n");
    N_VDestroy(v);
    return (NULL);
  }

  NVEC_CUDA_CONTENT(v)->stream_exec_policy = DEFAULT_STREAMING_EXECPOLICY.clone();
  NVEC_CUDA_CONTENT(v)->reduce_exec_policy = DEFAULT_REDUCTION_EXECPOLICY.clone();
  if (NVEC_CUDA_CONTENT(v)->stream_exec_policy == NULL ||
      NVEC_CUDA_CONTENT(v)->reduce_exec_policy == NULL)
  {
    N_VDestroy(v);
    return (NULL);
  }

  NVEC_CUDA_CONTENT(v)->host_data =
    SUNMemoryHelper_Wrap(NVEC_CUDA_MEMHELP(v), vdata, SUNMEMTYPE_UVM);
  if (NVEC_CUDA_CONTENT(v)->host_data == NULL)
  {
    SUNDIALS_DEBUG_PRINT(
      "ERROR in N_VMakeManaged_Cuda: SUNMemoryHelper_Wrap returned NULL\n");
    N_VDestroy(v);
    return (NULL);
  }

  NVEC_CUDA_CONTENT(v)->device_data =
    SUNMemoryHelper_Alias(NVEC_CUDA_MEMHELP(v), NVEC_CUDA_CONTENT(v)->host_data);
  if (NVEC_CUDA_CONTENT(v)->device_data == NULL)
  {
    SUNDIALS_DEBUG_PRINT(
      "ERROR in N_VMakeManaged_Cuda: SUNMemoryHelper_Alias returned NULL\n");
    N_VDestroy(v);
    return (NULL);
  }

  return (v);
}

N_Vector N_VNewWithPrecision_Cuda(sunindextype length, SUNPrecision precision,
                                  SUNContext sunctx)
{
  return cudaCreateAllocatingVector(length, precision, SUNFALSE, SUNTRUE, NULL,
                                    __func__, sunctx);
}

N_Vector N_VNewManagedWithPrecision_Cuda(sunindextype length,
                                         SUNPrecision precision,
                                         SUNContext sunctx)
{
  return cudaCreateAllocatingVector(length, precision, SUNTRUE, SUNTRUE, NULL,
                                    __func__, sunctx);
}

N_Vector N_VNewWithMemHelpAndPrecision_Cuda(sunindextype length,
                                            SUNPrecision precision,
                                            sunbooleantype use_managed_mem,
                                            SUNMemoryHelper helper,
                                            SUNContext sunctx)
{
  return cudaCreateAllocatingVector(length, precision, use_managed_mem,
                                    SUNFALSE, helper, __func__, sunctx);
}

N_Vector N_VMakeWithPrecision_Cuda(sunindextype length, SUNPrecision precision,
                                   void* h_vdata, void* d_vdata,
                                   SUNContext sunctx)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  (void)length;
  (void)precision;
  (void)h_vdata;
  (void)d_vdata;
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                      "CUDA vectors require real working builds",
                      SUN_ERR_ARG_INCOMPATIBLE, sunctx);
  return NULL;
#else
  if (!cudaIsCompiledPrecision(precision))
  {
    cudaReportUncompiledPrecision(precision, __func__, sunctx);
    return NULL;
  }
  SUNErrCode size_err = cudaStorageBytes(length, precision, NULL);
  if (size_err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Vector length is negative or overflows storage size",
                        size_err, sunctx);
    return NULL;
  }
  if (length > 0 && (h_vdata == NULL || d_vdata == NULL)) { return NULL; }

  N_Vector v = N_VNewEmpty_Cuda(sunctx);
  if (v == NULL) { return NULL; }

  NVEC_CUDA_CONTENT(v)->length          = length;
  NVEC_CUDA_CONTENT(v)->mem_helper      = SUNMemoryHelper_Cuda(sunctx);
  NVEC_CUDA_CONTENT(v)->own_helper      = SUNTRUE;
  NVEC_CUDA_PRIVATE(v)->use_managed_mem = SUNFALSE;
  NVEC_CUDA_PRIVATE(v)->precision       = precision;
  if (NVEC_CUDA_MEMHELP(v) == NULL)
  {
    N_VDestroy(v);
    return NULL;
  }

  NVEC_CUDA_CONTENT(v)->stream_exec_policy = DEFAULT_STREAMING_EXECPOLICY.clone();
  NVEC_CUDA_CONTENT(v)->reduce_exec_policy = DEFAULT_REDUCTION_EXECPOLICY.clone();
  if (NVEC_CUDA_CONTENT(v)->stream_exec_policy == NULL ||
      NVEC_CUDA_CONTENT(v)->reduce_exec_policy == NULL)
  {
    N_VDestroy(v);
    return NULL;
  }

  if (length > 0)
  {
    NVEC_CUDA_CONTENT(v)->host_data =
      SUNMemoryHelper_Wrap(NVEC_CUDA_MEMHELP(v), h_vdata, SUNMEMTYPE_HOST);
    NVEC_CUDA_CONTENT(v)->device_data =
      SUNMemoryHelper_Wrap(NVEC_CUDA_MEMHELP(v), d_vdata, SUNMEMTYPE_DEVICE);
    if (NVEC_CUDA_CONTENT(v)->host_data == NULL ||
        NVEC_CUDA_CONTENT(v)->device_data == NULL)
    {
      N_VDestroy(v);
      return NULL;
    }
  }
  return v;
#endif
}

N_Vector N_VMakeManagedWithPrecision_Cuda(sunindextype length,
                                          SUNPrecision precision, void* vdata,
                                          SUNContext sunctx)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  (void)length;
  (void)precision;
  (void)vdata;
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                      "CUDA vectors require real working builds",
                      SUN_ERR_ARG_INCOMPATIBLE, sunctx);
  return NULL;
#else
  if (!cudaIsCompiledPrecision(precision))
  {
    cudaReportUncompiledPrecision(precision, __func__, sunctx);
    return NULL;
  }
  SUNErrCode size_err = cudaStorageBytes(length, precision, NULL);
  if (size_err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Vector length is negative or overflows storage size",
                        size_err, sunctx);
    return NULL;
  }
  if (length > 0 && vdata == NULL) { return NULL; }

  N_Vector v = N_VNewEmpty_Cuda(sunctx);
  if (v == NULL) { return NULL; }

  NVEC_CUDA_CONTENT(v)->length          = length;
  NVEC_CUDA_CONTENT(v)->mem_helper      = SUNMemoryHelper_Cuda(sunctx);
  NVEC_CUDA_CONTENT(v)->own_helper      = SUNTRUE;
  NVEC_CUDA_PRIVATE(v)->use_managed_mem = SUNTRUE;
  NVEC_CUDA_PRIVATE(v)->precision       = precision;
  if (NVEC_CUDA_MEMHELP(v) == NULL)
  {
    N_VDestroy(v);
    return NULL;
  }

  NVEC_CUDA_CONTENT(v)->stream_exec_policy = DEFAULT_STREAMING_EXECPOLICY.clone();
  NVEC_CUDA_CONTENT(v)->reduce_exec_policy = DEFAULT_REDUCTION_EXECPOLICY.clone();
  if (NVEC_CUDA_CONTENT(v)->stream_exec_policy == NULL ||
      NVEC_CUDA_CONTENT(v)->reduce_exec_policy == NULL)
  {
    N_VDestroy(v);
    return NULL;
  }

  if (length > 0)
  {
    NVEC_CUDA_CONTENT(v)->host_data =
      SUNMemoryHelper_Wrap(NVEC_CUDA_MEMHELP(v), vdata, SUNMEMTYPE_UVM);
    if (NVEC_CUDA_CONTENT(v)->host_data == NULL)
    {
      N_VDestroy(v);
      return NULL;
    }
    NVEC_CUDA_CONTENT(v)->device_data =
      SUNMemoryHelper_Alias(NVEC_CUDA_MEMHELP(v),
                            NVEC_CUDA_CONTENT(v)->host_data);
    if (NVEC_CUDA_CONTENT(v)->device_data == NULL)
    {
      N_VDestroy(v);
      return NULL;
    }
  }
  return v;
#endif
}

static SUNErrCode cudaReplaceSinglePointerRaw(void* data, N_Vector v,
                                              bool device, const char* func)
{
  SUNFunctionBegin(v ? v->sunctx : NULL);
  SUNErrCode err = SUN_SUCCESS;
  if (!v || !v->ops || !v->ops->nvgetvectorid || !v->content)
  {
    err = SUN_ERR_ARG_CORRUPT;
  }
  else if (N_VGetVectorID(v) != SUNDIALS_NVEC_CUDA)
  {
    err = SUN_ERR_ARG_WRONGTYPE;
  }
  if (err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, func, __FILE__, NULL, err, SUNCTX_);
    return err;
  }

  N_VectorContent_Cuda vc = NVEC_CUDA_CONTENT(v);
  if (!vc->priv || !vc->mem_helper || !vc->mem_helper->ops ||
      !vc->mem_helper->ops->dealloc || !vc->stream_exec_policy ||
      !NVEC_CUDA_STREAM(v))
  {
    err = SUN_ERR_ARG_CORRUPT;
    SUNHandleErrWithMsg(__LINE__, func, __FILE__, NULL, err, SUNCTX_);
    return err;
  }

  void* queue        = (void*)NVEC_CUDA_STREAM(v);
  const bool managed = N_VIsManagedMemory_Cuda(v);

  if (managed)
  {
    if (data != NULL)
    {
      if (vc->host_data && vc->device_data && vc->host_data->ptr == data &&
          vc->device_data->ptr == data)
      {
        return SUN_SUCCESS;
      }
      if (vc->device_data && vc->device_data->ptr == data && !vc->host_data)
      {
        SUNMemory new_host = SUNMemoryHelper_Alias(vc->mem_helper,
                                                   vc->device_data);
        if (!new_host)
        {
          SUNHandleErrWithMsg(__LINE__, func, __FILE__, NULL,
                              SUN_ERR_MALLOC_FAIL, SUNCTX_);
          return SUN_ERR_MALLOC_FAIL;
        }
        vc->host_data = new_host;
        return SUN_SUCCESS;
      }
      if (vc->host_data && vc->host_data->ptr == data && !vc->device_data)
      {
        SUNMemory new_device = SUNMemoryHelper_Alias(vc->mem_helper,
                                                     vc->host_data);
        if (!new_device)
        {
          SUNHandleErrWithMsg(__LINE__, func, __FILE__, NULL,
                              SUN_ERR_MALLOC_FAIL, SUNCTX_);
          return SUN_ERR_MALLOC_FAIL;
        }
        vc->device_data = new_device;
        return SUN_SUCCESS;
      }
    }
    else if (!vc->host_data && !vc->device_data) { return SUN_SUCCESS; }

    SUNMemory new_host   = NULL;
    SUNMemory new_device = NULL;
    if (data != NULL)
    {
      new_host = SUNMemoryHelper_Wrap(vc->mem_helper, data, SUNMEMTYPE_UVM);
      if (!new_host) { err = SUN_ERR_MALLOC_FAIL; }
      if (err == SUN_SUCCESS)
      {
        new_device = SUNMemoryHelper_Alias(vc->mem_helper, new_host);
        if (!new_device) { err = SUN_ERR_MALLOC_FAIL; }
      }
    }

    /* Release owning descriptor first so a failed release preserves aliases. */
    SUNMemory* old_data[2] = {&vc->host_data, &vc->device_data};
    if (vc->device_data && vc->device_data->own)
    {
      old_data[0] = &vc->device_data;
      old_data[1] = &vc->host_data;
    }
    for (int i = 0; i < 2 && err == SUN_SUCCESS; i++)
    {
      if (!*old_data[i]) { continue; }
      err = SUNMemoryHelper_Dealloc(vc->mem_helper, *old_data[i], queue);
      if (err == SUN_SUCCESS) { *old_data[i] = NULL; }
    }
    if (err != SUN_SUCCESS)
    {
      (void)SUNMemoryHelper_Dealloc(vc->mem_helper, new_host, queue);
      (void)SUNMemoryHelper_Dealloc(vc->mem_helper, new_device, queue);
      SUNHandleErrWithMsg(__LINE__, func, __FILE__, NULL, err, SUNCTX_);
      return err;
    }

    vc->host_data   = new_host;
    vc->device_data = new_device;
    return SUN_SUCCESS;
  }

  SUNMemory* target      = device ? &vc->device_data : &vc->host_data;
  SUNMemoryType mem_type = device ? SUNMEMTYPE_DEVICE : SUNMEMTYPE_HOST;

  if (data != NULL && *target && (*target)->ptr == data) { return SUN_SUCCESS; }
  if (data == NULL && !*target) { return SUN_SUCCESS; }

  SUNMemory new_mem = NULL;
  if (data != NULL)
  {
    new_mem = SUNMemoryHelper_Wrap(vc->mem_helper, data, mem_type);
    if (!new_mem) { err = SUN_ERR_MALLOC_FAIL; }
  }

  if (err == SUN_SUCCESS && *target)
  {
    err = SUNMemoryHelper_Dealloc(vc->mem_helper, *target, queue);
    if (err == SUN_SUCCESS) { *target = NULL; }
  }
  if (err != SUN_SUCCESS)
  {
    (void)SUNMemoryHelper_Dealloc(vc->mem_helper, new_mem, queue);
    SUNHandleErrWithMsg(__LINE__, func, __FILE__, NULL, err, SUNCTX_);
    return err;
  }

  *target = new_mem;
  return SUN_SUCCESS;
}

static SUNErrCode nvSetHostArrayPointerRaw_Cuda(void* h_vdata, N_Vector v)
{
  return cudaReplaceSinglePointerRaw(h_vdata, v, false, __func__);
}

static SUNErrCode nvSetDeviceArrayPointerRaw_Cuda(void* d_vdata, N_Vector v)
{
  return cudaReplaceSinglePointerRaw(d_vdata, v, true, __func__);
}

/* ----------------------------------------------------------------------------
 * Set pointer to the raw host data. Does not free the existing pointer.
 */

void nvSetHostArrayPointer_Cuda(sunrealtype* h_vdata, N_Vector v)
{
  if (!cudaRequireWorkingPrecision(v, __func__, true)) { return; }

  N_VectorContent_Cuda vc = NVEC_CUDA_CONTENT(v);
  if (N_VIsManagedMemory_Cuda(v))
  {
    if (vc->host_data)
    {
      vc->host_data->ptr = (void*)h_vdata;
      if (vc->device_data) { vc->device_data->ptr = (void*)h_vdata; }
      else if (vc->mem_helper)
      {
        vc->device_data = SUNMemoryHelper_Alias(vc->mem_helper, vc->host_data);
      }
    }
    else if (vc->mem_helper)
    {
      SUNMemory new_host =
        SUNMemoryHelper_Wrap(vc->mem_helper, (void*)h_vdata, SUNMEMTYPE_UVM);
      if (new_host)
      {
        vc->host_data = new_host;
        if (vc->device_data) { vc->device_data->ptr = (void*)h_vdata; }
        else
        {
          vc->device_data = SUNMemoryHelper_Alias(vc->mem_helper, new_host);
        }
      }
    }
  }
  else
  {
    if (vc->host_data) { vc->host_data->ptr = (void*)h_vdata; }
    else if (vc->mem_helper)
    {
      vc->host_data =
        SUNMemoryHelper_Wrap(vc->mem_helper, (void*)h_vdata, SUNMEMTYPE_HOST);
    }
  }
}

/* ----------------------------------------------------------------------------
 * Set pointer to the raw device data
 */

void nvSetDeviceArrayPointer_Cuda(sunrealtype* d_vdata, N_Vector v)
{
  if (!cudaRequireWorkingPrecision(v, __func__, true)) { return; }

  N_VectorContent_Cuda vc = NVEC_CUDA_CONTENT(v);
  if (N_VIsManagedMemory_Cuda(v))
  {
    if (vc->device_data)
    {
      vc->device_data->ptr = (void*)d_vdata;
      if (vc->host_data) { vc->host_data->ptr = (void*)d_vdata; }
      else if (vc->mem_helper)
      {
        vc->host_data = SUNMemoryHelper_Alias(vc->mem_helper, vc->device_data);
      }
    }
    else if (vc->mem_helper)
    {
      SUNMemory new_device =
        SUNMemoryHelper_Wrap(vc->mem_helper, (void*)d_vdata, SUNMEMTYPE_UVM);
      if (new_device)
      {
        vc->device_data = new_device;
        if (vc->host_data) { vc->host_data->ptr = (void*)d_vdata; }
        else
        {
          vc->host_data = SUNMemoryHelper_Alias(vc->mem_helper, new_device);
        }
      }
    }
  }
  else
  {
    if (vc->device_data) { vc->device_data->ptr = (void*)d_vdata; }
    else if (vc->mem_helper)
    {
      vc->device_data =
        SUNMemoryHelper_Wrap(vc->mem_helper, (void*)d_vdata, SUNMEMTYPE_DEVICE);
    }
  }
}

/* ----------------------------------------------------------------------------
 * Replace storage, retaining unchanged pointers and their ownership
 */

SUNErrCode N_VReplaceArrayPointer_Cuda(sunrealtype* h_data, sunrealtype* d_data,
                                     N_Vector v)
{
  SUNFunctionBegin(v ? v->sunctx : NULL);
  SUNErrCode err = SUN_SUCCESS;
  if (!v || !v->ops || !v->ops->nvgetvectorid || !v->content)
  {
    err = SUN_ERR_ARG_CORRUPT;
  }
  else if (N_VGetVectorID(v) != SUNDIALS_NVEC_CUDA)
  {
    err = SUN_ERR_ARG_WRONGTYPE;
  }
  if (err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL, err, SUNCTX_);
    return err;
  }

  N_VectorContent_Cuda vc = NVEC_CUDA_CONTENT(v);
  if (!vc->priv || !vc->mem_helper || !vc->mem_helper->ops ||
      !vc->mem_helper->ops->dealloc || !vc->stream_exec_policy)
  {
    err = SUN_ERR_ARG_CORRUPT;
  }
  else if (N_VIsManagedMemory_Cuda(v) && h_data != d_data)
  {
    err = SUN_ERR_ARG_INCOMPATIBLE;
  }
  else if (nvGetPrecision_Cuda(v) != SUN_PRECISION_WORKING)
  {
    err = SUN_ERR_ARG_INCOMPATIBLE;
  }
  if (err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL, err, SUNCTX_);
    return err;
  }

  const bool managed = N_VIsManagedMemory_Cuda(v);
  const bool change_host = h_data != nvGetHostArrayPointer_Cuda(v);
  const bool change_device = d_data != nvGetDeviceArrayPointer_Cuda(v);
  SUNMemory new_host = NULL, new_device = NULL;
  void* queue = (void*)NVEC_CUDA_STREAM(v);

  /* Do not borrow an allocation that this call is about to release. */
  if ((change_host && vc->host_data && vc->host_data->own &&
       vc->host_data->ptr && d_data == vc->host_data->ptr) ||
      (change_device && vc->device_data && vc->device_data->own &&
       vc->device_data->ptr && h_data == vc->device_data->ptr))
  {
    err = SUN_ERR_ARG_INCOMPATIBLE;
  }
  if (err == SUN_SUCCESS && change_host && h_data)
  {
    new_host = SUNMemoryHelper_Wrap(vc->mem_helper, h_data,
                                    managed ? SUNMEMTYPE_UVM : SUNMEMTYPE_HOST);
    if (!new_host) { err = SUN_ERR_MALLOC_FAIL; }
  }
  if (err == SUN_SUCCESS && change_device && d_data)
  {
    new_device = SUNMemoryHelper_Wrap(vc->mem_helper, d_data,
                                      managed ? SUNMEMTYPE_UVM : SUNMEMTYPE_DEVICE);
    if (!new_device) { err = SUN_ERR_MALLOC_FAIL; }
  }

  /* Release managed ownership first so a failed release preserves both aliases.
   * Borrowed descriptors also go through the helper: its dealloc releases only
   * the descriptor when own is false. */
  SUNMemory* old_data[2] = {&vc->host_data, &vc->device_data};
  bool changed[2] = {change_host, change_device};
  if (managed && vc->device_data && vc->device_data->own)
  {
    old_data[0] = &vc->device_data;
    old_data[1] = &vc->host_data;
    changed[0] = change_device;
    changed[1] = change_host;
  }
  for (int i = 0; i < 2 && err == SUN_SUCCESS; i++)
  {
    if (!changed[i] || !*old_data[i]) { continue; }
    err = SUNMemoryHelper_Dealloc(vc->mem_helper, *old_data[i], queue);
    if (err == SUN_SUCCESS) { *old_data[i] = NULL; }
  }
  if (err != SUN_SUCCESS)
  {
    /* Keep any slot already released above NULL. A retry must not free it
       again, and neither replacement belongs to the vector yet. */
    (void)SUNMemoryHelper_Dealloc(vc->mem_helper, new_host, queue);
    (void)SUNMemoryHelper_Dealloc(vc->mem_helper, new_device, queue);
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL, err, SUNCTX_);
    return err;
  }

  if (change_host) { vc->host_data = new_host; }
  if (change_device) { vc->device_data = new_device; }
  return SUN_SUCCESS;
}

/* ----------------------------------------------------------------------------
 * Return a flag indicating if the memory for the vector data is managed
 */

sunbooleantype N_VIsManagedMemory_Cuda(N_Vector x)
{
  if (!x || !x->content || !NVEC_CUDA_CONTENT(x)->priv) { return SUNFALSE; }
  return NVEC_CUDA_PRIVATE(x)->use_managed_mem;
}

SUNCudaExecPolicy* N_VGetKernelExecPolicy_Cuda(N_Vector x)
{
  SUNFunctionBegin(x ? x->sunctx : NULL);
  SUNErrCode err = SUN_SUCCESS;
  if (!x || !x->ops || !x->ops->nvgetvectorid || !x->content)
  {
    err = SUN_ERR_ARG_CORRUPT;
  }
  else if (N_VGetVectorID(x) != SUNDIALS_NVEC_CUDA)
  {
    err = SUN_ERR_ARG_WRONGTYPE;
  }
  if (err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL, err, SUNCTX_);
    return NULL;
  }
  return NVEC_CUDA_CONTENT(x)->stream_exec_policy;
}

SUNErrCode N_VSetKernelExecPolicy_Cuda(N_Vector x,
                                       SUNCudaExecPolicy* stream_exec_policy,
                                       SUNCudaExecPolicy* reduce_exec_policy)
{
  SUNFunctionBegin(x ? x->sunctx : NULL);
  SUNErrCode err = SUN_SUCCESS;
  if (!x || !x->ops || !x->ops->nvgetvectorid || !x->content)
  {
    err = SUN_ERR_ARG_CORRUPT;
  }
  else if (N_VGetVectorID(x) != SUNDIALS_NVEC_CUDA)
  {
    err = SUN_ERR_ARG_WRONGTYPE;
  }
  if (err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL, err, SUNCTX_);
    return err;
  }

  N_VectorContent_Cuda vc              = NVEC_CUDA_CONTENT(x);
  SUNCudaExecPolicy* new_stream_policy = NULL;
  SUNCudaExecPolicy* new_reduce_policy = NULL;

  /* Clone replacement policies before deleting the existing ones so passing
   * a borrowed policy from N_VGetKernelExecPolicy_Cuda(x) is safe. */
  try
  {
    new_stream_policy = (stream_exec_policy == NULL)
                          ? DEFAULT_STREAMING_EXECPOLICY.clone()
                          : stream_exec_policy->clone();
    new_reduce_policy = (reduce_exec_policy == NULL)
                          ? DEFAULT_REDUCTION_EXECPOLICY.clone()
                          : reduce_exec_policy->clone();
  }
  catch (...)
  {
    delete new_stream_policy;
    delete new_reduce_policy;
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL, SUN_ERR_MALLOC_FAIL,
                        SUNCTX_);
    return SUN_ERR_MALLOC_FAIL;
  }

  if (new_stream_policy == NULL || new_reduce_policy == NULL)
  {
    delete new_stream_policy;
    delete new_reduce_policy;
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL, SUN_ERR_MALLOC_FAIL,
                        SUNCTX_);
    return SUN_ERR_MALLOC_FAIL;
  }

  /* Delete the old policies */
  delete vc->stream_exec_policy;
  delete vc->reduce_exec_policy;

  vc->stream_exec_policy = new_stream_policy;
  vc->reduce_exec_policy = new_reduce_policy;

  return SUN_SUCCESS;
}

/* ----------------------------------------------------------------------------
 * Copy external array data into existing device storage
 */

SUNErrCode N_VCopyFromArray_Cuda(const sunrealtype* data,
                                SUNMemoryType source_type, N_Vector v)
{
  SUNFunctionBegin(v ? v->sunctx : NULL);
  SUNErrCode err = SUN_SUCCESS;
  if (!v || !v->ops || !v->ops->nvgetvectorid || !v->content)
  {
    err = SUN_ERR_ARG_CORRUPT;
  }
  else if (N_VGetVectorID(v) != SUNDIALS_NVEC_CUDA)
  {
    err = SUN_ERR_ARG_WRONGTYPE;
  }
  if (err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL, err, SUNCTX_);
    return err;
  }

  N_VectorContent_Cuda vc = NVEC_CUDA_CONTENT(v);
  if (!vc->mem_helper || !vc->mem_helper->ops ||
      (!vc->mem_helper->ops->copyasync && !vc->mem_helper->ops->copy) ||
      !vc->stream_exec_policy || !vc->device_data ||
      (vc->length > 0 && (!data || !vc->device_data->ptr)))
  {
    err = SUN_ERR_ARG_CORRUPT;
  }
  else if (vc->length < 0 ||
           static_cast<size_t>(vc->length) >
             std::numeric_limits<size_t>::max() / sizeof(sunrealtype) ||
           (source_type != SUNMEMTYPE_HOST && source_type != SUNMEMTYPE_PINNED &&
            source_type != SUNMEMTYPE_DEVICE && source_type != SUNMEMTYPE_UVM))
  {
    err = SUN_ERR_ARG_OUTOFRANGE;
  }
  else if (vc->device_data->type != SUNMEMTYPE_DEVICE &&
           vc->device_data->type != SUNMEMTYPE_UVM)
  {
    err = SUN_ERR_ARG_INCOMPATIBLE;
  }
  else if (nvGetPrecision_Cuda(v) != SUN_PRECISION_WORKING)
  {
    err = SUN_ERR_ARG_INCOMPATIBLE;
  }
  if (err == SUN_SUCCESS && vc->length > 0)
  {
    /* The helper consumes the descriptor during the call; only data must
     * remain alive until an asynchronous copy completes. */
    SUNMemory_ source = {const_cast<sunrealtype*>(data), source_type, SUNFALSE,
                         NVEC_CUDA_MEMSIZE(v), 1};
    err = SUNMemoryHelper_CopyAsync(vc->mem_helper, vc->device_data, &source,
                                    NVEC_CUDA_MEMSIZE(v),
                                    (void*)NVEC_CUDA_STREAM(v));
  }
  if (err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, NULL, err, SUNCTX_);
  }
  return err;
}

/* ----------------------------------------------------------------------------
 * Copy vector data to the device
 */

void N_VCopyToDevice_Cuda(N_Vector x)
{
  int copy_fail;
  size_t bytes = 0;

  if (x == NULL || x->content == NULL || NVEC_CUDA_CONTENT(x)->priv == NULL)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "Invalid CUDA vector",
                        SUN_ERR_ARG_CORRUPT, x ? x->sunctx : NULL);
    return;
  }

  N_VectorContent_Cuda vc = NVEC_CUDA_CONTENT(x);
  SUNErrCode size_err =
    cudaStorageBytes(vc->length, nvGetPrecision_Cuda(x), &bytes);
  if (size_err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Vector length is negative or overflows storage size",
                        size_err, x->sunctx);
    return;
  }
  if (bytes == 0) { return; }

  if (vc->mem_helper == NULL || vc->mem_helper->ops == NULL ||
      (!vc->mem_helper->ops->copyasync && !vc->mem_helper->ops->copy) ||
      vc->stream_exec_policy == NULL || NVEC_CUDA_STREAM(x) == NULL ||
      vc->host_data == NULL || vc->host_data->ptr == NULL ||
      vc->device_data == NULL || vc->device_data->ptr == NULL)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Cannot copy CUDA vector with NULL storage, memory "
                        "helper, or execution policy",
                        SUN_ERR_ARG_CORRUPT, x->sunctx);
    return;
  }

  copy_fail = SUNMemoryHelper_CopyAsync(vc->mem_helper, vc->device_data,
                                        vc->host_data, bytes,
                                        (void*)NVEC_CUDA_STREAM(x));

  if (copy_fail)
  {
    SUNDIALS_DEBUG_PRINT("ERROR in N_VCopyToDevice_Cuda: "
                         "SUNMemoryHelper_CopyAsync returned nonzero\n");
  }

  /* we synchronize with respect to the host, but only in this stream */
  SUNDIALS_CUDA_VERIFY(cudaStreamSynchronize(*NVEC_CUDA_STREAM(x)));
}

/* ----------------------------------------------------------------------------
 * Copy vector data from the device to the host
 */

void N_VCopyFromDevice_Cuda(N_Vector x)
{
  int copy_fail;
  size_t bytes = 0;

  if (x == NULL || x->content == NULL || NVEC_CUDA_CONTENT(x)->priv == NULL)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "Invalid CUDA vector",
                        SUN_ERR_ARG_CORRUPT, x ? x->sunctx : NULL);
    return;
  }

  N_VectorContent_Cuda vc = NVEC_CUDA_CONTENT(x);
  SUNErrCode size_err =
    cudaStorageBytes(vc->length, nvGetPrecision_Cuda(x), &bytes);
  if (size_err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Vector length is negative or overflows storage size",
                        size_err, x->sunctx);
    return;
  }
  if (bytes == 0) { return; }

  if (vc->mem_helper == NULL || vc->mem_helper->ops == NULL ||
      (!vc->mem_helper->ops->copyasync && !vc->mem_helper->ops->copy) ||
      vc->stream_exec_policy == NULL || NVEC_CUDA_STREAM(x) == NULL ||
      vc->host_data == NULL || vc->host_data->ptr == NULL ||
      vc->device_data == NULL || vc->device_data->ptr == NULL)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Cannot copy CUDA vector with NULL storage, memory "
                        "helper, or execution policy",
                        SUN_ERR_ARG_CORRUPT, x->sunctx);
    return;
  }

  copy_fail = SUNMemoryHelper_CopyAsync(vc->mem_helper, vc->host_data,
                                        vc->device_data, bytes,
                                        (void*)NVEC_CUDA_STREAM(x));

  if (copy_fail)
  {
    SUNDIALS_DEBUG_PRINT("ERROR in N_VCopyFromDevice_Cuda: "
                         "SUNMemoryHelper_CopyAsync returned nonzero\n");
  }

  /* we synchronize with respect to the host, but only in this stream */
  SUNDIALS_CUDA_VERIFY(cudaStreamSynchronize(*NVEC_CUDA_STREAM(x)));
}

/* ----------------------------------------------------------------------------
 * Function to print the a CUDA-based vector to stdout
 */

void nvPrint_Cuda(N_Vector x) { nvPrintFile_Cuda(x, stdout); }

/* ----------------------------------------------------------------------------
 * Function to print the a CUDA-based vector to outfile
 */

void nvPrintFile_Cuda(N_Vector x, FILE* outfile)
{
  sunindextype i;

  if (x == NULL || x->content == NULL || NVEC_CUDA_CONTENT(x)->priv == NULL ||
      outfile == NULL)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Cannot print CUDA vector with NULL vector or output "
                        "file",
                        SUN_ERR_ARG_CORRUPT, x ? x->sunctx : NULL);
    return;
  }

  const sunindextype length = NVEC_CUDA_CONTENT(x)->length;
  if (length < 0)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Vector length must be non-negative",
                        SUN_ERR_ARG_OUTOFRANGE, x->sunctx);
    return;
  }
  if (length == 0) { return; }

  const void* hptr = nvGetHostArrayPointerRaw_Cuda(x);
  if (hptr == NULL)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Cannot print a CUDA vector without host data",
                        SUN_ERR_ARG_CORRUPT, x->sunctx);
    return;
  }

#ifdef SUNDIALS_DEBUG_PRINTVEC
  N_VCopyFromDevice_Cuda(x);
#endif

#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
  const SUNPrecision prec = nvGetPrecision_Cuda(x);
  if (prec != SUN_PRECISION_WORKING)
  {
    for (i = 0; i < length; i++)
    {
      const size_t idx = 2 * static_cast<size_t>(i);
      switch (prec)
      {
      case SUN_PRECISION_SINGLE:
        fprintf(outfile, "% .8e\n",
                static_cast<double>(static_cast<const float*>(hptr)[i]));
        break;
      case SUN_PRECISION_DOUBLE:
        fprintf(outfile, "% .16e\n", static_cast<const double*>(hptr)[i]);
        break;
      case SUN_PRECISION_COMPLEX_SINGLE:
        fprintf(outfile, "% .8e + i% .8e\n",
                static_cast<double>(static_cast<const float*>(hptr)[idx]),
                static_cast<double>(static_cast<const float*>(hptr)[idx + 1]));
        break;
      case SUN_PRECISION_COMPLEX_DOUBLE:
        fprintf(outfile, "% .16e + i% .16e\n",
                static_cast<const double*>(hptr)[idx],
                static_cast<const double*>(hptr)[idx + 1]);
        break;
      default: break;
      }
    }
    return;
  }
#endif

  const sunrealtype* rptr = static_cast<const sunrealtype*>(hptr);
  for (i = 0; i < length; i++) { fprintf(outfile, SUN_FORMAT_E "\n", rptr[i]); }

  return;
}

/*
 * -----------------------------------------------------------------
 * implementation of vector operations
 * -----------------------------------------------------------------
 */

N_Vector nvCloneEmpty_Cuda(N_Vector w)
{
  N_Vector v;

  if (w == NULL || w->content == NULL || NVEC_CUDA_CONTENT(w)->priv == NULL)
  {
    return (NULL);
  }
  if (cudaStorageBytes(NVEC_CUDA_CONTENT(w)->length, nvGetPrecision_Cuda(w),
                       NULL) != SUN_SUCCESS)
  {
    return (NULL);
  }

  /* Create vector */
  v = NULL;
  v = N_VNewEmpty_Cuda(w->sunctx);
  if (v == NULL) { return (NULL); }

  /* Attach operations */
  if (N_VCopyOps(w, v))
  {
    N_VDestroy(v);
    return (NULL);
  }

  /* Set content */
  NVEC_CUDA_CONTENT(v)->length          = NVEC_CUDA_CONTENT(w)->length;
  NVEC_CUDA_PRIVATE(v)->use_managed_mem = NVEC_CUDA_PRIVATE(w)->use_managed_mem;
  NVEC_CUDA_PRIVATE(v)->precision       = NVEC_CUDA_PRIVATE(w)->precision;

  return (v);
}

#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
static N_Vector nvCloneWithPrecision_Cuda(N_Vector w, SUNPrecision precision)
{
  if (w == NULL || w->content == NULL || NVEC_CUDA_CONTENT(w)->priv == NULL)
  {
    return NULL;
  }
  if (!cudaIsCompiledPrecision(precision))
  {
    cudaReportUncompiledPrecision(precision, __func__, w->sunctx);
    return NULL;
  }

  N_VectorContent_Cuda wc = NVEC_CUDA_CONTENT(w);
  if (wc->mem_helper == NULL || wc->stream_exec_policy == NULL ||
      wc->reduce_exec_policy == NULL)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Cannot clone CUDA vector with uninitialized memory "
                        "helper or execution policy",
                        SUN_ERR_ARG_CORRUPT, w->sunctx);
    return NULL;
  }

  SUNErrCode size_err = cudaStorageBytes(wc->length, precision, NULL);
  if (size_err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Vector length is negative or overflows storage size",
                        size_err, w->sunctx);
    return NULL;
  }

  N_Vector v = nvCloneEmpty_Cuda(w);
  if (v == NULL) { return NULL; }

  NVEC_CUDA_PRIVATE(v)->precision  = precision;
  NVEC_CUDA_MEMHELP(v)             = SUNMemoryHelper_Clone(wc->mem_helper);
  NVEC_CUDA_CONTENT(v)->own_helper = SUNTRUE;
  if (NVEC_CUDA_MEMHELP(v) == NULL)
  {
    N_VDestroy(v);
    return NULL;
  }

  NVEC_CUDA_CONTENT(v)->stream_exec_policy = wc->stream_exec_policy->clone();
  NVEC_CUDA_CONTENT(v)->reduce_exec_policy = wc->reduce_exec_policy->clone();
  if (NVEC_CUDA_CONTENT(v)->stream_exec_policy == NULL ||
      NVEC_CUDA_CONTENT(v)->reduce_exec_policy == NULL || AllocateData(v))
  {
    N_VDestroy(v);
    return NULL;
  }

  return v;
}
#endif

N_Vector nvClone_Cuda(N_Vector w)
{
  N_Vector v;

  if (w == NULL || w->content == NULL || NVEC_CUDA_CONTENT(w)->priv == NULL)
  {
    return (NULL);
  }

  N_VectorContent_Cuda wc = NVEC_CUDA_CONTENT(w);
  if (wc->mem_helper == NULL || wc->stream_exec_policy == NULL ||
      wc->reduce_exec_policy == NULL)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Cannot clone CUDA vector with uninitialized memory "
                        "helper or execution policy",
                        SUN_ERR_ARG_CORRUPT, w->sunctx);
    return (NULL);
  }

  SUNErrCode size_err =
    cudaStorageBytes(wc->length, nvGetPrecision_Cuda(w), NULL);
  if (size_err != SUN_SUCCESS)
  {
    SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                        "Vector length is negative or overflows storage size",
                        size_err, w->sunctx);
    return (NULL);
  }

  v = NULL;
  v = nvCloneEmpty_Cuda(w);
  if (v == NULL) { return (NULL); }

  NVEC_CUDA_MEMHELP(v)             = SUNMemoryHelper_Clone(wc->mem_helper);
  NVEC_CUDA_CONTENT(v)->own_helper = SUNTRUE;
  if (NVEC_CUDA_MEMHELP(v) == NULL)
  {
    SUNDIALS_DEBUG_PRINT(
      "ERROR in nvClone_Cuda: SUNMemoryHelper_Clone returned NULL\n");
    N_VDestroy(v);
    return (NULL);
  }

  NVEC_CUDA_CONTENT(v)->stream_exec_policy = wc->stream_exec_policy->clone();
  NVEC_CUDA_CONTENT(v)->reduce_exec_policy = wc->reduce_exec_policy->clone();
  if (NVEC_CUDA_CONTENT(v)->stream_exec_policy == NULL ||
      NVEC_CUDA_CONTENT(v)->reduce_exec_policy == NULL)
  {
    N_VDestroy(v);
    return (NULL);
  }

  if (AllocateData(v))
  {
    SUNDIALS_DEBUG_PRINT(
      "ERROR in nvClone_Cuda: AllocateData returned nonzero\n");
    N_VDestroy(v);
    return (NULL);
  }

  return (v);
}

void nvDestroy_Cuda(N_Vector v)
{
  N_VectorContent_Cuda vc;
  N_PrivateVectorContent_Cuda vcp;

  if (v == NULL) { return; }

  /* free ops structure */
  if (v->ops != NULL)
  {
    free(v->ops);
    v->ops = NULL;
  }

  /* extract content */
  vc = NVEC_CUDA_CONTENT(v);
  if (vc == NULL)
  {
    free(v);
    v = NULL;
    return;
  }

  vcp = (N_PrivateVectorContent_Cuda)vc->priv;

  /* free items in content (including reusable reduction scratch) */
  if (NVEC_CUDA_MEMHELP(v))
  {
    void* queue = cudaQueueOrNull(v);
    if (vc->mem_helper->ops && vc->mem_helper->ops->dealloc)
    {
      if (vcp != NULL)
      {
        void* rqueue =
          vc->reduce_exec_policy && vc->reduce_exec_policy->stream()
            ? static_cast<void*>(
                const_cast<cudaStream_t*>(vc->reduce_exec_policy->stream()))
            : queue;
        for (int s = 0; s < 2; ++s)
        {
          if (vcp->scratch[s] != NULL)
          {
            SUNMemoryHelper_Dealloc(NVEC_CUDA_MEMHELP(v), vcp->scratch[s],
                                    rqueue);
            vcp->scratch[s]       = NULL;
            vcp->scratch_bytes[s] = 0;
          }
        }
      }
      SUNMemoryHelper_Dealloc(NVEC_CUDA_MEMHELP(v), vc->host_data, queue);
      vc->host_data = NULL;
      SUNMemoryHelper_Dealloc(NVEC_CUDA_MEMHELP(v), vc->device_data, queue);
      vc->device_data = NULL;
    }
    if (vc->own_helper) { SUNMemoryHelper_Destroy(vc->mem_helper); }
    vc->mem_helper = NULL;
  }

  /* free private content */
  if (vcp != NULL)
  {
    free(vcp);
    vc->priv = NULL;
  }

  /* we can delete the exec policies now that we are done with the streams */
  delete vc->stream_exec_policy;
  vc->stream_exec_policy = NULL;
  delete vc->reduce_exec_policy;
  vc->reduce_exec_policy = NULL;

  /* free content struct */
  free(vc);

  /* free vector */
  free(v);

  return;
}


/*
 * -----------------------------------------------------------------
 * OPTIONAL XBraid interface operations
 * -----------------------------------------------------------------
 */

SUNErrCode nvBufSize_Cuda(N_Vector x, sunindextype* size)
{
  if (x == NULL || x->content == NULL || NVEC_CUDA_CONTENT(x)->priv == NULL ||
      size == NULL)
  {
    return SUN_ERR_ARG_CORRUPT;
  }

  size_t bytes = 0;
  SUNErrCode err =
    cudaStorageBytes(NVEC_CUDA_CONTENT(x)->length, nvGetPrecision_Cuda(x),
                     &bytes);
  if (err != SUN_SUCCESS) { return err; }
  if (static_cast<std::uintmax_t>(bytes) >
      static_cast<std::uintmax_t>(std::numeric_limits<sunindextype>::max()))
  {
    return SUN_ERR_ARG_OUTOFRANGE;
  }

  *size = static_cast<sunindextype>(bytes);
  return SUN_SUCCESS;
}

SUNErrCode nvBufPack_Cuda(N_Vector x, void* buf)
{
  int copy_fail = 0;
  cudaError_t cuerr;

  if (x == NULL || x->content == NULL || NVEC_CUDA_CONTENT(x)->priv == NULL)
  {
    return SUN_ERR_ARG_CORRUPT;
  }

  N_VectorContent_Cuda vc = NVEC_CUDA_CONTENT(x);
  size_t bytes            = 0;
  SUNErrCode err =
    cudaStorageBytes(vc->length, nvGetPrecision_Cuda(x), &bytes);
  if (err != SUN_SUCCESS) { return err; }

  if (vc->mem_helper == NULL || vc->mem_helper->ops == NULL ||
      (!vc->mem_helper->ops->copyasync && !vc->mem_helper->ops->copy) ||
      vc->mem_helper->ops->dealloc == NULL ||
      vc->stream_exec_policy == NULL || NVEC_CUDA_STREAM(x) == NULL)
  {
    return SUN_ERR_ARG_CORRUPT;
  }

  if (vc->length == 0) { return SUN_SUCCESS; }

  if (buf == NULL || vc->device_data == NULL || vc->device_data->ptr == NULL)
  {
    return SUN_ERR_ARG_CORRUPT;
  }

  SUNMemory buf_mem = SUNMemoryHelper_Wrap(vc->mem_helper, buf,
                                           SUNMEMTYPE_HOST);
  if (buf_mem == NULL) { return SUN_ERR_MALLOC_FAIL; }

  void* queue = (void*)NVEC_CUDA_STREAM(x);
  copy_fail = SUNMemoryHelper_CopyAsync(vc->mem_helper, buf_mem,
                                        vc->device_data, bytes, queue);

  /* we synchronize with respect to the host, but only in this stream */
  cuerr = cudaStreamSynchronize(*NVEC_CUDA_STREAM(x));

  SUNMemoryHelper_Dealloc(vc->mem_helper, buf_mem, queue);

  if (!SUNDIALS_CUDA_VERIFY(cuerr) || copy_fail) { return SUN_ERR_GENERIC; }
  else { return SUN_SUCCESS; }
}

SUNErrCode nvBufUnpack_Cuda(N_Vector x, void* buf)
{
  int copy_fail = 0;
  cudaError_t cuerr;

  if (x == NULL || x->content == NULL || NVEC_CUDA_CONTENT(x)->priv == NULL)
  {
    return SUN_ERR_ARG_CORRUPT;
  }

  N_VectorContent_Cuda vc = NVEC_CUDA_CONTENT(x);
  size_t bytes            = 0;
  SUNErrCode err =
    cudaStorageBytes(vc->length, nvGetPrecision_Cuda(x), &bytes);
  if (err != SUN_SUCCESS) { return err; }

  if (vc->mem_helper == NULL || vc->mem_helper->ops == NULL ||
      (!vc->mem_helper->ops->copyasync && !vc->mem_helper->ops->copy) ||
      vc->mem_helper->ops->dealloc == NULL ||
      vc->stream_exec_policy == NULL || NVEC_CUDA_STREAM(x) == NULL)
  {
    return SUN_ERR_ARG_CORRUPT;
  }

  if (vc->length == 0) { return SUN_SUCCESS; }

  if (buf == NULL || vc->device_data == NULL || vc->device_data->ptr == NULL)
  {
    return SUN_ERR_ARG_CORRUPT;
  }

  SUNMemory buf_mem = SUNMemoryHelper_Wrap(vc->mem_helper, buf,
                                           SUNMEMTYPE_HOST);
  if (buf_mem == NULL) { return SUN_ERR_MALLOC_FAIL; }

  void* queue = (void*)NVEC_CUDA_STREAM(x);
  copy_fail = SUNMemoryHelper_CopyAsync(vc->mem_helper, vc->device_data,
                                        buf_mem, bytes, queue);

  /* we synchronize with respect to the host, but only in this stream */
  cuerr = cudaStreamSynchronize(*NVEC_CUDA_STREAM(x));

  SUNMemoryHelper_Dealloc(vc->mem_helper, buf_mem, queue);

  if (!SUNDIALS_CUDA_VERIFY(cuerr) || copy_fail) { return SUN_ERR_GENERIC; }
  else { return SUN_SUCCESS; }
}

/*
 * -----------------------------------------------------------------
 * Enable / Disable fused and vector array operations
 * -----------------------------------------------------------------
 */

#ifdef SUNDIALS_NVECTOR_CUDA_MULTI_FORMAT
/* Generic fallbacks cannot preflight mixed arrays or accumulate before a
   narrow store. Keep guarded callbacks even when fast fused ops are disabled. */
#define CUDA_FUSED_OPTION(name) (tf ? name##_Cuda : name##_CudaFallback)
#else
#define CUDA_FUSED_OPTION(name) (tf ? name##_Cuda : NULL)
#endif

SUNErrCode N_VEnableFusedOps_Cuda(N_Vector v, sunbooleantype tf)
{
  /* check that vector is non-NULL */
  if (v == NULL) { return SUN_ERR_GENERIC; }

  /* check that ops structure is non-NULL */
  if (v->ops == NULL) { return SUN_ERR_GENERIC; }

  /* fused vector operations */
  v->ops->nvlinearcombination = CUDA_FUSED_OPTION(nvLinearCombination);
  v->ops->nvscaleaddmulti     = CUDA_FUSED_OPTION(nvScaleAddMulti);
  v->ops->nvdotprodmulti      = CUDA_FUSED_OPTION(nvDotProdMulti);
  /* vector array operations */
  v->ops->nvlinearsumvectorarray = CUDA_FUSED_OPTION(nvLinearSumVectorArray);
  v->ops->nvscalevectorarray     = CUDA_FUSED_OPTION(nvScaleVectorArray);
  v->ops->nvconstvectorarray     = CUDA_FUSED_OPTION(nvConstVectorArray);
  v->ops->nvwrmsnormvectorarray  = CUDA_FUSED_OPTION(nvWrmsNormVectorArray);
  v->ops->nvwrmsnormmaskvectorarray =
    CUDA_FUSED_OPTION(nvWrmsNormMaskVectorArray);
  v->ops->nvscaleaddmultivectorarray =
    CUDA_FUSED_OPTION(nvScaleAddMultiVectorArray);
  v->ops->nvlinearcombinationvectorarray =
    CUDA_FUSED_OPTION(nvLinearCombinationVectorArray);
  /* single buffer reduction operations */
  v->ops->nvdotprodmultilocal = CUDA_FUSED_OPTION(nvDotProdMulti);

  /* return success */
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableLinearCombination_Cuda(N_Vector v, sunbooleantype tf)
{
  if (v == NULL) { return SUN_ERR_GENERIC; }
  if (v->ops == NULL) { return SUN_ERR_GENERIC; }
  v->ops->nvlinearcombination = CUDA_FUSED_OPTION(nvLinearCombination);
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableScaleAddMulti_Cuda(N_Vector v, sunbooleantype tf)
{
  if (v == NULL) { return SUN_ERR_GENERIC; }
  if (v->ops == NULL) { return SUN_ERR_GENERIC; }
  v->ops->nvscaleaddmulti = CUDA_FUSED_OPTION(nvScaleAddMulti);
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableDotProdMulti_Cuda(N_Vector v, sunbooleantype tf)
{
  if (v == NULL) { return SUN_ERR_GENERIC; }
  if (v->ops == NULL) { return SUN_ERR_GENERIC; }
  v->ops->nvdotprodmulti      = CUDA_FUSED_OPTION(nvDotProdMulti);
  v->ops->nvdotprodmultilocal = CUDA_FUSED_OPTION(nvDotProdMulti);
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableLinearSumVectorArray_Cuda(N_Vector v, sunbooleantype tf)
{
  if (v == NULL) { return SUN_ERR_GENERIC; }
  if (v->ops == NULL) { return SUN_ERR_GENERIC; }
  v->ops->nvlinearsumvectorarray = CUDA_FUSED_OPTION(nvLinearSumVectorArray);
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableScaleVectorArray_Cuda(N_Vector v, sunbooleantype tf)
{
  if (v == NULL) { return SUN_ERR_GENERIC; }
  if (v->ops == NULL) { return SUN_ERR_GENERIC; }
  v->ops->nvscalevectorarray = CUDA_FUSED_OPTION(nvScaleVectorArray);
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableConstVectorArray_Cuda(N_Vector v, sunbooleantype tf)
{
  if (v == NULL) { return SUN_ERR_GENERIC; }
  if (v->ops == NULL) { return SUN_ERR_GENERIC; }
  v->ops->nvconstvectorarray = CUDA_FUSED_OPTION(nvConstVectorArray);
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableWrmsNormVectorArray_Cuda(N_Vector v, sunbooleantype tf)
{
  if (v == NULL) { return SUN_ERR_GENERIC; }
  if (v->ops == NULL) { return SUN_ERR_GENERIC; }
  v->ops->nvwrmsnormvectorarray = CUDA_FUSED_OPTION(nvWrmsNormVectorArray);
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableWrmsNormMaskVectorArray_Cuda(N_Vector v, sunbooleantype tf)
{
  if (v == NULL) { return SUN_ERR_GENERIC; }
  if (v->ops == NULL) { return SUN_ERR_GENERIC; }
  v->ops->nvwrmsnormmaskvectorarray =
    CUDA_FUSED_OPTION(nvWrmsNormMaskVectorArray);
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableScaleAddMultiVectorArray_Cuda(N_Vector v, sunbooleantype tf)
{
  if (v == NULL) { return SUN_ERR_GENERIC; }
  if (v->ops == NULL) { return SUN_ERR_GENERIC; }
  v->ops->nvscaleaddmultivectorarray =
    CUDA_FUSED_OPTION(nvScaleAddMultiVectorArray);
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableLinearCombinationVectorArray_Cuda(N_Vector v,
                                                      sunbooleantype tf)
{
  if (v == NULL) { return SUN_ERR_GENERIC; }
  if (v->ops == NULL) { return SUN_ERR_GENERIC; }
  v->ops->nvlinearcombinationvectorarray =
    CUDA_FUSED_OPTION(nvLinearCombinationVectorArray);
  return SUN_SUCCESS;
}

#undef CUDA_FUSED_OPTION

} // extern "C"

/*
 * Private helper functions.
 */

static int AllocateData(N_Vector v)
{
  int alloc_fail                  = 0;
  N_VectorContent_Cuda vc         = NVEC_CUDA_CONTENT(v);
  N_PrivateVectorContent_Cuda vcp = NVEC_CUDA_PRIVATE(v);
  size_t bytes                    = 0;

  SUNErrCode size_err =
    cudaStorageBytes(vc->length, nvGetPrecision_Cuda(v), &bytes);
  if (size_err != SUN_SUCCESS) { return size_err; }
  if (bytes == 0) { return SUN_SUCCESS; }

  if (vc->mem_helper == NULL || vc->stream_exec_policy == NULL ||
      NVEC_CUDA_STREAM(v) == NULL)
  {
    return SUN_ERR_ARG_CORRUPT;
  }

  void* queue = (void*)NVEC_CUDA_STREAM(v);

  if (vcp->use_managed_mem)
  {
    alloc_fail = SUNMemoryHelper_Alloc(vc->mem_helper, &(vc->device_data),
                                       bytes, SUNMEMTYPE_UVM, queue);
    if (alloc_fail || vc->device_data == NULL)
    {
      SUNDIALS_DEBUG_PRINT("ERROR in AllocateData: SUNMemoryHelper_Alloc "
                           "failed for SUNMEMTYPE_UVM\n");
      return SUN_ERR_GENERIC;
    }
    vc->host_data = SUNMemoryHelper_Alias(vc->mem_helper, vc->device_data);
    if (vc->host_data == NULL)
    {
      SUNDIALS_DEBUG_PRINT("ERROR in AllocateData: SUNMemoryHelper_Alias "
                           "failed for SUNMEMTYPE_UVM\n");
      return SUN_ERR_GENERIC;
    }
  }
  else
  {
    alloc_fail = SUNMemoryHelper_Alloc(vc->mem_helper, &(vc->host_data), bytes,
                                       SUNMEMTYPE_HOST, queue);
    if (alloc_fail || vc->host_data == NULL)
    {
      SUNDIALS_DEBUG_PRINT("ERROR in AllocateData: SUNMemoryHelper_Alloc "
                           "failed to alloc SUNMEMTYPE_HOST\n");
      return SUN_ERR_GENERIC;
    }

    alloc_fail = SUNMemoryHelper_Alloc(vc->mem_helper, &(vc->device_data),
                                       bytes, SUNMEMTYPE_DEVICE, queue);
    if (alloc_fail || vc->device_data == NULL)
    {
      SUNDIALS_DEBUG_PRINT("ERROR in AllocateData: SUNMemoryHelper_Alloc "
                           "failed to alloc SUNMEMTYPE_DEVICE\n");
      return SUN_ERR_GENERIC;
    }
  }

  return SUN_SUCCESS;
}


/* Deprecated concrete operation wrappers */

extern "C" {

void N_VAbs_Cuda(N_Vector x, N_Vector z) { nvAbs_Cuda(x, z); }

void N_VAddConst_Cuda(N_Vector x, sunrealtype b, N_Vector z)
{
  nvAddConst_Cuda(x, b, z);
}

SUNErrCode N_VBufPack_Cuda(N_Vector x, void* buf)
{
  return nvBufPack_Cuda(x, buf);
}

SUNErrCode N_VBufSize_Cuda(N_Vector x, sunindextype* size)
{
  return nvBufSize_Cuda(x, size);
}

SUNErrCode N_VBufUnpack_Cuda(N_Vector x, void* buf)
{
  return nvBufUnpack_Cuda(x, buf);
}

N_Vector N_VCloneEmpty_Cuda(N_Vector w) { return nvCloneEmpty_Cuda(w); }

N_Vector N_VClone_Cuda(N_Vector w) { return nvClone_Cuda(w); }

void N_VCompare_Cuda(sunrealtype c, N_Vector x, N_Vector z)
{
  nvCompare_Cuda(c, x, z);
}

SUNErrCode N_VConstVectorArray_Cuda(int nvec, sunrealtype c, N_Vector* Z)
{
  return nvConstVectorArray_Cuda(nvec, c, Z);
}

void N_VConst_Cuda(sunrealtype c, N_Vector z) { nvConst_Cuda(c, z); }

sunbooleantype N_VConstrMask_Cuda(N_Vector c, N_Vector x, N_Vector m)
{
  return nvConstrMask_Cuda(c, x, m);
}

void N_VDestroy_Cuda(N_Vector v) { nvDestroy_Cuda(v); }

void N_VDiv_Cuda(N_Vector x, N_Vector y, N_Vector z) { nvDiv_Cuda(x, y, z); }

SUNErrCode N_VDotProdMulti_Cuda(int nvec, N_Vector x, N_Vector* Y,
                                sunrealtype* dotprods)
{
  return nvDotProdMulti_Cuda(nvec, x, Y, dotprods);
}

SUNErrCode N_VDotProdReal_Cuda(N_Vector x, N_Vector y, sunrealtype* result)
{
  return nvDotProdReal_Cuda(x, y, result);
}

sunbooleantype N_VInvTest_Cuda(N_Vector x, N_Vector z)
{
  return nvInvTest_Cuda(x, z);
}

void N_VInv_Cuda(N_Vector x, N_Vector z) { nvInv_Cuda(x, z); }

sunrealtype N_VL1Norm_Cuda(N_Vector x) { return nvL1Norm_Cuda(x); }

SUNErrCode N_VLinearCombinationVectorArray_Cuda(int nvec, int nsum,
                                                sunrealtype* c, N_Vector** X,
                                                N_Vector* Z)
{
  return nvLinearCombinationVectorArray_Cuda(nvec, nsum, c, X, Z);
}

SUNErrCode N_VLinearCombination_Cuda(int nvec, sunrealtype* c, N_Vector* X,
                                     N_Vector Z)
{
  return nvLinearCombination_Cuda(nvec, c, X, Z);
}

SUNErrCode N_VLinearSumVectorArray_Cuda(int nvec, sunrealtype a, N_Vector* X,
                                        sunrealtype b, N_Vector* Y, N_Vector* Z)
{
  return nvLinearSumVectorArray_Cuda(nvec, a, X, b, Y, Z);
}

void N_VLinearSum_Cuda(sunrealtype a, N_Vector x, sunrealtype b, N_Vector y,
                       N_Vector z)
{
  nvLinearSum_Cuda(a, x, b, y, z);
}

sunrealtype N_VMaxNorm_Cuda(N_Vector x) { return nvMaxNorm_Cuda(x); }

sunrealtype N_VMinQuotient_Cuda(N_Vector num, N_Vector denom)
{
  return nvMinQuotient_Cuda(num, denom);
}

sunrealtype N_VMin_Cuda(N_Vector x) { return nvMin_Cuda(x); }

void N_VPrintFile_Cuda(N_Vector v, FILE* outfile)
{
  nvPrintFile_Cuda(v, outfile);
}

void N_VPrint_Cuda(N_Vector v) { nvPrint_Cuda(v); }

void N_VProd_Cuda(N_Vector x, N_Vector y, N_Vector z) { nvProd_Cuda(x, y, z); }

SUNErrCode N_VScaleAddMultiVectorArray_Cuda(int nvec, int nsum, sunrealtype* a,
                                            N_Vector* X, N_Vector** Y,
                                            N_Vector** Z)
{
  return nvScaleAddMultiVectorArray_Cuda(nvec, nsum, a, X, Y, Z);
}

SUNErrCode N_VScaleAddMulti_Cuda(int nvec, sunrealtype* c, N_Vector X,
                                 N_Vector* Y, N_Vector* Z)
{
  return nvScaleAddMulti_Cuda(nvec, c, X, Y, Z);
}

SUNErrCode N_VScaleVectorArray_Cuda(int nvec, sunrealtype* c, N_Vector* X,
                                    N_Vector* Z)
{
  return nvScaleVectorArray_Cuda(nvec, c, X, Z);
}

void N_VScale_Cuda(sunrealtype c, N_Vector x, N_Vector z)
{
  nvScale_Cuda(c, x, z);
}

void N_VSetDeviceArrayPointer_Cuda(sunrealtype* d_vdata_1d, N_Vector v)
{
  N_VSetDeviceArrayPointer(d_vdata_1d, v);
}

void N_VSetHostArrayPointer_Cuda(sunrealtype* h_vdata_1d, N_Vector v)
{
  N_VSetArrayPointer(h_vdata_1d, v);
}

sunrealtype N_VWL2Norm_Cuda(N_Vector x, N_Vector w)
{
  return nvWL2Norm_Cuda(x, w);
}

sunrealtype N_VWSqrSumLocal_Cuda(N_Vector x, N_Vector w)
{
  return nvWSqrSumLocal_Cuda(x, w);
}

sunrealtype N_VWSqrSumMaskLocal_Cuda(N_Vector x, N_Vector w, N_Vector id)
{
  return nvWSqrSumMaskLocal_Cuda(x, w, id);
}

SUNErrCode N_VWrmsNormMaskVectorArray_Cuda(int nvec, N_Vector* X, N_Vector* W,
                                           N_Vector id, sunrealtype* nrm)
{
  return nvWrmsNormMaskVectorArray_Cuda(nvec, X, W, id, nrm);
}

sunrealtype N_VWrmsNormMask_Cuda(N_Vector x, N_Vector w, N_Vector id)
{
  return nvWrmsNormMask_Cuda(x, w, id);
}

SUNErrCode N_VWrmsNormVectorArray_Cuda(int nvec, N_Vector* X, N_Vector* W,
                                       sunrealtype* nrm)
{
  return nvWrmsNormVectorArray_Cuda(nvec, X, W, nrm);
}

sunrealtype N_VWrmsNorm_Cuda(N_Vector x, N_Vector w)
{
  return nvWrmsNorm_Cuda(x, w);
}

} // extern "C"
