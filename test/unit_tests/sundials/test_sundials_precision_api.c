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
 * -----------------------------------------------------------------*/

#include <stdio.h>
#include <stdlib.h>

#include <nvector/nvector_serial.h>
#include <string.h>

#include "sundials_precision_impl.h"
#include <sundials/sundials_errors.h>
#include <sundials/sundials_math.h>
#include <sundials/sundials_nvector_senswrapper.h>
#include <sunmatrix/sunmatrix_band.h>
#include <sunmatrix/sunmatrix_dense.h>
#include <sunmatrix/sunmatrix_sparse.h>

#define CHECK(condition)                                              \
  do {                                                                \
    if (!(condition))                                                 \
    {                                                                 \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
      return 1;                                                       \
    }                                                                 \
  }                                                                   \
  while (0)

int check_precision_api_cpp(N_Vector v, void* host, void* device);
int check_matrix_precision_api_cpp(SUNMatrix A, void* expected);

struct captured_err
{
  char msg[256];
};

static void capture_err_handler(int line, const char* func, const char* file,
                                const char* msg, SUNErrCode err_code,
                                void* err_user_data, SUNContext sunctx)
{
  (void)line;
  (void)func;
  (void)file;
  (void)err_code;
  (void)sunctx;
  struct captured_err* cap = (struct captured_err*)err_user_data;
  if (cap && msg)
  {
    snprintf(cap->msg, sizeof(cap->msg), "%s", msg);
  }
}

#if defined(SUNDIALS_SINGLE_PRECISION) && defined(SUNDIALS_SCALAR_TYPE_REAL)
typedef double alternate_real;
#define ALTERNATE_PRECISION SUN_PRECISION_DOUBLE
#else
typedef float alternate_real;
#define ALTERNATE_PRECISION SUN_PRECISION_SINGLE
#endif

static int test_legacy(SUNContext ctx)
{
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  sunscalartype data[] = {SUN_CCONST(2.0, 3.0), SUN_CCONST(-4.0, 1.0)};
#else
#if !defined(WIN32) && !defined(_WIN32)
  /* Real C builds must not pull in <complex.h> and define the macro I. */
  int I = 7;
  CHECK(I == 7);
#endif
  sunscalartype data[] = {2, -4};
#endif
  N_Vector v = N_VMakeWithPrecision_Serial(2, SUN_PRECISION_WORKING, data, ctx);
  SUNMatrix A = SUNDenseMatrix(1, 2, ctx);
  CHECK(v && A);
  CHECK(N_VGetPrecision(v) == SUN_PRECISION_WORKING);
  CHECK(SUNMatGetPrecision(A) == SUN_PRECISION_WORKING);
  CHECK(N_VSupportsPrecision(v, SUN_PRECISION_WORKING) == SUNTRUE);
  CHECK(N_VSupportsPrecision(v, SUN_PRECISION_NONE) == SUNFALSE);
  CHECK(N_VSupportsPrecision(v, SUN_PRECISION_COMPOSITE) == SUNFALSE);
  CHECK(N_VSupportsPrecision(v, SUN_PRECISION_USER_MIN + 77) == SUNFALSE);
  CHECK(N_VSupportsPrecision(NULL, SUN_PRECISION_WORKING) == SUNFALSE);
  CHECK(SUNMatSupportsPrecision(A, SUN_PRECISION_WORKING) == SUNTRUE);
  CHECK(SUNMatSupportsPrecision(A, SUN_PRECISION_NONE) == SUNFALSE);
  CHECK(SUNMatSupportsPrecision(A, SUN_PRECISION_COMPOSITE) == SUNFALSE);
  CHECK(SUNMatSupportsPrecision(A, SUN_PRECISION_USER_MIN + 77) == SUNFALSE);
  CHECK(SUNMatSupportsPrecision(NULL, SUN_PRECISION_WORKING) == SUNFALSE);
  /* A working-format vector fits the scalar domain in either build; the
     query checks the domain only, so NULL fits too. */
  CHECK(N_VSupportsScalar(v) && N_VSupportsScalar(NULL));
  CHECK(N_VGetArrayPointerRaw(v) == N_VGetArrayPointer(v));
  CHECK(N_VGetDeviceArrayPointerRaw(v) == NULL);
  CHECK(SUNMatGetDataRaw(A) == SUNDenseMatrix_Data(A));
  CHECK(N_VSetDeviceArrayPointerRaw(data, v) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_NOT_IMPLEMENTED);

  sunscalartype replacement[2];
  CHECK(N_VSetArrayPointerRaw(replacement, v) == SUN_SUCCESS);
  CHECK(N_VGetArrayPointer(v) == replacement);
  CHECK(N_VSetArrayPointerRaw(data, v) == SUN_SUCCESS);

  N_Vector w  = N_VCloneWithPrecision(v, SUN_PRECISION_WORKING);
  SUNMatrix B = SUNMatCloneWithPrecision(A, SUN_PRECISION_WORKING);
  CHECK(w && w != v && N_VGetLength(w) == 2);
  CHECK(B && B != A && SUNDenseMatrix_Rows(B) == 1 &&
        SUNDenseMatrix_Columns(B) == 2);
  CHECK(N_VGetPrecision(w) == SUN_PRECISION_WORKING);
  CHECK(SUNMatGetPrecision(B) == SUN_PRECISION_WORKING);
  sunscalartype* wdata = N_VGetArrayPointer(w);
  sunscalartype* adata = SUNDenseMatrix_Data(A);
  sunscalartype* bdata = SUNDenseMatrix_Data(B);
  CHECK(wdata && wdata != data && bdata && bdata != adata);
  for (int i = 0; i < 2; ++i)
  {
    adata[i] = data[i];
    wdata[i] = bdata[i] = 0;
  }
  CHECK(N_VConvert(v, w) == SUN_SUCCESS);
  CHECK(SUNMatConvert(A, B) == SUN_SUCCESS);
  /* Mismatched shapes must fail before the destination changes, in both
     directions, even when optional error checks are off. */
  SUNMatrix larger = SUNDenseMatrix(2, 2, ctx);
  CHECK(larger);
  SUNDenseMatrix_Data(larger)[0] = 42;
  CHECK(SUNMatConvert(A, larger) == SUN_ERR_ARG_DIMSMISMATCH);
  CHECK(SUNDenseMatrix_Data(larger)[0] == 42);
  CHECK(SUNMatConvert(larger, B) == SUN_ERR_ARG_DIMSMISMATCH);
  (void)SUNContext_GetLastError(ctx);
  SUNMatDestroy(larger);
  for (int i = 0; i < 2; ++i)
  {
    CHECK(wdata[i] == data[i]);
    CHECK(bdata[i] == data[i]);
  }
  CHECK(N_VCloneWithPrecision(v, SUN_PRECISION_HALF) == NULL);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(SUNMatCloneWithPrecision(A, SUN_PRECISION_HALF) == NULL);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VMakeWithPrecision_Serial(2, SUN_PRECISION_HALF, data, ctx) == NULL);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);

  N_VDestroy(w);
  N_VDestroy(v);
  SUNMatDestroy(B);
  SUNMatDestroy(A);
  return 0;
}

struct vector_content
{
  SUNPrecision precision;
  void* host;
  void* device;
  N_Vector expected_source;
  SUNPrecision requested;
  int real_dot_calls;
};

static SUNPrecision vector_precision(N_Vector v)
{
  return ((struct vector_content*)v->content)->precision;
}

static sunbooleantype vector_supports_precision(N_Vector v, SUNPrecision p)
{
  (void)v;
  return (p == SUN_PRECISION_SINGLE || p == SUN_PRECISION_COMPLEX_DOUBLE)
           ? SUNTRUE
           : SUNFALSE;
}

static void* get_host(N_Vector v)
{
  return ((struct vector_content*)v->content)->host;
}

static void* get_device(N_Vector v)
{
  return ((struct vector_content*)v->content)->device;
}

static SUNErrCode set_host(void* data, N_Vector v)
{
  ((struct vector_content*)v->content)->host = data;
  return SUN_SUCCESS;
}

static SUNErrCode set_device(void* data, N_Vector v)
{
  ((struct vector_content*)v->content)->device = data;
  return SUN_SUCCESS;
}

static sunscalartype* get_legacy_host(N_Vector v) { return get_host(v); }

static sunscalartype* get_legacy_device(N_Vector v) { return get_device(v); }

static void set_legacy_host(sunscalartype* data, N_Vector v)
{
  set_host(data, v);
}

static void set_legacy_device(sunscalartype* data, N_Vector v)
{
  set_device(data, v);
}

static N_Vector clone_vector(N_Vector v, SUNPrecision precision)
{
  ((struct vector_content*)v->content)->requested = precision;
  return N_VNewEmpty(v->sunctx);
}

static SUNErrCode convert_vector(N_Vector source, N_Vector destination)
{
  struct vector_content* dst = destination->content;
  if (source != dst->expected_source) { return SUN_ERR_ARG_CORRUPT; }
  *(alternate_real*)dst->host =
    (alternate_real)SUN_REAL(N_VGetArrayPointer(source)[0]);
  return SUN_SUCCESS;
}

static sunindextype vector_length(N_Vector v)
{
  (void)v;
  return 1;
}

static SUNErrCode real_dot(N_Vector x, N_Vector y, sunrealtype* result)
{
  (void)x;
  ++((struct vector_content*)y->content)->real_dot_calls;
  *result = SUN_RCONST(6.25);
  return SUN_SUCCESS;
}

static int test_dot_fallback(N_Vector v, N_Vector w)
{
  struct vector_content x  = {.precision = ALTERNATE_PRECISION};
  struct vector_content* y = w->content;
  v->content               = &x;
  y->precision             = ALTERNATE_PRECISION;

  /* Real storage can supply the scalar result exactly even in a complex build. */
  sunscalartype dot = 0;
  CHECK(N_VDotProd(v, w, &dot) == SUN_SUCCESS);
  CHECK(SUN_REAL(dot) == SUN_RCONST(6.25) && SUN_IMAG(dot) == 0);
  CHECK(y->real_dot_calls == 1);

  N_Vector operands[]  = {v, w};
  sunscalartype dots[] = {0, 0};
  CHECK(N_VDotProdMultiLocal(2, v, operands, dots) == SUN_SUCCESS);
  for (int i = 0; i < 2; ++i)
  {
    CHECK(SUN_REAL(dots[i]) == SUN_RCONST(6.25) && SUN_IMAG(dots[i]) == 0);
  }
  CHECK(x.real_dot_calls == 1 && y->real_dot_calls == 2);

  y->precision = SUN_PRECISION_COMPLEX_SINGLE;
  dot          = 9;
  dots[0]      = 8;
  dots[1]      = 7;
  CHECK(N_VDotProd(v, w, &dot) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(dot == 9);
  CHECK(N_VDotProdMultiLocal(2, v, operands, dots) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(dots[0] == 8 && dots[1] == 7);
  x.precision = y->precision;
  CHECK(N_VDotProd(v, w, &dot) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(dot == 9);
  CHECK(x.real_dot_calls == 1 && y->real_dot_calls == 2);
  v->content = NULL;
  return 0;
}

static int test_custom_vector(SUNContext ctx)
{
  N_Vector v = N_VNewEmpty(ctx);
  N_Vector w = N_VNewEmpty(ctx);
  CHECK(v && w);
  CHECK(!v->ops->nvgetprecision && !v->ops->nvclonewithprecision &&
        !v->ops->nvconvert && !v->ops->nvgetarraypointerraw &&
        !v->ops->nvgetdevicearraypointerraw && !v->ops->nvsetarraypointerraw &&
        !v->ops->nvsetdevicearraypointerraw);
  CHECK(N_VGetPrecision(v) == SUN_PRECISION_WORKING);
  CHECK(N_VCloneWithPrecision(v, SUN_PRECISION_WORKING) == NULL);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VGetArrayPointerRaw(v) == NULL &&
        N_VGetDeviceArrayPointerRaw(v) == NULL);
  CHECK(N_VSetArrayPointerRaw(NULL, v) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(N_VSetDeviceArrayPointerRaw(NULL, v) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(N_VConvert(v, w) == SUN_ERR_NOT_IMPLEMENTED);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_NOT_IMPLEMENTED);

  v->ops->nvgetprecision             = vector_precision;
  v->ops->nvclonewithprecision       = clone_vector;
  v->ops->nvconvert                  = convert_vector;
  v->ops->nvgetarraypointerraw       = get_host;
  v->ops->nvgetdevicearraypointerraw = get_device;
  v->ops->nvsetarraypointerraw       = set_host;
  v->ops->nvsetdevicearraypointerraw = set_device;
  v->ops->nvgetarraypointer          = get_legacy_host;
  v->ops->nvgetdevicearraypointer    = get_legacy_device;
  v->ops->nvsetarraypointer          = set_legacy_host;
  v->ops->nvsetdevicearraypointer    = set_legacy_device;
  v->ops->nvgetlength                = vector_length;
  v->ops->nvgetlocallength           = vector_length;
  v->ops->nvdotprodreal              = real_dot;
  v->ops->nvdotprodlocalreal         = real_dot;

  struct vector_content content = {.precision = ALTERNATE_PRECISION};
  w->content                    = &content;
  CHECK(N_VCopyOps(v, w) == SUN_SUCCESS);
  CHECK(w->ops->nvconvert == convert_vector);
  N_Vector clone = N_VCloneWithPrecision(w, SUN_PRECISION_HALF);
  CHECK(clone && clone != w && content.requested == SUN_PRECISION_HALF);
  N_VDestroy(clone);

  float single[2];
  double dbl[2];
  suncomplexfloat cs[2];
  suncomplexdouble cd[2];

  const struct
  {
    SUNPrecision precision;
    void* host;
    void* device;
  } formats[] = {{SUN_PRECISION_SINGLE, &single[0], &single[1]},
                 {SUN_PRECISION_DOUBLE, &dbl[0], &dbl[1]},
                 {SUN_PRECISION_COMPLEX_SINGLE, &cs[0], &cs[1]},
                 {SUN_PRECISION_COMPLEX_DOUBLE, &cd[0], &cd[1]}};

  for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); ++i)
  {
    content.precision = formats[i].precision;
    CHECK(N_VGetPrecision(w) == content.precision);
    CHECK(N_VSetArrayPointerRaw(formats[i].host, w) == SUN_SUCCESS);
    CHECK(N_VSetDeviceArrayPointerRaw(formats[i].device, w) == SUN_SUCCESS);
    CHECK(N_VGetArrayPointerRaw(w) == formats[i].host);
    CHECK(N_VGetDeviceArrayPointerRaw(w) == formats[i].device);

    float* host_s              = NULL;
    double* host_d             = NULL;
    suncomplexfloat* host_cs   = NULL;
    suncomplexdouble* host_cd  = NULL;
    float* dev_s               = NULL;
    double* dev_d              = NULL;
    suncomplexfloat* dev_cs    = NULL;
    suncomplexdouble* dev_cd   = NULL;
    SUNErrCode host_err[]      = {N_VGetArrayPointerAs(w, &host_s),
                                  N_VGetArrayPointerAs(w, &host_d),
                                  N_VGetArrayPointerAs(w, &host_cs),
                                  N_VGetArrayPointerAs(w, &host_cd)};
    SUNErrCode dev_err[]       = {N_VGetDeviceArrayPointerAs(w, &dev_s),
                                  N_VGetDeviceArrayPointerAs(w, &dev_d),
                                  N_VGetDeviceArrayPointerAs(w, &dev_cs),
                                  N_VGetDeviceArrayPointerAs(w, &dev_cd)};
    void* host[]               = {host_s, host_d, host_cs, host_cd};
    void* device[]             = {dev_s, dev_d, dev_cs, dev_cd};
    for (size_t j = 0; j < sizeof(formats) / sizeof(formats[0]); ++j)
    {
      CHECK(host_err[j] == (i == j ? SUN_SUCCESS : SUN_ERR_ARG_INCOMPATIBLE));
      CHECK(dev_err[j] == (i == j ? SUN_SUCCESS : SUN_ERR_ARG_INCOMPATIBLE));
      CHECK(host[j] == (i == j ? formats[i].host : NULL));
      CHECK(device[j] == (i == j ? formats[i].device : NULL));
    }
    void* raw_host = NULL;
    void* raw_dev  = NULL;
    CHECK(N_VGetArrayPointerForPrecision(w, formats[i].precision, &raw_host) ==
          SUN_SUCCESS);
    CHECK(N_VGetDeviceArrayPointerForPrecision(w, formats[i].precision,
                                               &raw_dev) == SUN_SUCCESS);
    CHECK(raw_host == formats[i].host && raw_dev == formats[i].device);
    (void)SUNContext_GetLastError(ctx);

    if (content.precision != SUN_PRECISION_WORKING)
    {
      sunscalartype replacement = 0;
      (void)SUNContext_GetLastError(ctx);
      CHECK(N_VGetArrayPointer(w) == NULL);
      CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
      CHECK(N_VGetDeviceArrayPointer(w) == NULL);
      CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
      N_VSetArrayPointer(&replacement, w);
      CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
      N_VSetDeviceArrayPointer(&replacement, w);
      CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
      CHECK(N_VGetArrayPointerRaw(w) == formats[i].host);
      CHECK(N_VGetDeviceArrayPointerRaw(w) == formats[i].device);
    }
  }
  CHECK(check_precision_api_cpp(w, &cd[0], &cd[1]) == 0);

  /* Verify actionable diagnostic names both requested and actual formats. */
  struct captured_err cap = {{0}};
  CHECK(SUNContext_PushErrHandler(ctx, capture_err_handler, &cap) == SUN_SUCCESS);
  float* wrong_ptr = NULL;
  CHECK(N_VGetArrayPointerAs(w, &wrong_ptr) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(wrong_ptr == NULL);
  CHECK(strstr(cap.msg, "single") != NULL &&
        strstr(cap.msg, "complex_double") != NULL);
  (void)SUNContext_GetLastError(ctx);
  CHECK(SUNContext_PopErrHandler(ctx) == SUN_SUCCESS);

  /* Verify N_VSupportsPrecision fallback and custom slot. */
  CHECK(N_VSupportsPrecision(w, SUN_PRECISION_COMPLEX_DOUBLE) == SUNTRUE);
  CHECK(N_VSupportsPrecision(w, SUN_PRECISION_SINGLE) == SUNFALSE);
  w->ops->nvsupportsprecision = vector_supports_precision;
  CHECK(N_VSupportsPrecision(w, SUN_PRECISION_SINGLE) == SUNTRUE);
  CHECK(N_VSupportsPrecision(w, SUN_PRECISION_COMPLEX_DOUBLE) == SUNTRUE);
  CHECK(N_VSupportsPrecision(w, SUN_PRECISION_HALF) == SUNFALSE);
  CHECK(N_VSupportsPrecision(w, SUN_PRECISION_COMPOSITE) == SUNFALSE);
  w->ops->nvsupportsprecision = NULL;

  CHECK(test_dot_fallback(v, w) == 0);
  (void)SUNContext_GetLastError(ctx);

  sunscalartype data = 3;
  N_Vector serial    = N_VMake_Serial(1, &data, ctx);
  CHECK(serial);
  alternate_real converted = -1;
  content.expected_source  = serial;
  content.precision        = ALTERNATE_PRECISION;
  content.host             = &converted;
  CHECK(N_VConvert(serial, w) == SUN_SUCCESS && converted == 3);
  /* The source conversion hook cannot override the destination's policy. */
  CHECK(N_VConvert(w, serial) == SUN_ERR_ARG_INCOMPATIBLE && data == 3);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  w->ops->nvconvert = NULL;
  converted         = -1;
  CHECK(N_VConvert(serial, w) == SUN_ERR_ARG_INCOMPATIBLE && converted == -1);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);

  CHECK(N_VCopyOps(serial, w) == SUN_SUCCESS);
  CHECK(w->ops->nvgetprecision == serial->ops->nvgetprecision &&
        w->ops->nvclonewithprecision == serial->ops->nvclonewithprecision &&
        w->ops->nvconvert == serial->ops->nvconvert &&
        w->ops->nvgetarraypointerraw == serial->ops->nvgetarraypointerraw &&
        w->ops->nvgetdevicearraypointerraw ==
          serial->ops->nvgetdevicearraypointerraw &&
        w->ops->nvsetarraypointerraw == serial->ops->nvsetarraypointerraw &&
        w->ops->nvsetdevicearraypointerraw ==
          serial->ops->nvsetdevicearraypointerraw);
  N_VDestroy(serial);
  N_VFreeEmpty(w);
  N_VFreeEmpty(v);
  return 0;
}

struct matrix_content
{
  SUNPrecision precision;
  void* data;
  alternate_real value;
  SUNMatrix expected_source;
  SUNPrecision requested;
};

static SUNPrecision matrix_precision(SUNMatrix A)
{
  (void)A;
  return ALTERNATE_PRECISION;
}

static SUNPrecision matrix_content_precision(SUNMatrix A)
{
  return ((struct matrix_content*)A->content)->precision;
}

static sunbooleantype matrix_supports_precision(SUNMatrix A, SUNPrecision p)
{
  (void)A;
  return (p == SUN_PRECISION_SINGLE || p == SUN_PRECISION_DOUBLE) ? SUNTRUE
                                                                  : SUNFALSE;
}

static void* matrix_data(SUNMatrix A)
{
  struct matrix_content* c = (struct matrix_content*)A->content;
  return c->data ? c->data : &c->value;
}

static SUNMatrix clone_matrix(SUNMatrix A, SUNPrecision precision)
{
  ((struct matrix_content*)A->content)->requested = precision;
  return SUNMatNewEmpty(A->sunctx);
}

static SUNErrCode convert_matrix(SUNMatrix source, SUNMatrix destination)
{
  struct matrix_content* dst = destination->content;
  if (source != dst->expected_source) { return SUN_ERR_ARG_CORRUPT; }
  dst->value = (alternate_real)SUN_REAL(SUNDenseMatrix_Data(source)[0]);
  return SUN_SUCCESS;
}

static int test_custom_matrix(SUNContext ctx)
{
  SUNMatrix A = SUNMatNewEmpty(ctx);
  SUNMatrix B = SUNMatNewEmpty(ctx);
  SUNMatrix D = SUNDenseMatrix(1, 1, ctx);
  CHECK(A && B && D);
  CHECK(!A->ops->getprecision && !A->ops->clonewithprecision &&
        !A->ops->convert && !A->ops->getdataraw);
  CHECK(SUNMatGetPrecision(A) == SUN_PRECISION_WORKING);
  CHECK(SUNMatGetDataRaw(A) == NULL);
  CHECK(SUNMatCloneWithPrecision(A, SUN_PRECISION_WORKING) == NULL);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(SUNMatConvert(A, B) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);

  A->ops->getprecision          = matrix_content_precision;
  A->ops->clonewithprecision    = clone_matrix;
  A->ops->convert               = convert_matrix;
  A->ops->getdataraw            = matrix_data;
  A->ops->supportsprecision     = matrix_supports_precision;
  struct matrix_content content = {ALTERNATE_PRECISION, NULL, -1, D,
                                   SUN_PRECISION_NONE};
  B->content                    = &content;
  CHECK(SUNMatCopyOps(A, B) == SUN_SUCCESS);
  CHECK(SUNMatGetPrecision(B) == ALTERNATE_PRECISION);
  CHECK(SUNMatGetDataRaw(B) == &content.value);
  CHECK(SUNMatSupportsPrecision(B, SUN_PRECISION_SINGLE) == SUNTRUE);
  CHECK(SUNMatSupportsPrecision(B, SUN_PRECISION_DOUBLE) == SUNTRUE);
  CHECK(SUNMatSupportsPrecision(B, SUN_PRECISION_HALF) == SUNFALSE);
  CHECK(SUNMatSupportsPrecision(B, SUN_PRECISION_COMPOSITE) == SUNFALSE);

  float m_single[1];
  double m_double[1];
  suncomplexfloat m_cs[1];
  suncomplexdouble m_cd[1];
  const struct
  {
    SUNPrecision precision;
    void* ptr;
  } mformats[] = {{SUN_PRECISION_SINGLE, &m_single[0]},
                  {SUN_PRECISION_DOUBLE, &m_double[0]},
                  {SUN_PRECISION_COMPLEX_SINGLE, &m_cs[0]},
                  {SUN_PRECISION_COMPLEX_DOUBLE, &m_cd[0]}};
  for (size_t i = 0; i < sizeof(mformats) / sizeof(mformats[0]); ++i)
  {
    content.precision = mformats[i].precision;
    content.data      = mformats[i].ptr;
    float* ps         = NULL;
    double* pd        = NULL;
    suncomplexfloat* pcs  = NULL;
    suncomplexdouble* pcd = NULL;
    SUNErrCode errs[]     = {SUNMatGetDataAs(B, &ps), SUNMatGetDataAs(B, &pd),
                             SUNMatGetDataAs(B, &pcs), SUNMatGetDataAs(B, &pcd)};
    void* ptrs[]          = {ps, pd, pcs, pcd};
    for (size_t j = 0; j < sizeof(mformats) / sizeof(mformats[0]); ++j)
    {
      CHECK(errs[j] == (i == j ? SUN_SUCCESS : SUN_ERR_ARG_INCOMPATIBLE));
      CHECK(ptrs[j] == (i == j ? mformats[i].ptr : NULL));
    }
    void* raw = NULL;
    CHECK(SUNMatGetDataForPrecision(B, mformats[i].precision, &raw) ==
          SUN_SUCCESS);
    CHECK(raw == mformats[i].ptr);
    (void)SUNContext_GetLastError(ctx);
  }
  CHECK(check_matrix_precision_api_cpp(B, &m_cd[0]) == 0);
  (void)SUNContext_GetLastError(ctx);

  struct captured_err cap = {{0}};
  CHECK(SUNContext_PushErrHandler(ctx, capture_err_handler, &cap) == SUN_SUCCESS);
  float* wrong_mat = NULL;
  CHECK(SUNMatGetDataAs(B, &wrong_mat) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(wrong_mat == NULL);
  CHECK(strstr(cap.msg, "single") != NULL &&
        strstr(cap.msg, "complex_double") != NULL);
  (void)SUNContext_GetLastError(ctx);
  CHECK(SUNContext_PopErrHandler(ctx) == SUN_SUCCESS);

  content.precision = ALTERNATE_PRECISION;
  content.data      = NULL;
  SUNMatrix C       = SUNMatCloneWithPrecision(B, SUN_PRECISION_DOUBLE);
  CHECK(C && C != B && content.requested == SUN_PRECISION_DOUBLE);
  SUNMatDestroy(C);

  SUNDenseMatrix_Data(D)[0] = 3;
  CHECK(SUNMatConvert(D, B) == SUN_SUCCESS && content.value == 3);
  CHECK(SUNMatConvert(B, D) == SUN_ERR_ARG_INCOMPATIBLE &&
        SUNDenseMatrix_Data(D)[0] == 3);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
  B->ops->convert = NULL;
  content.value   = -1;
  CHECK(SUNMatConvert(D, B) == SUN_ERR_ARG_INCOMPATIBLE && content.value == -1);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);

  B->ops->getprecision       = NULL;
  B->ops->clonewithprecision = NULL;
  B->ops->getdataraw         = NULL;
  B->ops->supportsprecision  = NULL;
  CHECK(SUNMatCopyOps(B, A) == SUN_SUCCESS);
  CHECK(!A->ops->getprecision && !A->ops->clonewithprecision &&
        !A->ops->convert && !A->ops->getdataraw && !A->ops->supportsprecision);
  SUNMatDestroy(D);
  SUNMatFreeEmpty(B);
  SUNMatFreeEmpty(A);
  return 0;
}

/* Release a block filled with a pattern. The volatile writes keep the
   compiler from removing the allocation and the pattern. */
static int release_patterned_block(size_t size)
{
  volatile unsigned char* bytes = malloc(size);
  CHECK(bytes);
  for (size_t i = 0; i < size; i++) { bytes[i] = 0xAB; }
  free((void*)bytes);
  return 0;
}

/* A wrapper clone copies only the operations the wrapper defines. Every other
   slot, including the optional precision slots, must be NULL and not heap
   garbage that a solver guard could call. */
static int test_senswrapper_clone(SUNContext ctx)
{
  (void)SUNContext_GetLastError(ctx);
  N_Vector y = N_VNew_Serial(2, ctx);
  CHECK(y);
  N_Vector w = N_VNew_SensWrapper(2, y);
  CHECK(w);

  /* Release blocks of the sizes the clone allocates. malloc often hands
     these blocks back, so any field the clone does not set holds the
     pattern, not zero. */
  for (int k = 0; k < 256; k++)
  {
    CHECK(release_patterned_block(sizeof(struct N_Vector_Ops_)) == 0);
    CHECK(release_patterned_block(sizeof(struct N_Vector_)) == 0);
  }

  N_Vector c = N_VCloneEmpty_SensWrapper(w);
  CHECK(c);

  /* The clone shares the wrapper's context. */
  CHECK(c->sunctx == w->sunctx);

  /* A clone copies only the operations the wrapper defines. Every other
     slot, including the unimplemented optional precision slots, must be NULL.
     A solver guard calls these slots when they are not NULL. */
  CHECK(c->ops->nvgetprecision == w->ops->nvgetprecision &&
        !c->ops->nvclonewithprecision && !c->ops->nvconvert &&
        !c->ops->nvgetarraypointerraw && !c->ops->nvsetarraypointerraw &&
        !c->ops->nvlinearsumcomplex && !c->ops->nvsupportsprecision);
  CHECK(c->ops->nvgetcommunicator == w->ops->nvgetcommunicator);
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  CHECK(c->ops->nvhascomplexdata == w->ops->nvhascomplexdata);
#endif
  CHECK(N_VGetPrecision(c) == SUN_PRECISION_WORKING);

  N_VDestroy(c);
  N_VDestroy(w);
  N_VDestroy(y);
  return 0;
}

#if defined(SUNDIALS_SCALAR_TYPE_REAL)
static sunbooleantype complex_data(N_Vector v)
{
  (void)v;
  return SUNTRUE;
}

static sunbooleantype real_data(N_Vector v)
{
  (void)v;
  return SUNFALSE;
}

static SUNComm child_communicator(N_Vector v)
{
  (void)v;
#if SUNDIALS_MPI_ENABLED
  return MPI_COMM_SELF;
#else
  return 42;
#endif
}

/* The guard must use the optional domain query, not the destructor pointer.
   A vector with the wrapper destructor but a different implementation must
   not be read as wrapper content. */
static int test_senswrapper_domain(SUNContext ctx)
{
  N_Vector fake = N_VNewEmpty(ctx);
  CHECK(fake);
  fake->ops->nvdestroy = N_VDestroy_SensWrapper;
  fake->ops->nvgetprecision = NULL;
  CHECK(sunVectorSupportsScalar(fake));
  N_VFreeEmpty(fake);

  N_Vector real_child = N_VNewEmpty(ctx);
  N_Vector complex_child = N_VNewEmpty(ctx);
  N_Vector comm_child = N_VNewEmpty(ctx);
  CHECK(real_child && complex_child && comm_child);
  real_child->ops->nvhascomplexdata = real_data;
  complex_child->ops->nvhascomplexdata = complex_data;
  comm_child->ops->nvgetcommunicator = child_communicator;

  N_Vector w = N_VNewEmpty_SensWrapper(2, ctx);
  CHECK(w);
  NV_VEC_SW(w, 0) = real_child;
  NV_VEC_SW(w, 1) = complex_child;
  CHECK(w->ops->nvhascomplexdata && w->ops->nvhascomplexdata(w));
  CHECK(!sunVectorSupportsScalar(w) && !N_VSupportsScalar(w));

  /* The wrapper finds a communicator even when an earlier child has none. */
  NV_VEC_SW(w, 1) = comm_child;
  CHECK(N_VGetCommunicator(w) == child_communicator(NULL));

  NV_VEC_SW(w, 1) = real_child;
  CHECK(!w->ops->nvhascomplexdata(w));
  CHECK(sunVectorSupportsScalar(w) && N_VSupportsScalar(w));

  N_VDestroy(w);
  N_VFreeEmpty(real_child);
  N_VFreeEmpty(complex_child);
  N_VFreeEmpty(comm_child);
  return 0;
}
#endif

static int test_matvec_guards(SUNContext ctx)
{
  (void)SUNContext_GetLastError(ctx);
  sunscalartype input        = 2, output;
  alternate_real tagged_data = 17;
  N_Vector x                 = N_VMake_Serial(1, &input, ctx);
  N_Vector y                 = N_VMake_Serial(1, &output, ctx);
  N_Vector tagged = N_VMakeWithPrecision_Serial(1, ALTERNATE_PRECISION,
                                                &tagged_data, ctx);
  struct vector_content mock = {.precision = ALTERNATE_PRECISION,
                                .host      = &tagged_data};
  if (!tagged)
  {
    /* Keep the guard test active in working-only builds. */
    CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_ARG_INCOMPATIBLE);
    tagged = N_VNewEmpty(ctx);
    CHECK(tagged);
    tagged->content                = &mock;
    tagged->ops->nvgetarraypointer = get_legacy_host;
    tagged->ops->nvgetlength       = vector_length;
    tagged->ops->nvgetprecision    = vector_precision;
  }
  CHECK(x && y && N_VGetPrecision(tagged) == ALTERNATE_PRECISION);

  SUNMatrix matrices[] = {
#ifndef SUNDIALS_SUNMATRIX_DENSE_MULTI_FORMAT
    SUNDenseMatrix(1, 1, ctx),
#endif
    SUNBandMatrix(1, 0, 0, ctx),
    SUNSparseMatrix(1, 1, 1, SUN_CSC_MAT, ctx),
    SUNSparseMatrix(1, 1, 1, SUN_CSR_MAT, ctx)};
  typedef SUNErrCode (*Matvec)(SUNMatrix, N_Vector, N_Vector);
  const Matvec products[] = {SUNMatMatvec, SUNMatHermitianTransposeVec};
  for (size_t i = 0; i < sizeof(matrices) / sizeof(matrices[0]); ++i)
  {
    SUNMatrix A = matrices[i];
    CHECK(A);
    SUNPrecision (*saved_getprecision)(SUNMatrix) = A->ops->getprecision;
    for (size_t j = 0; j < sizeof(products) / sizeof(products[0]); ++j)
    {
      output = 23;
      CHECK(products[j](A, tagged, y) == SUN_ERR_ARG_INCOMPATIBLE);
      CHECK(output == 23);
      CHECK(products[j](A, x, tagged) == SUN_ERR_ARG_INCOMPATIBLE);
      CHECK(tagged_data == 17);
      A->ops->getprecision = matrix_precision;
      CHECK(products[j](A, x, y) == SUN_ERR_ARG_INCOMPATIBLE);
      CHECK(output == 23);
      A->ops->getprecision = saved_getprecision;
      (void)SUNContext_GetLastError(ctx);
      CHECK(products[j](A, x, y) == SUN_SUCCESS && output == 0);
    }
    SUNMatDestroy(A);
  }

  if (tagged->content == &mock) { N_VFreeEmpty(tagged); }
  else { N_VDestroy(tagged); }
  N_VDestroy(y);
  N_VDestroy(x);
  return 0;
}

static void failing_linearsum(sunscalartype a, N_Vector x, sunscalartype b,
                              N_Vector y, N_Vector z)
{
  (void)a;
  (void)x;
  (void)b;
  (void)y;
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "injected linearsum failure",
                      SUN_ERR_ARG_INCOMPATIBLE, z->sunctx);
}

static void failing_scale(sunscalartype c, N_Vector x, N_Vector z)
{
  (void)c;
  (void)x;
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "injected scale failure",
                      SUN_ERR_ARG_INCOMPATIBLE, z->sunctx);
}

static void failing_const(sunscalartype c, N_Vector z)
{
  (void)c;
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "injected const failure",
                      SUN_ERR_ARG_INCOMPATIBLE, z->sunctx);
}

static sunrealtype failing_wrmsnorm(N_Vector x, N_Vector w)
{
  (void)w;
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "injected wrmsnorm failure",
                      SUN_ERR_ARG_INCOMPATIBLE, x->sunctx);
  return SUN_RCONST(-1.0);
}

static sunrealtype failing_wrmsnormmask(N_Vector x, N_Vector w, N_Vector id)
{
  (void)x;
  (void)w;
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__,
                      "injected wrmsnormmask failure", SUN_ERR_ARG_INCOMPATIBLE,
                      id->sunctx);
  return SUN_RCONST(-1.0);
}

static SUNErrCode dummy_scalar_dot(N_Vector x, N_Vector y,
                                   sunscalartype* result)
{
  (void)x;
  (void)y;
  *result = SUN_RCONST(1.0);
  return SUN_SUCCESS;
}

static int test_security_hardening(SUNContext ctx)
{
  (void)SUNContext_GetLastError(ctx);

  /* M11: SUN_PRECISION_NONE / SUN_PRECISION_COMPOSITE / sunctx == NULL guards
     and strict-aliasing-free *As macros (including NULL ptr_out). */
  sunscalartype vdata = 5;
  N_Vector v          = N_VMake_Serial(1, &vdata, ctx);
  SUNMatrix A         = SUNDenseMatrix(1, 1, ctx);
  CHECK(v && A);

  void* raw = (void*)0x1;
  CHECK(N_VGetArrayPointerForPrecision(v, SUN_PRECISION_NONE, &raw) ==
          SUN_ERR_ARG_INCOMPATIBLE &&
        raw == NULL);
  raw = (void*)0x1;
  CHECK(N_VGetDeviceArrayPointerForPrecision(v, SUN_PRECISION_NONE, &raw) ==
          SUN_ERR_ARG_INCOMPATIBLE &&
        raw == NULL);
  raw = (void*)0x1;
  CHECK(N_VGetArrayPointerForPrecision(v, SUN_PRECISION_COMPOSITE, &raw) ==
          SUN_ERR_ARG_INCOMPATIBLE &&
        raw == NULL);
  raw = (void*)0x1;
  CHECK(SUNMatGetDataForPrecision(A, SUN_PRECISION_NONE, &raw) ==
          SUN_ERR_ARG_INCOMPATIBLE &&
        raw == NULL);
  raw = (void*)0x1;
  CHECK(SUNMatGetDataForPrecision(A, SUN_PRECISION_COMPOSITE, &raw) ==
          SUN_ERR_ARG_INCOMPATIBLE &&
        raw == NULL);

  /* Null-context vector/matrix must never bypass precision checks via
     SUN_PRECISION_NONE == SUN_PRECISION_NONE. */
  v->sunctx = NULL;
  raw       = (void*)0x1;
  CHECK(N_VGetArrayPointerForPrecision(v, SUN_PRECISION_NONE, &raw) ==
          SUN_ERR_ARG_CORRUPT &&
        raw == NULL);
  raw = (void*)0x1;
  CHECK(N_VGetDeviceArrayPointerForPrecision(v, SUN_PRECISION_NONE, &raw) ==
          SUN_ERR_ARG_CORRUPT &&
        raw == NULL);
  CHECK(N_VGetArrayPointer(v) == NULL);
  v->sunctx = ctx;

  A->sunctx = NULL;
  raw       = (void*)0x1;
  CHECK(SUNMatGetDataForPrecision(A, SUN_PRECISION_NONE, &raw) ==
          SUN_ERR_ARG_CORRUPT &&
        raw == NULL);
  A->sunctx = ctx;

  /* NULL output pointers and mismatched-type sentinel clearing via *As. */
  CHECK(N_VGetArrayPointerAs(v, (double**)NULL) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VGetDeviceArrayPointerAs(v, (double**)NULL) == SUN_ERR_ARG_CORRUPT);
  CHECK(SUNMatGetDataAs(A, (double**)NULL) == SUN_ERR_ARG_CORRUPT);
  alternate_real dummy_val = 0;
  alternate_real* wrong_v  = &dummy_val;
  alternate_real* wrong_m  = &dummy_val;
  CHECK(N_VGetArrayPointerAs(v, &wrong_v) == SUN_ERR_ARG_INCOMPATIBLE &&
        wrong_v == NULL);
  CHECK(SUNMatGetDataAs(A, &wrong_m) == SUN_ERR_ARG_INCOMPATIBLE &&
        wrong_m == NULL);

  /* M10: NULL vector / ops / output guards in N_VDotProd* and
     N_VDotProdMultiLocal, and ops == NULL in sunVectorHasComplexData. */
  sunscalartype dot = 0;
  sunrealtype rdot  = 0;
  CHECK(N_VDotProd(NULL, v, &dot) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProd(v, NULL, &dot) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProd(NULL, NULL, NULL) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdReal(NULL, v, &rdot) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdReal(v, NULL, &rdot) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdReal(NULL, NULL, NULL) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdLocal(NULL, v, &dot) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdLocal(v, NULL, &dot) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdLocal(NULL, NULL, NULL) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdLocalReal(NULL, v, &rdot) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdLocalReal(v, NULL, &rdot) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdLocalReal(NULL, NULL, NULL) == SUN_ERR_ARG_CORRUPT);

  N_Vector empty_ops = N_VNewEmpty(ctx);
  CHECK(empty_ops);
  empty_ops->ops->nvdotprodlocalscalar = dummy_scalar_dot;
  N_Vector bad_arr[2]                  = {v, NULL};
  sunscalartype dots[2]                = {0, 0};
  CHECK(N_VDotProdMultiLocal(-1, empty_ops, bad_arr, dots) ==
        SUN_ERR_ARG_OUTOFRANGE);
  CHECK(N_VDotProdMultiLocal(1, NULL, bad_arr, dots) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdMultiLocal(1, empty_ops, NULL, dots) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdMultiLocal(1, empty_ops, bad_arr, NULL) ==
        SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdMultiLocal(2, empty_ops, bad_arr, dots) ==
        SUN_ERR_ARG_CORRUPT);

  /* Also test real-slot fallback with NULL element in N_VDotProdMultiLocal
     (tag with a real format so NV_DOT_REAL is selected in COMPLEX builds too). */
  struct vector_content real_content   = {.precision = ALTERNATE_PRECISION};
  empty_ops->content                   = &real_content;
  empty_ops->ops->nvgetprecision       = vector_precision;
  empty_ops->ops->nvdotprodlocalscalar = NULL;
  empty_ops->ops->nvdotprodlocalreal   = real_dot;
  N_Vector bad_real_arr[2]             = {empty_ops, NULL};
  CHECK(N_VDotProdMultiLocal(2, empty_ops, bad_real_arr, dots) ==
        SUN_ERR_ARG_CORRUPT);
  empty_ops->content = NULL;

  struct N_Vector_ corrupt_no_ops = {.content = NULL,
                                     .ops     = NULL,
                                     .sunctx  = ctx};
  CHECK(sunVectorHasComplexData(&corrupt_no_ops) == SUNTRUE);
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  CHECK(N_VSupportsScalar(&corrupt_no_ops) == SUNFALSE);
#endif
  CHECK(N_VDotProd(v, &corrupt_no_ops, &dot) == SUN_ERR_ARG_CORRUPT);
  CHECK(N_VDotProdMultiLocal(1, &corrupt_no_ops, bad_arr, dots) ==
        SUN_ERR_ARG_CORRUPT);

  /* M9: Void fallback calls in sundials_nvector.c must propagate last_err. */
  N_Vector failv = N_VNewEmpty(ctx);
  CHECK(failv);
  failv->ops->nvlinearsum    = failing_linearsum;
  failv->ops->nvscale        = failing_scale;
  failv->ops->nvconst        = failing_const;
  failv->ops->nvwrmsnorm     = failing_wrmsnorm;
  failv->ops->nvwrmsnormmask = failing_wrmsnormmask;

  sunscalartype coeffs[2] = {SUN_RCONST(1.0), SUN_RCONST(2.0)};
  N_Vector arr1[2]        = {failv, failv};
  N_Vector* arr2[2]       = {arr1, arr1};
  sunrealtype nrms[2]     = {0, 0};
  CHECK(N_VLinearCombination(2, coeffs, arr1, failv) ==
        SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VScaleAddMulti(2, coeffs, failv, arr1, arr1) ==
        SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VLinearSumVectorArray(2, SUN_RCONST(1.0), arr1, SUN_RCONST(1.0), arr1,
                                arr1) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VScaleVectorArray(2, coeffs, arr1, arr1) == SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VConstVectorArray(2, SUN_RCONST(1.0), arr1) ==
        SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VWrmsNormVectorArray(2, arr1, arr1, nrms) ==
        SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VWrmsNormMaskVectorArray(2, arr1, arr1, failv, nrms) ==
        SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VScaleAddMultiVectorArray(2, 2, coeffs, arr1, arr2, arr2) ==
        SUN_ERR_ARG_INCOMPATIBLE);
  CHECK(N_VLinearCombinationVectorArray(2, 2, coeffs, arr2, arr1) ==
        SUN_ERR_ARG_INCOMPATIBLE);

  /* A pre-existing last_err must not cause a succeeding fallback to fail. */
  N_Vector ok_arr[1] = {v};
  SUNHandleErrWithMsg(__LINE__, __func__, __FILE__, "prior error",
                      SUN_ERR_OP_FAIL, ctx);
  CHECK(N_VConstVectorArray(1, SUN_RCONST(3.0), ok_arr) == SUN_SUCCESS);
  CHECK(SUNContext_GetLastError(ctx) == SUN_ERR_OP_FAIL);
  CHECK(vdata == SUN_RCONST(3.0));

  N_VFreeEmpty(failv);
  N_VFreeEmpty(empty_ops);
  SUNMatDestroy(A);
  N_VDestroy(v);
  return 0;
}

int main(void)
{
  SUNContext ctx = NULL;
  CHECK(SUNContext_Create(SUN_COMM_NULL, &ctx) == SUN_SUCCESS);
  CHECK(SUNContext_ClearErrHandlers(ctx) == SUN_SUCCESS);
  int failed = test_legacy(ctx) || test_custom_vector(ctx) ||
               test_custom_matrix(ctx) || test_senswrapper_clone(ctx);
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  failed = failed || test_senswrapper_domain(ctx);
#endif
  failed = failed || test_matvec_guards(ctx) || test_security_hardening(ctx);
  CHECK(SUNContext_Free(&ctx) == SUN_SUCCESS);
  return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
