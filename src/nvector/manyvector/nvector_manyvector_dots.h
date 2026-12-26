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

/* Four-phase dot-product protocol for ManyVector / MPIManyVector:
 *   MV_DOT_LOCAL   : local dot only (no child collectives allowed)
 *   MV_DOT_GLOBAL  : non-MPI ManyVector global dot
 *   MV_DOT_PREPARE : MPI first pass; computes local children and sets
 *                    *deferred = 1 for any distributed child lacking local dot
 *   MV_DOT_DEFERRED: MPI fallback pass when any rank had *deferred != 0;
 *                    every member of a child communicator agrees on the path.
 */
enum ManyVectorDotPhase
{
  MV_DOT_LOCAL,
  MV_DOT_GLOBAL,
  MV_DOT_PREPARE,
  MV_DOT_DEFERRED
};

#define MV_DOT_STACK_CAP 32

#if defined(MANYVECTOR_BUILD_WITH_MPI) || defined(SUNDIALS_SCALAR_TYPE_REAL)
static SUNPrecision ManyVectorRealFormat(N_Vector v)
{
  SUNPrecision precision = N_VGetPrecision(v);
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  if (precision == SUN_PRECISION_WORKING) { return precision; }
#endif
  const SUNPrecisionDescriptor* desc = SUNPrecision_GetDescriptor(v->sunctx,
                                                                  precision);
  if (!desc || desc->domain != SUN_PRECISION_DOMAIN_REAL)
  {
    return SUN_PRECISION_NONE;
  }
  return precision;
}
#endif

#ifdef MANYVECTOR_BUILD_WITH_MPI
static SUNErrCode ManyVectorAllReduceSumReal(MPI_Comm comm, int count,
                                             const sunrealtype* sendbuf,
                                             sunrealtype* recvbuf)
{
  int inter = 0;
  if (MPI_Comm_test_inter(comm, &inter) != MPI_SUCCESS)
  {
    return SUN_ERR_MPI_FAIL;
  }
  if (!inter)
  {
    const void* src = (sendbuf == recvbuf) ? MPI_IN_PLACE : (const void*)sendbuf;
    return MPI_Allreduce(src, recvbuf, count, MPI_SUNREALTYPE, MPI_SUM, comm) ==
               MPI_SUCCESS
             ? SUN_SUCCESS
             : SUN_ERR_MPI_FAIL;
  }
  int rank = 0;
  if (MPI_Comm_rank(comm, &rank) != MPI_SUCCESS) { return SUN_ERR_MPI_FAIL; }
  sunrealtype remote[4], send2[4], locsum[4];
  if (count > 4) { return SUN_ERR_ARG_OUTOFRANGE; }
  if (MPI_Allreduce(sendbuf, remote, count, MPI_SUNREALTYPE, MPI_SUM, comm) !=
      MPI_SUCCESS)
  {
    return SUN_ERR_MPI_FAIL;
  }
  for (int i = 0; i < count; i++) { send2[i] = (rank == 0) ? remote[i] : ZERO; }
  if (MPI_Allreduce(send2, locsum, count, MPI_SUNREALTYPE, MPI_SUM, comm) !=
      MPI_SUCCESS)
  {
    return SUN_ERR_MPI_FAIL;
  }
  for (int i = 0; i < count; i++) { recvbuf[i] = remote[i] + locsum[i]; }
  return SUN_SUCCESS;
}

/* Reduce nvec elements with MPI_SUM across both intra- and intercommunicators.
   On an intercommunicator, MPI_Allreduce sums only the remote group; a second
   Allreduce with only rank 0 of each group contributing its received remote sum
   brings back the local group's sum so every rank in both groups gets local +
   remote. */
static SUNErrCode ManyVectorAllReduceSum(MPI_Comm comm, int nvec,
                                         const void* sendbuf, void* recvbuf,
                                         sunbooleantype use_complex)
{
  MPI_Datatype dt = use_complex ? MPI_SUNCOMPLEXTYPE : MPI_SUNSCALARTYPE;
  int inter;
  if (MPI_Comm_test_inter(comm, &inter) != MPI_SUCCESS)
  {
    return SUN_ERR_MPI_FAIL;
  }
  if (!inter)
  {
    if (sendbuf == recvbuf) { sendbuf = MPI_IN_PLACE; }
    return MPI_Allreduce(sendbuf, recvbuf, nvec, dt, MPI_SUM, comm) ==
               MPI_SUCCESS
             ? SUN_SUCCESS
             : SUN_ERR_MPI_FAIL;
  }

  size_t elem = use_complex ? sizeof(suncomplextype) : sizeof(sunscalartype);
  size_t size = (size_t)nvec * elem;
  int rank    = 0;
  if (MPI_Comm_rank(comm, &rank) != MPI_SUCCESS) { return SUN_ERR_MPI_FAIL; }

  suncomplextype remote_stack[MV_DOT_STACK_CAP + 2];
  suncomplextype send2_stack[MV_DOT_STACK_CAP + 2];
  suncomplextype local_stack[MV_DOT_STACK_CAP + 2];
  void* remote =
    nvec <= MV_DOT_STACK_CAP + 2 ? (void*)remote_stack : malloc(size);
  void* send2 =
    nvec <= MV_DOT_STACK_CAP + 2 ? (void*)send2_stack : malloc(size);
  void* locsum =
    nvec <= MV_DOT_STACK_CAP + 2 ? (void*)local_stack : malloc(size);
  SUNErrCode err = ManyVectorAgreeError(
    comm, remote && send2 && locsum ? SUN_SUCCESS : SUN_ERR_MALLOC_FAIL);
  if (err == SUN_SUCCESS)
  {
    if (MPI_Allreduce(sendbuf, remote, nvec, dt, MPI_SUM, comm) != MPI_SUCCESS)
    {
      err = SUN_ERR_MPI_FAIL;
    }
    else
    {
      if (rank == 0) { memcpy(send2, remote, size); }
      else { memset(send2, 0, size); }
      if (MPI_Allreduce(send2, locsum, nvec, dt, MPI_SUM, comm) != MPI_SUCCESS)
      {
        err = SUN_ERR_MPI_FAIL;
      }
      else if (use_complex)
      {
        const suncomplextype* r = (const suncomplextype*)remote;
        const suncomplextype* l = (const suncomplextype*)locsum;
        suncomplextype* out     = (suncomplextype*)recvbuf;
        for (int i = 0; i < nvec; i++) { out[i] = r[i] + l[i]; }
      }
      else
      {
        const sunscalartype* r = (const sunscalartype*)remote;
        const sunscalartype* l = (const sunscalartype*)locsum;
        sunscalartype* out     = (sunscalartype*)recvbuf;
        for (int i = 0; i < nvec; i++) { out[i] = r[i] + l[i]; }
      }
    }
  }
  if (remote && remote != (void*)remote_stack) { free(remote); }
  if (send2 && send2 != (void*)send2_stack) { free(send2); }
  if (locsum && locsum != (void*)local_stack) { free(locsum); }
  return err;
}

static SUNErrCode ManyVectorGlobalDotSupport(N_Vector x, N_Vector y,
                                             sunbooleantype use_complex)
{
  if (use_complex && y->ops->nvdotprodcomplex) { return SUN_SUCCESS; }
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
  if (use_complex && (ManyVectorRealFormat(x) == SUN_PRECISION_NONE ||
                      ManyVectorRealFormat(y) == SUN_PRECISION_NONE))
  {
    return SUN_ERR_NOT_IMPLEMENTED;
  }
#endif
  /* The core query decides the path for y (scalar slot, or real slot with a
     real format); the real path also needs x to have y's real format. */
  if (!N_VSupportsDotProd(y)) { return SUN_ERR_NOT_IMPLEMENTED; }
  if (y->ops->nvdotprodscalar ||
      ManyVectorRealFormat(x) == ManyVectorRealFormat(y))
  {
    return SUN_SUCCESS;
  }
  return SUN_ERR_NOT_IMPLEMENTED;
}
#endif

static SUNErrCode ManyVectorDot(N_Vector x, N_Vector y, void* values, int j,
                                sunbooleantype use_complex,
                                enum ManyVectorDotPhase phase, int* deferred)
{
  suncomplextype complex_sum = ZERO;
  sunscalartype scalar_sum   = ZERO;
  SUNErrCode error           = SUN_SUCCESS;
  for (sunindextype i = 0; i < MANYVECTOR_NUM_SUBVECS(x); i++)
  {
    N_Vector subx = MANYVECTOR_SUBVEC(x, i);
    N_Vector suby = MANYVECTOR_SUBVEC(y, i);
    /* The query matches N_VDotProdLocal's dispatch, so a child with only an
       exact real local dot in a real format stays on the local path. */
    sunbooleantype local = N_VSupportsDotProdLocal(suby) ||
                           (use_complex && suby->ops->nvdotprodlocalcomplex);
#if defined(SUNDIALS_SCALAR_TYPE_REAL)
    if (use_complex && !suby->ops->nvdotprodlocalcomplex && local)
    {
      local = ManyVectorRealFormat(subx) != SUN_PRECISION_NONE &&
              ManyVectorRealFormat(suby) != SUN_PRECISION_NONE;
    }
#endif
    SUNComm comm = SUN_COMM_NULL;
    if (!local || phase == MV_DOT_DEFERRED) { comm = N_VGetCommunicator(suby); }
#ifdef MANYVECTOR_BUILD_WITH_MPI
    /* A nested MPI ManyVector can itself need a collective fallback. */
    if ((phase == MV_DOT_PREPARE || phase == MV_DOT_DEFERRED) &&
        suby->ops->nvdotprodscalar == MVAPPEND(nvDotProd))
    {
      comm = N_VGetCommunicator(suby);
      if (comm != MPI_COMM_NULL) { local = SUNFALSE; }
    }
    if (phase == MV_DOT_DEFERRED && comm != MPI_COMM_NULL)
    {
      /* On the fallback pass the entire child communicator chooses the
         same path, even when only some members lack a local slot. */
      int child_deferred = !local;
      SUNErrCode status  = ManyVectorGlobalDotSupport(subx, suby, use_complex);
      status = ManyVectorAgreeDotError(comm, status, &child_deferred);
      if (status == SUN_ERR_MPI_FAIL || (child_deferred && status != SUN_SUCCESS))
      {
        if (error == SUN_SUCCESS) { error = status; }
        continue;
      }
      local = !child_deferred;
    }
#endif
    if (!local && comm != SUN_COMM_NULL)
    {
      if (phase == MV_DOT_LOCAL) { return SUN_ERR_NOT_IMPLEMENTED; }
      if (phase == MV_DOT_PREPARE)
      {
        *deferred = 1;
        continue;
      }
    }

    int rank = 0;
#ifdef MANYVECTOR_BUILD_WITH_MPI
    int status = MPI_SUCCESS;
    if (!local && comm != MPI_COMM_NULL)
    {
      status = MPI_Comm_rank(comm, &rank);
    }
#endif
    SUNErrCode err;
    if (use_complex)
    {
      suncomplextype contribution;
      err = local ? N_VDotProdLocalComplex(subx, suby, &contribution)
                  : N_VDotProdComplex(subx, suby, &contribution);
      if (err == SUN_SUCCESS && rank == 0) { complex_sum += contribution; }
    }
    else
    {
      sunscalartype contribution;
      err = local ? N_VDotProdLocal(subx, suby, &contribution)
                  : N_VDotProd(subx, suby, &contribution);
      if (err == SUN_SUCCESS && rank == 0) { scalar_sum += contribution; }
    }
#ifdef MANYVECTOR_BUILD_WITH_MPI
    if (status != MPI_SUCCESS) { err = SUN_ERR_MPI_FAIL; }
#endif
    if (err != SUN_SUCCESS)
    {
      if (phase != MV_DOT_DEFERRED) { return err; }
      /* Even after an error, participate in later child collectives. */
      if (error == SUN_SUCCESS) { error = err; }
    }
  }
  if (use_complex) { ((suncomplextype*)values)[j] = complex_sum; }
  else { ((sunscalartype*)values)[j] = scalar_sum; }
  return error;
}

static SUNErrCode ManyVectorDots(int nvec, N_Vector x, N_Vector* Y,
                                 void* result, sunbooleantype use_complex,
                                 sunbooleantype local, sunbooleantype multi)
{
  size_t element = use_complex ? sizeof(suncomplextype) : sizeof(sunscalartype);
  if (nvec < 0 || (uintmax_t)nvec > SIZE_MAX / element)
  {
    return SUN_ERR_ARG_OUTOFRANGE;
  }
  if (!nvec) { return SUN_SUCCESS; }

  size_t size = (size_t)nvec * element;
  suncomplextype complex_stack[MV_DOT_STACK_CAP];
  sunscalartype scalar_stack[MV_DOT_STACK_CAP];
  void* stack_buf = use_complex ? (void*)complex_stack : (void*)scalar_stack;
  void* values    = nvec <= MV_DOT_STACK_CAP ? stack_buf : malloc(size);
  SUNErrCode err = values ? SUN_SUCCESS : SUN_ERR_MALLOC_FAIL;
  if (!x || !x->ops || !Y || !result) { err = SUN_ERR_ARG_CORRUPT; }
  for (int j = 0; err == SUN_SUCCESS && j < nvec; j++)
  {
    if (!Y[j] || !Y[j]->ops) { err = SUN_ERR_ARG_CORRUPT; }
  }
  if (err == SUN_SUCCESS && use_complex)
  {
    err = MVComplexCheckArray(x, nvec, Y);
  }
  enum ManyVectorDotPhase phase = local ? MV_DOT_LOCAL : MV_DOT_GLOBAL;
  int deferred                  = 0;
  /* A multi-dot conjugates each Y[j], so the scalar dot gets Y[j] first. */
  const sunbooleantype reverse = multi;
#ifdef MANYVECTOR_BUILD_WITH_MPI
  MPI_Comm comm =
    (local || !x || !x->content) ? MPI_COMM_NULL : MANYVECTOR_COMM(x);
  if (comm != MPI_COMM_NULL) { phase = MV_DOT_PREPARE; }
#endif

  for (int j = 0; err == SUN_SUCCESS && j < nvec; j++)
  {
    err = ManyVectorDot(reverse ? Y[j] : x, reverse ? x : Y[j], values, j,
                        use_complex, phase, &deferred);
  }

#ifdef MANYVECTOR_BUILD_WITH_MPI
  if (comm != MPI_COMM_NULL)
  {
    sunbooleantype done = SUNFALSE;
    if (nvec <= MV_DOT_STACK_CAP)
    {
      /* Fast single-Allreduce path: piggyback error and deferred indicators
         with the dot-product values. Only fall back to error agreement or the
         deferred child-collective pass when a rank reports an error or
         deferred child. */
      suncomplextype csend[MV_DOT_STACK_CAP + 2];
      suncomplextype crecv[MV_DOT_STACK_CAP + 2];
      sunscalartype ssend[MV_DOT_STACK_CAP + 2];
      sunscalartype srecv[MV_DOT_STACK_CAP + 2];
      void* psend = use_complex ? (void*)csend : (void*)ssend;
      void* precv = use_complex ? (void*)crecv : (void*)srecv;
      if (use_complex)
      {
        const suncomplextype* vals = (const suncomplextype*)values;
        for (int j = 0; j < nvec; j++)
        {
          csend[j] = (err == SUN_SUCCESS && !deferred) ? vals[j] : ZERO;
        }
        csend[nvec]     = (err == SUN_SUCCESS) ? ZERO : ONE;
        csend[nvec + 1] = deferred ? ONE : ZERO;
      }
      else
      {
        const sunscalartype* vals = (const sunscalartype*)values;
        for (int j = 0; j < nvec; j++)
        {
          ssend[j] = (err == SUN_SUCCESS && !deferred) ? vals[j] : ZERO;
        }
        ssend[nvec]     = (err == SUN_SUCCESS) ? ZERO : ONE;
        ssend[nvec + 1] = deferred ? ONE : ZERO;
      }
      SUNErrCode red_err =
        ManyVectorAllReduceSum(comm, nvec + 2, psend, precv, use_complex);
      if (red_err != SUN_SUCCESS)
      {
        err  = red_err;
        done = SUNTRUE;
      }
      else
      {
        sunrealtype any_err =
          use_complex ? SUN_CREAL(crecv[nvec]) : SUN_REAL(srecv[nvec]);
        sunrealtype any_def =
          use_complex ? SUN_CREAL(crecv[nvec + 1]) : SUN_REAL(srecv[nvec + 1]);
        if (any_err == ZERO && any_def == ZERO)
        {
          memcpy(result, precv, size);
          done = SUNTRUE;
        }
      }
    }

    if (!done)
    {
      /* Agree on errors and whether any rank needs the fallback pass before
         allowing a child or parent data collective, so a rank-local error can
         never cause collective mismatch or deadlock. */
      err = ManyVectorAgreeDotError(comm, err, &deferred);
      if (err == SUN_SUCCESS && deferred)
      {
        for (int j = 0; j < nvec; j++)
        {
          SUNErrCode child = ManyVectorDot(reverse ? Y[j] : x,
                                           reverse ? x : Y[j], values, j,
                                           use_complex, MV_DOT_DEFERRED,
                                           &deferred);
          if (err == SUN_SUCCESS) { err = child; }
        }
        err = ManyVectorAgreeError(comm, err);
      }
      if (err == SUN_SUCCESS)
      {
        err = ManyVectorAllReduceSum(comm, nvec, values, result, use_complex);
      }
    }
  }
  else
#endif
  {
    if (err == SUN_SUCCESS) { memcpy(result, values, size); }
  }

  if (values && values != stack_buf) { free(values); }
  return err;
}

static SUNErrCode MVAPPEND(nvDotProdComplex)(N_Vector x, N_Vector y,
                                             suncomplextype* result)
{
  return ManyVectorDots(1, x, &y, result, SUNTRUE, SUNFALSE, SUNFALSE);
}

static SUNErrCode MVAPPEND(nvDotProdLocalComplex)(N_Vector x, N_Vector y,
                                                  suncomplextype* result)
{
  return ManyVectorDots(1, x, &y, result, SUNTRUE, SUNTRUE, SUNFALSE);
}

static SUNErrCode MVAPPEND(nvDotProdMultiComplex)(int nvec, N_Vector x,
                                                  N_Vector* Y,
                                                  suncomplextype* result)
{
  return ManyVectorDots(nvec, x, Y, result, SUNTRUE, SUNFALSE, SUNTRUE);
}

static SUNErrCode MVAPPEND(nvDotProdMultiLocalComplex)(int nvec, N_Vector x,
                                                       N_Vector* Y,
                                                       suncomplextype* result)
{
  return ManyVectorDots(nvec, x, Y, result, SUNTRUE, SUNTRUE, SUNTRUE);
}

#ifdef MANYVECTOR_BUILD_WITH_MPI
static SUNErrCode ManyVectorDotAllReduce(int nvec, N_Vector x, void* sum,
                                         size_t element,
                                         sunbooleantype use_complex)
{
  MPI_Comm comm = MANYVECTOR_COMM(x);
  if (comm == MPI_COMM_NULL) { return SUN_ERR_ARG_CORRUPT; }
  if (nvec < 0 || (uintmax_t)nvec > SIZE_MAX / element)
  {
    return SUN_ERR_ARG_OUTOFRANGE;
  }
  if (!nvec) { return SUN_SUCCESS; }

  return ManyVectorAllReduceSum(comm, nvec, sum, sum, use_complex);
}

static SUNErrCode MVAPPEND(nvDotProdMultiAllReduceComplex)(int nvec, N_Vector x,
                                                           suncomplextype* sum)
{
  return ManyVectorDotAllReduce(nvec, x, sum, sizeof(*sum), SUNTRUE);
}
#endif

static void MVAPPEND(SetComplexDotOps)(N_Vector v)
{
  v->ops->nvdotprodcomplex           = MVAPPEND(nvDotProdComplex);
  v->ops->nvdotprodlocalcomplex      = MVAPPEND(nvDotProdLocalComplex);
  v->ops->nvdotprodmulticomplex      = MVAPPEND(nvDotProdMultiComplex);
  v->ops->nvdotprodmultilocalcomplex = MVAPPEND(nvDotProdMultiLocalComplex);
#ifdef MANYVECTOR_BUILD_WITH_MPI
  v->ops->nvdotprodmultiallreducecomplex =
    MVAPPEND(nvDotProdMultiAllReduceComplex);
#endif
}
