# ---------------------------------------------------------------
# SUNDIALS Copyright Start
# Copyright (c) 2025-2026, Lawrence Livermore National Security,
# University of Maryland Baltimore County, and the SUNDIALS contributors.
# All rights reserved.
#
# See the top-level LICENSE and NOTICE files for details.
#
# SPDX-License-Identifier: BSD-3-Clause
# SUNDIALS Copyright End
# ---------------------------------------------------------------
# Repurposed SUNDIALS C examples compiled as standalone benchmark
# executables (bench_ex_<name>) across all 6 native integrator and
# nonlinear solver packages, usable both in-tree (even when
# SUNDIALS_ENABLE_*_EXAMPLES=OFF) and in standalone comparison builds.
# ---------------------------------------------------------------

function(_sundials_bench_add_example target src_rel)
  set(_options MPI)
  set(_one_value_args INCLUDE_SUBDIR)
  set(_multi_value_args REQUIRES LIBS SMOKE_ARGS)
  cmake_parse_arguments(EX "${_options}" "${_one_value_args}"
                        "${_multi_value_args}" ${ARGN})

  set(_src "${_SUNDIALS_BENCH_ROOT_DIR}/../${src_rel}")
  if(NOT EXISTS "${_src}")
    return()
  endif()

  if(EX_MPI AND NOT TARGET MPI::MPI_C)
    return()
  endif()

  foreach(_req IN LISTS EX_REQUIRES)
    if(NOT TARGET "${_req}")
      return()
    endif()
  endforeach()

  add_executable(${target} "${_src}")
  _sundials_bench_apply_common_flags(${target})
  if(src_rel MATCHES "\\.cpp$")
    set_target_properties(${target} PROPERTIES CXX_STANDARD 17
                                               CXX_STANDARD_REQUIRED ON)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(${target} PRIVATE -Wno-unused-parameter)
    endif()
  else()
    set_target_properties(${target} PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED
                                                             ON)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(${target} PRIVATE -Wno-unused-parameter)
    endif()
  endif()
  if(EX_INCLUDE_SUBDIR)
    target_include_directories(
      ${target} PRIVATE "${_SUNDIALS_BENCH_ROOT_DIR}/../${EX_INCLUDE_SUBDIR}")
  endif()
  target_link_libraries(${target} PRIVATE ${EX_REQUIRES} ${EX_LIBS})
  if(EX_MPI)
    target_link_libraries(${target} PRIVATE MPI::MPI_C)
  endif()
  if(UNIX)
    target_link_libraries(${target} PRIVATE m)
  endif()
  _sundials_bench_install(${target} packages)

  if(NOT SUNDIALS_BENCH_STANDALONE
     AND BUILD_TESTING
     AND NOT EX_MPI)
    add_test(NAME "${target}_smoke" COMMAND ${target} ${EX_SMOKE_ARGS})
  endif()
endfunction()

function(sundials_bench_add_example_targets)
  # -------------------------------------------------------------
  # ARKODE (7/7 steppers: ARKStep, ERKStep, MRIStep, LSRKStep, SPRKStep,
  # SplittingStep, ForcingStep)
  # -------------------------------------------------------------
  _sundials_bench_add_example(
    bench_ex_ark_brusselator_1d
    examples/arkode/ark_brusselator/c_1d/ark_brusselator_1d.c
    REQUIRES
    SUNDIALS::arkode
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixband
    SUNDIALS::sunlinsolband)

  _sundials_bench_add_example(
    bench_ex_ark_heat_1d_adapt
    examples/arkode/ark_heat_1d/c_adapt/ark_heat_1d_adapt.c REQUIRES
    SUNDIALS::arkode SUNDIALS::nvecserial SUNDIALS::sunlinsolpcg)

  _sundials_bench_add_example(
    bench_ex_ark_robertson_root
    examples/arkode/ark_robertson/c_root/ark_robertson_root.c
    REQUIRES
    SUNDIALS::arkode
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixdense
    SUNDIALS::sunlinsoldense)

  _sundials_bench_add_example(
    bench_ex_ark_brusselator_1d_mri
    examples/arkode/ark_brusselator/c_1d_mri/ark_brusselator_1d_mri.c
    REQUIRES
    SUNDIALS::arkode
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixband
    SUNDIALS::sunlinsolband)

  _sundials_bench_add_example(
    bench_ex_ark_brusselator_1d_imexmri
    examples/arkode/ark_brusselator/c_1d_imexmri/ark_brusselator_1d_imexmri.c
    REQUIRES
    SUNDIALS::arkode
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixband
    SUNDIALS::sunlinsolband
    SMOKE_ARGS
    0
    0.001)

  _sundials_bench_add_example(
    bench_ex_ark_analytic_lsrk
    examples/arkode/ark_analytic/c_lsrk/ark_analytic_lsrk.c REQUIRES
    SUNDIALS::arkode SUNDIALS::nvecserial)

  _sundials_bench_add_example(
    bench_ex_ark_brusselator_lsrk_domeigest
    examples/arkode/ark_brusselator/c_lsrk_domeigest/ark_brusselator_lsrk_domeigest.c
    REQUIRES
    SUNDIALS::arkode
    SUNDIALS::nvecserial
    SUNDIALS::sundomeigestpower)

  _sundials_bench_add_example(
    bench_ex_ark_harmonic_symplectic
    examples/arkode/ark_harmonic/c/ark_harmonic_symplectic.c
    INCLUDE_SUBDIR
    examples/arkode/ark_harmonic/c
    REQUIRES
    SUNDIALS::arkode
    SUNDIALS::nvecserial)

  _sundials_bench_add_example(
    bench_ex_ark_adv_diff_react_splitting
    examples/arkode/ark_advection_diffusion_reaction/c/ark_advection_diffusion_reaction_splitting.c
    REQUIRES
    SUNDIALS::arkode
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixband
    SUNDIALS::sunlinsolband)

  _sundials_bench_add_example(
    bench_ex_ark_analytic_partitioned
    examples/arkode/ark_analytic/c_partitioned/ark_analytic_partitioned.c
    REQUIRES
    SUNDIALS::arkode
    SUNDIALS::nvecserial
    SMOKE_ARGS
    forcing)

  _sundials_bench_add_example(
    bench_ex_ark_kpr_mt
    examples/arkode/ark_kpr/cpp_mt/ark_kpr_mt.cpp
    INCLUDE_SUBDIR
    examples/utilities
    REQUIRES
    SUNDIALS::arkode
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixdense
    SUNDIALS::sunlinsoldense
    SUNDIALS::sunnonlinsolnewton
    SUNDIALS::sunnonlinsolfixedpoint
    SMOKE_ARGS
    0
    5)

  _sundials_bench_add_example(
    bench_ex_ark_heat_2d
    examples/arkode/ark_heat_2d/cpp/ark_heat_2d.cpp
    INCLUDE_SUBDIR
    examples/utilities
    REQUIRES
    SUNDIALS::arkode
    SUNDIALS::nvecserial
    SUNDIALS::sunlinsolpcg
    SUNDIALS::sunlinsolspgmr
    SMOKE_ARGS
    --mesh
    16
    16
    --output
    1)

  _sundials_bench_add_example(
    bench_ex_ark_conserved_exp_entropy_erk
    examples/arkode/ark_entropy/c_conserved_erk/ark_conserved_exp_entropy_erk.c
    REQUIRES SUNDIALS::arkode SUNDIALS::nvecserial)

  # -------------------------------------------------------------
  # CVODE
  # -------------------------------------------------------------
  _sundials_bench_add_example(
    bench_ex_cv_adv_diff_bnd
    examples/cvode/cv_adv_diff/c/cv_adv_diff_bnd.c
    REQUIRES
    SUNDIALS::cvode
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixband
    SUNDIALS::sunlinsolband)

  _sundials_bench_add_example(
    bench_ex_cv_diurnal_kry_bp
    examples/cvode/cv_diurnal/c_kry_bp/cv_diurnal_kry_bp.c REQUIRES
    SUNDIALS::cvode SUNDIALS::nvecserial SUNDIALS::sunlinsolspgmr)

  _sundials_bench_add_example(
    bench_ex_cv_vdp_auto_nls
    examples/cvode/cv_vdp/c/cv_vdp_auto_nls.c
    REQUIRES
    SUNDIALS::cvode
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixdense
    SUNDIALS::sunlinsoldense
    SUNDIALS::sunnonlinsolauto)

  _sundials_bench_add_example(
    bench_ex_cv_adv_diff_non_p
    examples/cvode/cv_adv_diff/c_mpi_non/cv_adv_diff_non_p.c
    MPI
    REQUIRES
    SUNDIALS::cvode
    SUNDIALS::nvecparallel
    SUNDIALS::sunnonlinsolfixedpoint)

  _sundials_bench_add_example(
    bench_ex_cv_diurnal_kry_bbd_p
    examples/cvode/cv_diurnal/c_mpi_kry_bbd/cv_diurnal_kry_bbd_p.c
    MPI
    REQUIRES
    SUNDIALS::cvode
    SUNDIALS::nvecparallel
    SUNDIALS::sunlinsolspgmr)

  # -------------------------------------------------------------
  # CVODES
  # -------------------------------------------------------------
  _sundials_bench_add_example(
    bench_ex_cvs_diurnal_fsa_kry
    examples/cvodes/cvs_diurnal/c_fsa_kry/cvs_diurnal_fsa_kry.c
    REQUIRES
    SUNDIALS::cvodes
    SUNDIALS::nvecserial
    SUNDIALS::sunlinsolspgmr
    SMOKE_ARGS
    -sensi
    sim
    t)

  _sundials_bench_add_example(
    bench_ex_cvs_adv_diff_asai_bnd
    examples/cvodes/cvs_adv_diff/c_asai_bnd/cvs_adv_diff_asai_bnd.c
    REQUIRES
    SUNDIALS::cvodes
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixband
    SUNDIALS::sunlinsolband)

  _sundials_bench_add_example(
    bench_ex_cvs_food_web_asai_kry
    examples/cvodes/cvs_food_web/c_asai_kry/cvs_food_web_asai_kry.c REQUIRES
    SUNDIALS::cvodes SUNDIALS::nvecserial SUNDIALS::sunlinsolspgmr)

  # -------------------------------------------------------------
  # IDA
  # -------------------------------------------------------------
  _sundials_bench_add_example(
    bench_ex_ida_food_web_bnd
    examples/ida/ida_food_web/c_bnd/ida_food_web_bnd.c
    REQUIRES
    SUNDIALS::ida
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixband
    SUNDIALS::sunlinsolband)

  _sundials_bench_add_example(
    bench_ex_ida_food_web_kry
    examples/ida/ida_food_web/c_kry/ida_food_web_kry.c REQUIRES SUNDIALS::ida
    SUNDIALS::nvecserial SUNDIALS::sunlinsolspgmr)

  _sundials_bench_add_example(
    bench_ex_ida_heat_2d_kry examples/ida/ida_heat_2d/c_kry/ida_heat_2d_kry.c
    REQUIRES SUNDIALS::ida SUNDIALS::nvecserial SUNDIALS::sunlinsolspgmr)

  _sundials_bench_add_example(
    bench_ex_ida_food_web_kry_bbd_p
    examples/ida/ida_food_web/c_mpi_kry_bbd/ida_food_web_kry_bbd_p.c
    MPI
    REQUIRES
    SUNDIALS::ida
    SUNDIALS::nvecparallel
    SUNDIALS::sunlinsolspgmr)

  # -------------------------------------------------------------
  # IDAS
  # -------------------------------------------------------------
  _sundials_bench_add_example(
    bench_ex_idas_food_web_bnd
    examples/idas/idas_food_web/c/idas_food_web_bnd.c
    REQUIRES
    SUNDIALS::idas
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixband
    SUNDIALS::sunlinsolband)

  _sundials_bench_add_example(
    bench_ex_idas_bruss_fsa_kry_bbd_p
    examples/idas/idas_brusselator/c_mpi_fsa_kry_bbd/idas_bruss_fsa_kry_bbd_p.c
    MPI
    REQUIRES
    SUNDIALS::idas
    SUNDIALS::nvecparallel
    SUNDIALS::sunlinsolspgmr)

  _sundials_bench_add_example(
    bench_ex_idas_bruss_asap_kry_bbd_p
    examples/idas/idas_brusselator/c_mpi_asap_kry_bbd/idas_bruss_asap_kry_bbd_p.c
    MPI
    REQUIRES
    SUNDIALS::idas
    SUNDIALS::nvecparallel
    SUNDIALS::sunlinsolspgmr)

  # -------------------------------------------------------------
  # KINSOL
  # -------------------------------------------------------------
  _sundials_bench_add_example(
    bench_ex_kin_laplace_bnd
    examples/kinsol/kin_laplace/c_bnd/kin_laplace_bnd.c
    REQUIRES
    SUNDIALS::kinsol
    SUNDIALS::nvecserial
    SUNDIALS::sunmatrixband
    SUNDIALS::sunlinsolband)

  _sundials_bench_add_example(
    bench_ex_kin_laplace_picard_kry
    examples/kinsol/kin_laplace/c_picard_kry/kin_laplace_picard_kry.c REQUIRES
    SUNDIALS::kinsol SUNDIALS::nvecserial SUNDIALS::sunlinsolspgmr)

  _sundials_bench_add_example(
    bench_ex_kin_food_web_kry examples/kinsol/kin_food_web/c/kin_food_web_kry.c
    REQUIRES SUNDIALS::kinsol SUNDIALS::nvecserial SUNDIALS::sunlinsolspgmr)

  _sundials_bench_add_example(
    bench_ex_kin_food_web_kry_bbd_p
    examples/kinsol/kin_food_web/c_mpi_kry_bbd/kin_food_web_kry_bbd_p.c
    MPI
    REQUIRES
    SUNDIALS::kinsol
    SUNDIALS::nvecparallel
    SUNDIALS::sunlinsolspgmr)
endfunction()
