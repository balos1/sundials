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

sundials_add_executable(nvec_mixed_precision_matvec
                        nvec_mixed_precision_matvec.c)
target_link_libraries(nvec_mixed_precision_matvec
                      PRIVATE sundials_nvecserial sundials_sunmatrixdense
                              ${EXE_EXTRA_LINK_LIBS})
set_target_properties(nvec_mixed_precision_matvec PROPERTIES FOLDER "Examples")

sundials_add_test(nvec_mixed_precision_matvec nvec_mixed_precision_matvec
                  NO_DIFF)

if(SUNDIALS_ENABLE_CVODE AND NOT SUNDIALS_SCALAR_TYPE STREQUAL "COMPLEX")
  sundials_add_executable(cv_roberts_mixed_precision
                          cv_roberts_mixed_precision.c)
  target_link_libraries(cv_roberts_mixed_precision
                        PRIVATE sundials_cvode sundials_nvecserial
                                sundials_sunmatrixdense sundials_sunlinsoldense
                                ${EXE_EXTRA_LINK_LIBS})
  set_target_properties(cv_roberts_mixed_precision PROPERTIES FOLDER "Examples")
  sundials_add_test(cv_roberts_mixed_precision cv_roberts_mixed_precision
                    NO_DIFF)
endif()
