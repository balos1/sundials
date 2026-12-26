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
