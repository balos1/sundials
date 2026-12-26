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

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include <sundials/precision/sundials_format_dispatch.hpp>

#include "sundials_compiled_formats.hpp"

namespace sp = sundials::precision;

static_assert(sp::contains<sp::compiled::nvector_serial>(SUN_PRECISION_WORKING));
static_assert(
  sp::contains<sp::compiled::sunmatrix_dense>(SUN_PRECISION_WORKING));

using formats =
  sp::format_list<SUN_PRECISION_HALF, SUN_PRECISION_COMPLEX_HALF, SUN_PRECISION_DOUBLE>;
using singleton = sp::format_list<SUN_PRECISION_DOUBLE>;

#define CHECK(...)                                                           \
  do {                                                                       \
    if (!(__VA_ARGS__))                                                      \
    {                                                                        \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
      std::abort();                                                          \
    }                                                                        \
  }                                                                          \
  while (false)

void check_dispatch()
{
  int calls             = 0;
  SUNPrecision selected = SUN_PRECISION_NONE;
  auto visit            = [&](auto id) -> SUNErrCode
  {
    using tag_type = decltype(id);
    static_assert(
      std::is_same_v<tag_type, std::integral_constant<SUNPrecision, tag_type::value>>);
    ++calls;
    selected = tag_type::value;
    return selected == SUN_PRECISION_DOUBLE ? SUN_ERR_ARG_OUTOFRANGE
                                            : SUN_SUCCESS;
  };

  for (SUNPrecision tag :
       {SUN_PRECISION_HALF, SUN_PRECISION_COMPLEX_HALF, SUN_PRECISION_DOUBLE})
  {
    CHECK(sp::contains<formats>(tag));
    calls               = 0;
    selected            = SUN_PRECISION_NONE;
    const auto expected = tag == SUN_PRECISION_DOUBLE ? SUN_ERR_ARG_OUTOFRANGE
                                                      : SUN_SUCCESS;
    CHECK(sp::dispatch<formats>(tag, visit) == expected);
    CHECK(calls == 1 && selected == tag);
    CHECK(sp::dispatch_known<formats>(tag, visit) == expected);
    CHECK(calls == 2 && selected == tag);
  }

  static_assert(sp::contains<formats>(SUN_PRECISION_HALF));
  static_assert(!sp::contains<formats>(SUN_PRECISION_SINGLE));
  static_assert(sp::contains<singleton>(SUN_PRECISION_DOUBLE));
  static_assert(!sp::contains<singleton>(SUN_PRECISION_HALF));

  CHECK(sp::dispatch_known<singleton>(SUN_PRECISION_DOUBLE, visit) ==
        SUN_ERR_ARG_OUTOFRANGE);
  CHECK(calls == 3 && selected == SUN_PRECISION_DOUBLE);
  for (SUNPrecision tag : {SUN_PRECISION_SINGLE, SUN_PRECISION_USER_MIN})
  {
    CHECK(!sp::contains<formats>(tag));
    CHECK(sp::dispatch<formats>(tag, visit) == SUN_ERR_ARG_INCOMPATIBLE);
    CHECK(calls == 3 && selected == SUN_PRECISION_DOUBLE);
  }
}

int main()
{
  check_dispatch();
  return 0;
}
