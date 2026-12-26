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

#ifndef SUNDIALS_FORMAT_DISPATCH_HPP
#define SUNDIALS_FORMAT_DISPATCH_HPP

#include <cstddef>
#include <type_traits>
#include <utility>

#include <sundials/sundials_errors.h>
#include <sundials/sundials_precision.hpp>

namespace sundials::precision {

template<SUNPrecision... Ids>
struct format_list
{};

namespace detail {

template<SUNPrecision Id>
using format_id = std::integral_constant<SUNPrecision, Id>;

template<class List>
struct format_dispatch;

template<SUNPrecision... Ids>
struct format_dispatch<format_list<Ids...>>
{
  SUNDIALS_HOST_DEVICE static constexpr bool contains(SUNPrecision tag)
  {
    return ((tag == Ids) || ...);
  }

  template<class F>
  SUNDIALS_HOST_DEVICE static SUNErrCode checked(SUNPrecision tag, F&& f)
  {
    SUNErrCode status = SUN_ERR_ARG_INCOMPATIBLE;
    (void)((tag == Ids && (status = std::forward<F>(f)(format_id<Ids>{}), true)) ||
           ...);
    return status;
  }

  template<class F>
  SUNDIALS_HOST_DEVICE static SUNErrCode known(SUNPrecision tag, F&& f)
  {
    if constexpr (sizeof...(Ids) == 1)
    {
      return (std::forward<F>(f)(format_id<Ids>{}), ...);
    }
    else { return checked(tag, std::forward<F>(f)); }
  }
};

} // namespace detail

// Return true iff tag is in List.
template<class List>
SUNDIALS_HOST_DEVICE constexpr bool contains(SUNPrecision tag)
{
  return detail::format_dispatch<List>::contains(tag);
}

// Call f once for the matching ID and return its SUNErrCode. A tag not in List
// returns SUN_ERR_ARG_INCOMPATIBLE without calling f.
template<class List, class F>
SUNDIALS_HOST_DEVICE SUNErrCode dispatch(SUNPrecision tag, F&& f)
{
  return detail::format_dispatch<List>::checked(tag, std::forward<F>(f));
}

// Precondition: tag is already known to be in List. For a singleton List,
// tag is ignored and f is called directly with the sole ID, without a check.
template<class List, class F>
SUNDIALS_HOST_DEVICE SUNErrCode dispatch_known(SUNPrecision tag, F&& f)
{
  return detail::format_dispatch<List>::known(tag, std::forward<F>(f));
}

} // namespace sundials::precision

#endif
