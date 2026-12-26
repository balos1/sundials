/* -----------------------------------------------------------------------------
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
 * ---------------------------------------------------------------------------*/

#ifndef SUNDIALS_SUNDIALS_LOW_PRECISION_HPP
#define SUNDIALS_SUNDIALS_LOW_PRECISION_HPP

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#ifndef SUNDIALS_HOST_DEVICE
#if defined(__CUDACC__) || defined(__HIPCC__)
#define SUNDIALS_HOST_DEVICE __host__ __device__
#else
#define SUNDIALS_HOST_DEVICE
#endif
#endif

namespace sundials::precision {

// Host storage uses explicit encodings, independent of any native narrow type.
struct binary16
{
  std::uint16_t bits;
};

struct bfloat16
{
  std::uint16_t bits;
};

namespace detail {

template<class T>
using EnableLowPrecisionSource =
  std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double> ||
                     std::is_same_v<T, long double>,
                   int>;

static_assert(std::numeric_limits<float>::is_iec559 &&
                std::numeric_limits<float>::radix == 2 &&
                std::numeric_limits<float>::digits == 24 &&
                std::numeric_limits<float>::min_exponent == -125 &&
                std::numeric_limits<float>::max_exponent == 128,
              "Low-precision conversions require IEEE 754 binary32 float");

static_assert(std::numeric_limits<double>::is_iec559 &&
                std::numeric_limits<double>::radix == 2 &&
                std::numeric_limits<double>::digits == 53 &&
                std::numeric_limits<double>::min_exponent == -1021 &&
                std::numeric_limits<double>::max_exponent == 1024,
              "Low-precision conversions require IEEE 754 binary64 double");

// Generic fallback for long double (handles binary80/128 and IBM double-double).
template<int FractionBits, int Bias, class T>
SUNDIALS_HOST_DEVICE inline std::uint16_t narrow_bits_generic(T value) noexcept
{
  constexpr int min_exponent = 1 - Bias;
  constexpr unsigned inf     = (2u * Bias + 1u) << FractionBits;
  const unsigned sign        = std::signbit(value) ? 0x8000u : 0u;

  if (std::isnan(value))
  {
    return static_cast<std::uint16_t>(sign | inf | (1u << (FractionBits - 1)));
  }
  if (std::isinf(value)) { return static_cast<std::uint16_t>(sign | inf); }
  if (value == T{0}) { return static_cast<std::uint16_t>(sign); }

  int exponent;
  const T fraction = std::frexp(std::fabs(value), &exponent);
  if (exponent > Bias + 1) { return static_cast<std::uint16_t>(sign | inf); }
  if (exponent < min_exponent - FractionBits)
  {
    return static_cast<std::uint16_t>(sign);
  }

  const bool normal = exponent > min_exponent;
  const int shift   = normal ? 1 : exponent - min_exponent;
  const T scaled    = std::ldexp(fraction, FractionBits + shift);
  auto rounded      = static_cast<unsigned>(scaled);
  const T remainder = scaled - static_cast<T>(rounded);
  if (remainder > T{0.5} || (remainder == T{0.5} && (rounded & 1u)))
  {
    ++rounded;
  }

  const unsigned base = normal ? exponent - min_exponent - 1 : 0;
  return static_cast<std::uint16_t>(sign | ((base << FractionBits) + rounded));
}

SUNDIALS_HOST_DEVICE inline std::uint16_t float_to_binary16_bits(
  float value) noexcept
{
  std::uint32_t u;
  std::memcpy(&u, &value, sizeof(u));
  const std::uint16_t sign = static_cast<std::uint16_t>((u >> 16) & 0x8000u);
  const std::uint32_t abs_u = u & 0x7fffffffu;

  if (abs_u > 0x7f800000u)
  {
    return static_cast<std::uint16_t>(sign | 0x7e00u);
  }
  if (abs_u >= 0x47800000u)
  {
    return static_cast<std::uint16_t>(sign | 0x7c00u);
  }
  if (abs_u >= 0x38800000u)
  {
    const std::uint32_t h          = abs_u - 0x38000000u;
    const std::uint32_t round_bias = 0x0fffu + ((h >> 13) & 1u);
    return static_cast<std::uint16_t>(sign | ((h + round_bias) >> 13));
  }
  if (abs_u < 0x33000000u) { return sign; }

  const int exp           = static_cast<int>(abs_u >> 23) - 127;
  const std::uint32_t sig = (abs_u & 0x007fffffu) | 0x00800000u;
  const int shift         = (-14 - exp) + 13;
  const std::uint32_t mask     = (std::uint32_t{1} << shift) - 1u;
  const std::uint32_t half_bit = std::uint32_t{1} << (shift - 1);
  const std::uint32_t rem      = sig & mask;
  std::uint32_t q              = sig >> shift;
  if (rem > half_bit || (rem == half_bit && (q & 1u))) { ++q; }
  return static_cast<std::uint16_t>(sign | q);
}

SUNDIALS_HOST_DEVICE inline std::uint16_t float_to_bfloat16_bits(
  float value) noexcept
{
  std::uint32_t u;
  std::memcpy(&u, &value, sizeof(u));
  const std::uint32_t abs_u = u & 0x7fffffffu;

  if (abs_u > 0x7f800000u)
  {
    return static_cast<std::uint16_t>(((u >> 16) & 0x8000u) | 0x7fc0u);
  }
  if (abs_u == 0x7f800000u) { return static_cast<std::uint16_t>(u >> 16); }

  const std::uint32_t round_bias = 0x7fffu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>((u + round_bias) >> 16);
}

template<int FractionBits, int Bias>
SUNDIALS_HOST_DEVICE inline std::uint16_t double_to_narrow_bits(
  double value) noexcept
{
  std::uint64_t u;
  std::memcpy(&u, &value, sizeof(u));
  const std::uint16_t sign  = static_cast<std::uint16_t>((u >> 48) & 0x8000u);
  const std::uint64_t abs_u = u & 0x7fffffffffffffffULL;

  constexpr unsigned inf_bits = (2u * Bias + 1u) << FractionBits;
  constexpr unsigned nan_bits = inf_bits | (1u << (FractionBits - 1));
  constexpr int min_exp       = 1 - Bias;
  constexpr int norm_shift    = 52 - FractionBits;

  if (abs_u > 0x7ff0000000000000ULL)
  {
    return static_cast<std::uint16_t>(sign | nan_bits);
  }

  constexpr std::uint64_t ovf_thresh =
    static_cast<std::uint64_t>(1023 + Bias + 1) << 52;
  if (abs_u >= ovf_thresh)
  {
    return static_cast<std::uint16_t>(sign | inf_bits);
  }

  constexpr std::uint64_t norm_thresh =
    static_cast<std::uint64_t>(1023 + min_exp) << 52;
  if (abs_u >= norm_thresh)
  {
    constexpr std::uint64_t rebias =
      static_cast<std::uint64_t>(1023 - Bias) << 52;
    const std::uint64_t h = abs_u - rebias;
    const std::uint64_t round_bias =
      ((std::uint64_t{1} << (norm_shift - 1)) - 1ULL) +
      ((h >> norm_shift) & 1ULL);
    return static_cast<std::uint16_t>(sign | ((h + round_bias) >> norm_shift));
  }

  constexpr std::uint64_t underflow_thresh =
    static_cast<std::uint64_t>(1023 + min_exp - FractionBits - 1) << 52;
  if (abs_u < underflow_thresh) { return sign; }

  const int exp           = static_cast<int>(abs_u >> 52) - 1023;
  const std::uint64_t sig = (abs_u & 0x000fffffffffffffULL) |
                            0x0010000000000000ULL;
  const int shift              = (min_exp - exp) + norm_shift;
  const std::uint64_t mask     = (std::uint64_t{1} << shift) - 1ULL;
  const std::uint64_t half_bit = std::uint64_t{1} << (shift - 1);
  const std::uint64_t rem      = sig & mask;
  std::uint64_t q              = sig >> shift;
  if (rem > half_bit || (rem == half_bit && (q & 1ULL))) { ++q; }
  return static_cast<std::uint16_t>(sign | q);
}

SUNDIALS_HOST_DEVICE inline float binary16_bits_to_float(
  std::uint16_t bits) noexcept
{
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
  const std::uint32_t exp  = (bits >> 10) & 0x1fu;
  std::uint32_t mant       = bits & 0x03ffu;
  std::uint32_t u;

  if (exp == 0x1fu)
  {
    u = sign | 0x7f800000u | (mant ? 0x00400000u : 0u);
  }
  else if (exp == 0u)
  {
    if (mant == 0u) { u = sign; }
    else
    {
      int e = 127 - 14;
      while ((mant & 0x0400u) == 0u)
      {
        mant <<= 1;
        --e;
      }
      mant &= 0x03ffu;
      u = sign | (static_cast<std::uint32_t>(e) << 23) | (mant << 13);
    }
  }
  else
  {
    u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }

  float result;
  std::memcpy(&result, &u, sizeof(result));
  return result;
}

SUNDIALS_HOST_DEVICE inline float bfloat16_bits_to_float(
  std::uint16_t bits) noexcept
{
  std::uint32_t u;
  if ((bits & 0x7fffu) > 0x7f80u)
  {
    u = (static_cast<std::uint32_t>(bits & 0x8000u) << 16) | 0x7fc00000u;
  }
  else { u = static_cast<std::uint32_t>(bits) << 16; }

  float result;
  std::memcpy(&result, &u, sizeof(result));
  return result;
}

} // namespace detail

// Host-only conversions support float (binary32), double (binary64), and
// long double, with gradual underflow. Narrowing rounds directly to nearest,
// ties to even, regardless of the active rounding direction. Widening is exact
// for finite values. In both directions NaNs keep their sign but lose their
// payload: narrowing sets only the quiet bit, and widening uses float quiet_NaN.
template<class T, detail::EnableLowPrecisionSource<T> = 0>
SUNDIALS_HOST_DEVICE inline binary16 to_binary16(T value) noexcept
{
  if constexpr (std::is_same_v<T, float>)
  {
    return binary16{detail::float_to_binary16_bits(value)};
  }
  else if constexpr (std::is_same_v<T, double>)
  {
    return binary16{detail::double_to_narrow_bits<10, 15>(value)};
  }
  else { return binary16{detail::narrow_bits_generic<10, 15>(value)}; }
}

template<class T, detail::EnableLowPrecisionSource<T> = 0>
SUNDIALS_HOST_DEVICE inline bfloat16 to_bfloat16(T value) noexcept
{
  if constexpr (std::is_same_v<T, float>)
  {
    return bfloat16{detail::float_to_bfloat16_bits(value)};
  }
  else if constexpr (std::is_same_v<T, double>)
  {
    return bfloat16{detail::double_to_narrow_bits<7, 127>(value)};
  }
  else { return bfloat16{detail::narrow_bits_generic<7, 127>(value)}; }
}

SUNDIALS_HOST_DEVICE inline float from_binary16(binary16 value) noexcept
{
  return detail::binary16_bits_to_float(value.bits);
}

SUNDIALS_HOST_DEVICE inline float from_bfloat16(bfloat16 value) noexcept
{
  return detail::bfloat16_bits_to_float(value.bits);
}

} // namespace sundials::precision

#endif // SUNDIALS_SUNDIALS_LOW_PRECISION_HPP
