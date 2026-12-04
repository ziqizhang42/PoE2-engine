#ifndef POE2_SOLVED_BITS_HPP
#define POE2_SOLVED_BITS_HPP

#include <bit>
#include <cstdint>

#if defined(__BMI2__)
#include <immintrin.h>
#endif

namespace poe2::solved {

// The bits of `value` at the set bits of `mask`, packed together from bit 0 up.
[[nodiscard]] constexpr std::uint32_t gather_bits_portable(std::uint32_t value,
                                                           std::uint32_t mask) noexcept {
  std::uint32_t gathered = 0;
  for (int index = 0; mask != 0; ++index, mask &= mask - 1) {
    gathered |= ((value >> std::countr_zero(mask)) & 1U) << index;
  }
  return gathered;
}

// The low bits of `value` spread out to the set bits of `mask`, lowest first.
[[nodiscard]] constexpr std::uint32_t scatter_bits_portable(std::uint32_t value,
                                                            std::uint32_t mask) noexcept {
  std::uint32_t scattered = 0;
  for (int index = 0; mask != 0; ++index, mask &= mask - 1) {
    scattered |= ((value >> index) & 1U) << std::countr_zero(mask);
  }
  return scattered;
}

[[nodiscard]] inline std::uint32_t gather_bits(std::uint32_t value, std::uint32_t mask) noexcept {
#if defined(__BMI2__)
  return _pext_u32(value, mask);
#else
  return gather_bits_portable(value, mask);
#endif
}

[[nodiscard]] inline std::uint32_t scatter_bits(std::uint32_t value, std::uint32_t mask) noexcept {
#if defined(__BMI2__)
  return _pdep_u32(value, mask);
#else
  return scatter_bits_portable(value, mask);
#endif
}

}  // namespace poe2::solved

#endif  // POE2_SOLVED_BITS_HPP
