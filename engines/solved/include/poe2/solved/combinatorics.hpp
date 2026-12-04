#ifndef POE2_SOLVED_COMBINATORICS_HPP
#define POE2_SOLVED_COMBINATORICS_HPP

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace poe2::solved {

inline constexpr int kLargestSetSize = 25;

inline constexpr std::array<std::array<std::uint64_t, kLargestSetSize + 1>, kLargestSetSize + 1>
    kBinomials = []() consteval {
      std::array<std::array<std::uint64_t, kLargestSetSize + 1>, kLargestSetSize + 1> table{};
      for (std::size_t n = 0; n <= kLargestSetSize; ++n) {
        table[n][0] = 1;
        for (std::size_t r = 1; r <= n; ++r) {
          table[n][r] = table[n - 1][r - 1] + table[n - 1][r];
        }
      }
      return table;
    }();

// The number of ways to choose r of n things, zero when that is impossible.
[[nodiscard]] constexpr std::uint64_t binomial(int n, int r) noexcept {
  if (r < 0 || n < 0 || r > n) {
    return 0;
  }
  return kBinomials[static_cast<std::size_t>(n)][static_cast<std::size_t>(r)];
}

// The next larger number with as many set bits. `set` must not be zero.
[[nodiscard]] constexpr std::uint64_t next_combination(std::uint64_t set) noexcept {
  const std::uint64_t lowest = set & (~set + 1);
  const std::uint64_t ripple = set + lowest;
  return (((ripple ^ set) >> 2) / lowest) | ripple;
}

// The smallest number with `size` set bits.
[[nodiscard]] constexpr std::uint64_t first_combination(int size) noexcept {
  return (std::uint64_t{1} << size) - 1;
}

// Ranks sets of up to 25 squares among the sets of their size: the set with squares
// p1 < p2 < ... < pj has rank C(p1, 1) + C(p2, 2) + ... + C(pj, j). Sets of one size are ranked
// 0, 1, 2, ... in increasing order of their bit masks, whatever the board size.
class ColexRank final {
 public:
  [[nodiscard]] static const ColexRank& instance() {
    static const ColexRank rank;
    return rank;
  }

  [[nodiscard]] std::uint32_t operator()(std::uint32_t set) const noexcept {
    const std::uint32_t low = set & 511U;
    const std::uint32_t middle = (set >> 9) & 255U;
    const std::uint32_t high = (set >> 17) & 255U;
    const auto below_middle = static_cast<std::uint32_t>(std::popcount(low));
    const std::uint32_t below_high =
        below_middle + static_cast<std::uint32_t>(std::popcount(middle));
    return low_[low * kOrdinals] + middle_[middle * kOrdinals + below_middle] +
           high_[high * kOrdinals + below_high];
  }

 private:
  // A part's contribution depends on how many squares of the set lie below the part.
  static constexpr std::size_t kOrdinals = kLargestSetSize + 1;

  ColexRank() {
    fill(low_, 0);
    fill(middle_, 9);
    fill(high_, 17);
  }

  template <std::size_t Size>
  static void fill(std::array<std::uint32_t, Size>& part, int first_square) {
    for (std::uint32_t squares = 0; squares < Size / kOrdinals; ++squares) {
      for (std::uint32_t below = 0; below < kOrdinals; ++below) {
        std::uint64_t rank = 0;
        int ordinal = static_cast<int>(below);
        for (int bit = 0; (squares >> bit) != 0; ++bit) {
          if (((squares >> bit) & 1U) != 0) {
            rank += binomial(first_square + bit, ++ordinal);
          }
        }
        part[squares * kOrdinals + below] = static_cast<std::uint32_t>(rank);
      }
    }
  }

  std::array<std::uint32_t, 512 * kOrdinals> low_{};
  std::array<std::uint32_t, 256 * kOrdinals> middle_{};
  std::array<std::uint32_t, 256 * kOrdinals> high_{};
};

// The set of `size` squares with the given rank.
[[nodiscard]] constexpr std::uint32_t colex_unrank(std::uint64_t rank, int size) noexcept {
  std::uint32_t set = 0;
  for (int ordinal = size; ordinal >= 1; --ordinal) {
    int square = ordinal - 1;
    while (binomial(square + 1, ordinal) <= rank) {
      ++square;
    }
    rank -= binomial(square, ordinal);
    set |= std::uint32_t{1} << square;
  }
  return set;
}

}  // namespace poe2::solved

#endif  // POE2_SOLVED_COMBINATORICS_HPP
