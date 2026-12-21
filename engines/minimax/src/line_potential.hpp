#ifndef POE2_MINIMAX_LINE_POTENTIAL_HPP
#define POE2_MINIMAX_LINE_POTENTIAL_HPP

#include <array>
#include <cstdint>
#include <limits>

#include "poe2/board.hpp"
#include "poe2/minimax/net.hpp"

namespace poe2::minimax::pattern_gain {

static_assert(kBoardSize == 7);
static_assert(kMaximumLinePotential <= std::numeric_limits<std::uint8_t>::max());

// A run scores two per adjacent pair plus 2, 4, 8, 16 per contained segment
// of length 4, 5, 6, 7. Estimate lengths 2 through 6 after taking each empty
// square, giving each other empty square a half chance of belonging to the
// player. In quarter points a pair with s stones contributes 4 * 2^s and a
// longer window contributes 2^s. A blocking stone rules the window out.
[[nodiscard]] inline GainLayerTables::LinePotentials line_potentials(int code,
                                                                     int length) noexcept {
  std::array<int, kBoardSize> cells{};
  for (int& cell : cells) {
    cell = code % 3;
    code /= 3;
  }
  GainLayerTables::LinePotentials potential{};
  for (int start = 0; start < length; ++start) {
    int players = 0;
    int stones = 0;
    for (int end = start; end < length; ++end) {
      players |= cells[end];
      if (players == 3) {
        break;
      }
      stones += cells[end] != 0;
      const int size = end - start + 1;
      if (size != 2 && (size < 4 || size > 6)) {
        continue;
      }
      const int weight = (size == 2 ? 4 : 1) << stones;
      for (int offset = start; offset <= end; ++offset) {
        if (cells[offset] == 0) {
          auto& sides = potential.sides[offset];
          if (players != 2) {
            sides[0] += weight;
          }
          if (players != 1) {
            sides[1] += weight;
          }
        }
      }
    }
  }
  return potential;
}

}  // namespace poe2::minimax::pattern_gain

#endif
