#ifndef POE2_TESTS_SOLVED_TEST_SUPPORT_HPP
#define POE2_TESTS_SOLVED_TEST_SUPPORT_HPP

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <random>

#include "poe2/solved/bits.hpp"
#include "poe2/solved/combinatorics.hpp"
#include "poe2/solved/rules.hpp"
#include "poe2/solved/solver.hpp"
#include "poe2/solved/table.hpp"

namespace poe2::solved::testing {

[[nodiscard]] inline int random_empty_square(Stones empty, std::mt19937_64& random) {
  auto skipped = static_cast<int>(random() % static_cast<std::uint64_t>(std::popcount(empty)));
  while (skipped-- > 0) {
    empty &= empty - 1;
  }
  return std::countr_zero(empty);
}

template <int N>
[[nodiscard]] Position random_position(int plies, std::mt19937_64& random) {
  const Rules<N>& rules = Rules<N>::instance();
  Position position;
  for (int ply = 0; ply < plies; ++ply) {
    const Stones empty = Rules<N>::kBoardMask & ~position.occupied();
    position = rules.play(position, random_empty_square(empty, random));
  }
  return position;
}

// The margin by trying every line of play, with scores counted from scratch.
template <int N>
[[nodiscard]] int plain_minimax(const Position& position) {
  const Rules<N>& rules = Rules<N>::instance();
  const Stones empty = Rules<N>::kBoardMask & ~position.occupied();
  const auto mover = static_cast<std::size_t>(position.side_to_move());
  if (empty == 0) {
    return rules.score(position.stones[mover]) - rules.score(position.stones[mover ^ 1]);
  }
  int best = -1000;
  for (Stones rest = empty; rest != 0; rest &= rest - 1) {
    Position next = position;
    next.stones[mover] |= Stones{1} << std::countr_zero(rest);
    best = std::max(best, -plain_minimax<N>(next));
  }
  return best;
}

// A table with every value found by search.
template <int N>
[[nodiscard]] Table<N> searched_table(int last_ply, Solver<N>& solver) {
  const Rules<N>& rules = Rules<N>::instance();
  Table<N> table(last_ply);
  for (int ply = 0; ply <= last_ply; ++ply) {
    std::size_t index = 0;
    for (const Stones occupied : table.kept_sets(ply)) {
      std::uint64_t colouring = first_combination((ply + 1) / 2);
      for (std::uint64_t entry = 0; entry < Table<N>::colourings(ply); ++entry, ++index) {
        Position position;
        position.stones[0] = scatter_bits(static_cast<std::uint32_t>(colouring), occupied);
        position.stones[1] = occupied ^ position.stones[0];
        position.scores = {rules.score(position.stones[0]), rules.score(position.stones[1])};
        table.values(ply)[index] =
            static_cast<std::int8_t>(solver.margin(position) - position.lead());
        if (entry + 1 < Table<N>::colourings(ply)) {
          colouring = next_combination(colouring);
        }
      }
    }
  }
  return table;
}

// The first six plies of 4x4, searched once for every test that wants a table.
[[nodiscard]] inline const Table<4>& searched_4x4_table() {
  static const Table<4> table = [] {
    Solver<4> solver(std::size_t{1} << 26);
    return searched_table<4>(6, solver);
  }();
  return table;
}

}  // namespace poe2::solved::testing

#endif  // POE2_TESTS_SOLVED_TEST_SUPPORT_HPP
