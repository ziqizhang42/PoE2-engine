#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <random>

#include "poe2/solved/rules.hpp"
#include "poe2/solved/solver.hpp"
#include "solved_test_support.hpp"

namespace {

using poe2::solved::kUnbounded;
using poe2::solved::Position;
using poe2::solved::Rules;
using poe2::solved::Solver;
using poe2::solved::Stones;
using poe2::solved::testing::plain_minimax;
using poe2::solved::testing::random_position;

constexpr std::size_t kSmallTable = std::size_t{1} << 16;
constexpr std::size_t kTestTable = std::size_t{1} << 22;

// The first player's final margin after opening on `square`.
template <int N>
[[nodiscard]] int margin_after(Solver<N>& solver, int square) {
  return -solver.margin(Rules<N>::instance().play(Position{}, square));
}

template <int N>
void require_solver_matches_plain_minimax() {
  std::mt19937_64 random(400 + N);  // NOLINT(bugprone-random-generator-seed)
  Solver<N> shared(kTestTable);

  for (int empties = 0; empties <= 7; ++empties) {
    for (int sample = 0; sample < 25; ++sample) {
      const Position position = random_position<N>(Rules<N>::kCellCount - empties, random);
      const int expected = plain_minimax<N>(position);

      // A table too small to hold the search still gives the right answer.
      Solver<N> crowded(kSmallTable);
      REQUIRE(crowded.margin(position) == expected);
      REQUIRE(shared.margin(position) == expected);
      REQUIRE(shared.search(position, expected - 1, expected) >= expected);
      REQUIRE(shared.search(position, expected, expected + 1) <= expected);
      REQUIRE(shared.margin_from(position, expected) == expected);
      REQUIRE(shared.margin_from(position, expected - 3) == expected);
      REQUIRE(shared.margin_from(position, -kUnbounded) == expected);
    }
  }
}

}  // namespace

TEST_CASE("the solver matches plain minimax near the end of the game", "[solved]") {
  require_solver_matches_plain_minimax<3>();
  require_solver_matches_plain_minimax<4>();
  require_solver_matches_plain_minimax<5>();
}

TEST_CASE("the solver plays the whole 3x3 game as plain minimax does", "[solved]") {
  Solver<3> solver(kTestTable);
  REQUIRE(solver.margin(Position{}) == plain_minimax<3>(Position{}));
}

TEST_CASE("the 3x3 board is worth 7 to the first player", "[solved]") {
  Solver<3> solver(kTestTable);
  REQUIRE(solver.margin(Position{}) == 7);
  // a1, b1 and b2 stand for every corner, edge and the centre.
  REQUIRE(margin_after(solver, 0) == -1);
  REQUIRE(margin_after(solver, 1) == 2);
  REQUIRE(margin_after(solver, 4) == 7);
}

// The second player can always answer on the square opposite through the centre, which ends
// with equal scores, and the solve shows the first player can hold that from any first move.
TEST_CASE("the 4x4 board is worth 0 after every first move", "[solved]") {
  Solver<4> solver(std::size_t{1} << 26);
  for (int square = 0; square < Rules<4>::kCellCount; ++square) {
    REQUIRE(margin_after(solver, square) == 0);
  }
}
