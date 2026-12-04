#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <random>

#include "poe2/board.hpp"
#include "poe2/solved/bits.hpp"
#include "poe2/solved/rules.hpp"
#include "solved_test_support.hpp"

namespace {

using poe2::solved::kSymmetryCount;
using poe2::solved::Position;
using poe2::solved::Rules;
using poe2::solved::Stones;
using poe2::solved::testing::random_empty_square;

// A small board placed in the corner of the 7x7 board keeps every run it has, so the 7x7 game
// must score it the same way.
template <int N>
void require_scores_match_the_7x7_game() {
  const Rules<N>& rules = Rules<N>::instance();
  std::mt19937_64 random(100 + N);  // NOLINT(bugprone-random-generator-seed)

  for (int game = 0; game < 300; ++game) {
    Position small;
    poe2::Position large;
    for (int ply = 0; ply < Rules<N>::kCellCount; ++ply) {
      const Stones empty = Rules<N>::kBoardMask & ~small.occupied();
      const int square = random_empty_square(empty, random);
      small = rules.play(small, square);
      // The 7x7 game alternates the same two players, so the embedded stones keep their owners.
      REQUIRE(large.play(poe2::Square{square / N, square % N}));

      REQUIRE(small.scores[0] == large.score(poe2::Player::kOne));
      REQUIRE(small.scores[1] == large.score(poe2::Player::kTwo));
      REQUIRE(rules.score(small.stones[0]) == small.scores[0]);
      REQUIRE(rules.score(small.stones[1]) == small.scores[1]);
    }
  }
}

template <int N>
void require_lines_gathered_alike() {
  const Rules<N>& rules = Rules<N>::instance();
  std::mt19937_64 random(200 + N);  // NOLINT(bugprone-random-generator-seed)

  for (int sample = 0; sample < 20000; ++sample) {
    const auto stones = static_cast<Stones>(random()) & Rules<N>::kBoardMask;
    for (const typename Rules<N>::Line& line : rules.lines()) {
      const std::uint32_t expected = poe2::solved::gather_bits_portable(stones, line.mask);
      REQUIRE(rules.line_pattern_portable(stones, line) == expected);
      REQUIRE(rules.line_pattern(stones, line) == expected);
    }
  }
}

template <int N>
void require_symmetries_keep_scores() {
  const Rules<N>& rules = Rules<N>::instance();
  std::mt19937_64 random(300 + N);  // NOLINT(bugprone-random-generator-seed)

  for (int sample = 0; sample < 2000; ++sample) {
    const auto stones = static_cast<Stones>(random()) & Rules<N>::kBoardMask;
    for (int symmetry = 0; symmetry < kSymmetryCount; ++symmetry) {
      const Stones image = rules.image(symmetry, stones);
      REQUIRE(std::popcount(image) == std::popcount(stones));
      REQUIRE(rules.score(image) == rules.score(stones));
      REQUIRE(rules.image(Rules<N>::inverse(symmetry), image) == stones);
    }
  }

  for (int symmetry = 0; symmetry < kSymmetryCount; ++symmetry) {
    for (int square = 0; square < Rules<N>::kCellCount; ++square) {
      REQUIRE(rules.image(symmetry, Stones{1} << square) ==
              Stones{1} << rules.image_square(symmetry, square));
    }
  }
}

}  // namespace

TEST_CASE("small-board scores match the 7x7 game", "[solved]") {
  require_scores_match_the_7x7_game<3>();
  require_scores_match_the_7x7_game<4>();
  require_scores_match_the_7x7_game<5>();
}

TEST_CASE("a line's stones are gathered the same way with and without BMI2", "[solved]") {
  require_lines_gathered_alike<3>();
  require_lines_gathered_alike<4>();
  require_lines_gathered_alike<5>();
}

TEST_CASE("bits are gathered and scattered the same way with and without BMI2", "[solved]") {
  std::mt19937_64 random(7);  // NOLINT(bugprone-random-generator-seed)
  for (int sample = 0; sample < 20000; ++sample) {
    const auto value = static_cast<std::uint32_t>(random());
    const auto mask = static_cast<std::uint32_t>(random());
    const std::uint32_t gathered = poe2::solved::gather_bits_portable(value, mask);
    REQUIRE(poe2::solved::gather_bits(value, mask) == gathered);
    REQUIRE(poe2::solved::scatter_bits(value, mask) ==
            poe2::solved::scatter_bits_portable(value, mask));
    REQUIRE(poe2::solved::scatter_bits_portable(gathered, mask) == (value & mask));
  }
}

TEST_CASE("turning and mirroring a small board keeps its score", "[solved]") {
  require_symmetries_keep_scores<3>();
  require_symmetries_keep_scores<4>();
  require_symmetries_keep_scores<5>();
}
