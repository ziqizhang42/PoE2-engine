#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "poe2/solved/analysis.hpp"
#include "poe2/solved/rules.hpp"
#include "poe2/solved/solver.hpp"
#include "poe2/solved/table.hpp"
#include "solved_test_support.hpp"

namespace {

using poe2::solved::Analysis;
using poe2::solved::Analyzer;
using poe2::solved::Line;
using poe2::solved::Position;
using poe2::solved::Rules;
using poe2::solved::Solver;
using poe2::solved::Stones;
using poe2::solved::Table;
using poe2::solved::testing::random_position;
using poe2::solved::testing::searched_4x4_table;

constexpr std::size_t kSearchBytes = std::size_t{1} << 24;

// Everything an analysis promises, against a separate search of each move.
template <int N>
void require_exact(Analyzer<N>& analyzer, Solver<N>& solver, const Position& position) {
  const Rules<N>& rules = Rules<N>::instance();
  std::vector<Analysis> updates;
  const Analysis analysis =
      analyzer.analyze(position, [&](const Analysis& update) { updates.push_back(update); });

  Stones covered = 0;
  for (std::size_t index = 0; index < analysis.lines.size(); ++index) {
    const Line& line = analysis.lines[index];
    REQUIRE(line.equivalent_squares.front() == line.square);
    REQUIRE(line.best_line.front() == line.square);
    for (const int square : line.equivalent_squares) {
      REQUIRE((covered & (Stones{1} << square)) == 0);
      covered |= Stones{1} << square;
      REQUIRE(-solver.margin(rules.play(position, square)) == line.margin);
    }
    if (index > 0) {
      const Line& before = analysis.lines[index - 1];
      REQUIRE((before.margin > line.margin ||
               (before.margin == line.margin && before.square < line.square)));
    }
  }
  REQUIRE(covered == (Rules<N>::kBoardMask & ~position.occupied()));

  // The first line is played out, and playing it gives the margin it names.
  const Line& best = analysis.lines.front();
  Position end = position;
  for (const int square : best.best_line) {
    REQUIRE((end.occupied() & (Stones{1} << square)) == 0);
    end = rules.play(end, square);
  }
  REQUIRE(end.ply() == Rules<N>::kCellCount);
  const auto mover = static_cast<std::size_t>(position.side_to_move());
  REQUIRE(end.scores[mover] - end.scores[mover ^ 1] == best.margin);

  // The early report differs only in how far the first line's best line goes.
  REQUIRE(updates.size() == 1);
  Analysis early = updates.front();
  REQUIRE(early.lines.front().best_line.size() <= best.best_line.size());
  REQUIRE(std::equal(early.lines.front().best_line.begin(), early.lines.front().best_line.end(),
                     best.best_line.begin()));
  early.lines.front().best_line = best.best_line;
  early.nodes = analysis.nodes;
  REQUIRE(early == analysis);
}

template <int N>
void require_exact_without_table(int fewest_stones) {
  std::mt19937_64 random(500 + N);  // NOLINT(bugprone-random-generator-seed)
  Analyzer<N> analyzer(nullptr, kSearchBytes);
  Solver<N> solver(kSearchBytes);
  for (int ply = fewest_stones; ply < Rules<N>::kCellCount; ++ply) {
    for (int sample = 0; sample < 6; ++sample) {
      require_exact(analyzer, solver, random_position<N>(ply, random));
    }
  }
}

}  // namespace

TEST_CASE("the empty 3x3 board has three kinds of first move", "[solved]") {
  Analyzer<3> analyzer(nullptr, kSearchBytes);
  const Analysis analysis = analyzer.analyze(Position{});

  REQUIRE(analysis.lines.size() == 3);
  REQUIRE(analysis.lines[0].equivalent_squares == std::vector<int>{4});
  REQUIRE(analysis.lines[0].margin == 7);
  REQUIRE(analysis.lines[0].best_line.size() == 9);
  REQUIRE(analysis.lines[1].equivalent_squares == std::vector<int>{1, 3, 5, 7});
  REQUIRE(analysis.lines[1].margin == 2);
  REQUIRE(analysis.lines[1].best_line == std::vector<int>{1});
  REQUIRE(analysis.lines[2].equivalent_squares == std::vector<int>{0, 2, 6, 8});
  REQUIRE(analysis.lines[2].margin == -1);
}

TEST_CASE("an analysis without a table is exact", "[solved]") {
  require_exact_without_table<3>(0);
  require_exact_without_table<4>(6);
  require_exact_without_table<5>(16);
}

// An engine analyzes one position after another for as long as its page is open, and what the
// search remembers of earlier positions must not crowd out the position being searched.
TEST_CASE("analyses on one analyzer do not slow each other down", "[solved]") {
  constexpr std::size_t kCrowdedBytes = std::size_t{1} << 14;
  constexpr int kStones = 6;
  constexpr int kPositions = 60;
  std::mt19937_64 random(8);  // NOLINT(bugprone-random-generator-seed)
  Analyzer<4> reused(nullptr, kCrowdedBytes);
  std::uint64_t reused_nodes = 0;
  std::uint64_t fresh_nodes = 0;

  for (int sample = 0; sample < kPositions; ++sample) {
    const Position position = random_position<4>(kStones, random);
    Analyzer<4> fresh(nullptr, kCrowdedBytes);
    const Analysis expected = fresh.analyze(position);
    const Analysis analysis = reused.analyze(position);
    REQUIRE(analysis.lines == expected.lines);
    fresh_nodes += expected.nodes;
    reused_nodes += analysis.nodes;
  }
  REQUIRE(reused_nodes * 4 <= fresh_nodes * 5);
}

TEST_CASE("an analyzer after new_game counts the positions a new one counts", "[solved]") {
  std::mt19937_64 random(9);  // NOLINT(bugprone-random-generator-seed)
  Analyzer<4> reused(nullptr, kSearchBytes);
  const Position position = random_position<4>(5, random);
  for (int sample = 0; sample < 4; ++sample) {
    static_cast<void>(reused.analyze(random_position<4>(5, random)));
  }
  static_cast<void>(reused.analyze(position));

  Analyzer<4> fresh(nullptr, kSearchBytes);
  const Analysis expected = fresh.analyze(position);
  REQUIRE(reused.analyze(position).nodes < expected.nodes);
  reused.new_game();
  REQUIRE(reused.analyze(position) == expected);
}

TEST_CASE("an analysis with a table is exact on both sides of the table's edge", "[solved]") {
  Solver<4> solver(std::size_t{1} << 26);
  const auto table = std::make_shared<const Table<4>>(searched_4x4_table());
  Analyzer<4> analyzer(table, kSearchBytes);
  std::mt19937_64 random(6);  // NOLINT(bugprone-random-generator-seed)

  for (int ply = 0; ply <= 9; ++ply) {
    for (int sample = 0; sample < 12; ++sample) {
      require_exact(analyzer, solver, random_position<4>(ply, random));
    }
  }
}

TEST_CASE("positions the table answers are not searched until their best line is extended",
          "[solved]") {
  const auto table = std::make_shared<const Table<4>>(searched_4x4_table());
  Analyzer<4> analyzer(table, kSearchBytes);
  std::mt19937_64 random(7);  // NOLINT(bugprone-random-generator-seed)

  for (int ply = 0; ply <= 6; ++ply) {
    const Position position = random_position<4>(ply, random);
    std::vector<Analysis> updates;
    const Analysis analysis =
        analyzer.analyze(position, [&](const Analysis& update) { updates.push_back(update); });
    REQUIRE(updates.size() == 1);
    // Up to five stones every reply is in the table; at six the replies are searched.
    REQUIRE((updates.front().nodes == 0) == (ply <= 5));
    // The table carries a line as far as the position with six stones.
    const std::size_t table_moves = ply <= 5 ? static_cast<std::size_t>(6 - ply) : 1;
    REQUIRE(updates.front().lines.front().best_line.size() == table_moves);
    REQUIRE(analysis.lines.front().best_line.size() == static_cast<std::size_t>(16 - ply));
  }
}
