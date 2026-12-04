#include "poe2/solved/analysis.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <utility>

namespace poe2::solved {

namespace {

// The groups of empty squares that the position's own symmetries carry into each other.
template <int N>
[[nodiscard]] std::vector<Stones> move_groups(const Position& position) {
  const Rules<N>& rules = Rules<N>::instance();
  std::array<int, kSymmetryCount> kept{};
  std::size_t kept_count = 0;
  for (int symmetry = 0; symmetry < kSymmetryCount; ++symmetry) {
    if (rules.image(symmetry, position.stones[0]) == position.stones[0] &&
        rules.image(symmetry, position.stones[1]) == position.stones[1]) {
      kept[kept_count++] = symmetry;
    }
  }

  std::vector<Stones> groups;
  Stones ungrouped = Rules<N>::kBoardMask & ~position.occupied();
  while (ungrouped != 0) {
    const int square = std::countr_zero(ungrouped);
    Stones group = 0;
    for (std::size_t index = 0; index < kept_count; ++index) {
      group |= Stones{1} << rules.image_square(kept[index], square);
    }
    groups.push_back(group);
    ungrouped &= ~group;
  }
  return groups;
}

[[nodiscard]] std::vector<int> squares_of(Stones stones) {
  std::vector<int> squares;
  for (; stones != 0; stones &= stones - 1) {
    squares.push_back(std::countr_zero(stones));
  }
  return squares;
}

}  // namespace

template <int N>
Analyzer<N>::Analyzer(std::shared_ptr<const Table<N>> table, std::size_t search_bytes)
    : table_(std::move(table)), solver_(search_bytes) {}

template <int N>
Analysis Analyzer<N>::analyze(const Position& position, const AnalysisSink& known) {
  const Rules<N>& rules = Rules<N>::instance();
  solver_.start_unrelated_search();
  const std::uint64_t nodes_before = solver_.nodes();
  Analysis analysis;
  for (const Stones group : move_groups<N>(position)) {
    const int square = std::countr_zero(group);
    analysis.lines.push_back(Line{
        .square = square,
        .equivalent_squares = squares_of(group),
        .margin = -margin(rules.play(position, square)),
        .best_line = {square},
    });
  }
  std::ranges::stable_sort(analysis.lines, std::greater{}, &Line::margin);
  for (Line& line : analysis.lines) {
    follow_table(rules.play(position, line.square), line.best_line);
  }
  analysis.nodes = solver_.nodes() - nodes_before;
  if (known) {
    known(analysis);
  }

  Line& best = analysis.lines.front();
  Position end = position;
  for (const int square : best.best_line) {
    end = rules.play(end, square);
  }
  follow_search(end, best.best_line.size() % 2 == 0 ? best.margin : -best.margin, best.best_line);
  analysis.nodes = solver_.nodes() - nodes_before;
  return analysis;
}

template <int N>
int Analyzer<N>::margin(const Position& position) {
  const int ply = position.ply();
  if (table_ != nullptr && table_->covers(ply)) {
    return table_->margin(position);
  }
  if (table_ != nullptr && table_->covers(ply - 1)) {
    return solver_.margin_from(position, floor_from_table(position));
  }
  return solver_.margin(position);
}

// A bound from the positions before each of the last mover's stones, which the table holds:
// the position before stone s is worth at least gain(s) - value(here) to its mover, so
// value(here) is at least gain(s) - value(before s).
template <int N>
int Analyzer<N>::floor_from_table(const Position& position) const noexcept {
  const Rules<N>& rules = Rules<N>::instance();
  const auto last_mover = static_cast<std::size_t>(position.side_to_move() ^ 1);
  int floor = -kUnbounded;
  for (Stones rest = position.stones[last_mover]; rest != 0; rest &= rest - 1) {
    const int square = std::countr_zero(rest);
    Position before = position;
    before.stones[last_mover] &= ~(Stones{1} << square);
    const Stones stones = before.stones[last_mover];
    floor = std::max(floor, rules.gain(stones, rules.in_runs(stones), square) -
                                table_->remaining_margin(before));
  }
  return position.lead() + floor;
}

// Extends the line with best moves for as long as the table knows every reply's value.
template <int N>
void Analyzer<N>::follow_table(Position position, std::vector<int>& line) const {
  const Rules<N>& rules = Rules<N>::instance();
  while (table_ != nullptr && position.ply() < Rules<N>::kCellCount &&
         table_->covers(position.ply() + 1)) {
    int best = -kUnbounded;
    int best_reply = -1;
    for (Stones rest = Rules<N>::kBoardMask & ~position.occupied(); rest != 0; rest &= rest - 1) {
      const int square = std::countr_zero(rest);
      const int value = -table_->margin(rules.play(position, square));
      if (value > best) {
        best = value;
        best_reply = square;
      }
    }
    line.push_back(best_reply);
    position = rules.play(position, best_reply);
  }
}

// Extends the line to the end of the game from a position whose margin is known.
template <int N>
void Analyzer<N>::follow_search(Position position, int known_margin, std::vector<int>& line) {
  const Rules<N>& rules = Rules<N>::instance();
  while (position.ply() < Rules<N>::kCellCount) {
    const int square = best_square(position, known_margin);
    line.push_back(square);
    position = rules.play(position, square);
    known_margin = -known_margin;
  }
}

// A move that keeps the known margin. No reply leaves the opponent less than its negative, so
// a move is best exactly when a search of the reply's position fails to beat that.
template <int N>
int Analyzer<N>::best_square(const Position& position, int known_margin) {
  const Rules<N>& rules = Rules<N>::instance();
  const auto mover = static_cast<std::size_t>(position.side_to_move());
  const Stones mover_runs = rules.in_runs(position.stones[mover]);
  const Stones other_runs = rules.in_runs(position.stones[mover ^ 1]);
  std::array<std::pair<int, int>, Rules<N>::kCellCount> moves;
  std::size_t move_count = 0;
  for (Stones rest = Rules<N>::kBoardMask & ~position.occupied(); rest != 0; rest &= rest - 1) {
    const int square = std::countr_zero(rest);
    const int promise = 2 * rules.gain(position.stones[mover], mover_runs, square) +
                        rules.gain(position.stones[mover ^ 1], other_runs, square);
    moves[move_count++] = {-promise, square};
  }
  std::sort(moves.begin(), moves.begin() + static_cast<std::ptrdiff_t>(move_count));

  for (std::size_t index = 0; index + 1 < move_count; ++index) {
    const int square = moves[index].second;
    if (solver_.search(rules.play(position, square), -known_margin, -known_margin + 1) <=
        -known_margin) {
      return square;
    }
  }
  return moves[move_count - 1].second;
}

template class Analyzer<3>;
template class Analyzer<4>;
template class Analyzer<5>;

}  // namespace poe2::solved
