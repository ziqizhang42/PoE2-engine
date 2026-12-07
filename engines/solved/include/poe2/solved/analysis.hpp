#ifndef POE2_SOLVED_ANALYSIS_HPP
#define POE2_SOLVED_ANALYSIS_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "poe2/solved/rules.hpp"
#include "poe2/solved/solver.hpp"
#include "poe2/solved/table.hpp"

namespace poe2::solved {

// A move and the moves that mirror or turn into it under the symmetries the position has.
struct Line {
  int square = 0;
  // Every square of the group in increasing order, `square` included.
  std::vector<int> equivalent_squares;
  // The mover's final score minus the opponent's after this move, both sides playing perfectly.
  int margin = 0;
  // Perfect play beginning with `square`.
  std::vector<int> best_line;

  friend bool operator==(const Line&, const Line&) = default;
};

struct Analysis {
  // One line per group of equivalent moves, best first; equal margins by lowest square.
  std::vector<Line> lines;
  std::uint64_t nodes = 0;

  friend bool operator==(const Analysis&, const Analysis&) = default;
};

using AnalysisSink = std::function<void(const Analysis&)>;

// The exact value of every move of a position: from the table where it reaches, by search
// beyond it. A search just past the table starts from the bound the table gives it.
template <int N>
class Analyzer final {
 public:
  // Without a table every position is searched, which only the smaller boards can afford from
  // the first move.
  Analyzer(std::shared_ptr<const Table<N>> table, std::size_t search_bytes);

  // `position` must have an empty square. `known` receives the lines as soon as every margin
  // is exact, with best lines that stop where the table stops. The result carries the first
  // line's best line on to the end of the game; nothing else differs.
  [[nodiscard]] Analysis analyze(const Position& position, const AnalysisSink& known = {});

  // Forgets what earlier analyses searched, so the next one counts the positions a new analyzer
  // counts.
  void new_game() noexcept { solver_.clear(); }

  [[nodiscard]] const Table<N>* table() const noexcept { return table_.get(); }

 private:
  [[nodiscard]] int margin(const Position& position);
  [[nodiscard]] int floor_from_table(const Position& position) const noexcept;
  [[nodiscard]] int best_square(const Position& position, int known_margin);
  void follow_table(Position position, std::vector<int>& line) const;
  void follow_search(Position position, int known_margin, std::vector<int>& line);

  std::shared_ptr<const Table<N>> table_;
  Solver<N> solver_;
};

extern template class Analyzer<3>;
extern template class Analyzer<4>;
extern template class Analyzer<5>;

}  // namespace poe2::solved

#endif  // POE2_SOLVED_ANALYSIS_HPP
