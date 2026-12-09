#ifndef POE2_MCTS_SEARCH_HPP
#define POE2_MCTS_SEARCH_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "poe2/engine.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/move.hpp"

namespace poe2::mcts {

inline constexpr std::size_t kMebibyte = std::size_t{1} << 20U;
inline constexpr std::size_t kDefaultTreeBytes = 256 * kMebibyte;

enum class Objective : std::uint8_t {
  kWin,
  kMargin,
};

[[nodiscard]] std::string_view objective_name(Objective objective) noexcept;

// How a simulation judges the position it ends at.
enum class Value : std::uint8_t {
  // The final result of one game of uniformly random moves.
  kPlayout,
  // The pattern-gain net's score, as minimax's leaves use it.
  kNet,
};

[[nodiscard]] std::string_view value_name(Value value) noexcept;

// Margins are summed in the units of the net's score, 1/32 of a half-point, so that a net's
// fractional scores add exactly and a playout's margin is a whole number of them.
inline constexpr int kMarginUnitsPerHalfPoint = 32;

// The net's score is the final margin under perfect play at this many empty squares or fewer.
inline constexpr int kExactEmptySquares = 2;

// The chance that the side to move wins, from the net's score for it in half-points, with the
// given number of empty squares (from 3; with fewer the score is exact). Fitted to the built-in
// net, run2/g000.
[[nodiscard]] double win_chance(double score, int empty_squares) noexcept;

struct SearchOptions {
  Objective objective = Objective::kWin;
  Value value = Value::kPlayout;
  // The net of the net value; null selects the built-in net.
  std::shared_ptr<const minimax::Net> net;
  // The constant c of UCB1, mean + c * sqrt(ln(parent visits) / visits), with every mean in
  // [0, 1]. UCT (Kocsis and Szepesvari, 2006) takes sqrt(2) from Auer, Cesa-Bianchi, and
  // Fischer (2002); 0.5 beat it in a gate with random playouts (docs/research-log.md,
  // 2026-12-09).
  double exploration = 0.5;
  // Each search draws from this seed and the position's hash, so one position searched for the
  // same number of simulations gives the same result whatever was searched before.
  std::uint64_t seed = 1;
  // The most memory the tree may take. A full tree stops growing, and later simulations end at
  // the node where they would have added one.
  std::size_t tree_bytes = kDefaultTreeBytes;

  friend bool operator==(const SearchOptions&, const SearchOptions&) = default;
};

inline constexpr std::uint32_t kNoNode = std::numeric_limits<std::uint32_t>::max();

// A node's results are from the point of view of the player who made the move into it, which is
// the side to move at its parent, the player who chooses among it and its siblings.
struct TreeNode {
  Bitboard untried_moves = 0;
  // The sum of the simulations' chances of a win, a draw counting half.
  double win_sum = 0.0;
  // The sum of the simulations' final margins after the handicap, in margin units.
  std::int64_t margin_sum = 0;
  std::uint64_t visits = 0;
  std::uint32_t first_child = kNoNode;
  std::uint32_t next_sibling = kNoNode;
  std::uint8_t move_index = 0;
};

// A move at the root, from the point of view of the side to move there.
struct RootMove {
  Move move;
  std::uint64_t visits = 0;
  // The mean chance of a win, a draw counting half.
  double win_rate = 0.0;
  // The mean final margin, in half-points after the handicap.
  double mean_margin = 0.0;

  friend bool operator==(const RootMove&, const RootMove&) = default;
};

struct SearchResult {
  std::optional<Move> best_move;
  // Most visits first, and the lower square index first among equal visits. The first is the
  // best move.
  std::vector<RootMove> root_moves;
  std::vector<Move> principal_variation;
  std::uint64_t simulations = 0;
  std::size_t tree_nodes = 0;
  // The lowest and highest final margins of the search's simulations, for player one, in
  // half-points.
  double lowest_margin = 0.0;
  double highest_margin = 0.0;

  friend bool operator==(const SearchResult&, const SearchResult&) = default;
};

class Search final {
 public:
  explicit Search(const SearchOptions& options);

  [[nodiscard]] const SearchOptions& options() const noexcept;
  // The net of the net value, the built-in net when the options name none.
  [[nodiscard]] const minimax::Net& net() const noexcept;
  [[nodiscard]] std::size_t node_capacity() const noexcept;
  [[nodiscard]] std::size_t tree_storage_bytes() const noexcept;

  // Stops at the simulation limit or the time limit, whichever comes first, and ignores a depth
  // limit. Without either limit it searches nothing and names the first legal move.
  [[nodiscard]] SearchResult search(const Position& position, const engine::EngineLimits& limits);

 private:
  SearchOptions options_;
  std::shared_ptr<const minimax::Net> net_;
  std::size_t node_capacity_;
  std::vector<TreeNode> nodes_;
};

}  // namespace poe2::mcts

#endif  // POE2_MCTS_SEARCH_HPP
