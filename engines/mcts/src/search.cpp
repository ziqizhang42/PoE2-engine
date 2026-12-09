#include "poe2/mcts/search.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "poe2/minimax/evaluation.hpp"

namespace poe2::mcts {

static_assert(kMarginUnitsPerHalfPoint == minimax::kPatternGainScale);

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kSimulationsPerClockCheck = 64;

// SplitMix64 (Steele, Lea, and Flood, 2014). The standard library's distributions differ between
// implementations, so with them one seed would not give the same moves under GCC, Clang, and
// Emscripten.
class Random final {
 public:
  explicit Random(std::uint64_t seed) noexcept : state_{seed} {}

  [[nodiscard]] std::uint64_t next() noexcept {
    state_ += 0x9e3779b97f4a7c15ULL;
    std::uint64_t mixed = state_;
    mixed = (mixed ^ (mixed >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    mixed = (mixed ^ (mixed >> 27U)) * 0x94d049bb133111ebULL;
    return mixed ^ (mixed >> 31U);
  }

  // A uniform integer from 0 through bound - 1, for bound > 0, by Lemire's multiply-and-reject
  // method ("Fast Random Integer Generation in an Interval", 2019).
  [[nodiscard]] std::uint32_t below(std::uint32_t bound) noexcept {
    std::uint64_t product = (next() >> 32U) * bound;
    auto low = static_cast<std::uint32_t>(product);
    if (low < bound) {
      const std::uint32_t threshold = (0U - bound) % bound;
      while (low < threshold) {
        product = (next() >> 32U) * bound;
        low = static_cast<std::uint32_t>(product);
      }
    }
    return static_cast<std::uint32_t>(product >> 32U);
  }

 private:
  std::uint64_t state_;
};

class Budget final {
 public:
  explicit Budget(const engine::EngineLimits& limits) noexcept : simulations_{limits.nodes} {
    if (limits.move_time.has_value()) {
      deadline_ = engine::deadline_after(Clock::now(), *limits.move_time);
    }
  }

  [[nodiscard]] bool exhausted(std::uint64_t simulations) const noexcept {
    if (simulations_.has_value() && simulations >= *simulations_) {
      return true;
    }
    return deadline_.has_value() && simulations % kSimulationsPerClockCheck == 0 &&
           Clock::now() >= *deadline_;
  }

 private:
  std::optional<std::uint64_t> simulations_;
  std::optional<Clock::time_point> deadline_;
};

// Player one's final margin in half-points: twice the difference in points, less Player 2's
// handicap.
[[nodiscard]] Score final_margin(const Position& position) noexcept {
  const ScoreByPlayer scores = position.scores();
  return 2 * (scores.player_one - scores.player_two) - kPlayerTwoHandicapHalfPoints;
}

[[nodiscard]] double win_value(std::int64_t margin) noexcept {
  if (margin > 0) {
    return 1.0;
  }
  return margin == 0 ? 0.5 : 0.0;
}

// What a simulation found, for player one.
struct Outcome {
  double win = 0.0;
  // In margin units.
  std::int64_t margin = 0;
};

[[nodiscard]] Outcome outcome_of_final_margin(Score margin) noexcept {
  const std::int64_t units = std::int64_t{margin} * kMarginUnitsPerHalfPoint;
  return Outcome{.win = win_value(units), .margin = units};
}

[[nodiscard]] int random_square(Bitboard squares, Random& random) noexcept {
  for (std::uint32_t skip = random.below(static_cast<std::uint32_t>(std::popcount(squares)));
       skip > 0; --skip) {
    squares &= squares - 1;
  }
  return std::countr_zero(squares);
}

// Plays uniformly random moves to the end of the game and returns player one's final margin.
[[nodiscard]] Score play_out(Position position, Random& random) noexcept {
  std::array<std::uint8_t, kCellCount> squares{};
  std::uint32_t count = 0;
  for (Bitboard empty = position.legal_moves(); empty != 0; empty &= empty - 1) {
    squares[count] = static_cast<std::uint8_t>(std::countr_zero(empty));
    ++count;
  }

  MoveUndo undo;
  for (std::uint32_t played = 0; played < count; ++played) {
    std::swap(squares[played], squares[played + random.below(count - played)]);
    position.make_move_unchecked(squares[played], undo);
  }
  return final_margin(position);
}

[[nodiscard]] Move move_of(const TreeNode& node) noexcept {
  return Move{.square = square_from_index(node.move_index)};
}

class TreeSearch final {
 public:
  TreeSearch(std::vector<TreeNode>& nodes, std::size_t capacity, const SearchOptions& options,
             const minimax::PatternGainTables& net, const Position& root)
      : nodes_{nodes},
        capacity_{capacity},
        options_{options},
        net_{net},
        root_{root},
        random_{options.seed ^ root.hash()} {
    nodes_.clear();
    nodes_.push_back(TreeNode{.untried_moves = root.legal_moves()});
  }

  [[nodiscard]] std::uint64_t simulations() const noexcept { return simulations_; }

  void run_simulation() {
    Position position = root_;
    std::array<std::uint32_t, kCellCount + 1> path{};
    std::size_t length = 0;
    std::uint32_t node = 0;
    path[length++] = node;

    MoveUndo undo;
    while (nodes_[node].untried_moves == 0 && nodes_[node].first_child != kNoNode) {
      node = select_child(node);
      position.make_move_unchecked(nodes_[node].move_index, undo);
      path[length++] = node;
    }
    if (nodes_[node].untried_moves != 0 && nodes_.size() < capacity_) {
      node = expand(node, position);
      path[length++] = node;
    }

    const Outcome outcome = judge(position);
    lowest_margin_ = std::min(lowest_margin_, outcome.margin);
    highest_margin_ = std::max(highest_margin_, outcome.margin);
    back_up(std::span{path}.first(length), outcome);
    ++simulations_;
  }

  [[nodiscard]] SearchResult result() const {
    SearchResult result{.simulations = simulations_, .tree_nodes = nodes_.size()};
    if (simulations_ > 0) {
      result.lowest_margin = half_points(lowest_margin_);
      result.highest_margin = half_points(highest_margin_);
    }

    for (std::uint32_t child = nodes_.front().first_child; child != kNoNode;
         child = nodes_[child].next_sibling) {
      const TreeNode& node = nodes_[child];
      const auto visits = static_cast<double>(node.visits);
      result.root_moves.push_back(RootMove{
          .move = move_of(node),
          .visits = node.visits,
          .win_rate = node.win_sum / visits,
          .mean_margin = half_points(node.margin_sum) / visits,
      });
    }
    std::ranges::sort(result.root_moves, [](const RootMove& left, const RootMove& right) {
      if (left.visits != right.visits) {
        return left.visits > right.visits;
      }
      return square_index(left.move.square) < square_index(right.move.square);
    });

    for (std::uint32_t node = most_visited_child(0); node != kNoNode;
         node = most_visited_child(node)) {
      result.principal_variation.push_back(move_of(nodes_[node]));
    }

    if (!result.root_moves.empty()) {
      result.best_move = result.root_moves.front().move;
    } else {
      result.best_move = Move{.square = square_from_index(std::countr_zero(root_.legal_moves()))};
    }
    return result;
  }

 private:
  [[nodiscard]] static double half_points(std::int64_t margin) noexcept {
    return static_cast<double>(margin) / kMarginUnitsPerHalfPoint;
  }

  [[nodiscard]] Outcome judge(const Position& position) {
    if (options_.value == Value::kPlayout) {
      return outcome_of_final_margin(play_out(position, random_));
    }

    const Bitboard legal_moves = position.legal_moves();
    const int empty_squares = std::popcount(legal_moves);
    const minimax::FixedEvaluation score =
        minimax::evaluate_pattern_gain_fixed(position, legal_moves, empty_squares, net_);
    const double win =
        empty_squares <= kExactEmptySquares
            ? win_value(score)
            : win_chance(static_cast<double>(score) / kMarginUnitsPerHalfPoint, empty_squares);
    if (position.side_to_move() == Player::kOne) {
      return Outcome{.win = win, .margin = score};
    }
    return Outcome{.win = 1.0 - win, .margin = -std::int64_t{score}};
  }

  [[nodiscard]] std::uint32_t select_child(std::uint32_t parent) const noexcept {
    const double log_visits = std::log(static_cast<double>(nodes_[parent].visits));
    // Margins are divided by the range of final margins seen so far, so that the means of a
    // node's children span at most 1, as win rates do. Bringing them into [0, 1] would also add
    // an offset, the same for every child, which does not change the choice.
    const double margin_scale =
        std::max(static_cast<double>(highest_margin_) - static_cast<double>(lowest_margin_), 1.0);

    std::uint32_t best = kNoNode;
    double best_value = 0.0;
    for (std::uint32_t child = nodes_[parent].first_child; child != kNoNode;
         child = nodes_[child].next_sibling) {
      const TreeNode& node = nodes_[child];
      const double value =
          mean(node, margin_scale) +
          options_.exploration * std::sqrt(log_visits / static_cast<double>(node.visits));
      if (best == kNoNode || value > best_value) {
        best = child;
        best_value = value;
      }
    }
    return best;
  }

  [[nodiscard]] double mean(const TreeNode& node, double margin_scale) const noexcept {
    const auto visits = static_cast<double>(node.visits);
    if (options_.objective == Objective::kWin) {
      return node.win_sum / visits;
    }
    return static_cast<double>(node.margin_sum) / visits / margin_scale;
  }

  [[nodiscard]] std::uint32_t expand(std::uint32_t parent, Position& position) {
    const int move_index = random_square(nodes_[parent].untried_moves, random_);
    nodes_[parent].untried_moves &= ~(Bitboard{1} << move_index);

    MoveUndo undo;
    position.make_move_unchecked(move_index, undo);
    const auto child = static_cast<std::uint32_t>(nodes_.size());
    nodes_.push_back(TreeNode{
        .untried_moves = position.legal_moves(),
        .next_sibling = nodes_[parent].first_child,
        .move_index = static_cast<std::uint8_t>(move_index),
    });
    nodes_[parent].first_child = child;
    return child;
  }

  void back_up(std::span<const std::uint32_t> path, const Outcome& outcome) noexcept {
    Player mover = opponent(root_.side_to_move());
    for (const std::uint32_t index : path) {
      TreeNode& node = nodes_[index];
      const bool player_one = mover == Player::kOne;
      ++node.visits;
      node.win_sum += player_one ? outcome.win : 1.0 - outcome.win;
      node.margin_sum += player_one ? outcome.margin : -outcome.margin;
      mover = opponent(mover);
    }
  }

  [[nodiscard]] std::uint32_t most_visited_child(std::uint32_t parent) const noexcept {
    std::uint32_t best = kNoNode;
    for (std::uint32_t child = nodes_[parent].first_child; child != kNoNode;
         child = nodes_[child].next_sibling) {
      if (best == kNoNode || nodes_[child].visits > nodes_[best].visits ||
          (nodes_[child].visits == nodes_[best].visits &&
           nodes_[child].move_index < nodes_[best].move_index)) {
        best = child;
      }
    }
    return best;
  }

  std::vector<TreeNode>& nodes_;
  std::size_t capacity_;
  const SearchOptions& options_;
  const minimax::PatternGainTables& net_;
  const Position& root_;
  Random random_;
  std::uint64_t simulations_ = 0;
  std::int64_t lowest_margin_ = std::numeric_limits<std::int64_t>::max();
  std::int64_t highest_margin_ = std::numeric_limits<std::int64_t>::min();
};

}  // namespace

std::string_view objective_name(Objective objective) noexcept {
  return objective == Objective::kWin ? "win" : "margin";
}

std::string_view value_name(Value value) noexcept {
  return value == Value::kPlayout ? "playout" : "net";
}

// Fitted to the outcomes of 1,600 games of minimax with run2/g000 at 100,000 positions a move from
// development-v2 openings, and checked on 400 more (tools/mcts_win_chance.py; docs/research-log.md,
// 2026-12-09). The steepness is quadratic in the number of empty squares, and two offsets are
// linear in it: one for the side to move, which the net overrates early in the game, and one for
// Player 1, which it overrates later.
double win_chance(double score, int empty_squares) noexcept {
  constexpr std::array<double, 3> kSteepness{0.471598, -0.529950, 0.668508};
  constexpr std::array<double, 2> kMoverOffset{0.129661, 0.318512};
  constexpr std::array<double, 2> kPlayerOneOffset{0.235646, -0.474394};
  constexpr double kMiddle = 24.0;

  const double x = (static_cast<double>(empty_squares) - kMiddle) / kMiddle;
  const double steepness = kSteepness[0] + (x * (kSteepness[1] + (x * kSteepness[2])));
  const double mover_offset = kMoverOffset[0] + (x * kMoverOffset[1]);
  const double player_one_offset = kPlayerOneOffset[0] + (x * kPlayerOneOffset[1]);
  // Player 1 moves first on a board of an odd number of squares, so it is to move when an odd
  // number are empty.
  const bool player_one_to_move = empty_squares % 2 == 1;
  const double logit = (score * steepness) - mover_offset -
                       (player_one_to_move ? player_one_offset : -player_one_offset);
  return 1.0 / (1.0 + std::exp(-logit));
}

Search::Search(const SearchOptions& options)
    : options_{options},
      net_{options.net != nullptr ? options.net : minimax::default_net()},
      node_capacity_{std::clamp<std::size_t>(options.tree_bytes / sizeof(TreeNode), 1, kNoNode)} {
  nodes_.reserve(node_capacity_);
}

const SearchOptions& Search::options() const noexcept { return options_; }

const minimax::Net& Search::net() const noexcept { return *net_; }

std::size_t Search::node_capacity() const noexcept { return node_capacity_; }

std::size_t Search::tree_storage_bytes() const noexcept {
  return node_capacity_ * sizeof(TreeNode);
}

SearchResult Search::search(const Position& position, const engine::EngineLimits& limits) {
  const Bitboard legal_moves = position.legal_moves();
  if (legal_moves == 0) {
    return {};
  }
  if (!limits.nodes.has_value() && !limits.move_time.has_value()) {
    return SearchResult{.best_move =
                            Move{.square = square_from_index(std::countr_zero(legal_moves))}};
  }

  const Budget budget{limits};
  TreeSearch tree{nodes_, node_capacity_, options_, net_->pattern_gain(), position};
  while (!budget.exhausted(tree.simulations())) {
    tree.run_simulation();
  }
  return tree.result();
}

}  // namespace poe2::mcts
