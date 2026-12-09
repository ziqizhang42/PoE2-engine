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

namespace poe2::mcts {

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kPlayoutsPerClockCheck = 64;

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
  explicit Budget(const engine::EngineLimits& limits) noexcept : playouts_{limits.nodes} {
    if (limits.move_time.has_value()) {
      deadline_ = deadline_after(*limits.move_time);
    }
  }

  [[nodiscard]] bool exhausted(std::uint64_t playouts) const noexcept {
    if (playouts_.has_value() && playouts >= *playouts_) {
      return true;
    }
    return deadline_.has_value() && playouts % kPlayoutsPerClockCheck == 0 &&
           Clock::now() >= *deadline_;
  }

 private:
  // A time too long for the clock to represent is no deadline at all.
  [[nodiscard]] static std::optional<Clock::time_point> deadline_after(
      std::chrono::milliseconds move_time) noexcept {
    const Clock::time_point now = Clock::now();
    const auto room =
        std::chrono::duration_cast<std::chrono::milliseconds>(Clock::time_point::max() - now);
    if (move_time >= room) {
      return std::nullopt;
    }
    return now + move_time;
  }

  std::optional<std::uint64_t> playouts_;
  std::optional<Clock::time_point> deadline_;
};

// Player one's final margin in half-points: twice the difference in points, less Player 2's
// handicap.
[[nodiscard]] Score final_margin(const Position& position) noexcept {
  const ScoreByPlayer scores = position.scores();
  return 2 * (scores.player_one - scores.player_two) - kPlayerTwoHandicapHalfPoints;
}

[[nodiscard]] std::uint64_t win_points(Score margin) noexcept {
  if (margin > 0) {
    return 2;
  }
  return margin == 0 ? 1 : 0;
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
             const Position& root)
      : nodes_{nodes},
        capacity_{capacity},
        options_{options},
        root_{root},
        random_{options.seed ^ root.hash()} {
    nodes_.clear();
    nodes_.push_back(TreeNode{.untried_moves = root.legal_moves()});
  }

  [[nodiscard]] std::uint64_t playouts() const noexcept { return playouts_; }

  void run_playout() {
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

    const Score margin = play_out(position, random_);
    lowest_margin_ = std::min(lowest_margin_, margin);
    highest_margin_ = std::max(highest_margin_, margin);
    back_up(std::span{path}.first(length), margin);
    ++playouts_;
  }

  [[nodiscard]] SearchResult result() const {
    SearchResult result{.playouts = playouts_, .tree_nodes = nodes_.size()};
    if (playouts_ > 0) {
      result.lowest_margin = lowest_margin_;
      result.highest_margin = highest_margin_;
    }

    for (std::uint32_t child = nodes_.front().first_child; child != kNoNode;
         child = nodes_[child].next_sibling) {
      const TreeNode& node = nodes_[child];
      const auto visits = static_cast<double>(node.visits);
      result.root_moves.push_back(RootMove{
          .move = move_of(node),
          .visits = node.visits,
          .win_rate = static_cast<double>(node.win_points) / (2.0 * visits),
          .mean_margin = static_cast<double>(node.margin_sum) / visits,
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
      return static_cast<double>(node.win_points) / (2.0 * visits);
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

  void back_up(std::span<const std::uint32_t> path, Score margin) noexcept {
    Player mover = opponent(root_.side_to_move());
    for (const std::uint32_t index : path) {
      TreeNode& node = nodes_[index];
      const Score margin_for_mover = mover == Player::kOne ? margin : -margin;
      ++node.visits;
      node.win_points += win_points(margin_for_mover);
      node.margin_sum += margin_for_mover;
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
  const Position& root_;
  Random random_;
  std::uint64_t playouts_ = 0;
  Score lowest_margin_ = std::numeric_limits<Score>::max();
  Score highest_margin_ = std::numeric_limits<Score>::min();
};

}  // namespace

std::string_view objective_name(Objective objective) noexcept {
  return objective == Objective::kWin ? "win" : "margin";
}

Search::Search(const SearchOptions& options)
    : options_{options},
      node_capacity_{std::clamp<std::size_t>(options.tree_bytes / sizeof(TreeNode), 1, kNoNode)} {
  nodes_.reserve(node_capacity_);
}

const SearchOptions& Search::options() const noexcept { return options_; }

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
  TreeSearch tree{nodes_, node_capacity_, options_, position};
  while (!budget.exhausted(tree.playouts())) {
    tree.run_playout();
  }
  return tree.result();
}

}  // namespace poe2::mcts
