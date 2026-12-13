#ifndef POE2_MCTS_SEARCH_INTERNAL_HPP
#define POE2_MCTS_SEARCH_INTERNAL_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "poe2/engine.hpp"
#include "poe2/mcts/search.hpp"

namespace poe2::mcts::detail {

using Clock = std::chrono::steady_clock;

inline constexpr std::uint64_t kSimulationsPerClockCheck = 64;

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
  explicit Budget(const engine::EngineLimits& limits) noexcept
      : simulations_{limits.nodes}, stop_{limits.stop} {
    if (limits.move_time.has_value()) {
      deadline_ = engine::deadline_after(Clock::now(), *limits.move_time);
    }
    if (limits.depth.has_value()) {
      depth_ = static_cast<std::uint64_t>(std::max(*limits.depth, 0));
    }
  }

  [[nodiscard]] bool exhausted(std::uint64_t simulations) const noexcept {
    if (simulations_.has_value() && simulations >= *simulations_) {
      return true;
    }
    return simulations % kSimulationsPerClockCheck == 0 && out_of_time();
  }

  // The most visits the root may have, or the most there can be without a simulation limit.
  [[nodiscard]] std::uint64_t visit_limit() const noexcept {
    return simulations_.value_or(std::numeric_limits<std::uint64_t>::max());
  }

  // Whether the time has run out or the search was stopped, which ends it the same way.
  [[nodiscard]] bool out_of_time() const noexcept {
    return stop_.requested() || (deadline_.has_value() && Clock::now() >= *deadline_);
  }

  [[nodiscard]] bool limits_depth() const noexcept { return depth_.has_value(); }

  // Whether the search's own simulations have reached the depth limit on average: whether the
  // depth a report gives, their average depth rounded down, is at least the limit, as Lc0's
  // `go depth` stops.
  [[nodiscard]] bool deep_enough(std::uint64_t depth_sum,
                                 std::uint64_t simulations) const noexcept {
    return depth_.has_value() && simulations > 0 && depth_sum / simulations >= *depth_;
  }

 private:
  std::optional<std::uint64_t> simulations_;
  engine::StopSignal stop_;
  std::optional<Clock::time_point> deadline_;
  std::optional<std::uint64_t> depth_;
};

// Runs the tree's simulations until the budget, which counts the root's visits, is spent or its
// depth is reached, reporting to the sink as ProgressSink describes, and returns the tree's
// result. A reused tree already has a best move, so it is reported after the first simulation,
// the first with depths to report. A simulation returns whether it made another move the most
// visited.
template <typename Tree>
[[nodiscard]] SearchResult run_search(Tree& tree, const Budget& budget,
                                      const ProgressSink& progress) {
  Clock::time_point last_report = Clock::now();
  bool report_reused = tree.reused_visits() > 0;
  while (!budget.exhausted(tree.reused_visits() + tree.simulations()) &&
         !budget.deep_enough(tree.depth_sum(), tree.simulations())) {
    const bool best_move_changed = tree.run_simulation();
    if (!progress) {
      continue;
    }
    if (best_move_changed || report_reused ||
        (tree.simulations() % kSimulationsPerClockCheck == 0 &&
         Clock::now() - last_report >= kProgressInterval)) {
      report_reused = false;
      progress(tree.result());
      last_report = Clock::now();
    }
  }
  return tree.result();
}

// Player one's final margin in half-points: twice the difference in points, less Player 2's
// handicap.
[[nodiscard]] inline Score final_margin(
    const Position& position, int handicap_half_points = kPlayerTwoHandicapHalfPoints) noexcept {
  const ScoreByPlayer scores = position.scores();
  return 2 * (scores.player_one - scores.player_two) - handicap_half_points;
}

[[nodiscard]] inline double win_value(std::int64_t margin) noexcept {
  if (margin > 0) {
    return 1.0;
  }
  return margin == 0 ? 0.5 : 0.0;
}

[[nodiscard]] inline std::size_t stone_index(Player player) noexcept {
  return static_cast<std::size_t>(player_index(player));
}

// The stones a later position adds to an earlier one, by player, if it follows it by alternate
// moves from the earlier position's side to move.
[[nodiscard]] inline std::optional<std::array<Bitboard, 2>> stones_added(
    const Position& earlier, const Position& later) noexcept {
  std::array<Bitboard, 2> added{};
  for (const Player player : {Player::kOne, Player::kTwo}) {
    const Bitboard before = earlier.board().bits(player);
    const Bitboard after = later.board().bits(player);
    if ((before & ~after) != 0) {
      return std::nullopt;
    }
    added[stone_index(player)] = after & ~before;
  }
  const int mover = std::popcount(added[stone_index(earlier.side_to_move())]);
  const int other = std::popcount(added[stone_index(opponent(earlier.side_to_move()))]);
  if (mover != other && mover != other + 1) {
    return std::nullopt;
  }
  return added;
}

// The children of a tree's nodes other than the root, counted by the bit width of their parent's
// visits: a pruning at a threshold of 2^k removes the children counted at widths up to k, those of
// the nodes with fewer than 2^k visits.
using ChildrenByVisits = std::array<std::uint64_t, 65>;

// The threshold for pruning a full tree of `nodes` nodes: the smallest power of two that removes at
// least half of them, or if none does, the one that removes every node below the root's children.
// 0 when that removes nothing. A node has at least as many visits as any node below it, so a
// pruning removes whole subtrees.
[[nodiscard]] inline std::uint64_t pruning_threshold(const ChildrenByVisits& children,
                                                     std::size_t nodes) noexcept {
  std::uint64_t removed = 0;
  std::size_t widest = 0;
  for (std::size_t width = 1; width < children.size() - 1; ++width) {
    removed += children[width];
    if (children[width] != 0) {
      widest = width;
    }
    if (removed * 2 >= nodes) {
      return std::uint64_t{1} << width;
    }
  }
  return removed == 0 ? 0 : std::uint64_t{1} << widest;
}

// The nodes a pruning keeps, and where each goes: the kept nodes keep their order and move down
// over the removed ones, so a node's new index is the number of kept nodes before it, and a child
// still lies after its parent. It takes 12 bytes for every 64 nodes.
class KeptNodes final {
 public:
  explicit KeptNodes(std::size_t nodes) : words_((nodes + 63) / 64), counts_(words_.size()) {}

  void keep(std::uint32_t node) noexcept { words_[node / 64] |= bit(node); }

  // Counts the kept nodes, after the last keep() and before the first new_index().
  void count() noexcept {
    std::uint32_t total = 0;
    for (std::size_t word = 0; word < words_.size(); ++word) {
      counts_[word] = total;
      total += static_cast<std::uint32_t>(std::popcount(words_[word]));
    }
    size_ = total;
  }

  [[nodiscard]] bool kept(std::uint32_t node) const noexcept {
    return (words_[node / 64] & bit(node)) != 0;
  }

  [[nodiscard]] std::uint32_t new_index(std::uint32_t node) const noexcept {
    return counts_[node / 64] +
           static_cast<std::uint32_t>(std::popcount(words_[node / 64] & (bit(node) - 1)));
  }

  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  [[nodiscard]] static std::uint64_t bit(std::uint32_t node) noexcept {
    return std::uint64_t{1} << (node % 64);
  }

  std::vector<std::uint64_t> words_;
  std::vector<std::uint32_t> counts_;
  std::size_t size_ = 0;
};

// Searches with PUCT until the budget is spent, judging games against the handicap. The options
// must name an MCTS net. With a previous root, it continues that search's tree if the tree holds
// the root.
[[nodiscard]] SearchResult search_puct(std::vector<PuctNode>& nodes, std::size_t capacity,
                                       const SearchOptions& options, const Position& root,
                                       int handicap_half_points,
                                       const std::optional<Position>& previous_root,
                                       const Budget& budget, const ProgressSink& progress);

}  // namespace poe2::mcts::detail

#endif  // POE2_MCTS_SEARCH_INTERNAL_HPP
