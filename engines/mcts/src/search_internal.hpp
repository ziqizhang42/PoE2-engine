#ifndef POE2_MCTS_SEARCH_INTERNAL_HPP
#define POE2_MCTS_SEARCH_INTERNAL_HPP

#include <chrono>
#include <cstddef>
#include <cstdint>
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

// Runs the tree's simulations until the budget is spent, reporting to the sink as ProgressSink
// describes, and returns the tree's result. A simulation returns whether it made another move the
// most visited.
template <typename Tree>
[[nodiscard]] SearchResult run_search(Tree& tree, const Budget& budget,
                                      const ProgressSink& progress) {
  Clock::time_point last_report = Clock::now();
  while (!budget.exhausted(tree.simulations())) {
    const bool best_move_changed = tree.run_simulation();
    if (!progress) {
      continue;
    }
    if (best_move_changed || (tree.simulations() % kSimulationsPerClockCheck == 0 &&
                              Clock::now() - last_report >= kProgressInterval)) {
      progress(tree.result());
      last_report = Clock::now();
    }
  }
  return tree.result();
}

// Player one's final margin in half-points: twice the difference in points, less Player 2's
// handicap.
[[nodiscard]] inline Score final_margin(const Position& position) noexcept {
  const ScoreByPlayer scores = position.scores();
  return 2 * (scores.player_one - scores.player_two) - kPlayerTwoHandicapHalfPoints;
}

[[nodiscard]] inline double win_value(std::int64_t margin) noexcept {
  if (margin > 0) {
    return 1.0;
  }
  return margin == 0 ? 0.5 : 0.0;
}

// Searches with PUCT until the budget is spent. The options must name an MCTS net.
[[nodiscard]] SearchResult search_puct(std::vector<PuctNode>& nodes, std::size_t capacity,
                                       const SearchOptions& options, const Position& root,
                                       const Budget& budget, const ProgressSink& progress);

}  // namespace poe2::mcts::detail

#endif  // POE2_MCTS_SEARCH_INTERNAL_HPP
