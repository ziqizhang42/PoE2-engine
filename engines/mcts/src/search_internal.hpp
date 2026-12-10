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
                                       const Budget& budget);

}  // namespace poe2::mcts::detail

#endif  // POE2_MCTS_SEARCH_INTERNAL_HPP
