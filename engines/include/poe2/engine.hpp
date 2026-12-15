#ifndef POE2_ENGINE_HPP
#define POE2_ENGINE_HPP

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/move.hpp"

namespace poe2::engine {

// Stops a search as its time running out would, once `word` no longer holds `runs_while`. The
// word belongs to the caller, who changes it from another thread, in a browser the page's main
// thread through the engine's shared memory. A search reads it where it would read its clock.
struct StopSignal {
  const std::atomic<std::int32_t>* word = nullptr;
  std::int32_t runs_while = 0;

  [[nodiscard]] bool given() const noexcept { return word != nullptr; }
  [[nodiscard]] bool requested() const noexcept {
    return word != nullptr && word->load(std::memory_order_relaxed) != runs_while;
  }
};

struct EngineLimits {
  std::optional<int> depth;
  std::optional<std::chrono::milliseconds> move_time;
  std::optional<std::uint64_t> nodes;
  StopSignal stop;
};

struct CompletedSearchIteration {
  Move best_move;
  Score score = 0;
  int depth = 0;
  std::uint64_t nodes = 0;

  friend constexpr bool operator==(const CompletedSearchIteration&,
                                   const CompletedSearchIteration&) = default;
};

// Hundredths of a depth, for engines whose depth is an average.
inline constexpr std::uint64_t kHundredthsPerDepth = 100;

struct EngineResult {
  std::optional<Move> best_move;
  std::optional<Score> score;
  int depth = 0;
  // From an engine whose depth is an average, as MCTS's is (its simulations' mean depth), that
  // average in hundredths, rounded down. Info lines give it with two decimals in place of `depth`,
  // which is its whole part.
  std::optional<std::uint64_t> depth_hundredths;
  // The most moves from the root the search looked, from an engine whose search goes deeper in
  // some lines than `depth` says (UCI's seldepth).
  std::optional<int> selective_depth;
  // The chances that the side to move wins, draws, and loses, in thousandths that sum to 1000,
  // from an engine that estimates them (Lc0's wdl).
  std::optional<std::array<int, 3>> win_draw_loss;
  // The score is the result of perfect play: `depth` reached the end of the game with every
  // move searched in full.
  bool exact = false;
  std::uint64_t nodes = 0;
  std::uint64_t completed_nodes = 0;
  std::vector<Move> principal_variation;
  std::optional<CompletedSearchIteration> previous_iteration;
};

using InfoSink = std::function<void(std::string_view)>;

// The time move_time after start, or nullopt when the clock cannot represent it: a time limit
// that never runs out. Adding the two directly overflows the clock's signed count of nanoseconds
// for a move time of about 292 years or more, which the protocol accepts.
[[nodiscard]] inline std::optional<std::chrono::steady_clock::time_point> deadline_after(
    std::chrono::steady_clock::time_point start, std::chrono::milliseconds move_time) noexcept {
  const auto room = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::time_point::max() - start);
  if (move_time >= room) {
    return std::nullopt;
  }
  return start + move_time;
}

class Engine {
 public:
  virtual ~Engine() = default;

  virtual void new_game() {}
  // Sets Player 2's handicap, in half-points, for the searches that follow; the protocol's
  // position command gives it. An engine that cannot play to another handicap refuses it.
  [[nodiscard]] virtual bool set_handicap(int half_points) {
    return half_points == kStandardHandicapHalfPoints;
  }
  // Extra handshake facts, each sent as "id <line>" after the engine name.
  [[nodiscard]] virtual std::vector<std::string> identity() const { return {}; }
  [[nodiscard]] virtual EngineResult choose_move(const Position& position,
                                                 const EngineLimits& limits,
                                                 const InfoSink& info) = 0;
};

}  // namespace poe2::engine

#endif  // POE2_ENGINE_HPP
