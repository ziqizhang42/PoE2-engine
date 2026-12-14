#ifndef POE2_MCTS_ENGINE_HPP
#define POE2_MCTS_ENGINE_HPP

#include <string>
#include <string_view>
#include <vector>

#include "poe2/engine.hpp"
#include "poe2/mcts/search.hpp"

namespace poe2::mcts {

[[nodiscard]] std::string_view engine_version() noexcept;

// The facts the engine reports in the protocol's handshake and prints for --version.
[[nodiscard]] std::vector<std::string> engine_identity(const Search& search);

// The line reported after each search: the best move's win rate and, with UCB1, its mean margin,
// and the tree.
[[nodiscard]] std::string search_diagnostics(const SearchResult& result, const Search& search);

// The protocol's view of a search's result, which the engine also sends while it searches: its
// depth is the average depth rounded down, its score the best move's mean margin (none with an
// MCTS net, whose value has no margin), and its wdl the best move's results, all for the side to
// move.
[[nodiscard]] engine::EngineResult engine_result(const SearchResult& result, const Search& search);

class MctsEngine final : public engine::Engine {
 public:
  explicit MctsEngine(const SearchOptions& options);

  [[nodiscard]] std::vector<std::string> identity() const override;
  // Forgets the tree, so that each game's first search starts a new one.
  void new_game() override;
  // Any handicap the net reads, 0 through engine_stdio::kLargestHandicapHalfPoints.
  [[nodiscard]] bool set_handicap(int half_points) override;
  [[nodiscard]] engine::EngineResult choose_move(const Position& position,
                                                 const engine::EngineLimits& limits,
                                                 const engine::InfoSink& info) override;

 private:
  Search search_;
  int handicap_half_points_ = kPlayerTwoHandicapHalfPoints;
};

}  // namespace poe2::mcts

#endif  // POE2_MCTS_ENGINE_HPP
