#ifndef POE2_MCTS_ENGINE_HPP
#define POE2_MCTS_ENGINE_HPP

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/engine.hpp"
#include "poe2/mcts/search.hpp"

namespace poe2::mcts {

[[nodiscard]] std::string_view engine_version() noexcept;

// The facts the engine reports in the protocol's handshake and prints for --version.
[[nodiscard]] std::vector<std::string> engine_identity(const SearchOptions& options,
                                                       std::size_t tree_bytes);

// The line reported after each search: the best move's win rate and mean margin, and the tree.
[[nodiscard]] std::string search_diagnostics(const SearchResult& result, const Search& search);

class MctsEngine final : public engine::Engine {
 public:
  explicit MctsEngine(const SearchOptions& options);

  [[nodiscard]] std::vector<std::string> identity() const override;
  [[nodiscard]] engine::EngineResult choose_move(const Position& position,
                                                 const engine::EngineLimits& limits,
                                                 const engine::InfoSink& info) override;

 private:
  Search search_;
};

}  // namespace poe2::mcts

#endif  // POE2_MCTS_ENGINE_HPP
