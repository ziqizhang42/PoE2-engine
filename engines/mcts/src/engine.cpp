#include "poe2/mcts/engine.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/mcts/engine_version.hpp"

namespace poe2::mcts {

namespace {

[[nodiscard]] std::string format_shortest(double value) {
  std::array<char, 32> text{};
  const auto result = std::to_chars(text.data(), text.data() + text.size(), value);
  return {text.data(), result.ptr};
}

[[nodiscard]] std::string format_fixed(double value, int decimals) {
  std::array<char, 32> text{};
  const auto result = std::to_chars(text.data(), text.data() + text.size(), value,
                                    std::chars_format::fixed, decimals);
  return {text.data(), result.ptr};
}

}  // namespace

std::string_view engine_version() noexcept { return kEngineVersion; }

std::vector<std::string> engine_identity(const SearchOptions& options, std::size_t tree_bytes) {
  return {
      "version " + std::string{kEngineVersion},
      "objective " + std::string{objective_name(options.objective)},
      "exploration " + format_shortest(options.exploration),
      "seed " + std::to_string(options.seed),
      "tree-bytes " + std::to_string(tree_bytes),
  };
}

std::string search_diagnostics(const SearchResult& result, const Search& search) {
  std::string line = "objective ";
  line += objective_name(search.options().objective);
  if (!result.root_moves.empty()) {
    const RootMove& best = result.root_moves.front();
    line += " winrate " + format_fixed(best.win_rate, 4);
    line += " meanmargin " + format_fixed(best.mean_margin, 2);
  }
  line += " playouts " + std::to_string(result.playouts);
  line += " treenodes " + std::to_string(result.tree_nodes);
  line += " treecapacity " + std::to_string(search.node_capacity());
  line += " lowestmargin " + std::to_string(result.lowest_margin);
  line += " highestmargin " + std::to_string(result.highest_margin);
  return line;
}

MctsEngine::MctsEngine(const SearchOptions& options) : search_{options} {}

std::vector<std::string> MctsEngine::identity() const {
  return engine_identity(search_.options(), search_.tree_storage_bytes());
}

engine::EngineResult MctsEngine::choose_move(const Position& position,
                                             const engine::EngineLimits& limits,
                                             const engine::InfoSink& info) {
  if (info && position.legal_moves() != 0 && !limits.nodes.has_value() &&
      !limits.move_time.has_value()) {
    info("error mcts_requires_nodes_or_movetime");
  }

  const SearchResult result = search_.search(position, limits);
  if (info && result.playouts > 0) {
    info(search_diagnostics(result, search_));
  }

  engine::EngineResult engine_result{
      .best_move = result.best_move,
      .nodes = result.playouts,
      .principal_variation = result.principal_variation,
  };
  if (!result.root_moves.empty()) {
    engine_result.score = static_cast<Score>(std::lround(result.root_moves.front().mean_margin));
  }
  return engine_result;
}

}  // namespace poe2::mcts
