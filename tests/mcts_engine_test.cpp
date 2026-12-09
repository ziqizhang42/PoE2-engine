#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/engine_stdio.hpp"
#include "poe2/mcts/engine.hpp"
#include "poe2/mcts/search.hpp"

namespace {

using poe2::mcts::MctsEngine;
using poe2::mcts::SearchOptions;

[[nodiscard]] SearchOptions small_tree() {
  return SearchOptions{.tree_bytes = poe2::mcts::kMebibyte};
}

}  // namespace

TEST_CASE("mcts reports its version and settings", "[mcts][engine]") {
  REQUIRE(poe2::mcts::engine_version() == POE2_PROJECT_VERSION);
  const SearchOptions options{
      .objective = poe2::mcts::Objective::kMargin,
      .exploration = 0.7,
      .seed = 9,
  };
  REQUIRE(poe2::mcts::engine_identity(options, 4800) ==
          std::vector<std::string>{
              std::string{"version "} + POE2_PROJECT_VERSION,
              "objective margin",
              "exploration 0.7",
              "seed 9",
              "tree-bytes 4800",
          });

  const MctsEngine engine{SearchOptions{.tree_bytes = 100 * sizeof(poe2::mcts::TreeNode)}};
  REQUIRE(engine.identity().back() ==
          "tree-bytes " + std::to_string(100 * sizeof(poe2::mcts::TreeNode)));
}

TEST_CASE("mcts diagnostics name the best move's results and the tree", "[mcts][engine]") {
  const poe2::mcts::Search search{SearchOptions{
      .objective = poe2::mcts::Objective::kMargin,
      .tree_bytes = 100 * sizeof(poe2::mcts::TreeNode),
  }};
  const poe2::mcts::SearchResult result{
      .root_moves = {poe2::mcts::RootMove{.visits = 30, .win_rate = 0.75, .mean_margin = -3.25}},
      .playouts = 40,
      .tree_nodes = 41,
      .lowest_margin = -57,
      .highest_margin = 63,
  };
  REQUIRE(poe2::mcts::search_diagnostics(result, search) ==
          "objective margin winrate 0.7500 meanmargin -3.25 playouts 40 treenodes 41 "
          "treecapacity 100 lowestmargin -57 highestmargin 63");
}

TEST_CASE("mcts engine returns the search's move, margin, and line", "[mcts][engine]") {
  MctsEngine engine{small_tree()};
  std::vector<std::string> lines;
  const poe2::engine::InfoSink info = [&lines](std::string_view line) { lines.emplace_back(line); };

  const poe2::engine::EngineResult result =
      engine.choose_move(poe2::Position{}, poe2::engine::EngineLimits{.nodes = 300}, info);
  poe2::mcts::Search search{small_tree()};
  const poe2::mcts::SearchResult expected =
      search.search(poe2::Position{}, poe2::engine::EngineLimits{.nodes = 300});

  REQUIRE(result.best_move == expected.best_move);
  REQUIRE(result.score == std::lround(expected.root_moves.front().mean_margin));
  REQUIRE(result.nodes == 300);
  REQUIRE(result.depth == 0);
  REQUIRE_FALSE(result.exact);
  REQUIRE(result.principal_variation == expected.principal_variation);
  REQUIRE(lines == std::vector<std::string>{poe2::mcts::search_diagnostics(expected, search)});
}

TEST_CASE("mcts engine plays through the stdio protocol", "[mcts][engine]") {
  MctsEngine engine{small_tree()};
  std::istringstream input{
      "poe2\n"
      "isready\n"
      "position startpos moves d4 c3\n"
      "go nodes 300\n"
      "go depth 2\n"
      "quit\n"};
  std::ostringstream output;

  REQUIRE(poe2::engine_stdio::run_engine_stdio("mcts", engine, input, output) == 0);
  const std::string text = output.str();
  REQUIRE(text.starts_with("id name mcts\nid version "));
  REQUIRE(text.contains("\nid objective win\n"));
  REQUIRE(text.contains("\npoe2ok\nreadyok\n"));
  REQUIRE(text.contains("\ninfo objective win winrate "));
  REQUIRE(text.contains(" nodes 300 pv "));
  REQUIRE(text.contains("\ninfo error mcts_requires_nodes_or_movetime\n"));
  REQUIRE(text.contains("\nbestmove a1\n"));
}
