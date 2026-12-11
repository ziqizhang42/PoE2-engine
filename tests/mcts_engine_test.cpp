#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "poe2/engine_stdio.hpp"
#include "poe2/mcts/engine.hpp"
#include "poe2/mcts/net.hpp"
#include "poe2/mcts/search.hpp"
#include "poe2/minimax/net.hpp"

namespace {

using poe2::mcts::MctsEngine;
using poe2::mcts::SearchOptions;

[[nodiscard]] SearchOptions small_tree() {
  return SearchOptions{.value = poe2::mcts::Value::kNet, .tree_bytes = poe2::mcts::kMebibyte};
}

[[nodiscard]] std::shared_ptr<const poe2::mcts::MctsNet> reference_mcts_net() {
  return poe2::mcts::load_any_net_file(std::filesystem::path{POE2_SOURCE_DIR} / "tests" /
                                       "fixtures" / "mcts-nets" /
                                       std::string{poe2::mcts::kMctsV0Design} / "reference.poe2net")
      .mcts;
}

[[nodiscard]] SearchOptions puct_options(std::shared_ptr<const poe2::mcts::MctsNet> net) {
  return SearchOptions{
      .value = poe2::mcts::Value::kNet,
      .selection = poe2::mcts::Selection::kPuct,
      .mcts_net = std::move(net),
      .puct = 1.5,
      .first_play_reduction = 0.25,
      .tree_bytes = 100 * sizeof(poe2::mcts::PuctNode),
  };
}

}  // namespace

TEST_CASE("mcts reports its version and settings", "[mcts][engine]") {
  REQUIRE(poe2::mcts::engine_version() == POE2_PROJECT_VERSION);
  const std::string tree_bytes = std::to_string(100 * sizeof(poe2::mcts::TreeNode));
  const poe2::mcts::Search playouts{SearchOptions{
      .objective = poe2::mcts::Objective::kMargin,
      .value = poe2::mcts::Value::kPlayout,
      .exploration = 0.7,
      .seed = 9,
      .tree_bytes = 100 * sizeof(poe2::mcts::TreeNode),
  }};
  REQUIRE(poe2::mcts::engine_identity(playouts) ==
          std::vector<std::string>{
              std::string{"version "} + POE2_PROJECT_VERSION,
              "objective margin",
              "value playout",
              "selection ucb1",
              "exploration 0.7",
              "seed 9",
              "tree-bytes " + tree_bytes,
          });

  const poe2::minimax::Net& built_in = *poe2::minimax::default_net();
  const MctsEngine engine{SearchOptions{
      .value = poe2::mcts::Value::kNet,
      .tree_bytes = 100 * sizeof(poe2::mcts::TreeNode),
  }};
  REQUIRE(engine.identity() ==
          std::vector<std::string>{
              std::string{"version "} + POE2_PROJECT_VERSION,
              "objective win",
              "value net",
              "net " + std::string{built_in.name()} + ' ' + std::string{built_in.id()} + ' ' +
                  std::string{built_in.sha256()},
              "selection ucb1",
              "exploration 0.5",
              "seed 1",
              "tree-bytes " + tree_bytes,
          });
}

TEST_CASE("mcts with puct reports its net and constants", "[mcts][engine][puct]") {
  const std::shared_ptr<const poe2::mcts::MctsNet> net = reference_mcts_net();
  const poe2::mcts::Search search{puct_options(net)};
  REQUIRE(poe2::mcts::engine_identity(search) ==
          std::vector<std::string>{
              std::string{"version "} + POE2_PROJECT_VERSION,
              "objective win",
              "value net",
              "net reference/mcts-v0 " + std::string{net->id()} + ' ' + std::string{net->sha256()},
              "selection puct",
              "puct 1.5",
              "first-play-reduction 0.25",
              "seed 1",
              "tree-bytes " + std::to_string(100 * sizeof(poe2::mcts::PuctNode)),
          });

  const poe2::mcts::SearchResult result{
      .root_moves = {poe2::mcts::RootMove{.visits = 30, .win_rate = 0.75}},
      .simulations = 40,
      .tree_nodes = 41,
  };
  REQUIRE(poe2::mcts::search_diagnostics(result, search) ==
          "objective win value net selection puct winrate 0.7500 simulations 40 treenodes 41 "
          "treecapacity 100");
}

TEST_CASE("mcts engine with puct returns the search's move and line but no score",
          "[mcts][engine][puct]") {
  SearchOptions options = puct_options(reference_mcts_net());
  options.tree_bytes = poe2::mcts::kMebibyte;
  MctsEngine engine{options};
  std::vector<std::string> lines;
  const poe2::engine::InfoSink info = [&lines](std::string_view line) { lines.emplace_back(line); };

  const poe2::engine::EngineResult result =
      engine.choose_move(poe2::Position{}, poe2::engine::EngineLimits{.nodes = 300}, info);
  poe2::mcts::Search search{options};
  const poe2::mcts::SearchResult expected =
      search.search(poe2::Position{}, poe2::engine::EngineLimits{.nodes = 300});

  REQUIRE(result.best_move == expected.best_move);
  REQUIRE_FALSE(result.score.has_value());
  REQUIRE(result.nodes == 300);
  REQUIRE(result.principal_variation == expected.principal_variation);
  REQUIRE(lines == std::vector<std::string>{poe2::mcts::search_diagnostics(expected, search)});
}

TEST_CASE("mcts engine with ucb1 and an mcts net reports no margin and no score",
          "[mcts][engine]") {
  const SearchOptions options{
      .value = poe2::mcts::Value::kNet,
      .mcts_net = reference_mcts_net(),
      .tree_bytes = poe2::mcts::kMebibyte,
  };
  MctsEngine engine{options};
  std::vector<std::string> lines;
  const poe2::engine::InfoSink info = [&lines](std::string_view line) { lines.emplace_back(line); };

  const poe2::engine::EngineResult result =
      engine.choose_move(poe2::Position{}, poe2::engine::EngineLimits{.nodes = 300}, info);
  poe2::mcts::Search search{options};
  const poe2::mcts::SearchResult expected =
      search.search(poe2::Position{}, poe2::engine::EngineLimits{.nodes = 300});

  REQUIRE(result.best_move == expected.best_move);
  REQUIRE_FALSE(result.score.has_value());
  REQUIRE(result.principal_variation == expected.principal_variation);
  REQUIRE(lines == std::vector<std::string>{poe2::mcts::search_diagnostics(expected, search)});
  REQUIRE(lines.front().starts_with("objective win value net selection ucb1 winrate "));
  REQUIRE(lines.front().ends_with(" simulations 300 treenodes 301 treecapacity " +
                                  std::to_string(search.node_capacity())));
  REQUIRE(lines.front().find("margin") == std::string::npos);
}

TEST_CASE("mcts diagnostics name the best move's results and the tree", "[mcts][engine]") {
  const poe2::mcts::Search search{SearchOptions{
      .objective = poe2::mcts::Objective::kMargin,
      .value = poe2::mcts::Value::kNet,
      .tree_bytes = 100 * sizeof(poe2::mcts::TreeNode),
  }};
  const poe2::mcts::SearchResult result{
      .root_moves = {poe2::mcts::RootMove{.visits = 30, .win_rate = 0.75, .mean_margin = -3.25}},
      .simulations = 40,
      .tree_nodes = 41,
      .lowest_margin = -57,
      .highest_margin = 63.15625,
  };
  REQUIRE(poe2::mcts::search_diagnostics(result, search) ==
          "objective margin value net winrate 0.7500 meanmargin -3.25 simulations 40 "
          "treenodes 41 treecapacity 100 lowestmargin -57 highestmargin 63.15625");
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
  REQUIRE(text.contains("\nid objective win\nid value net\nid net "));
  REQUIRE(text.contains("\npoe2ok\nreadyok\n"));
  REQUIRE(text.contains("\ninfo objective win value net winrate "));
  REQUIRE(text.contains(" nodes 300 pv "));
  REQUIRE(text.contains("\ninfo error mcts_requires_nodes_or_movetime\n"));
  REQUIRE(text.contains("\nbestmove a1\n"));
}
