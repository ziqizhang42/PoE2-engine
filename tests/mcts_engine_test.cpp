#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <filesystem>
#include <memory>
#include <optional>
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

// What a new engine sends while and after it searches: a line for each progress report, then the
// diagnostics.
[[nodiscard]] std::vector<std::string> expected_info(poe2::mcts::Search& search,
                                                     const poe2::Position& position,
                                                     const poe2::engine::EngineLimits& limits) {
  search.new_game();
  std::vector<std::string> lines;
  const poe2::mcts::SearchResult result = search.search(
      position, limits, poe2::kStandardHandicapHalfPoints,
      [&](const poe2::mcts::SearchResult& report) {
        const std::optional<std::string> fields =
            poe2::engine_stdio::format_result_fields(poe2::mcts::engine_result(report, search));
        REQUIRE(fields.has_value());
        lines.push_back(fields.value_or(""));
      });
  lines.push_back(poe2::mcts::search_diagnostics(result, search));
  return lines;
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
      .tree_reuse = false,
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
              "tree-reuse off",
              "threads 1",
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
              "tree-reuse on",
              "threads 1",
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
              "tree-reuse on",
              "threads 1",
          });

  const poe2::mcts::SearchResult result{
      .root_moves = {poe2::mcts::RootMove{.visits = 30, .win_rate = 0.75}},
      .simulations = 40,
      .tree_nodes = 41,
  };
  REQUIRE(poe2::mcts::search_diagnostics(result, search) ==
          "objective win value net selection puct winrate 0.7500 simulations 40 treenodes 41 "
          "treecapacity 100 prunings 0 reused 0");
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
  REQUIRE(lines ==
          expected_info(search, poe2::Position{}, poe2::engine::EngineLimits{.nodes = 300}));
  REQUIRE(lines.size() > 1);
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
  REQUIRE(lines ==
          expected_info(search, poe2::Position{}, poe2::engine::EngineLimits{.nodes = 300}));
  REQUIRE(lines.back().starts_with("objective win value net selection ucb1 winrate "));
  REQUIRE(lines.back().ends_with(" simulations 300 treenodes 301 treecapacity " +
                                 std::to_string(search.node_capacity()) + " prunings 0 reused 0"));
  REQUIRE(lines.back().find("margin") == std::string::npos);
  REQUIRE(lines.front().find("score") == std::string::npos);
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
          "treenodes 41 treecapacity 100 prunings 0 reused 0 lowestmargin -57 "
          "highestmargin 63.15625");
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
  REQUIRE(result.depth == static_cast<int>(expected.average_depth));
  REQUIRE(result.depth >= 1);
  // The info lines give the average depth to two decimals, rounded down.
  REQUIRE(result.depth_hundredths == expected.average_depth_hundredths);
  REQUIRE(expected.average_depth_hundredths ==
          static_cast<std::uint64_t>(expected.average_depth * 100.0));
  REQUIRE(result.selective_depth == expected.selective_depth);
  REQUIRE(result.win_draw_loss.has_value());
  REQUIRE_FALSE(result.exact);
  REQUIRE(result.principal_variation == expected.principal_variation);
  REQUIRE(lines ==
          expected_info(search, poe2::Position{}, poe2::engine::EngineLimits{.nodes = 300}));
  REQUIRE(lines.front().starts_with("depth 1.00 seldepth 1 score "));
  search.new_game();
  const std::optional<poe2::Move> first =
      search.search(poe2::Position{}, poe2::engine::EngineLimits{.nodes = 1}).best_move;
  REQUIRE(first.has_value());
  REQUIRE(
      lines.front().ends_with(" nodes 1 pv " + poe2::format_move(first.value_or(poe2::Move{}))));
}

TEST_CASE("mcts engine gives the best move's wins, draws, and losses in thousandths",
          "[mcts][engine]") {
  const poe2::mcts::Search search{small_tree()};
  const auto win_draw_loss = [&search](double win_rate, double draw_rate) {
    const poe2::mcts::SearchResult result{
        .best_move = poe2::Move{},
        .root_moves = {poe2::mcts::RootMove{
            .visits = 3, .win_rate = win_rate, .draw_rate = draw_rate}},
        .simulations = 3,
    };
    return poe2::mcts::engine_result(result, search).win_draw_loss;
  };
  using Shares = std::array<int, 3>;
  REQUIRE(win_draw_loss(0.6, 0.1) == Shares{550, 100, 350});
  REQUIRE(win_draw_loss(1.0, 0.0) == Shares{1000, 0, 0});
  REQUIRE(win_draw_loss(0.5, 1.0) == Shares{0, 1000, 0});
  REQUIRE(win_draw_loss(1.0 / 3.0, 0.0) == Shares{333, 0, 667});
  REQUIRE(win_draw_loss(0.625, 0.25) == Shares{500, 250, 250});

  // Rounded shares stay within one thousandth of the exact ones, none negative, summing to 1000.
  constexpr int kSteps = 2000;
  for (int wins = 0; wins <= kSteps; wins += 7) {
    for (int draws = 0; wins + draws <= kSteps; draws += 13) {
      const double win = static_cast<double>(wins) / kSteps;
      const double draw = static_cast<double>(draws) / kSteps;
      const std::optional<Shares> shares = win_draw_loss(win + (draw / 2.0), draw);
      REQUIRE(shares.has_value());
      const Shares value = shares.value_or(Shares{});
      REQUIRE(value[0] + value[1] + value[2] == 1000);
      for (const auto& [share, exact] : {std::pair{value[0], win}, std::pair{value[1], draw},
                                         std::pair{value[2], 1.0 - win - draw}}) {
        REQUIRE(share >= 0);
        REQUIRE(std::abs(share - (1000.0 * exact)) <= 1.0 + 1e-9);
      }
    }
  }

  const poe2::mcts::SearchResult nothing{.best_move = poe2::Move{}};
  REQUIRE_FALSE(poe2::mcts::engine_result(nothing, search).win_draw_loss.has_value());
  REQUIRE_FALSE(poe2::mcts::engine_result(nothing, search).selective_depth.has_value());
}

TEST_CASE("mcts engine plays through the stdio protocol", "[mcts][engine]") {
  MctsEngine engine{small_tree()};
  std::istringstream input{
      "poe2\n"
      "isready\n"
      "position startpos moves d4 c3\n"
      "go nodes 300\n"
      "go depth 2\n"
      "go depth 2 nodes 1000000\n"
      "quit\n"};
  std::ostringstream output;

  REQUIRE(poe2::engine_stdio::run_engine_stdio("mcts", engine, input, output) == 0);
  const std::string text = output.str();
  REQUIRE(text.starts_with("id name mcts\nid version "));
  REQUIRE(text.contains("\nid objective win\nid value net\nid net "));
  REQUIRE(text.contains("\npoe2ok\nreadyok\n"));
  REQUIRE(text.contains("\ninfo objective win value net winrate "));
  REQUIRE(text.contains("\ninfo depth 1.00 seldepth 1 score "));
  REQUIRE(text.contains(" wdl "));
  REQUIRE(text.contains(" nodes 300 pv "));
  REQUIRE(text.contains("\ninfo error mcts_requires_nodes_or_movetime\n"));
  REQUIRE(text.contains("\nbestmove a1\n"));
  // A depth stops a search with a limit once its simulations reach it on average.
  REQUIRE(text.contains("\ninfo depth 2.00 seldepth "));
  REQUIRE_FALSE(text.contains(" nodes 1000000 "));
}

TEST_CASE("mcts engine continues its tree within a game and starts anew after newgame",
          "[mcts][engine][reuse]") {
  MctsEngine engine{small_tree()};
  std::istringstream input{
      "position startpos moves d4 c3\n"
      "go nodes 2000\n"
      "position startpos moves d4 c3\n"
      "go nodes 3000\n"
      "newgame\n"
      "position startpos moves d4 c3\n"
      "go nodes 3000\n"
      "quit\n"};
  std::ostringstream output;
  REQUIRE(poe2::engine_stdio::run_engine_stdio("mcts", engine, input, output) == 0);

  std::vector<std::string> diagnostics;
  std::istringstream lines{output.str()};
  for (std::string line; std::getline(lines, line);) {
    if (line.starts_with("info objective ")) {
      diagnostics.push_back(line);
    }
  }
  REQUIRE(diagnostics.size() == 3);
  REQUIRE(diagnostics[0].contains(" simulations 2000 "));
  REQUIRE(diagnostics[0].contains(" reused 0 "));
  REQUIRE(diagnostics[1].contains(" simulations 1000 "));
  REQUIRE(diagnostics[1].contains(" reused 2000 "));
  REQUIRE(diagnostics[2].contains(" simulations 3000 "));
  REQUIRE(diagnostics[2].contains(" reused 0 "));
  REQUIRE(output.str().contains(" nodes 3000 pv "));
}

TEST_CASE("mcts engine searches to the handicap its position command names", "[mcts][engine]") {
  const auto result_line = [](std::string_view position_command) {
    MctsEngine engine{small_tree()};
    std::istringstream input{std::string{position_command} + "\ngo nodes 2000\nquit\n"};
    std::ostringstream output;
    REQUIRE(poe2::engine_stdio::run_engine_stdio("mcts", engine, input, output) == 0);
    std::string last;
    std::istringstream lines{output.str()};
    for (std::string line; std::getline(lines, line);) {
      if (line.starts_with("info depth ")) {
        last = line;
      }
    }
    return last;
  };

  poe2::Position position;
  for (const poe2::Square square : {poe2::Square{3, 3}, poe2::Square{2, 2}}) {
    REQUIRE(poe2::apply_move(position, poe2::Move{.square = square}).accepted);
  }
  REQUIRE(poe2::format_move(poe2::Move{.square = {2, 2}}) == "c3");
  poe2::mcts::Search search{small_tree()};
  const std::optional<std::string> expected =
      poe2::engine_stdio::format_info_result(poe2::mcts::engine_result(
          search.search(position, poe2::engine::EngineLimits{.nodes = 2000}, 41), search));

  const std::string standard = result_line("position startpos moves d4 c3");
  REQUIRE(result_line("position startpos handicap 41 moves d4 c3") == expected);
  REQUIRE(result_line("position startpos handicap 14 moves d4 c3") == standard);
  REQUIRE(expected != standard);
}
