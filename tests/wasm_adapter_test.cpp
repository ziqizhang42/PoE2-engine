#include <algorithm>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/mcts/search.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/minimax/search.hpp"
#include "poe2/wasm/adapter.hpp"

namespace {

[[nodiscard]] std::vector<std::string> row_major_history(int plies) {
  std::vector<std::string> moves;
  moves.reserve(static_cast<std::size_t>(plies));
  for (int index = 0; index < plies; ++index) {
    moves.push_back(poe2::format_move(poe2::Move{.square = poe2::square_from_index(index)}));
  }
  return moves;
}

[[nodiscard]] poe2::wasm::AnalysisSuccess require_success(
    const poe2::wasm::AnalysisResponse& response) {
  const auto* success = std::get_if<poe2::wasm::AnalysisSuccess>(&response);
  REQUIRE(success != nullptr);
  if (success == nullptr) {
    return {};
  }
  return *success;
}

[[nodiscard]] poe2::wasm::AnalysisError require_error(const poe2::wasm::AnalysisResponse& response,
                                                      poe2::wasm::AnalysisErrorCode code) {
  const auto* error = std::get_if<poe2::wasm::AnalysisError>(&response);
  REQUIRE(error != nullptr);
  if (error == nullptr) {
    return {};
  }
  REQUIRE(error->code == code);
  return *error;
}

void require_aliases(const poe2::wasm::AnalysisSuccess& success) {
  REQUIRE_FALSE(success.lines.empty());
  REQUIRE(success.best_move == success.lines.front().move);
  REQUIRE(success.evaluation_half_points == success.lines.front().evaluation_half_points);
  REQUIRE(success.principal_variation == success.lines.front().principal_variation);
}

}  // namespace

TEST_CASE("WASM adapter exposes stable versions and the native engine's hash size",
          "[wasm][adapter]") {
  const poe2::wasm::Analyzer analyzer;

  REQUIRE(poe2::wasm::engine_version() == POE2_PROJECT_VERSION);
  REQUIRE(poe2::wasm::kApiVersion == 1);
  REQUIRE(analyzer.hash_storage_bytes() == 64 * poe2::minimax::kMebibyte);
}

TEST_CASE("WASM adapter makes the largest table that fits the size it is given",
          "[wasm][adapter]") {
  const poe2::wasm::AnalysisRequest request{
      .moves = row_major_history(45),
      .search_time_ms = 5000,
      .max_depth = 2,
  };
  const poe2::wasm::AnalysisSuccess expected =
      require_success(poe2::wasm::Analyzer{}.analyze(request));
  for (const std::size_t mebibytes : {1U, 3U, 100U}) {
    const poe2::wasm::AnalyzerOptions options{.hash_bytes = mebibytes * poe2::minimax::kMebibyte};
    poe2::wasm::Analyzer analyzer{options};

    REQUIRE(analyzer.hash_storage_bytes() == std::bit_floor(mebibytes) * poe2::minimax::kMebibyte);
    REQUIRE(poe2::wasm::search_table_bytes(options) == analyzer.hash_storage_bytes());
    REQUIRE(require_success(analyzer.analyze(request)) == expected);
  }
  REQUIRE(poe2::wasm::search_table_bytes(poe2::wasm::AnalyzerOptions{.full_board = false}) == 0);
}

TEST_CASE("WASM adapter normalizes search results to Player 1 and reuses its hash",
          "[wasm][adapter][parity]") {
  poe2::wasm::Analyzer analyzer;
  const poe2::wasm::AnalysisRequest request{
      .moves = row_major_history(45),
      .search_time_ms = 5000,
      .max_depth = 2,
  };

  const poe2::wasm::AnalysisSuccess first = require_success(analyzer.analyze(request));
  REQUIRE(first.best_move == "g7");
  REQUIRE(first.evaluation_half_points == 38);
  REQUIRE(first.completed_depth == 2);
  REQUIRE(first.nodes == 16);
  REQUIRE(first.principal_variation == std::vector<std::string>{"g7", "f7"});
  REQUIRE(first.lines.size() == 1);
  REQUIRE(first.lines.front().rank == 1);
  REQUIRE(first.lines.front().move == "g7");
  REQUIRE(first.lines.front().evaluation_half_points == 38);
  REQUIRE(first.lines.front().principal_variation == std::vector<std::string>{"g7", "f7"});
  REQUIRE(std::find(first.lines.front().equivalent_moves.begin(),
                    first.lines.front().equivalent_moves.end(),
                    "g7") != first.lines.front().equivalent_moves.end());
  require_aliases(first);

  const poe2::wasm::AnalysisSuccess second = require_success(analyzer.analyze(request));
  REQUIRE(second.best_move == first.best_move);
  REQUIRE(second.evaluation_half_points == first.evaluation_half_points);
  REQUIRE(second.completed_depth == first.completed_depth);
  REQUIRE(second.nodes == 2);
  REQUIRE(second.principal_variation == first.principal_variation);
  REQUIRE(second.lines == first.lines);
}

TEST_CASE("WASM adapter after new_game returns what a new analyzer returns",
          "[wasm][adapter][parity]") {
  const auto request_for = [](std::vector<std::string> moves) {
    return poe2::wasm::AnalysisRequest{
        .moves = std::move(moves), .search_time_ms = 600000, .max_depth = 6, .multi_pv = 2};
  };
  const poe2::wasm::AnalysisRequest request = request_for({"d4", "c3", "e5"});
  poe2::wasm::Analyzer reused;
  for (const std::vector<std::string>& moves :
       {std::vector<std::string>{"a1", "g7", "b2"}, std::vector<std::string>{"d4", "c3"},
        request.moves}) {
    static_cast<void>(require_success(reused.analyze(request_for(moves))));
  }

  poe2::wasm::Analyzer fresh;
  std::vector<poe2::wasm::AnalysisSuccess> expected_reports;
  const poe2::wasm::AnalysisSuccess expected =
      require_success(fresh.analyze(request, [&](const poe2::wasm::AnalysisSuccess& report) {
        expected_reports.push_back(report);
      }));
  REQUIRE(require_success(reused.analyze(request)).nodes < expected.nodes);

  reused.new_game();
  std::vector<poe2::wasm::AnalysisSuccess> reports;
  const poe2::wasm::AnalysisSuccess result = require_success(reused.analyze(
      request, [&](const poe2::wasm::AnalysisSuccess& report) { reports.push_back(report); }));
  REQUIRE(result == expected);
  REQUIRE(reports == expected_reports);
}

TEST_CASE("WASM adapter preserves Player 1 search scores when Player 1 is to move",
          "[wasm][adapter][parity]") {
  poe2::wasm::Analyzer analyzer;
  const poe2::wasm::AnalysisSuccess result =
      require_success(analyzer.analyze(poe2::wasm::AnalysisRequest{
          .moves = row_major_history(46),
          .search_time_ms = 5000,
          .max_depth = 1,
      }));

  REQUIRE(result.best_move == "g7");
  REQUIRE(result.evaluation_half_points == 66);
  REQUIRE(result.completed_depth == 1);
  REQUIRE(result.nodes == 4);
  REQUIRE(result.principal_variation == std::vector<std::string>{"g7"});
  require_aliases(result);
}

TEST_CASE("WASM adapter returns structured history errors", "[wasm][adapter][errors]") {
  poe2::wasm::Analyzer analyzer;

  std::vector<std::string> overlong_history = row_major_history(poe2::kCellCount);
  overlong_history.emplace_back("a1");
  const poe2::wasm::AnalysisError overlong =
      require_error(analyzer.analyze(poe2::wasm::AnalysisRequest{
                        .moves = std::move(overlong_history),
                        .search_time_ms = 10,
                    }),
                    poe2::wasm::AnalysisErrorCode::kInvalidHistory);
  REQUIRE(overlong.field == poe2::wasm::AnalysisErrorField::kMoves);

  const poe2::wasm::AnalysisError malformed =
      require_error(analyzer.analyze(poe2::wasm::AnalysisRequest{
                        .moves = {"h1"},
                        .search_time_ms = 10,
                    }),
                    poe2::wasm::AnalysisErrorCode::kMalformedHistoryMove);
  REQUIRE(malformed.field == poe2::wasm::AnalysisErrorField::kMoves);
  REQUIRE(malformed.move_index == 0);
  REQUIRE(malformed.move == "h1");
  REQUIRE_FALSE(malformed.reason.has_value());

  const poe2::wasm::AnalysisError illegal =
      require_error(analyzer.analyze(poe2::wasm::AnalysisRequest{
                        .moves = {"a1", "a1"},
                        .search_time_ms = 10,
                    }),
                    poe2::wasm::AnalysisErrorCode::kIllegalHistoryMove);
  REQUIRE(illegal.field == poe2::wasm::AnalysisErrorField::kMoves);
  REQUIRE(illegal.move_index == 1);
  REQUIRE(illegal.move == "a1");
  REQUIRE(illegal.reason == poe2::MoveError::kOccupied);

  const poe2::wasm::AnalysisError terminal =
      require_error(analyzer.analyze(poe2::wasm::AnalysisRequest{
                        .moves = row_major_history(poe2::kCellCount),
                        .search_time_ms = 10,
                    }),
                    poe2::wasm::AnalysisErrorCode::kTerminalPosition);
  REQUIRE(terminal.field == poe2::wasm::AnalysisErrorField::kMoves);
}

TEST_CASE("WASM adapter validates search limits", "[wasm][adapter][errors]") {
  poe2::wasm::Analyzer analyzer;

  const poe2::wasm::AnalysisError time_error =
      require_error(analyzer.analyze(poe2::wasm::AnalysisRequest{}),
                    poe2::wasm::AnalysisErrorCode::kInvalidSearchTime);
  REQUIRE(time_error.field == poe2::wasm::AnalysisErrorField::kSearchTimeMs);
  // A node limit makes the time limit optional, but a time given must still be valid.
  REQUIRE(require_error(analyzer.analyze(poe2::wasm::AnalysisRequest{
                            .search_time_ms = 0,
                            .max_nodes = 100,
                        }),
                        poe2::wasm::AnalysisErrorCode::kInvalidSearchTime)
              .field == poe2::wasm::AnalysisErrorField::kSearchTimeMs);

  for (const int depth : {0, poe2::kCellCount + 1}) {
    const poe2::wasm::AnalysisError depth_error =
        require_error(analyzer.analyze(poe2::wasm::AnalysisRequest{
                          .search_time_ms = 10,
                          .max_depth = depth,
                      }),
                      poe2::wasm::AnalysisErrorCode::kInvalidMaxDepth);
    REQUIRE(depth_error.field == poe2::wasm::AnalysisErrorField::kMaxDepth);
  }

  for (const int multi_pv : {0, 6}) {
    const poe2::wasm::AnalysisError multi_pv_error =
        require_error(analyzer.analyze(poe2::wasm::AnalysisRequest{
                          .search_time_ms = 10,
                          .multi_pv = multi_pv,
                      }),
                      poe2::wasm::AnalysisErrorCode::kInvalidMultiPv);
    REQUIRE(multi_pv_error.field == poe2::wasm::AnalysisErrorField::kMultiPv);
  }
}

TEST_CASE("WASM adapter stops a 7x7 search at maxNodes, on one thread whatever it was given",
          "[wasm][adapter][nodes]") {
  for (const std::uint64_t nodes : {std::uint64_t{0}, poe2::wasm::kLargestMaxNodes + 1}) {
    poe2::wasm::Analyzer analyzer;
    const poe2::wasm::AnalysisError error =
        require_error(analyzer.analyze(poe2::wasm::AnalysisRequest{
                          .search_time_ms = 10,
                          .max_nodes = nodes,
                      }),
                      poe2::wasm::AnalysisErrorCode::kInvalidMaxNodes);
    REQUIRE(error.field == poe2::wasm::AnalysisErrorField::kMaxNodes);
  }

  // Without a time limit it stops at the node limit alone.
  const poe2::wasm::AnalysisRequest timed{
      .moves = {"d4", "a1", "c4"}, .search_time_ms = 600000, .max_nodes = 20000, .multi_pv = 2};
  poe2::wasm::AnalysisRequest untimed = timed;
  untimed.search_time_ms.reset();
  REQUIRE(require_success(poe2::wasm::Analyzer{}.analyze(untimed)) ==
          require_success(poe2::wasm::Analyzer{}.analyze(timed)));

  // A node limit the search never reaches changes nothing at a fixed depth.
  const poe2::wasm::AnalysisRequest fixed_depth{
      .moves = {"d4", "a1", "c4"}, .search_time_ms = 600000, .max_depth = 4, .multi_pv = 2};
  poe2::wasm::AnalysisRequest unreached = fixed_depth;
  unreached.max_nodes = poe2::wasm::kLargestMaxNodes;
  REQUIRE(require_success(poe2::wasm::Analyzer{}.analyze(unreached)) ==
          require_success(poe2::wasm::Analyzer{}.analyze(fixed_depth)));

  for (const std::uint64_t nodes : {std::uint64_t{5000}, std::uint64_t{60000}}) {
    const poe2::wasm::AnalysisRequest request{
        .moves = {"d4", "a1", "c4"}, .search_time_ms = 600000, .max_nodes = nodes, .multi_pv = 2};
    poe2::wasm::Analyzer analyzer;
    const poe2::wasm::AnalysisSuccess first = require_success(analyzer.analyze(request));
    REQUIRE(first.completed_depth >= 1);
    REQUIRE(first.nodes <= nodes);
    REQUIRE_FALSE(first.exact);
    require_aliases(first);

    poe2::wasm::Analyzer threaded{poe2::wasm::AnalyzerOptions{.threads = 4}};
    REQUIRE(require_success(threaded.analyze(request)) == first);
    analyzer.new_game();
    REQUIRE(require_success(analyzer.analyze(request)) == first);
  }

  poe2::wasm::Analyzer analyzer;
  const poe2::wasm::AnalysisError cut_short = require_error(
      analyzer.analyze(poe2::wasm::AnalysisRequest{.search_time_ms = 600000, .max_nodes = 1}),
      poe2::wasm::AnalysisErrorCode::kSearchIncomplete);
  REQUIRE(cut_short.message == "maxNodes was reached before depth 1 completed");
}

TEST_CASE("WASM adapter accepts uppercase input and emits canonical notation", "[wasm][adapter]") {
  poe2::wasm::Analyzer analyzer;
  const poe2::wasm::AnalysisSuccess result =
      require_success(analyzer.analyze(poe2::wasm::AnalysisRequest{
          .moves = {"A1"},
          .search_time_ms = 5000,
          .max_depth = 1,
      }));

  REQUIRE(std::islower(static_cast<unsigned char>(result.best_move.front())) != 0);
  for (const std::string& move : result.principal_variation) {
    REQUIRE(std::islower(static_cast<unsigned char>(move.front())) != 0);
  }
  require_aliases(result);
}

TEST_CASE("WASM adapter accepts every Multi-PV count and defaults to one line",
          "[wasm][adapter][multipv]") {
  poe2::wasm::Analyzer analyzer;
  const poe2::wasm::AnalysisRequest default_request{
      .search_time_ms = 5000,
      .max_depth = 1,
  };
  const poe2::wasm::AnalysisSuccess default_result =
      require_success(analyzer.analyze(default_request));
  REQUIRE(default_result.lines.size() == 1);
  require_aliases(default_result);

  for (int multi_pv = 1; multi_pv <= 5; ++multi_pv) {
    const poe2::wasm::AnalysisSuccess result =
        require_success(analyzer.analyze(poe2::wasm::AnalysisRequest{
            .search_time_ms = 5000,
            .max_depth = 1,
            .multi_pv = multi_pv,
        }));
    REQUIRE(result.lines.size() == static_cast<std::size_t>(multi_pv));
    for (std::size_t index = 0; index < result.lines.size(); ++index) {
      REQUIRE(result.lines[index].rank == static_cast<int>(index) + 1);
    }
    require_aliases(result);
  }
}

TEST_CASE("WASM adapter keeps Player 2 lines in engine preference order",
          "[wasm][adapter][multipv][normalization]") {
  poe2::wasm::Analyzer analyzer;
  const poe2::wasm::AnalysisSuccess result =
      require_success(analyzer.analyze(poe2::wasm::AnalysisRequest{
          .moves = row_major_history(45),
          .search_time_ms = 5000,
          .max_depth = 2,
          .multi_pv = 4,
      }));

  REQUIRE(result.lines.size() == 4);
  for (std::size_t index = 1; index < result.lines.size(); ++index) {
    REQUIRE(result.lines[index - 1].evaluation_half_points <=
            result.lines[index].evaluation_half_points);
  }
  require_aliases(result);
}

TEST_CASE("WASM adapter returns fewer groups than requested when necessary",
          "[wasm][adapter][multipv]") {
  poe2::wasm::Analyzer analyzer;
  const poe2::wasm::AnalysisSuccess result =
      require_success(analyzer.analyze(poe2::wasm::AnalysisRequest{
          .moves = row_major_history(48),
          .search_time_ms = 5000,
          .multi_pv = 5,
      }));

  REQUIRE(result.lines.size() == 1);
  REQUIRE(result.lines.front().equivalent_moves == std::vector<std::string>{"g7"});
  require_aliases(result);
}

TEST_CASE("WASM adapter streams complete depths and returns the final snapshot",
          "[wasm][adapter][multipv][progress]") {
  poe2::wasm::Analyzer analyzer;
  std::vector<poe2::wasm::AnalysisSuccess> updates;
  const poe2::wasm::AnalysisSuccess result = require_success(analyzer.analyze(
      poe2::wasm::AnalysisRequest{
          .moves = row_major_history(43),
          .search_time_ms = 5000,
          .max_depth = 3,
          .multi_pv = 3,
      },
      [&updates](const poe2::wasm::AnalysisSuccess& update) { updates.push_back(update); }));

  REQUIRE(updates.size() == 3);
  for (std::size_t index = 0; index < updates.size(); ++index) {
    REQUIRE(updates[index].completed_depth == static_cast<int>(index) + 1);
    REQUIRE(updates[index].lines.size() == 3);
    require_aliases(updates[index]);
    if (index > 0) {
      REQUIRE(updates[index - 1].nodes < updates[index].nodes);
    }
  }
  REQUIRE(result == updates.back());
}

TEST_CASE("WASM adapter calls a result exact when the search reached the end of the game",
          "[wasm][adapter][exact]") {
  // Eight empty squares: the search ends at depth 6.
  constexpr int kPlies = 41;
  constexpr int kLastDepth = 6;
  poe2::wasm::AnalysisRequest request{
      .moves = row_major_history(kPlies), .search_time_ms = 60000, .multi_pv = 3};
  poe2::wasm::Analyzer analyzer;
  std::vector<poe2::wasm::AnalysisSuccess> updates;
  const poe2::wasm::AnalysisSuccess result = require_success(analyzer.analyze(
      request,
      [&updates](const poe2::wasm::AnalysisSuccess& update) { updates.push_back(update); }));

  // Every depth with late moves reduced, then the last depth again with every move in full.
  REQUIRE(updates.size() == kLastDepth + 1);
  for (std::size_t index = 0; index + 1 < updates.size(); ++index) {
    REQUIRE(updates[index].completed_depth == static_cast<int>(index) + 1);
    REQUIRE_FALSE(updates[index].exact);
    REQUIRE_FALSE(updates[index].lines.front().exact);
  }
  REQUIRE(result == updates.back());
  REQUIRE(result.completed_depth == kLastDepth);
  REQUIRE(result.exact);
  REQUIRE(result.lines.size() == 3);

  // Player 2 is to move, and every line is worth what playing out every reply gives.
  poe2::Position position;
  for (int index = 0; index < kPlies; ++index) {
    REQUIRE(position.play(poe2::square_from_index(index)));
  }
  REQUIRE(position.side_to_move() == poe2::Player::kTwo);
  for (const poe2::wasm::AnalysisLine& line : result.lines) {
    REQUIRE(line.exact);
    const std::optional<poe2::Move> move = poe2::parse_move(line.move);
    REQUIRE(move.has_value());
    if (!move.has_value()) {
      return;
    }
    poe2::Position after_move = position;
    REQUIRE(after_move.play(move->square));
    poe2::minimax::Search played_out{
        poe2::minimax::SearchOptions{.evaluator = poe2::minimax::Evaluator::kStatic}};
    const poe2::engine::EngineResult reply =
        played_out.run(after_move, poe2::engine::EngineLimits{.depth = poe2::kCellCount}, {});
    REQUIRE(reply.exact);
    REQUIRE(reply.score.has_value());
    // The search scores against the reference handicap, the analysis against the standard one.
    REQUIRE(reply.score.value_or(0) + poe2::kReferenceHandicapHalfPoints -
                poe2::kStandardHandicapHalfPoints ==
            line.evaluation_half_points);
  }

  // A depth limit short of the end of the game gives an estimate; one that reaches it does not.
  request.max_depth = kLastDepth - 1;
  REQUIRE_FALSE(require_success(analyzer.analyze(request)).exact);
  request.max_depth = kLastDepth;
  REQUIRE(require_success(analyzer.analyze(request)).exact);
  request.max_depth = poe2::kCellCount;
  REQUIRE(require_success(analyzer.analyze(request)).exact);
}

TEST_CASE("WASM adapter searches the 7x7 board on the threads it is given",
          "[wasm][adapter][threads]") {
  REQUIRE(poe2::wasm::Analyzer{}.threads() == 1);
  REQUIRE(poe2::wasm::Analyzer{poe2::wasm::AnalyzerOptions{.full_board = false, .threads = 4}}
              .threads() == 1);

  // Eight empty squares, so both searches reach the end of the game.
  const poe2::wasm::AnalysisRequest request{
      .moves = row_major_history(41), .search_time_ms = 60000, .multi_pv = 3};
  const poe2::wasm::AnalysisSuccess alone =
      require_success(poe2::wasm::Analyzer{}.analyze(request));
  poe2::wasm::Analyzer threaded{poe2::wasm::AnalyzerOptions{.threads = 4}};
  REQUIRE(threaded.threads() == 4);
  const poe2::wasm::AnalysisSuccess together = require_success(threaded.analyze(request));
  REQUIRE(alone.exact);
  REQUIRE(together.exact);
  REQUIRE(together.lines.size() == alone.lines.size());
  for (std::size_t index = 0; index < alone.lines.size(); ++index) {
    REQUIRE(together.lines[index].evaluation_half_points ==
            alone.lines[index].evaluation_half_points);
  }
}

TEST_CASE("WASM adapter analyzes with a given net or the built-in one", "[wasm][adapter][net]") {
  const poe2::wasm::AnalysisRequest request{.moves = {}, .search_time_ms = 5000, .max_depth = 2};
  poe2::wasm::Analyzer built_in{poe2::wasm::kDefaultHashBytes};
  REQUIRE(&built_in.net() == poe2::minimax::default_net().get());
  const poe2::wasm::AnalysisSuccess expected = require_success(built_in.analyze(request));

  const std::string_view design = poe2::minimax::default_net()->design();
  const std::vector<std::uint8_t> bytes = poe2::minimax::serialize_net(
      design, poe2::minimax::default_net()->metadata(), poe2::minimax::default_net()->parameters());
  const auto net = poe2::minimax::try_parse_net(bytes);
  REQUIRE(net.has_value());
  poe2::wasm::Analyzer loaded{poe2::wasm::kDefaultHashBytes, *net};
  REQUIRE(&loaded.net() == net->get());
  REQUIRE(loaded.net().sha256() == poe2::minimax::default_net()->sha256());
  REQUIRE(require_success(loaded.analyze(request)) == expected);

  poe2::minimax::PatternGainParameters shifted = poe2::minimax::default_net()->parameters();
  for (std::int32_t& intercept : shifted.intercept) {
    intercept += 3200;
  }
  poe2::wasm::Analyzer changed{poe2::wasm::kDefaultHashBytes,
                               poe2::minimax::parse_net(poe2::minimax::serialize_net(
                                   design, {{"name", "test/shifted"}}, shifted))};
  REQUIRE(changed.net().name() == "test/shifted");
  REQUIRE(require_success(changed.analyze(request)).evaluation_half_points !=
          expected.evaluation_half_points);
}

TEST_CASE("WASM adapter analyzes with the two-ply closure, which reads no net",
          "[wasm][adapter][net]") {
  const poe2::wasm::AnalysisRequest request{
      .moves = {"d4", "c3", "e5", "c5", "d3", "d5"}, .search_time_ms = 60000, .max_depth = 4};
  REQUIRE(poe2::wasm::Analyzer{}.evaluator() == poe2::minimax::Evaluator::kPatternGain);
  poe2::wasm::Analyzer analyzer{
      poe2::wasm::AnalyzerOptions{.evaluator = poe2::minimax::Evaluator::kTwoPlyClosure}};
  REQUIRE(analyzer.evaluator() == poe2::minimax::Evaluator::kTwoPlyClosure);
  REQUIRE(&analyzer.net() == poe2::minimax::default_net().get());
  const poe2::wasm::AnalysisSuccess result = require_success(analyzer.analyze(request));
  // `poe2_minimax --evaluator two-ply-closure` gives these, and smoke.mjs requires them of the
  // browser package.
  REQUIRE(result.best_move == "c4");
  REQUIRE(result.evaluation_half_points == -10);
  REQUIRE(result.nodes == 8418);
  REQUIRE(result.completed_depth == 4);
  REQUIRE(result.principal_variation == std::vector<std::string>{"c4", "e4", "e3", "c6"});

  poe2::minimax::PatternGainParameters shifted = poe2::minimax::default_net()->parameters();
  for (std::int32_t& intercept : shifted.intercept) {
    intercept += 3200;
  }
  poe2::wasm::Analyzer with_net{poe2::wasm::AnalyzerOptions{
      .net = poe2::minimax::parse_net(poe2::minimax::serialize_net(
          poe2::minimax::default_net()->design(), {{"name", "test/shifted"}}, shifted)),
      .evaluator = poe2::minimax::Evaluator::kTwoPlyClosure,
  }};
  REQUIRE(require_success(with_net.analyze(request)) == result);
}

namespace {

[[nodiscard]] poe2::wasm::AnalyzerOptions random_playouts() {
  return poe2::wasm::AnalyzerOptions{
      .search = poe2::wasm::SearchKind::kMcts,
      .mcts_evaluator = poe2::wasm::MctsEvaluator::kRandomPlayouts,
  };
}

[[nodiscard]] poe2::Position position_after(std::initializer_list<const char*> moves) {
  poe2::Position position;
  for (const char* name : moves) {
    const std::optional<poe2::Move> move = poe2::parse_move(name);
    REQUIRE((move.has_value() && position.play(move->square)));
  }
  return position;
}

}  // namespace

TEST_CASE("WASM adapter's MCTS may report a line for every move, where minimax may report 5",
          "[wasm][adapter][mcts]") {
  REQUIRE(poe2::wasm::largest_multi_pv(poe2::kBoardSize, poe2::wasm::SearchKind::kMinimax) == 5);
  REQUIRE(poe2::wasm::largest_multi_pv(poe2::kBoardSize, poe2::wasm::SearchKind::kMcts) ==
          poe2::kCellCount);
  for (const poe2::wasm::SearchKind search :
       {poe2::wasm::SearchKind::kMinimax, poe2::wasm::SearchKind::kMcts}) {
    REQUIRE(poe2::wasm::largest_multi_pv(5, search) == 25);
    REQUIRE(poe2::wasm::largest_multi_pv(3, search) == 9);
  }

  for (const poe2::wasm::AnalyzerOptions& options :
       {random_playouts(), poe2::wasm::AnalyzerOptions{.search = poe2::wasm::SearchKind::kMcts}}) {
    const poe2::wasm::AnalysisError error =
        require_error(poe2::wasm::Analyzer{options}.analyze(poe2::wasm::AnalysisRequest{
                          .max_nodes = 100, .multi_pv = poe2::kCellCount + 1}),
                      poe2::wasm::AnalysisErrorCode::kInvalidMultiPv);
    REQUIRE(error.message == "multiPv must be an integer from 1 through 49");

    // The search is the same whatever it reports, so the first lines are those of a request for
    // fewer. No turn or mirror keeps d4, a1, and c4 in place, so every legal move is a line.
    const poe2::wasm::AnalysisRequest three{
        .moves = {"d4", "a1", "c4"}, .max_nodes = 20000, .multi_pv = 3};
    poe2::wasm::AnalysisRequest every = three;
    every.multi_pv = poe2::kCellCount;
    const poe2::wasm::AnalysisSuccess few =
        require_success(poe2::wasm::Analyzer{options}.analyze(three));
    poe2::wasm::AnalysisSuccess all = require_success(poe2::wasm::Analyzer{options}.analyze(every));
    std::uint64_t visits = 0;
    for (const poe2::wasm::AnalysisLine& line : all.lines) {
      REQUIRE(line.visits > 0);
      visits += *line.visits;
    }
    REQUIRE(visits <= all.nodes);
    if (options.mcts_evaluator == poe2::wasm::MctsEvaluator::kRandomPlayouts) {
      REQUIRE(all.lines.size() == poe2::kCellCount - 3);
    }
    REQUIRE(all.lines.size() > 5);
    all.lines.resize(3);
    REQUIRE(all == few);

    // On the empty board the lines are the moves no turn or mirror makes the same, and together
    // they name every square once.
    const poe2::wasm::AnalysisSuccess opening =
        require_success(poe2::wasm::Analyzer{options}.analyze(
            poe2::wasm::AnalysisRequest{.max_nodes = 20000, .multi_pv = poe2::kCellCount}));
    std::vector<std::string> squares;
    for (const poe2::wasm::AnalysisLine& line : opening.lines) {
      squares.insert(squares.end(), line.equivalent_moves.begin(), line.equivalent_moves.end());
    }
    std::ranges::sort(squares);
    REQUIRE(std::ranges::adjacent_find(squares) == squares.end());
    if (options.mcts_evaluator == poe2::wasm::MctsEvaluator::kRandomPlayouts) {
      REQUIRE(opening.lines.size() == 10);
      REQUIRE(squares.size() == poe2::kCellCount);
    }
  }
}

TEST_CASE("WASM adapter analyzes the 7x7 board with MCTS's random playouts when asked",
          "[wasm][adapter][mcts]") {
  poe2::wasm::Analyzer analyzer{random_playouts()};
  REQUIRE(analyzer.search_kind() == poe2::wasm::SearchKind::kMcts);
  REQUIRE(analyzer.mcts_evaluator() == poe2::wasm::MctsEvaluator::kRandomPlayouts);
  REQUIRE(analyzer.threads() == 1);
  REQUIRE(analyzer.board_sizes() == std::vector<int>{poe2::kBoardSize});
  REQUIRE(analyzer.hash_storage_bytes() <= poe2::wasm::kDefaultHashBytes);
  REQUIRE(analyzer.hash_storage_bytes() + sizeof(poe2::mcts::TreeNode) >
          poe2::wasm::kDefaultHashBytes);

  const poe2::wasm::AnalysisRequest request{
      .moves = {"d4", "a1", "c4"}, .search_time_ms = 600000, .max_nodes = 20000, .multi_pv = 3};
  const poe2::wasm::AnalysisSuccess result = require_success(analyzer.analyze(request));
  require_aliases(result);
  REQUIRE(result.nodes == 20000);
  REQUIRE(result.lines.size() == 3);
  REQUIRE_FALSE(result.exact);

  poe2::Position position;
  for (const char* name : {"d4", "a1", "c4"}) {
    const std::optional<poe2::Move> move = poe2::parse_move(name);
    REQUIRE((move.has_value() && position.play(move->square)));
  }
  poe2::mcts::Search direct{poe2::mcts::SearchOptions{.tree_bytes = poe2::wasm::kDefaultHashBytes}};
  const poe2::mcts::SearchResult expected =
      direct.search(position, poe2::engine::EngineLimits{.nodes = 20000});
  REQUIRE(expected.best_move.has_value());
  REQUIRE(poe2::parse_move(result.best_move) == expected.best_move);
  REQUIRE(result.principal_variation.size() == expected.principal_variation.size());
  // The average depth to two decimals, rounded down, as the native engine's info lines give it.
  REQUIRE(result.completed_depth == static_cast<double>(expected.average_depth_hundredths) / 100.0);
  REQUIRE(result.completed_depth >= 1);
  REQUIRE(result.selective_depth == expected.selective_depth);
  REQUIRE(result.selective_depth >= static_cast<int>(result.principal_variation.size()));
  const poe2::mcts::RootMove& best = expected.root_moves.front();
  // Player 2 is to move, and the evaluation is Player 1's.
  REQUIRE(result.evaluation_half_points ==
          -static_cast<poe2::Score>(std::lround(best.mean_margin)));
  REQUIRE(result.lines.front().visits == best.visits);
  REQUIRE(result.lines.front().win_rate == 1.0 - best.win_rate);
  for (std::size_t index = 0; index < result.lines.size(); ++index) {
    const poe2::wasm::AnalysisLine& line = result.lines[index];
    REQUIRE(line.rank == static_cast<int>(index) + 1);
    REQUIRE(line.visits.has_value());
    REQUIRE(line.win_rate.has_value());
    REQUIRE(line.win_rate >= 0.0);
    REQUIRE(line.win_rate <= 1.0);
    REQUIRE(std::ranges::find(line.equivalent_moves, line.move) != line.equivalent_moves.end());
    REQUIRE_FALSE(line.exact);
    // Each line follows its own move's most visited replies.
    const auto root_move =
        std::ranges::find_if(expected.root_moves, [&](const poe2::mcts::RootMove& candidate) {
          return poe2::format_move(candidate.move) == line.move;
        });
    REQUIRE(root_move != expected.root_moves.end());
    REQUIRE(line.draw_rate == root_move->draw_rate);
    std::vector<std::string> expected_line;
    for (const poe2::Move step : root_move->principal_variation) {
      expected_line.push_back(poe2::format_move(step));
    }
    REQUIRE(line.principal_variation == expected_line);
    REQUIRE(line.principal_variation.size() > 1);
    if (index > 0) {
      REQUIRE(line.visits <= result.lines[index - 1].visits);
    }
  }

  // A search with a simulation limit returns the same from a new tree on any engine, with or
  // without a time limit.
  analyzer.new_game();
  REQUIRE(require_success(analyzer.analyze(request)) == result);
  poe2::wasm::AnalysisRequest untimed = request;
  untimed.search_time_ms.reset();
  analyzer.new_game();
  REQUIRE(require_success(analyzer.analyze(untimed)) == result);

  // A depth limit stops it at the simulation that brings the average depth there.
  poe2::wasm::AnalysisRequest with_depth = request;
  with_depth.max_depth = 2;
  analyzer.new_game();
  const poe2::wasm::AnalysisSuccess shallow = require_success(analyzer.analyze(with_depth));
  REQUIRE(shallow.completed_depth == 2);
  REQUIRE(shallow.nodes < 20000);
  poe2::wasm::AnalysisRequest as_many = request;
  as_many.max_nodes = shallow.nodes;
  analyzer.new_game();
  REQUIRE(require_success(analyzer.analyze(as_many)) == shallow);
  analyzer.new_game();
  REQUIRE(require_success(analyzer.analyze(request)) == result);
  REQUIRE(require_success(poe2::wasm::Analyzer{random_playouts()}.analyze(request)) == result);

  // The handicap decides who wins: against 1000 half-points Player 1 wins no simulation.
  poe2::wasm::AnalysisRequest hopeless = request;
  hopeless.handicap_half_points = 1000;
  for (const poe2::wasm::AnalysisLine& line : require_success(analyzer.analyze(hopeless)).lines) {
    REQUIRE(line.win_rate == 0.0);
    REQUIRE(line.evaluation_half_points < 0);
  }

  // A whole-point handicap lets games draw. Player 1's wins are the win rate less half the draws.
  poe2::wasm::AnalysisRequest drawable = request;
  drawable.handicap_half_points = 10;
  double draw_rates = 0.0;
  for (const poe2::wasm::AnalysisLine& line : require_success(analyzer.analyze(drawable)).lines) {
    const double draw_rate = line.draw_rate.value_or(-1.0);
    REQUIRE(draw_rate >= 0.0);
    REQUIRE(line.win_rate.value_or(-1.0) - (draw_rate / 2.0) >= 0.0);
    REQUIRE(line.win_rate.value_or(2.0) + (draw_rate / 2.0) <= 1.0);
    draw_rates += draw_rate;
  }
  REQUIRE(draw_rates > 0.0);

  // Each line holds every move that turns or mirrors into it, and no move is in two lines.
  const poe2::wasm::AnalysisSuccess opening = require_success(analyzer.analyze(
      poe2::wasm::AnalysisRequest{.search_time_ms = 600000, .max_nodes = 30000, .multi_pv = 5}));
  REQUIRE(opening.lines.size() == 5);
  std::vector<std::string> seen;
  for (const poe2::wasm::AnalysisLine& line : opening.lines) {
    if (line.move == "d4") {
      REQUIRE(line.equivalent_moves.size() == 1);
    } else {
      REQUIRE((line.equivalent_moves.size() == 4 || line.equivalent_moves.size() == 8));
    }
    for (const std::string& move : line.equivalent_moves) {
      REQUIRE(std::ranges::find(seen, move) == seen.end());
      seen.push_back(move);
    }
  }

  const poe2::wasm::AnalysisError refused = require_error(
      analyzer.analyze(poe2::wasm::AnalysisRequest{.search_time_ms = 10, .max_nodes = 0}),
      poe2::wasm::AnalysisErrorCode::kInvalidMaxNodes);
  REQUIRE(refused.field == poe2::wasm::AnalysisErrorField::kMaxNodes);

  // Minimax's lines have neither.
  const poe2::wasm::AnalysisSuccess minimax = require_success(poe2::wasm::Analyzer{}.analyze(
      poe2::wasm::AnalysisRequest{.search_time_ms = 600000, .max_depth = 2}));
  REQUIRE_FALSE(minimax.lines.front().visits.has_value());
  REQUIRE_FALSE(minimax.lines.front().win_rate.has_value());
  REQUIRE_FALSE(minimax.lines.front().draw_rate.has_value());
  REQUIRE_FALSE(minimax.selective_depth.has_value());
  REQUIRE(poe2::wasm::Analyzer{}.search_kind() == poe2::wasm::SearchKind::kMinimax);

  // An analyzer without the 7x7 board reports the search it was created with.
  const poe2::wasm::Analyzer smallest{poe2::wasm::AnalyzerOptions{
      .full_board = false, .smallest_board = true, .search = poe2::wasm::SearchKind::kMcts}};
  REQUIRE(smallest.search_kind() == poe2::wasm::SearchKind::kMcts);
  REQUIRE(smallest.board_sizes() == std::vector<int>{poe2::wasm::kSmallestBoardSize});
  REQUIRE(smallest.hash_storage_bytes() == 0);
}

TEST_CASE("WASM adapter's MCTS searches by PUCT with the built-in MCTS net by default",
          "[wasm][adapter][mcts]") {
  poe2::wasm::Analyzer analyzer{
      poe2::wasm::AnalyzerOptions{.search = poe2::wasm::SearchKind::kMcts}};
  REQUIRE(analyzer.mcts_evaluator() == poe2::wasm::MctsEvaluator::kPolicyValue);
  REQUIRE(analyzer.mcts_net().sha256() == poe2::mcts::built_in_net()->sha256());
  REQUIRE(analyzer.hash_storage_bytes() <= poe2::wasm::kDefaultHashBytes);
  REQUIRE(analyzer.hash_storage_bytes() + poe2::mcts::PuctLayout::kBytesPerNode >
          poe2::wasm::kDefaultHashBytes);

  const poe2::wasm::AnalysisRequest request{
      .moves = {"d4", "a1", "c4"}, .search_time_ms = 600000, .max_nodes = 20000, .multi_pv = 3};
  const poe2::wasm::AnalysisSuccess result = require_success(analyzer.analyze(request));
  require_aliases(result);
  REQUIRE(result.nodes == 20000);
  REQUIRE(result.lines.size() == 3);
  // The net gives chances of winning, not margins.
  REQUIRE_FALSE(result.evaluation_half_points.has_value());

  const poe2::Position position = position_after({"d4", "a1", "c4"});
  const auto direct = [&position](std::shared_ptr<const poe2::mcts::MctsNet> net) {
    const auto play = poe2::mcts::puct_play_settings(*net);
    poe2::mcts::Search search{poe2::mcts::SearchOptions{
        .value = poe2::mcts::Value::kNet,
        .selection = poe2::mcts::Selection::kPuct,
        .mcts_net = std::move(net),
        .first_play_reduction = play.first_play_reduction,
        .policy_temperature = play.policy_temperature,
        .tree_bytes = poe2::wasm::kDefaultHashBytes,
    }};
    return search.search(position, poe2::engine::EngineLimits{.nodes = 20000});
  };
  const poe2::mcts::SearchResult expected = direct(poe2::mcts::built_in_net());
  REQUIRE(poe2::parse_move(result.best_move) == expected.best_move);
  // The average depth to two decimals, rounded down, as the native engine's info lines give it.
  REQUIRE(result.completed_depth == static_cast<double>(expected.average_depth_hundredths) / 100.0);
  REQUIRE(result.selective_depth == expected.selective_depth);
  const poe2::mcts::RootMove& best = expected.root_moves.front();
  REQUIRE(result.lines.front().visits == best.visits);
  // Player 2 is to move, and the win rate is Player 1's.
  REQUIRE(result.lines.front().win_rate == 1.0 - best.win_rate);
  for (const poe2::wasm::AnalysisLine& line : result.lines) {
    REQUIRE_FALSE(line.evaluation_half_points.has_value());
    REQUIRE(line.win_rate >= 0.0);
    REQUIRE(line.win_rate <= 1.0);
    REQUIRE(line.principal_variation.front() == line.move);
    REQUIRE_FALSE(line.exact);
  }
  analyzer.new_game();
  REQUIRE(require_success(analyzer.analyze(request)) == result);

  // Another MCTS net searches as natively with it.
  const std::shared_ptr<const poe2::mcts::MctsNet> other =
      poe2::mcts::load_any_net_file(std::filesystem::path{POE2_SOURCE_DIR} / "tests" / "fixtures" /
                                    "mcts-nets" / "mcts-v1" / "reference.poe2net")
          .mcts;
  REQUIRE(other != nullptr);
  poe2::wasm::Analyzer with_net{poe2::wasm::AnalyzerOptions{
      .search = poe2::wasm::SearchKind::kMcts,
      .mcts_net = other,
  }};
  REQUIRE(with_net.mcts_net().sha256() == other->sha256());
  const poe2::wasm::AnalysisSuccess other_result = require_success(with_net.analyze(request));
  const poe2::mcts::SearchResult other_expected = direct(other);
  REQUIRE(poe2::parse_move(other_result.best_move) == other_expected.best_move);
  REQUIRE(other_result.lines.front().visits == other_expected.root_moves.front().visits);

  // Random playouts read no net and keep margins.
  poe2::wasm::Analyzer playouts{random_playouts()};
  REQUIRE(playouts.mcts_net().sha256() == poe2::mcts::built_in_net()->sha256());
  REQUIRE(require_success(playouts.analyze(request)).evaluation_half_points.has_value());
}

TEST_CASE("WASM adapter reports MCTS's progress without changing its result",
          "[wasm][adapter][mcts]") {
  // How often the visit leader changes depends on the net. Use the reference nets.
  const auto leader = [](const poe2::wasm::AnalysisSuccess& report) {
    return std::ranges::max_element(report.lines, {},
                                    [](const poe2::wasm::AnalysisLine& line) {
                                      return std::pair{
                                          line.visits.value(),
                                          -poe2::square_index(poe2::parse_move(line.move)->square)};
                                    })
        ->move;
  };
  const auto reference_net = [](std::string_view design) {
    return poe2::mcts::load_any_net_file(std::filesystem::path{POE2_SOURCE_DIR} / "tests" /
                                         "fixtures" / "mcts-nets" / design / "reference.poe2net")
        .mcts;
  };
  const std::vector<poe2::wasm::AnalyzerOptions> searches{
      {.search = poe2::wasm::SearchKind::kMcts,
       .mcts_net = reference_net(poe2::mcts::kMctsV1Design)},
      {.search = poe2::wasm::SearchKind::kMcts,
       .mcts_net = reference_net(poe2::mcts::kMctsV2Design)},
      {.search = poe2::wasm::SearchKind::kMcts,
       .mcts_net = reference_net(poe2::mcts::kMctsV3Design)},
      {.search = poe2::wasm::SearchKind::kMcts,
       .mcts_net = reference_net(poe2::mcts::kMctsV4Design)},
      random_playouts(),
  };
  for (const poe2::wasm::AnalyzerOptions& options : searches) {
    REQUIRE((options.mcts_evaluator == poe2::wasm::MctsEvaluator::kRandomPlayouts ||
             options.mcts_net != nullptr));
    CAPTURE(options.mcts_net == nullptr ? "random playouts" : options.mcts_net->design());
    const poe2::wasm::MctsEvaluator evaluator = options.mcts_evaluator;
    poe2::wasm::Analyzer analyzer{options};
    const poe2::wasm::AnalysisRequest request{
        .moves = {"d4", "a1", "c4"}, .search_time_ms = 600000, .max_nodes = 5000, .multi_pv = 3};
    const poe2::wasm::AnalysisSuccess unreported = require_success(analyzer.analyze(request));

    std::vector<poe2::wasm::AnalysisSuccess> reports;
    analyzer.new_game();
    const poe2::wasm::AnalysisSuccess result = require_success(analyzer.analyze(
        request,
        [&reports](const poe2::wasm::AnalysisSuccess& report) { reports.push_back(report); }));
    REQUIRE(result == unreported);

    // A report whenever the visit leader changes, each what the search would have returned had it
    // stopped there, and last the result itself. This search ends long before a report by time.
    // PUCT's first simulation judges the position itself and visits no move.
    REQUIRE(reports.size() > 2);
    REQUIRE(reports.front().nodes ==
            (evaluator == poe2::wasm::MctsEvaluator::kPolicyValue ? 2 : 1));
    REQUIRE(reports.back() == result);
    for (std::size_t index = 0; index < reports.size(); ++index) {
      const poe2::wasm::AnalysisSuccess& report = reports[index];
      require_aliases(report);
      poe2::wasm::AnalysisRequest stopped = request;
      stopped.max_nodes = report.nodes;
      analyzer.new_game();
      REQUIRE(require_success(analyzer.analyze(stopped)) == report);
      if (index > 0) {
        REQUIRE(report.nodes > reports[index - 1].nodes);
        if (index + 1 < reports.size()) {
          REQUIRE(leader(report) != leader(reports[index - 1]));
        }
      }
    }
  }
}

TEST_CASE("WASM adapter continues MCTS's tree from one analysis to the next until a new game",
          "[wasm][adapter][mcts]") {
  for (const poe2::wasm::MctsEvaluator evaluator :
       {poe2::wasm::MctsEvaluator::kPolicyValue, poe2::wasm::MctsEvaluator::kRandomPlayouts}) {
    CAPTURE(poe2::wasm::mcts_evaluator_name(evaluator));
    const auto mcts = [evaluator] {
      return poe2::wasm::Analyzer{poe2::wasm::AnalyzerOptions{
          .search = poe2::wasm::SearchKind::kMcts, .mcts_evaluator = evaluator}};
    };
    poe2::wasm::AnalysisRequest request{
        .moves = {"d4", "a1", "c4"}, .search_time_ms = 600000, .max_nodes = 5000};
    poe2::wasm::Analyzer analyzer = mcts();
    const poe2::wasm::AnalysisSuccess first = require_success(analyzer.analyze(request));
    REQUIRE(first.principal_variation.size() > 1);

    request.moves.push_back(first.best_move);
    std::vector<poe2::wasm::AnalysisSuccess> reports;
    const poe2::wasm::AnalysisSuccess next = require_success(analyzer.analyze(
        request,
        [&reports](const poe2::wasm::AnalysisSuccess& report) { reports.push_back(report); }));
    REQUIRE(next.nodes == 5000);
    // The tree it continues already has a best move, which it reports after its first
    // simulation.
    REQUIRE(reports.front().nodes == first.lines.front().visits.value_or(0) + 1);
    REQUIRE(reports.back() == next);

    // The same analyses give the same results on a new engine, and a new game starts a new tree.
    poe2::wasm::Analyzer again = mcts();
    poe2::wasm::AnalysisRequest opening = request;
    opening.moves.pop_back();
    REQUIRE(require_success(again.analyze(opening)) == first);
    REQUIRE(require_success(again.analyze(request)) == next);
    poe2::wasm::Analyzer fresh = mcts();
    const poe2::wasm::AnalysisSuccess alone = require_success(fresh.analyze(request));
    REQUIRE(alone.nodes == 5000);
    // The continued search starts from what the first found: with random playouts the results
    // of its earlier simulations, and with the net also the visits of positions below the new
    // root that the first search reached through other moves.
    REQUIRE(alone.lines != next.lines);
    analyzer.new_game();
    REQUIRE(require_success(analyzer.analyze(request)) == alone);
  }
}

TEST_CASE("WASM adapter searches MCTS on the threads it was created with",
          "[wasm][adapter][mcts]") {
  poe2::wasm::Analyzer analyzer{poe2::wasm::AnalyzerOptions{
      .threads = 4,
      .search = poe2::wasm::SearchKind::kMcts,
  }};
  REQUIRE(analyzer.threads() == 4);
  const poe2::wasm::AnalysisRequest request{
      .moves = {"d4", "a1", "c4"}, .search_time_ms = 600000, .max_nodes = 20000, .multi_pv = 3};
  std::vector<poe2::wasm::AnalysisSuccess> reports;
  const poe2::wasm::AnalysisSuccess result = require_success(analyzer.analyze(
      request,
      [&reports](const poe2::wasm::AnalysisSuccess& report) { reports.push_back(report); }));
  require_aliases(result);
  REQUIRE(result.nodes == 20000);
  REQUIRE(result.lines.size() == 3);
  REQUIRE(result.completed_depth >= 1);
  REQUIRE(reports.back() == result);
  for (const poe2::wasm::AnalysisLine& line : result.lines) {
    REQUIRE(line.principal_variation.front() == line.move);
    REQUIRE(line.win_rate >= 0.0);
    REQUIRE(line.win_rate <= 1.0);
  }
}

namespace {

[[nodiscard]] poe2::wasm::AnalyzerOptions search_on(
    poe2::wasm::SearchKind search, int threads,
    poe2::wasm::MctsEvaluator evaluator = poe2::wasm::MctsEvaluator::kPolicyValue) {
  return poe2::wasm::AnalyzerOptions{
      .threads = threads, .search = search, .mcts_evaluator = evaluator};
}

// Minimax, and MCTS with each of its evaluators.
[[nodiscard]] std::vector<poe2::wasm::AnalyzerOptions> every_search(int threads) {
  return {search_on(poe2::wasm::SearchKind::kMinimax, threads),
          search_on(poe2::wasm::SearchKind::kMcts, threads),
          search_on(poe2::wasm::SearchKind::kMcts, threads,
                    poe2::wasm::MctsEvaluator::kRandomPlayouts)};
}

}  // namespace

TEST_CASE("WASM adapter searches as before while the stop word holds a request's stopId",
          "[wasm][adapter][stop]") {
  for (const poe2::wasm::AnalyzerOptions& options : every_search(1)) {
    const poe2::wasm::AnalysisRequest plain{
        .moves = {"d4", "a1", "c4"}, .max_nodes = 20000, .multi_pv = 2};
    poe2::wasm::AnalysisRequest signalled = plain;
    signalled.stop_id = -5;
    poe2::wasm::Analyzer analyzer{options};
    analyzer.stop_word().store(-5);
    REQUIRE(require_success(analyzer.analyze(signalled)) ==
            require_success(poe2::wasm::Analyzer{options}.analyze(plain)));
  }
}

TEST_CASE("WASM adapter stops a 7x7 analysis once the stop word leaves its stopId",
          "[wasm][adapter][stop]") {
  for (const int threads : {1, 4}) {
    for (const poe2::wasm::AnalyzerOptions& options : every_search(threads)) {
      const poe2::wasm::SearchKind search = options.search;
      poe2::wasm::Analyzer analyzer{options};
      analyzer.stop_word().store(5);
      const poe2::wasm::AnalysisRequest request{
          .moves = {"d4", "a1", "c4"}, .search_time_ms = 600000, .multi_pv = 2, .stop_id = 5};
      std::vector<poe2::wasm::AnalysisSuccess> reports;
      const auto start = std::chrono::steady_clock::now();
      const poe2::wasm::AnalysisSuccess stopped =
          require_success(analyzer.analyze(request, [&](const poe2::wasm::AnalysisSuccess& report) {
            reports.push_back(report);
            // MCTS reports after its first simulation, before a sharp policy necessarily visits a
            // second root move; stop once both requested lines have been visited.
            if (report.lines.size() == 2) {
              analyzer.stop_word().store(6);
            }
          }));
      REQUIRE(std::chrono::steady_clock::now() - start < std::chrono::seconds{10});
      REQUIRE(stopped.completed_depth >= 1);
      REQUIRE(stopped.lines.size() == 2);
      REQUIRE_FALSE(stopped.exact);
      require_aliases(stopped);
      REQUIRE_FALSE(reports.empty());
      if (search == poe2::wasm::SearchKind::kMinimax && threads == 1) {
        REQUIRE(stopped.completed_depth == reports.front().completed_depth);
      }

      // The engine keeps working: the next analysis runs while the word holds its stopId.
      poe2::wasm::AnalysisRequest next = request;
      next.search_time_ms.reset();
      next.max_nodes = 20000;
      next.stop_id = 6;
      const poe2::wasm::AnalysisSuccess finished = require_success(analyzer.analyze(next));
      REQUIRE(finished.nodes >= 20000);
      require_aliases(finished);
    }
  }
}

TEST_CASE("WASM adapter says when an analysis was stopped before it had a result",
          "[wasm][adapter][stop]") {
  const poe2::wasm::AnalysisRequest request{
      .moves = {"d4", "a1", "c4"}, .search_time_ms = 600000, .stop_id = 1};
  poe2::wasm::Analyzer minimax;
  minimax.stop_word().store(2);
  const poe2::wasm::AnalysisError depthless =
      require_error(minimax.analyze(request), poe2::wasm::AnalysisErrorCode::kSearchIncomplete);
  REQUIRE(depthless.message == "the analysis was stopped before depth 1 completed");

  poe2::wasm::Analyzer mcts{search_on(poe2::wasm::SearchKind::kMcts, 1)};
  mcts.stop_word().store(2);
  const poe2::wasm::AnalysisError unvisited =
      require_error(mcts.analyze(request), poe2::wasm::AnalysisErrorCode::kSearchIncomplete);
  REQUIRE(unvisited.message == "the search ended before it visited a move");
}

TEST_CASE("WASM adapter's solved boards ignore a request's stopId", "[wasm][adapter][stop]") {
  poe2::wasm::Analyzer analyzer{
      poe2::wasm::AnalyzerOptions{.full_board = false, .smallest_board = true}};
  analyzer.stop_word().store(2);
  const poe2::wasm::AnalysisRequest plain{
      .moves = {"b2"}, .search_time_ms = 1, .multi_pv = 8, .board_size = 3};
  poe2::wasm::AnalysisRequest signalled = plain;
  signalled.stop_id = 1;
  REQUIRE(require_success(analyzer.analyze(signalled)) == require_success(analyzer.analyze(plain)));
}
