#include "poe2/engine_stdio.hpp"

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

poe2::engine_stdio::EngineLimits require_limits(
    std::optional<poe2::engine_stdio::EngineLimits> limits) {
  if (!limits.has_value()) {
    FAIL("go limits should parse");
    return {};
  }

  return *limits;
}

class RecordingEngine final : public poe2::engine_stdio::Engine {
 public:
  void new_game() override { ++new_games; }

  [[nodiscard]] poe2::engine_stdio::EngineResult choose_move(
      const poe2::Position&, const poe2::engine_stdio::EngineLimits& limits,
      const poe2::engine_stdio::InfoSink& info) override {
    called = true;
    observed = limits;
    info("depth 2 nodes 40");
    return poe2::engine_stdio::EngineResult{
        .best_move = poe2::Move{.square = {0, 0}},
        .score = 7,
        .depth = 3,
        .nodes = 99,
        .principal_variation = {poe2::Move{.square = {0, 0}}, poe2::Move{.square = {1, 1}}},
    };
  }

  poe2::engine_stdio::EngineLimits observed;
  int new_games = 0;
  bool called = false;
};

}  // namespace

TEST_CASE("go command parser accepts engine limits", "[engine_stdio]") {
  std::ostringstream output;

  const poe2::engine_stdio::EngineLimits empty =
      require_limits(poe2::engine_stdio::parse_go_limits("go", output));
  REQUIRE_FALSE(empty.depth.has_value());
  REQUIRE_FALSE(empty.move_time.has_value());
  REQUIRE_FALSE(empty.nodes.has_value());
  REQUIRE(output.str().empty());

  const poe2::engine_stdio::EngineLimits limits = require_limits(
      poe2::engine_stdio::parse_go_limits("go depth 5 movetime 250 nodes 1000", output));
  REQUIRE(limits.depth == 5);
  REQUIRE(limits.move_time == std::chrono::milliseconds{250});
  REQUIRE(limits.nodes == 1000);
  REQUIRE(poe2::engine_stdio::format_go_command(limits) == "go depth 5 movetime 250 nodes 1000");
  REQUIRE(output.str().empty());
}

TEST_CASE("a move time the clock cannot count from its start is no deadline", "[engine][time]") {
  using Clock = std::chrono::steady_clock;
  using std::chrono::milliseconds;
  const Clock::time_point start{std::chrono::hours{48}};

  REQUIRE(poe2::engine::deadline_after(start, milliseconds{250}) == start + milliseconds{250});

  const auto room = std::chrono::duration_cast<milliseconds>(Clock::time_point::max() - start);
  const milliseconds longest = room - milliseconds{1};
  REQUIRE(poe2::engine::deadline_after(start, longest) == start + longest);
  REQUIRE_FALSE(poe2::engine::deadline_after(start, room).has_value());
  REQUIRE_FALSE(poe2::engine::deadline_after(start, milliseconds::max()).has_value());
  REQUIRE_FALSE(poe2::engine::deadline_after(Clock::time_point::max() - std::chrono::seconds{1},
                                             std::chrono::seconds{2})
                    .has_value());
}

TEST_CASE("go command parser rejects malformed limits", "[engine_stdio]") {
  std::ostringstream output;

  REQUIRE_FALSE(poe2::engine_stdio::parse_go_limits("go depth nope", output).has_value());
  REQUIRE(output.str() == "info error malformed_go_value depth nope\n");

  output.str({});
  output.clear();
  REQUIRE_FALSE(poe2::engine_stdio::parse_go_limits("go movetime", output).has_value());
  REQUIRE(output.str() == "info error missing_go_value movetime\n");

  output.str({});
  output.clear();
  REQUIRE_FALSE(poe2::engine_stdio::parse_go_limits("go visits 10", output).has_value());
  REQUIRE(output.str() == "info error unknown_go_option visits\n");

  output.str({});
  output.clear();
  REQUIRE_FALSE(poe2::engine_stdio::parse_go_limits("go visits", output).has_value());
  REQUIRE(output.str() == "info error unknown_go_option visits\n");
}

TEST_CASE("engine stdio adapter passes limits and formats engine result info", "[engine_stdio]") {
  std::istringstream input{"newgame\ngo depth 3 movetime 25 nodes 99\nquit\n"};
  std::ostringstream output;
  RecordingEngine engine;

  REQUIRE(poe2::engine_stdio::run_engine_stdio("test", engine, input, output) == 0);

  REQUIRE(engine.new_games == 1);
  REQUIRE(engine.called);
  REQUIRE(engine.observed.depth == 3);
  REQUIRE(engine.observed.move_time == std::chrono::milliseconds{25});
  REQUIRE(engine.observed.nodes == 99);
  REQUIRE(output.str() ==
          "info depth 2 nodes 40\n"
          "info depth 3 score 7 nodes 99 pv a1 b2\n"
          "bestmove a1\n");
}

TEST_CASE("engine stdio formats a selective depth and wins, draws, and losses", "[engine_stdio]") {
  const poe2::engine_stdio::EngineResult result{
      .best_move = poe2::Move{.square = {0, 0}},
      .score = 7,
      .depth = 3,
      .selective_depth = 9,
      .win_draw_loss = std::array<int, 3>{600, 100, 300},
      .nodes = 99,
      .principal_variation = {poe2::Move{.square = {0, 0}}, poe2::Move{.square = {1, 1}}},
  };
  REQUIRE(poe2::engine_stdio::format_info_result(result) ==
          "info depth 3 seldepth 9 score 7 wdl 600 100 300 nodes 99 pv a1 b2");
  REQUIRE(poe2::engine_stdio::format_result_fields(result) ==
          "depth 3 seldepth 9 score 7 wdl 600 100 300 nodes 99 pv a1 b2");
  REQUIRE_FALSE(
      poe2::engine_stdio::format_result_fields(poe2::engine_stdio::EngineResult{}).has_value());
}

TEST_CASE("engine stdio gives an average depth with two decimals", "[engine_stdio]") {
  poe2::engine_stdio::EngineResult result{.depth = 3, .depth_hundredths = 342, .nodes = 99};
  REQUIRE(poe2::engine_stdio::format_info_result(result) == "info depth 3.42 nodes 99");
  result.depth_hundredths = 300;
  REQUIRE(poe2::engine_stdio::format_info_result(result) == "info depth 3.00 nodes 99");
  result.depth = 0;
  result.depth_hundredths = 7;
  REQUIRE(poe2::engine_stdio::format_info_result(result) == "info depth 0.07 nodes 99");
  result.depth_hundredths = 50;
  REQUIRE(poe2::engine_stdio::format_info_result(result) == "info depth 0.50 nodes 99");
}

namespace {

class HandicapEngine final : public poe2::engine_stdio::Engine {
 public:
  [[nodiscard]] bool set_handicap(int half_points) override {
    if (half_points > 100) {
      return false;
    }
    handicaps.push_back(half_points);
    return true;
  }

  [[nodiscard]] poe2::engine_stdio::EngineResult choose_move(
      const poe2::Position& position, const poe2::engine_stdio::EngineLimits&,
      const poe2::engine_stdio::InfoSink&) override {
    plies.push_back(position.ply());
    return poe2::engine_stdio::EngineResult{.best_move = poe2::Move{.square = {0, 0}}};
  }

  std::vector<int> handicaps;
  std::vector<int> plies;
};

}  // namespace

TEST_CASE("a position command always names its handicap, and one without is to the standard",
          "[engine_stdio]") {
  const std::array<std::string, 2> moves{"d4", "c3"};
  REQUIRE(poe2::engine_stdio::format_position_command(moves) ==
          "position startpos handicap 14 moves d4 c3");
  REQUIRE(poe2::engine_stdio::format_position_command(moves, poe2::kStandardHandicapHalfPoints) ==
          "position startpos handicap 14 moves d4 c3");
  REQUIRE(poe2::engine_stdio::format_position_command(moves, 11) ==
          "position startpos handicap 11 moves d4 c3");
  REQUIRE(poe2::engine_stdio::format_position_command(moves, 41) ==
          "position startpos handicap 41 moves d4 c3");
  REQUIRE(poe2::engine_stdio::format_position_command({}, 0) == "position startpos handicap 0");

  std::ostringstream output;
  const auto parsed = [&output](std::string_view command) {
    std::optional<poe2::engine_stdio::PositionCommand> result =
        poe2::engine_stdio::parse_position_command(command, output);
    if (!result.has_value()) {
      FAIL("position command should parse: " << command);
      return poe2::engine_stdio::PositionCommand{};
    }
    return *result;
  };

  const poe2::engine_stdio::PositionCommand handicapped =
      parsed("position startpos handicap 41 moves d4 c3");
  REQUIRE(handicapped.handicap_half_points == 41);
  REQUIRE(handicapped.position.ply() == 2);

  const poe2::engine_stdio::PositionCommand empty = parsed("position startpos handicap 0");
  REQUIRE(empty.handicap_half_points == 0);
  REQUIRE(empty.position.ply() == 0);

  const poe2::engine_stdio::PositionCommand standard = parsed("position startpos moves d4");
  REQUIRE(standard.handicap_half_points == poe2::kStandardHandicapHalfPoints);
  REQUIRE(standard.position.ply() == 1);
  REQUIRE(output.str().empty());
}

TEST_CASE("a position command with a malformed handicap is refused", "[engine_stdio]") {
  const auto refusal = [](std::string_view command) {
    std::ostringstream output;
    REQUIRE_FALSE(poe2::engine_stdio::parse_position_command(command, output).has_value());
    return output.str();
  };

  REQUIRE(refusal("position startpos handicap -1 moves d4") ==
          "info error malformed_handicap -1\n");
  REQUIRE(refusal("position startpos handicap 1001") == "info error malformed_handicap 1001\n");
  REQUIRE(refusal("position startpos handicap 4x") == "info error malformed_handicap 4x\n");
  REQUIRE(refusal("position startpos handicap") == "info error missing_handicap\n");
  REQUIRE(refusal("position startpos handicap 41 d4") == "info error expected_moves\n");
  REQUIRE(poe2::engine_stdio::parse_handicap_half_points("1000") == 1000);
  REQUIRE_FALSE(poe2::engine_stdio::parse_handicap_half_points("").has_value());
}

TEST_CASE("engine stdio tells the engine each position's handicap and keeps a refused one out",
          "[engine_stdio]") {
  std::istringstream input{
      "position startpos handicap 41 moves d4\ngo\n"
      "position startpos moves d4 c3\ngo\n"
      "position startpos handicap 500\ngo\nquit\n"};
  std::ostringstream output;
  HandicapEngine engine;

  REQUIRE(poe2::engine_stdio::run_engine_stdio("test", engine, input, output) == 0);

  REQUIRE(engine.handicaps == std::vector<int>{41, poe2::kStandardHandicapHalfPoints});
  REQUIRE(engine.plies == std::vector<int>{1, 2, 2});
  REQUIRE(output.str() ==
          "bestmove a1\nbestmove a1\ninfo error unsupported_handicap 500\nbestmove a1\n");
}

TEST_CASE("an engine that knows no handicap refuses every other one", "[engine_stdio]") {
  std::istringstream input{"position startpos handicap 41\nquit\n"};
  std::ostringstream output;
  RecordingEngine engine;

  REQUIRE(poe2::engine_stdio::run_engine_stdio("test", engine, input, output) == 0);
  REQUIRE(output.str() == "info error unsupported_handicap 41\n");
}
