#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "poe2/board.hpp"
#include "poe2/solved/analysis.hpp"
#include "poe2/solved/rules.hpp"
#include "poe2/solved/solver.hpp"
#include "poe2/solved/table.hpp"
#include "poe2/wasm/adapter.hpp"
#include "solved_test_support.hpp"

namespace {

using poe2::solved::Position;
using poe2::solved::Rules;
using poe2::solved::Solver;
using poe2::solved::Stones;
using poe2::solved::Table;
using poe2::solved::testing::random_empty_square;
using poe2::solved::testing::searched_4x4_table;
using poe2::wasm::AnalysisError;
using poe2::wasm::AnalysisErrorCode;
using poe2::wasm::AnalysisErrorField;
using poe2::wasm::AnalysisLine;
using poe2::wasm::AnalysisRequest;
using poe2::wasm::AnalysisResponse;
using poe2::wasm::AnalysisSuccess;

constexpr std::size_t kSearchBytes = std::size_t{1} << 24;

[[nodiscard]] std::optional<poe2::Score> shifted_by(std::optional<poe2::Score> evaluation,
                                                    int shift) {
  return evaluation.transform([shift](poe2::Score value) { return value + shift; });
}

template <int N>
[[nodiscard]] std::string square_name(int square) {
  return {static_cast<char>('a' + square % N), static_cast<char>('1' + square / N)};
}

template <int N>
[[nodiscard]] int square_of(const std::string& name) {
  return (name[1] - '1') * N + (name[0] - 'a');
}

template <int N>
[[nodiscard]] std::vector<std::string> random_history(int plies, std::mt19937_64& random) {
  std::vector<std::string> moves;
  Stones occupied = 0;
  for (int ply = 0; ply < plies; ++ply) {
    const int square = random_empty_square(Rules<N>::kBoardMask & ~occupied, random);
    occupied |= Stones{1} << square;
    moves.push_back(square_name<N>(square));
  }
  return moves;
}

template <int N>
[[nodiscard]] Position position_after(const std::vector<std::string>& moves) {
  Position position;
  for (const std::string& move : moves) {
    position = Rules<N>::instance().play(position, square_of<N>(move));
  }
  return position;
}

[[nodiscard]] AnalysisSuccess require_success(const AnalysisResponse& response) {
  const auto* success = std::get_if<AnalysisSuccess>(&response);
  REQUIRE(success != nullptr);
  return success != nullptr ? *success : AnalysisSuccess{};
}

AnalysisError require_error(const AnalysisResponse& response, AnalysisErrorCode code,
                            AnalysisErrorField field) {
  const auto* error = std::get_if<AnalysisError>(&response);
  REQUIRE(error != nullptr);
  if (error == nullptr) {
    return {};
  }
  REQUIRE(error->code == code);
  REQUIRE(error->field == field);
  return *error;
}

// Player 1's final points minus Player 2's, doubled, after perfect play from the position.
template <int N>
[[nodiscard]] int player_one_half_points(Solver<N>& solver, const Position& position) {
  const int margin = solver.margin(position);
  return 2 * (position.side_to_move() == 0 ? margin : -margin);
}

template <int N>
[[nodiscard]] int handicap_of(const AnalysisRequest& request) {
  return request.handicap_half_points.value_or(poe2::wasm::default_handicap_half_points(N));
}

// Everything a response for a solved board promises, against a separate search of each move.
template <int N>
void require_exact_response(const AnalysisSuccess& success, const AnalysisRequest& request,
                            Solver<N>& solver) {
  const Rules<N>& rules = Rules<N>::instance();
  const Position position = position_after<N>(request.moves);
  const bool player_one_to_move = position.side_to_move() == 0;
  const int handicap = handicap_of<N>(request);

  REQUIRE(success.exact);
  REQUIRE(success.completed_depth == Rules<N>::kCellCount - position.ply());
  REQUIRE(success.best_move == success.lines.front().move);
  REQUIRE(success.evaluation_half_points == success.lines.front().evaluation_half_points);
  REQUIRE(success.principal_variation == success.lines.front().principal_variation);

  for (std::size_t index = 0; index < success.lines.size(); ++index) {
    const AnalysisLine& line = success.lines[index];
    REQUIRE(line.exact);
    REQUIRE(line.rank == static_cast<int>(index) + 1);
    REQUIRE(line.principal_variation.front() == line.move);
    REQUIRE(std::ranges::is_sorted(line.equivalent_moves, {}, square_of<N>));
    REQUIRE(std::ranges::find(line.equivalent_moves, line.move) != line.equivalent_moves.end());
    for (const std::string& move : line.equivalent_moves) {
      const Position after = rules.play(position, square_of<N>(move));
      REQUIRE(line.evaluation_half_points == player_one_half_points(solver, after) - handicap);
    }
    if (index > 0) {
      const std::optional<poe2::Score> before = success.lines[index - 1].evaluation_half_points;
      REQUIRE(before.has_value());
      REQUIRE((player_one_to_move ? before >= line.evaluation_half_points
                                  : before <= line.evaluation_half_points));
    }
  }

  // The first line is played out to the end of the game and earns what it says.
  Position end = position;
  for (const std::string& move : success.principal_variation) {
    REQUIRE((end.occupied() & (Stones{1} << square_of<N>(move))) == 0);
    end = rules.play(end, square_of<N>(move));
  }
  REQUIRE(end.ply() == Rules<N>::kCellCount);
  REQUIRE(2 * (end.scores[0] - end.scores[1]) - handicap == success.evaluation_half_points);
}

[[nodiscard]] std::size_t move_count(const AnalysisSuccess& success) {
  std::size_t count = 0;
  for (const AnalysisLine& line : success.lines) {
    count += line.equivalent_moves.size();
  }
  return count;
}

[[nodiscard]] poe2::solved::Analyzer<4> analyzer_4x4() {
  return poe2::solved::Analyzer<4>{std::make_shared<const Table<4>>(searched_4x4_table()),
                                   kSearchBytes};
}

// A 5x5 table that holds only the empty board, which is enough for positions late in the game:
// they are searched without it.
[[nodiscard]] std::shared_ptr<const Table<5>> empty_board_table() {
  Table<5> table(0);
  table.values(0)[0] = 8;
  return std::make_shared<const Table<5>>(std::move(table));
}

}  // namespace

TEST_CASE("a solved board's lines are exact and cover every move", "[wasm][solved]") {
  poe2::solved::Analyzer<4> analyzer = analyzer_4x4();
  Solver<4> solver(std::size_t{1} << 26);
  std::mt19937_64 random(11);  // NOLINT(bugprone-random-generator-seed)

  for (int plies = 0; plies < 16; ++plies) {
    for (int sample = 0; sample < 4; ++sample) {
      const AnalysisRequest request{
          .moves = random_history<4>(plies, random),
          .search_time_ms = 1,
          .multi_pv = 16,
          .handicap_half_points = 3 * sample,
      };
      const AnalysisSuccess success =
          require_success(poe2::wasm::analyze_solved(analyzer, request));
      require_exact_response<4>(success, request, solver);
      REQUIRE(move_count(success) == static_cast<std::size_t>(16 - plies));
    }
  }
}

TEST_CASE("a solved board reports once and then only extends its best line", "[wasm][solved]") {
  poe2::solved::Analyzer<4> analyzer = analyzer_4x4();
  std::mt19937_64 random(12);  // NOLINT(bugprone-random-generator-seed)

  for (int plies = 0; plies <= 8; ++plies) {
    std::vector<AnalysisSuccess> updates;
    const AnalysisSuccess success = require_success(poe2::wasm::analyze_solved(
        analyzer,
        AnalysisRequest{
            .moves = random_history<4>(plies, random), .search_time_ms = 1, .multi_pv = 16},
        [&updates](const AnalysisSuccess& update) { updates.push_back(update); }));

    REQUIRE(updates.size() == 1);
    AnalysisSuccess update = updates.front();
    // The table holds six stones, so it answers for positions with up to five.
    REQUIRE((update.nodes == 0) == (plies <= 5));
    REQUIRE(update.principal_variation == update.lines.front().principal_variation);
    REQUIRE(update.principal_variation.size() <= success.principal_variation.size());
    REQUIRE(std::equal(update.principal_variation.begin(), update.principal_variation.end(),
                       success.principal_variation.begin()));
    REQUIRE(success.principal_variation.size() == static_cast<std::size_t>(16 - plies));
    update.principal_variation = success.principal_variation;
    update.lines.front().principal_variation = success.principal_variation;
    REQUIRE(update == success);
  }
}

TEST_CASE("a handicap shifts every evaluation of a solved board and changes no move",
          "[wasm][solved]") {
  poe2::solved::Analyzer<4> analyzer = analyzer_4x4();
  std::mt19937_64 random(13);  // NOLINT(bugprone-random-generator-seed)

  for (int plies = 0; plies < 16; plies += 3) {
    AnalysisRequest request{
        .moves = random_history<4>(plies, random), .search_time_ms = 1, .multi_pv = 16};
    const AnalysisSuccess standard = require_success(poe2::wasm::analyze_solved(analyzer, request));
    for (const int handicap : {0, 4, poe2::wasm::kLargestHandicapHalfPoints}) {
      request.handicap_half_points = handicap;
      AnalysisSuccess shifted = require_success(poe2::wasm::analyze_solved(analyzer, request));
      const int shift = handicap - poe2::wasm::default_handicap_half_points(4);
      shifted.evaluation_half_points = shifted_by(shifted.evaluation_half_points, shift);
      for (AnalysisLine& line : shifted.lines) {
        line.evaluation_half_points = shifted_by(line.evaluation_half_points, shift);
      }
      // The second analysis of a position finds it in the search's memory.
      shifted.nodes = standard.nodes;
      REQUIRE(shifted == standard);
    }
  }
}

TEST_CASE("a solved board returns the lines asked for, or as many as there are", "[wasm][solved]") {
  poe2::solved::Analyzer<4> analyzer = analyzer_4x4();
  const std::vector<std::string> moves{"b2", "a1", "c4"};
  const AnalysisSuccess every = require_success(poe2::wasm::analyze_solved(
      analyzer, AnalysisRequest{.moves = moves, .search_time_ms = 1, .multi_pv = 16}));
  REQUIRE(move_count(every) == 13);

  const AnalysisSuccess one = require_success(
      poe2::wasm::analyze_solved(analyzer, AnalysisRequest{.moves = moves, .search_time_ms = 1}));
  REQUIRE(one.lines.size() == 1);
  REQUIRE(one.lines.front() == every.lines.front());

  const AnalysisSuccess three = require_success(poe2::wasm::analyze_solved(
      analyzer, AnalysisRequest{.moves = moves, .search_time_ms = 1, .multi_pv = 3}));
  REQUIRE(three.lines.size() == 3);
  REQUIRE(std::equal(three.lines.begin(), three.lines.end(), every.lines.begin()));
}

TEST_CASE("a solved board accepts the search limits and ignores them", "[wasm][solved]") {
  poe2::solved::Analyzer<4> analyzer = analyzer_4x4();
  const std::vector<std::string> moves{"B2", "a1"};
  const AnalysisSuccess plain = require_success(poe2::wasm::analyze_solved(
      analyzer, AnalysisRequest{.moves = moves, .search_time_ms = 1, .multi_pv = 16}));
  const AnalysisSuccess limited =
      require_success(poe2::wasm::analyze_solved(analyzer, AnalysisRequest{.moves = moves,
                                                                           .search_time_ms = 60000,
                                                                           .max_depth = 1,
                                                                           .max_nodes = 1,
                                                                           .multi_pv = 16,
                                                                           .stop_id = 3}));
  REQUIRE(limited == plain);
  REQUIRE(plain.completed_depth == 14);

  require_error(poe2::wasm::analyze_solved(analyzer, AnalysisRequest{.search_time_ms = 0}),
                AnalysisErrorCode::kInvalidSearchTime, AnalysisErrorField::kSearchTimeMs);
  require_error(
      poe2::wasm::analyze_solved(analyzer, AnalysisRequest{.search_time_ms = 1, .max_depth = 50}),
      AnalysisErrorCode::kInvalidMaxDepth, AnalysisErrorField::kMaxDepth);
  require_error(
      poe2::wasm::analyze_solved(analyzer, AnalysisRequest{.search_time_ms = 1, .max_nodes = 0}),
      AnalysisErrorCode::kInvalidMaxNodes, AnalysisErrorField::kMaxNodes);
}

TEST_CASE("a solved board names what is wrong with a request", "[wasm][solved]") {
  poe2::solved::Analyzer<4> analyzer = analyzer_4x4();
  const auto analyze = [&analyzer](AnalysisRequest request) {
    request.search_time_ms = 1;
    return poe2::wasm::analyze_solved(analyzer, request);
  };

  const AnalysisError outside =
      require_error(analyze(AnalysisRequest{.moves = {"a1", "e4"}}),
                    AnalysisErrorCode::kMalformedHistoryMove, AnalysisErrorField::kMoves);
  REQUIRE(outside.message == "history move is not valid a1-d4 notation");
  REQUIRE(outside.move_index == 1);
  REQUIRE(outside.move == "e4");

  const AnalysisError occupied =
      require_error(analyze(AnalysisRequest{.moves = {"a1", "b3", "a1"}}),
                    AnalysisErrorCode::kIllegalHistoryMove, AnalysisErrorField::kMoves);
  REQUIRE(occupied.move_index == 2);
  REQUIRE(occupied.reason == poe2::MoveError::kOccupied);

  std::vector<std::string> full_board;
  full_board.reserve(17);
  for (int square = 0; square < 16; ++square) {
    full_board.push_back(square_name<4>(square));
  }
  require_error(analyze(AnalysisRequest{.moves = full_board}), AnalysisErrorCode::kTerminalPosition,
                AnalysisErrorField::kMoves);
  full_board.emplace_back("a1");
  REQUIRE(require_error(analyze(AnalysisRequest{.moves = full_board}),
                        AnalysisErrorCode::kInvalidHistory, AnalysisErrorField::kMoves)
              .message == "moves cannot contain more than 16 entries");

  for (const int multi_pv : {0, 17}) {
    REQUIRE(require_error(analyze(AnalysisRequest{.multi_pv = multi_pv}),
                          AnalysisErrorCode::kInvalidMultiPv, AnalysisErrorField::kMultiPv)
                .message == "multiPv must be an integer from 1 through 16");
  }
  for (const int handicap : {-1, poe2::wasm::kLargestHandicapHalfPoints + 1}) {
    REQUIRE(require_error(analyze(AnalysisRequest{.handicap_half_points = handicap}),
                          AnalysisErrorCode::kInvalidHandicap,
                          AnalysisErrorField::kHandicapHalfPoints)
                .message == "handicapHalfPoints must be an integer from 0 through 1000");
  }
}

TEST_CASE("an analyzer answers only for the boards it was created with", "[wasm][solved]") {
  poe2::wasm::Analyzer full_board;
  REQUIRE(full_board.board_sizes() == std::vector<int>{7});
  for (const int board_size : {3, 5}) {
    REQUIRE(require_error(
                full_board.analyze(AnalysisRequest{.search_time_ms = 1, .board_size = board_size}),
                AnalysisErrorCode::kUnsupportedBoardSize, AnalysisErrorField::kBoardSize)
                .message == "this engine was created without the " + std::to_string(board_size) +
                                "x" + std::to_string(board_size) + " board");
  }
  for (const int board_size : {0, 1, 4, 6, 8}) {
    REQUIRE(require_error(
                full_board.analyze(AnalysisRequest{.search_time_ms = 1, .board_size = board_size}),
                AnalysisErrorCode::kUnsupportedBoardSize, AnalysisErrorField::kBoardSize)
                .message == "boardSize must be 3, 5, or 7");
  }

  poe2::wasm::Analyzer solved_board{
      poe2::wasm::AnalyzerOptions{.full_board = false,
                                  .solved_table = empty_board_table(),
                                  .solved_search_bytes = kSearchBytes}};
  REQUIRE(solved_board.board_sizes() == std::vector<int>{5});
  REQUIRE(solved_board.hash_storage_bytes() == 0);
  REQUIRE(&solved_board.net() == poe2::minimax::default_net().get());
  REQUIRE(require_error(solved_board.analyze(AnalysisRequest{.search_time_ms = 1}),
                        AnalysisErrorCode::kUnsupportedBoardSize, AnalysisErrorField::kBoardSize)
              .message == "this engine was created without the 7x7 board");

  poe2::wasm::Analyzer both{poe2::wasm::AnalyzerOptions{.solved_table = empty_board_table(),
                                                        .solved_search_bytes = kSearchBytes}};
  REQUIRE(both.board_sizes() == std::vector<int>{5, 7});
  REQUIRE(both.hash_storage_bytes() == poe2::wasm::kDefaultHashBytes);

  poe2::wasm::Analyzer smallest{
      poe2::wasm::AnalyzerOptions{.full_board = false, .smallest_board = true}};
  REQUIRE(smallest.board_sizes() == std::vector<int>{3});
  REQUIRE(smallest.hash_storage_bytes() == 0);
  REQUIRE(smallest.threads() == 1);
  for (const int board_size : {5, 7}) {
    REQUIRE(require_error(
                smallest.analyze(AnalysisRequest{.search_time_ms = 1, .board_size = board_size}),
                AnalysisErrorCode::kUnsupportedBoardSize, AnalysisErrorField::kBoardSize)
                .message == "this engine was created without the " + std::to_string(board_size) +
                                "x" + std::to_string(board_size) + " board");
  }

  poe2::wasm::Analyzer every{poe2::wasm::AnalyzerOptions{.smallest_board = true,
                                                         .solved_table = empty_board_table(),
                                                         .solved_search_bytes = kSearchBytes}};
  REQUIRE(every.board_sizes() == std::vector<int>{3, 5, 7});
  for (const int board_size : {3, 5, 7}) {
    REQUIRE_FALSE(every.board_size_error(board_size).has_value());
  }
  REQUIRE(every.board_size_error(4).has_value());
}

TEST_CASE("every 3x3 position is analyzed exactly from the built-in table", "[wasm][solved]") {
  poe2::wasm::Analyzer analyzer{
      poe2::wasm::AnalyzerOptions{.full_board = false, .smallest_board = true}};
  Solver<3> solver(kSearchBytes);
  std::size_t positions = 0;

  for (Stones occupied = 0; occupied < Rules<3>::kBoardMask; ++occupied) {
    const int plies = std::popcount(occupied);
    const std::vector<int> squares = [occupied] {
      std::vector<int> found;
      for (Stones rest = occupied; rest != 0; rest &= rest - 1) {
        found.push_back(std::countr_zero(rest));
      }
      return found;
    }();
    // Every way of giving Player 1 its share of the stones, each played in one order.
    for (Stones player_one = 0; player_one <= occupied; ++player_one) {
      if ((player_one & ~occupied) != 0 || std::popcount(player_one) != (plies + 1) / 2) {
        continue;
      }
      std::vector<std::string> moves(squares.size());
      std::array<std::size_t, 2> next{0, 1};
      for (const int square : squares) {
        const std::size_t side = ((player_one >> square) & 1) != 0 ? 0 : 1;
        moves[next[side]] = square_name<3>(square);
        next[side] += 2;
      }

      const AnalysisRequest request{
          .moves = moves,
          .search_time_ms = 1,
          .multi_pv = 9,
          .board_size = 3,
          .handicap_half_points = static_cast<int>(positions % 3) * 7,
      };
      std::vector<AnalysisSuccess> updates;
      const AnalysisSuccess success = require_success(analyzer.analyze(
          request, [&updates](const AnalysisSuccess& update) { updates.push_back(update); }));
      require_exact_response<3>(success, request, solver);
      REQUIRE(move_count(success) == static_cast<std::size_t>(9 - plies));
      // The table reaches the end of the game, so nothing is searched and the one report is
      // already the whole result.
      REQUIRE(success.nodes == 0);
      REQUIRE(updates == std::vector<AnalysisSuccess>{success});
      ++positions;
    }
  }
  REQUIRE(positions == 5920);

  const AnalysisSuccess empty = require_success(
      analyzer.analyze(AnalysisRequest{.search_time_ms = 1, .multi_pv = 9, .board_size = 3}));
  std::vector<std::pair<std::string, std::vector<std::string>>> groups;
  for (const AnalysisLine& line : empty.lines) {
    REQUIRE(line.evaluation_half_points == (line.move == "b2" ? 0 : line.move == "b1" ? -10 : -16));
    groups.emplace_back(line.move, line.equivalent_moves);
  }
  REQUIRE(groups == std::vector<std::pair<std::string, std::vector<std::string>>>{
                        {"b2", {"b2"}},
                        {"b1", {"b1", "a2", "c2", "b3"}},
                        {"a1", {"a1", "c1", "a3", "c3"}},
                    });

  const AnalysisError outside = require_error(
      analyzer.analyze(AnalysisRequest{.moves = {"d1"}, .search_time_ms = 1, .board_size = 3}),
      AnalysisErrorCode::kMalformedHistoryMove, AnalysisErrorField::kMoves);
  REQUIRE(outside.message == "history move is not valid a1-c3 notation");
  REQUIRE(require_error(analyzer.analyze(
                            AnalysisRequest{.search_time_ms = 1, .multi_pv = 10, .board_size = 3}),
                        AnalysisErrorCode::kInvalidMultiPv, AnalysisErrorField::kMultiPv)
              .message == "multiPv must be an integer from 1 through 9");
}

TEST_CASE("a solved board's default handicap makes perfect play a draw", "[wasm][solved]") {
  poe2::wasm::Analyzer analyzer{poe2::wasm::AnalyzerOptions{.full_board = false,
                                                            .smallest_board = true,
                                                            .solved_table = empty_board_table(),
                                                            .solved_search_bytes = kSearchBytes}};
  REQUIRE(require_success(analyzer.analyze(AnalysisRequest{.search_time_ms = 1, .board_size = 3}))
              .evaluation_half_points == 0);

  // A 5x5 table of the empty board alone leaves the first moves to a search far too slow for a
  // test, so the 5x5 default is shown on a late position; the package's smoke test, with the
  // repository's table, shows the empty board.
  std::mt19937_64 random(15);  // NOLINT(bugprone-random-generator-seed)
  AnalysisRequest late{
      .moves = random_history<5>(18, random), .search_time_ms = 1, .multi_pv = 25, .board_size = 5};
  const AnalysisSuccess standard = require_success(analyzer.analyze(late));
  late.handicap_half_points = 16;
  analyzer.new_game();
  REQUIRE(require_success(analyzer.analyze(late)) == standard);

  poe2::solved::Analyzer<4> analyzer_4 = analyzer_4x4();
  REQUIRE(
      require_success(poe2::wasm::analyze_solved(analyzer_4, AnalysisRequest{.search_time_ms = 1}))
          .evaluation_half_points == 0);

  Solver<3> solver_3(kSearchBytes);
  REQUIRE(poe2::wasm::default_handicap_half_points(3) == 2 * solver_3.margin(Position{}));
  REQUIRE(poe2::wasm::default_handicap_half_points(4) ==
          2 * searched_4x4_table().remaining_margin(Position{}));
  REQUIRE(poe2::wasm::default_handicap_half_points(7) == poe2::kPlayerTwoHandicapHalfPoints);
}

TEST_CASE("the 5x5 board is analyzed exactly in its own notation", "[wasm][solved]") {
  poe2::wasm::Analyzer analyzer{poe2::wasm::AnalyzerOptions{.full_board = false,
                                                            .solved_table = empty_board_table(),
                                                            .solved_search_bytes = kSearchBytes}};
  Solver<5> solver(kSearchBytes);
  std::mt19937_64 random(14);  // NOLINT(bugprone-random-generator-seed)

  for (int plies = 16; plies < 25; ++plies) {
    for (int sample = 0; sample < 3; ++sample) {
      const AnalysisRequest request{
          .moves = random_history<5>(plies, random),
          .search_time_ms = 1,
          .multi_pv = 25,
          .board_size = 5,
          .handicap_half_points = 5 * sample,
      };
      const AnalysisSuccess success = require_success(analyzer.analyze(request));
      require_exact_response<5>(success, request, solver);
      REQUIRE(move_count(success) == static_cast<std::size_t>(25 - plies));
    }
  }

  const AnalysisError outside = require_error(
      analyzer.analyze(AnalysisRequest{.moves = {"f1"}, .search_time_ms = 1, .board_size = 5}),
      AnalysisErrorCode::kMalformedHistoryMove, AnalysisErrorField::kMoves);
  REQUIRE(outside.message == "history move is not valid a1-e5 notation");
  REQUIRE(require_error(analyzer.analyze(
                            AnalysisRequest{.search_time_ms = 1, .multi_pv = 26, .board_size = 5}),
                        AnalysisErrorCode::kInvalidMultiPv, AnalysisErrorField::kMultiPv)
              .message == "multiPv must be an integer from 1 through 25");
}

TEST_CASE("a handicap shifts every 7x7 evaluation and changes nothing else", "[wasm][adapter]") {
  AnalysisRequest request{
      .moves = {"d4", "c3", "e5"}, .search_time_ms = 60000, .max_depth = 3, .multi_pv = 4};
  poe2::wasm::Analyzer standard_analyzer;
  const AnalysisSuccess standard = require_success(standard_analyzer.analyze(request));
  REQUIRE_FALSE(standard.exact);

  for (const int handicap : {0, 12, poe2::wasm::kLargestHandicapHalfPoints}) {
    request.handicap_half_points = handicap;
    poe2::wasm::Analyzer analyzer;
    AnalysisSuccess shifted = require_success(analyzer.analyze(request));
    const int shift = handicap - poe2::kPlayerTwoHandicapHalfPoints;
    shifted.evaluation_half_points = shifted_by(shifted.evaluation_half_points, shift);
    for (AnalysisLine& line : shifted.lines) {
      REQUIRE_FALSE(line.exact);
      line.evaluation_half_points = shifted_by(line.evaluation_half_points, shift);
    }
    REQUIRE(shifted == standard);
  }

  REQUIRE(require_error(standard_analyzer.analyze(
                            AnalysisRequest{.search_time_ms = 1, .handicap_half_points = 1001}),
                        AnalysisErrorCode::kInvalidHandicap,
                        AnalysisErrorField::kHandicapHalfPoints)
              .message == "handicapHalfPoints must be an integer from 0 through 1000");
}
