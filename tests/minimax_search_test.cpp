#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "poe2/minimax/evaluation.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/minimax/search.hpp"
#include "poe2/move.hpp"
#include "poe2/symmetry.hpp"

namespace {

[[nodiscard]] poe2::engine::EngineLimits timed_limits(std::chrono::milliseconds move_time,
                                                      std::optional<int> depth = std::nullopt) {
  return poe2::engine::EngineLimits{.depth = depth, .move_time = move_time};
}

[[nodiscard]] poe2::engine::EngineLimits node_limits(std::uint64_t nodes,
                                                     std::optional<int> depth = std::nullopt) {
  return poe2::engine::EngineLimits{.depth = depth, .nodes = nodes};
}

[[nodiscard]] poe2::Score value_for(const poe2::Position& position, poe2::Player perspective) {
  const poe2::Score value = poe2::minimax::evaluate(position);
  return perspective == position.side_to_move() ? value : -value;
}

[[nodiscard]] poe2::Position position_with_empty_squares(poe2::Bitboard empty_squares) {
  poe2::Position position;
  for (int index = 0; index < poe2::kCellCount; ++index) {
    const poe2::Bitboard bit = poe2::Bitboard{1} << index;
    if ((empty_squares & bit) == 0) {
      REQUIRE(position.play(poe2::square_from_index(index)));
    }
  }

  return position;
}

struct StalledAnalysis {
  poe2::minimax::AnalysisResult result;
  std::vector<poe2::minimax::AnalysisResult> reports;
  int last_depth = 0;
};

// A timed analysis whose report of the last depth takes as long as the whole limit. The time is
// then up when the full search of that depth begins, so it stops at its first look at the clock.
[[nodiscard]] StalledAnalysis analyze_stalling_at_last_depth(const poe2::Position& position,
                                                             int line_count,
                                                             std::chrono::milliseconds limit,
                                                             int threads = 1) {
  poe2::minimax::Search search{poe2::minimax::SearchOptions{.threads = threads}};
  StalledAnalysis analysis{.last_depth = search.terminal_depth(position)};
  analysis.result =
      search.analyze(position, poe2::engine::EngineLimits{.move_time = limit}, line_count,
                     [&analysis, limit](const poe2::minimax::AnalysisResult& report) {
                       analysis.reports.push_back(report);
                       if (report.completed_depth == analysis.last_depth) {
                         std::this_thread::sleep_for(limit);
                       }
                     });
  return analysis;
}

[[nodiscard]] poe2::Position position_after(const std::string& moves) {
  poe2::Position position;
  std::istringstream words{moves};
  std::string text;
  while (words >> text) {
    const std::optional<poe2::Move> move = poe2::parse_move(text);
    REQUIRE(move.has_value());
    if (move.has_value()) {
      REQUIRE(position.play(move->square));
    }
  }
  return position;
}

// With these squares empty and the static evaluator, the last depth is 9 and the result is 15.
// Searching late moves less deeply at that depth dismisses the best move and returns 11.
[[nodiscard]] poe2::Position position_where_reductions_miss_the_best_move() {
  poe2::Bitboard empty_squares = 0;
  for (const int index : {8, 10, 16, 25, 28, 30, 33, 36, 37}) {
    empty_squares |= poe2::Bitboard{1} << index;
  }
  return position_with_empty_squares(empty_squares);
}

struct SearchDiagnostics {
  std::uint64_t tt_probes = 0;
  std::uint64_t tt_hits = 0;
  std::uint64_t tt_cutoffs = 0;
  std::uint64_t alpha_beta_cutoffs = 0;
  std::uint64_t tt_stores = 0;
  std::uint64_t symmetry_prunes = 0;
  std::uint64_t move_order_evaluations = 0;
  std::uint64_t static_evaluations = 0;
  std::uint64_t closure_evaluations = 0;
  std::uint64_t closure_gain_queries = 0;
  std::uint64_t gain_queries = 0;
  std::uint64_t history_updates = 0;
  std::uint64_t history_maluses = 0;
  std::uint64_t history_max = 0;
  std::uint64_t hash_entries = 0;
  std::uint64_t hash_capacity = 0;
  std::uint64_t hash_bytes = 0;
  std::uint64_t threads = 0;
  std::uint64_t deferred_moves = 0;
};

[[nodiscard]] SearchDiagnostics parse_diagnostics(std::string_view text) {
  SearchDiagnostics diagnostics;
  std::istringstream input{std::string{text}};
  std::string name;
  std::uint64_t value = 0;
  while (input >> name >> value) {
    if (name == "ttprobes") {
      diagnostics.tt_probes = value;
    } else if (name == "tthits") {
      diagnostics.tt_hits = value;
    } else if (name == "ttcutoffs") {
      diagnostics.tt_cutoffs = value;
    } else if (name == "abcutoffs") {
      diagnostics.alpha_beta_cutoffs = value;
    } else if (name == "ttstores") {
      diagnostics.tt_stores = value;
    } else if (name == "symmetryprunes") {
      diagnostics.symmetry_prunes = value;
    } else if (name == "moveorderevals") {
      diagnostics.move_order_evaluations = value;
    } else if (name == "staticevals") {
      diagnostics.static_evaluations = value;
    } else if (name == "closureevals") {
      diagnostics.closure_evaluations = value;
    } else if (name == "closuregainqueries") {
      diagnostics.closure_gain_queries = value;
    } else if (name == "gainqueries") {
      diagnostics.gain_queries = value;
    } else if (name == "historyupdates") {
      diagnostics.history_updates = value;
    } else if (name == "historymaluses") {
      diagnostics.history_maluses = value;
    } else if (name == "historymax") {
      diagnostics.history_max = value;
    } else if (name == "hashentries") {
      diagnostics.hash_entries = value;
    } else if (name == "hashcapacity") {
      diagnostics.hash_capacity = value;
    } else if (name == "hashbytes") {
      diagnostics.hash_bytes = value;
    } else if (name == "threads") {
      diagnostics.threads = value;
    } else if (name == "deferredmoves") {
      diagnostics.deferred_moves = value;
    }
  }
  return diagnostics;
}

[[nodiscard]] poe2::engine::EngineResult run_with_diagnostics(poe2::minimax::Search& search,
                                                              const poe2::Position& position,
                                                              std::chrono::milliseconds move_time,
                                                              SearchDiagnostics& diagnostics) {
  std::string message;
  const poe2::engine::EngineResult result = search.run(
      position, timed_limits(move_time), [&message](std::string_view text) { message = text; });
  diagnostics = parse_diagnostics(message);
  return result;
}

[[nodiscard]] poe2::engine::EngineResult run_fixed_depth_with_diagnostics(
    poe2::minimax::Search& search, const poe2::Position& position, int depth,
    SearchDiagnostics& diagnostics) {
  std::string message;
  const poe2::engine::EngineResult result =
      search.run(position, timed_limits(std::chrono::seconds{5}, depth),
                 [&message](std::string_view text) { message = text; });
  diagnostics = parse_diagnostics(message);
  return result;
}

[[nodiscard]] std::vector<poe2::Square> history_with_empty_squares(poe2::Bitboard empty_squares) {
  std::vector<poe2::Square> history;
  for (int index = 0; index < poe2::kCellCount; ++index) {
    if ((empty_squares & (poe2::Bitboard{1} << index)) == 0) {
      history.push_back(poe2::square_from_index(index));
    }
  }
  return history;
}

[[nodiscard]] poe2::Position position_from_history(
    const std::vector<poe2::Square>& history, poe2::Symmetry symmetry = poe2::Symmetry::kIdentity) {
  poe2::Position position;
  for (const poe2::Square square : history) {
    REQUIRE(position.play(poe2::transform_square(symmetry, square)));
  }
  return position;
}

void require_legal_principal_variation(const poe2::Position& root,
                                       const poe2::engine::EngineResult& result) {
  REQUIRE(result.best_move.has_value());
  REQUIRE_FALSE(result.principal_variation.empty());
  REQUIRE(result.principal_variation.front() == result.best_move);
  REQUIRE(result.principal_variation.size() <= static_cast<std::size_t>(result.depth));

  poe2::Position position = root;
  for (const poe2::Move move : result.principal_variation) {
    REQUIRE(position.play(move.square));
  }
}

[[nodiscard]] poe2::Score ordinary_negamax_oracle(poe2::Position& position, int depth) {
  if (depth == 0 || position.legal_moves() == 0) {
    return poe2::minimax::evaluate(position);
  }

  poe2::Score best = std::numeric_limits<poe2::Score>::lowest();
  poe2::Bitboard moves = position.legal_moves();
  while (moves != 0) {
    const int move_index = std::countr_zero(moves);
    moves &= moves - poe2::Bitboard{1};
    poe2::MoveUndo undo;
    REQUIRE(position.make_move(poe2::square_from_index(move_index), undo));
    best = std::max(best, -ordinary_negamax_oracle(position, depth - 1));
    position.unmake_move(undo);
  }
  return best;
}

struct RootOracleResult {
  poe2::Score value = std::numeric_limits<poe2::Score>::lowest();
  poe2::Bitboard optimal_moves = 0;
};

struct RootGroupOracleLine {
  poe2::PositionKey canonical_key;
  poe2::Bitboard moves = 0;
  poe2::Score value = std::numeric_limits<poe2::Score>::lowest();
};

[[nodiscard]] std::vector<RootGroupOracleLine> root_group_oracle(const poe2::Position& root,
                                                                 int depth) {
  REQUIRE(depth > 0);
  std::vector<RootGroupOracleLine> result;
  poe2::Position position = root;
  poe2::Bitboard moves = root.legal_moves();
  while (moves != 0) {
    const int move_index = std::countr_zero(moves);
    moves &= moves - poe2::Bitboard{1};
    const poe2::Square square = poe2::square_from_index(move_index);
    poe2::MoveUndo undo;
    REQUIRE(position.make_move(square, undo));
    const poe2::PositionKey canonical_key = poe2::canonicalize_position_key(position.key()).key;
    const poe2::Score value = -ordinary_negamax_oracle(position, depth - 1);
    position.unmake_move(undo);

    const auto group = std::find_if(result.begin(), result.end(),
                                    [canonical_key](const RootGroupOracleLine& candidate) {
                                      return candidate.canonical_key == canonical_key;
                                    });
    if (group == result.end()) {
      result.push_back(RootGroupOracleLine{
          .canonical_key = canonical_key,
          .moves = poe2::square_bit(square),
          .value = value,
      });
    } else {
      REQUIRE(group->value == value);
      group->moves |= poe2::square_bit(square);
    }
  }
  return result;
}

[[nodiscard]] poe2::PositionKey canonical_successor_key(const poe2::Position& root,
                                                        poe2::Move move) {
  poe2::Position child = root;
  REQUIRE(child.play(move.square));
  return poe2::canonicalize_position_key(child.key()).key;
}

void require_legal_analysis_line(const poe2::Position& root,
                                 const poe2::minimax::AnalysisLine& line, int depth) {
  REQUIRE(line.rank > 0);
  REQUIRE_FALSE(line.equivalent_moves.empty());
  REQUIRE_FALSE(line.principal_variation.empty());
  REQUIRE(line.principal_variation.front() == line.move);
  REQUIRE(line.principal_variation.size() <= static_cast<std::size_t>(depth));

  const poe2::PositionKey group_key = canonical_successor_key(root, line.move);
  bool includes_representative = false;
  for (const poe2::Move equivalent : line.equivalent_moves) {
    REQUIRE((root.legal_moves() & poe2::square_bit(equivalent.square)) != 0);
    REQUIRE(canonical_successor_key(root, equivalent) == group_key);
    includes_representative = includes_representative || equivalent == line.move;
  }
  REQUIRE(includes_representative);

  poe2::Position position = root;
  for (const poe2::Move move : line.principal_variation) {
    REQUIRE(position.play(move.square));
  }
}

[[nodiscard]] RootOracleResult ordinary_root_oracle(const poe2::Position& root, int depth) {
  REQUIRE(depth > 0);
  RootOracleResult result;
  poe2::Position position = root;
  poe2::Bitboard moves = position.legal_moves();
  while (moves != 0) {
    const int move_index = std::countr_zero(moves);
    moves &= moves - poe2::Bitboard{1};
    const poe2::Square square = poe2::square_from_index(move_index);
    poe2::MoveUndo undo;
    REQUIRE(position.make_move(square, undo));
    const poe2::Score value = -ordinary_negamax_oracle(position, depth - 1);
    position.unmake_move(undo);

    if (value > result.value) {
      result.value = value;
      result.optimal_moves = poe2::square_bit(square);
    } else if (value == result.value) {
      result.optimal_moves |= poe2::square_bit(square);
    }
  }
  return result;
}

void require_result_move_is_optimal(const poe2::engine::EngineResult& result,
                                    poe2::Bitboard optimal_moves) {
  REQUIRE(result.best_move.has_value());
  const poe2::Move best_move = result.best_move.value_or(poe2::Move{.square = {-1, -1}});
  REQUIRE((optimal_moves & poe2::square_bit(best_move.square)) != 0);
}

}  // namespace

TEST_CASE("minimax requires a search limit and returns a safe fallback", "[minimax]") {
  poe2::Position position;
  std::string message;

  poe2::minimax::Search search;
  const poe2::engine::EngineResult result =
      search.run(position, {}, [&message](std::string_view text) { message = text; });

  REQUIRE(result.best_move == poe2::Move{.square = {0, 0}});
  REQUIRE_FALSE(result.score.has_value());
  REQUIRE(result.depth == 0);
  REQUIRE(result.nodes == 0);
  REQUIRE(result.principal_variation.empty());
  REQUIRE(message == "error minimax_requires_search_limit");
}

TEST_CASE("node-only search stops exactly at its deterministic hard limit",
          "[minimax][nodes][determinism]") {
  const poe2::Position position;
  constexpr std::uint64_t kNodeLimit = 1'000;

  poe2::minimax::Search first_search;
  const poe2::engine::EngineResult first = first_search.run(position, node_limits(kNodeLimit), {});
  poe2::minimax::Search second_search;
  const poe2::engine::EngineResult second =
      second_search.run(position, node_limits(kNodeLimit), {});

  REQUIRE(first.nodes == kNodeLimit);
  REQUIRE(first.completed_nodes <= first.nodes);
  REQUIRE(second.best_move == first.best_move);
  REQUIRE(second.score == first.score);
  REQUIRE(second.depth == first.depth);
  REQUIRE(second.nodes == first.nodes);
  REQUIRE(second.principal_variation == first.principal_variation);
  REQUIRE(first.depth > 0);
  REQUIRE(first.score.has_value());
  require_legal_principal_variation(position, first);
}

TEST_CASE("node caps commit an iteration only at its exact completion boundary",
          "[minimax][nodes][boundary]") {
  const poe2::Position position;
  const poe2::minimax::SearchOptions options{
      .hash_bytes = 0,
      .use_symmetry = false,
      .evaluator = poe2::minimax::Evaluator::kTwoPlyClosure,
  };
  poe2::minimax::Search control_search{options};
  const poe2::engine::EngineResult control = control_search.run(position, node_limits(10'000), {});
  REQUIRE(control.depth > 1);
  const auto boundary = control.completed_nodes;
  REQUIRE(boundary > 1);

  poe2::minimax::Search short_search{options};
  const poe2::engine::EngineResult short_result =
      short_search.run(position, node_limits(boundary - 1), {});
  REQUIRE(short_result.nodes == boundary - 1);
  REQUIRE(short_result.depth == control.depth - 1);
  REQUIRE(short_result.completed_nodes < short_result.nodes);

  poe2::minimax::Search exact_search{options};
  const poe2::engine::EngineResult exact = exact_search.run(position, node_limits(boundary), {});
  REQUIRE(exact.depth == control.depth);
  REQUIRE(exact.nodes == boundary);
  REQUIRE(exact.completed_nodes == boundary);
  REQUIRE(exact.score == control.score);
  REQUIRE(exact.best_move == control.best_move);

  poe2::minimax::Search extra_search{options};
  const poe2::engine::EngineResult extra =
      extra_search.run(position, node_limits(boundary + 1), {});
  REQUIRE(extra.depth == control.depth);
  REQUIRE(extra.nodes == boundary + 1);
  REQUIRE(extra.completed_nodes == boundary);
  REQUIRE(extra.score == control.score);
  REQUIRE(extra.best_move == control.best_move);
}

TEST_CASE("explicit nonpositive depth limits are rejected", "[minimax][depth][limits]") {
  const poe2::Position position;
  for (const int depth : {0, -1}) {
    std::string message;
    poe2::minimax::Search search;
    const poe2::engine::EngineResult result =
        search.run(position, poe2::engine::EngineLimits{.depth = depth, .nodes = 100},
                   [&message](std::string_view text) { message = text; });
    REQUIRE(result.best_move == poe2::Move{.square = {0, 0}});
    REQUIRE_FALSE(result.score.has_value());
    REQUIRE(result.depth == 0);
    REQUIRE(result.nodes == 0);
    REQUIRE(result.completed_nodes == 0);
    REQUIRE(message == "error minimax_requires_positive_depth");
    REQUIRE(search.analyze(position, poe2::engine::EngineLimits{.depth = depth, .nodes = 100}, 1)
                .lines.empty());
  }
}

TEST_CASE("node and time limits stop at whichever budget is reached first",
          "[minimax][nodes][time]") {
  const poe2::Position position;
  constexpr std::uint64_t kNodeLimit = 100;
  poe2::minimax::Search search;
  const poe2::engine::EngineResult result = search.run(position,
                                                       poe2::engine::EngineLimits{
                                                           .move_time = std::chrono::seconds{5},
                                                           .nodes = kNodeLimit,
                                                       },
                                                       {});

  REQUIRE(result.nodes == kNodeLimit);
  REQUIRE(result.depth > 0);
  require_legal_principal_variation(position, result);
}

TEST_CASE("a move time too long for the clock is a time limit that never runs out",
          "[minimax][nodes][time]") {
  const poe2::Position position;
  constexpr std::uint64_t kNodeLimit = 20000;
  poe2::minimax::Search hour_search;
  const poe2::engine::EngineResult hour = hour_search.run(position,
                                                          poe2::engine::EngineLimits{
                                                              .move_time = std::chrono::hours{1},
                                                              .nodes = kNodeLimit,
                                                          },
                                                          {});
  poe2::minimax::Search longest_search;
  const poe2::engine::EngineResult longest =
      longest_search.run(position,
                         poe2::engine::EngineLimits{
                             .move_time = std::chrono::milliseconds::max(),
                             .nodes = kNodeLimit,
                         },
                         {});

  REQUIRE(longest.nodes == kNodeLimit);
  REQUIRE(longest.depth > 0);
  REQUIRE(longest.best_move == hour.best_move);
  REQUIRE(longest.score == hour.score);
  REQUIRE(longest.depth == hour.depth);
  REQUIRE(longest.principal_variation == hour.principal_variation);
}

namespace {

[[nodiscard]] poe2::engine::EngineLimits stoppable(poe2::engine::EngineLimits limits,
                                                   const std::atomic<std::int32_t>& word,
                                                   std::int32_t runs_while) {
  limits.stop = poe2::engine::StopSignal{.word = &word, .runs_while = runs_while};
  return limits;
}

}  // namespace

TEST_CASE("minimax orders by open lines and limits replies under time and node budgets",
          "[minimax][time][nodes][ordering][reductions]") {
  // With one stone each, every play has the same static score. The first move therefore
  // reveals the order, and only the first root move needs more than one reply at depth two.
  const poe2::minimax::SearchOptions options{
      .hash_bytes = 0, .use_symmetry = false, .evaluator = poe2::minimax::Evaluator::kStatic};
  poe2::minimax::Search search{options};
  std::atomic<std::int32_t> word{1};
  std::vector<poe2::minimax::AnalysisResult> reports;
  const auto result = search.analyze({}, stoppable(timed_limits(std::chrono::seconds{30}), word, 1),
                                     1, [&](const poe2::minimax::AnalysisResult& report) {
                                       reports.push_back(report);
                                       if (report.completed_depth == 3) {
                                         word.store(0);
                                       }
                                     });
  REQUIRE(result.completed_depth == 3);
  REQUIRE(reports.size() == 3);
  REQUIRE(reports[0].lines.size() == 1);
  CHECK(poe2::format_move(reports[0].lines.front().move) == "d4");
  CHECK(reports[0].nodes == 1 + 49);
  CHECK(reports[1].nodes == reports[0].nodes + 1 + 49 + 4 + 48);
  CHECK_FALSE(reports[1].exact);

  // Replay the same three depths, including the eight-move limit, with a node budget.
  auto combined = node_limits(result.nodes);
  combined.move_time = std::chrono::seconds{30};
  for (const auto& limits : {node_limits(result.nodes), combined}) {
    search.new_game();
    std::vector<poe2::minimax::AnalysisResult> replay;
    const auto fixed =
        search.analyze({}, limits, 1, [&](const auto& report) { replay.push_back(report); });
    CHECK(replay == reports);
    CHECK(fixed == result);
  }

  // An explicit depth still requires all 48 replies to the first move.
  constexpr std::uint64_t kFullNodes = 1 + 49 + 1 + 49 + 48 + 48;
  for (const auto& limits :
       {timed_limits(std::chrono::seconds{30}, 2), node_limits(kFullNodes, 2)}) {
    search.new_game();
    const auto fixed = search.run({}, limits, {});
    CHECK(fixed.best_move == reports[0].lines.front().move);
    CHECK(fixed.depth == 2);
    CHECK(fixed.nodes == kFullNodes);
  }
}

TEST_CASE("minimax searches as before while its stop signal holds its value",
          "[minimax][stop][determinism]") {
  const poe2::Position position = position_with_empty_squares(poe2::kBoardMask >> 9U);
  const std::atomic<std::int32_t> word{7};
  for (const poe2::engine::EngineLimits& limits :
       {node_limits(20000), poe2::engine::EngineLimits{.depth = 3}}) {
    poe2::minimax::Search plain;
    poe2::minimax::Search signalled;
    const poe2::engine::EngineResult expected = plain.run(position, limits, {});
    const poe2::engine::EngineResult actual =
        signalled.run(position, stoppable(limits, word, 7), {});
    REQUIRE(actual.best_move == expected.best_move);
    REQUIRE(actual.score == expected.score);
    REQUIRE(actual.depth == expected.depth);
    REQUIRE(actual.nodes == expected.nodes);
    REQUIRE(actual.completed_nodes == expected.completed_nodes);
    REQUIRE(actual.principal_variation == expected.principal_variation);
    REQUIRE(actual.exact == expected.exact);

    poe2::minimax::Search plain_analysis;
    poe2::minimax::Search signalled_analysis;
    REQUIRE(signalled_analysis.analyze(position, stoppable(limits, word, 7), 3) ==
            plain_analysis.analyze(position, limits, 3));
  }
}

TEST_CASE("minimax stops as when its time runs out once its stop signal changes",
          "[minimax][stop][threads]") {
  const poe2::Position position;
  // A node limit runs on one thread whatever was asked.
  for (const poe2::engine::EngineLimits& limits :
       {timed_limits(std::chrono::minutes{1}),
        node_limits(std::numeric_limits<std::uint64_t>::max() / 2)}) {
    for (const int threads : {1, 4}) {
      for (const int multi_pv : {1, 3}) {
        poe2::minimax::Search search{poe2::minimax::SearchOptions{.threads = threads}};
        std::atomic<std::int32_t> word{1};
        constexpr int kStopAfterDepth = 2;
        const auto start = std::chrono::steady_clock::now();
        const poe2::minimax::AnalysisResult result =
            search.analyze(position, stoppable(limits, word, 1), multi_pv,
                           [&word](const poe2::minimax::AnalysisResult& report) {
                             if (report.completed_depth == kStopAfterDepth) {
                               word.store(2);
                             }
                           });
        REQUIRE(std::chrono::steady_clock::now() - start < std::chrono::seconds{10});
        REQUIRE(result.completed_depth == kStopAfterDepth);
        REQUIRE(std::cmp_equal(result.lines.size(), multi_pv));
        REQUIRE_FALSE(result.exact);
      }
    }
  }
}

TEST_CASE("minimax stopped before it starts completes no depth", "[minimax][stop]") {
  const std::atomic<std::int32_t> word{2};
  poe2::minimax::Search search;
  const poe2::engine::EngineResult result =
      search.run(poe2::Position{}, stoppable(timed_limits(std::chrono::minutes{1}), word, 1), {});
  REQUIRE(result.best_move == poe2::Move{.square = {0, 0}});
  REQUIRE_FALSE(result.score.has_value());
  REQUIRE(result.depth == 0);
  REQUIRE(result.nodes == 0);
  REQUIRE(search.analyze(poe2::Position{}, stoppable(node_limits(1'000'000), word, 1), 3)
              .lines.empty());
}

TEST_CASE("depth-only search completes without consulting a clock or node budget",
          "[minimax][depth][determinism]") {
  const poe2::Position position;
  poe2::minimax::Search first_search;
  const poe2::engine::EngineResult first = first_search.run(position,
                                                            poe2::engine::EngineLimits{
                                                                .depth = 2,
                                                            },
                                                            {});
  poe2::minimax::Search second_search;
  const poe2::engine::EngineResult second = second_search.run(position,
                                                              poe2::engine::EngineLimits{
                                                                  .depth = 2,
                                                              },
                                                              {});

  REQUIRE(second.best_move == first.best_move);
  REQUIRE(second.score == first.score);
  REQUIRE(second.depth == first.depth);
  REQUIRE(second.nodes == first.nodes);
  REQUIRE(second.principal_variation == first.principal_variation);
  REQUIRE(first.depth == 2);
  REQUIRE(first.nodes > 0);
  require_legal_principal_variation(position, first);
}

TEST_CASE("iterative deepening keeps the last completed negamax result", "[minimax]") {
  poe2::Position position;
  const poe2::PositionKey original_key = position.key();
  const poe2::Player perspective = position.side_to_move();

  poe2::minimax::Search search;
  const auto start = std::chrono::steady_clock::now();
  const poe2::engine::EngineResult result =
      search.run(position, timed_limits(std::chrono::milliseconds{50}), {});
  const auto elapsed = std::chrono::steady_clock::now() - start;

  REQUIRE(result.best_move.has_value());
  const poe2::Move best_move = result.best_move.value_or(poe2::Move{.square = {-1, -1}});
  REQUIRE((position.legal_moves() & poe2::square_bit(best_move.square)) != 0);
  REQUIRE(result.score.has_value());
  REQUIRE(result.depth > 0);
  REQUIRE(result.depth < poe2::kCellCount);
  REQUIRE(result.nodes > 0);
  REQUIRE(result.principal_variation.size() <= static_cast<std::size_t>(result.depth));
  REQUIRE_FALSE(result.principal_variation.empty());
  REQUIRE(result.principal_variation.front() == result.best_move);
  REQUIRE(elapsed < std::chrono::seconds{1});
  REQUIRE(position.key() == original_key);

  poe2::Position leaf = position;
  for (const poe2::Move move : result.principal_variation) {
    REQUIRE(leaf.play(move.square));
  }
  if (result.principal_variation.size() == static_cast<std::size_t>(result.depth)) {
    poe2::minimax::FixedEvaluation leaf_value = poe2::minimax::evaluate_pattern_gain_fixed(leaf);
    if (perspective != leaf.side_to_move()) {
      leaf_value = -leaf_value;
    }
    REQUIRE(result.score == poe2::minimax::round_pattern_gain_evaluation(leaf_value));
  }
}

TEST_CASE("minimax honors a positive maximum depth without changing uncapped behavior",
          "[minimax][depth]") {
  const poe2::Position position;
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = 0,
      .use_symmetry = false,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};
  SearchDiagnostics diagnostics;
  const poe2::engine::EngineResult result =
      run_fixed_depth_with_diagnostics(search, position, 2, diagnostics);

  REQUIRE(result.depth == 2);
  REQUIRE(result.score.has_value());
  REQUIRE(result.nodes > 0);
  REQUIRE(diagnostics.static_evaluations > 0);
  REQUIRE(diagnostics.closure_evaluations == 0);
  require_legal_principal_variation(position, result);
}

TEST_CASE("closure stops at its exact terminal horizon with one two or three empty squares",
          "[minimax][closure][depth][terminal]") {
  const std::array<poe2::Bitboard, 3> empty_square_sets{{
      poe2::square_bit({0, 0}),
      poe2::square_bit({0, 0}) | poe2::square_bit({3, 4}),
      poe2::square_bit({0, 0}) | poe2::square_bit({3, 4}) | poe2::square_bit({6, 6}),
  }};

  for (const poe2::Bitboard empty_squares : empty_square_sets) {
    const poe2::Position position = position_with_empty_squares(empty_squares);
    const int empty_count = position.board().empty_count();
    const RootOracleResult oracle = ordinary_root_oracle(position, empty_count);
    poe2::minimax::Search closure{poe2::minimax::SearchOptions{
        .hash_bytes = 0,
        .use_symmetry = false,
        .evaluator = poe2::minimax::Evaluator::kTwoPlyClosure,
    }};
    SearchDiagnostics diagnostics;
    const poe2::engine::EngineResult result =
        run_with_diagnostics(closure, position, std::chrono::milliseconds{100}, diagnostics);

    CAPTURE(empty_count);
    REQUIRE(result.depth == 1);
    REQUIRE(result.score == oracle.value);
    require_result_move_is_optimal(result, oracle.optimal_moves);
    require_legal_principal_variation(position, result);
    REQUIRE(diagnostics.static_evaluations > 0);
    REQUIRE(diagnostics.closure_evaluations == diagnostics.static_evaluations);
  }
}

TEST_CASE("closure search depth d equals ordinary search depth d plus two without TT or symmetry",
          "[minimax][closure][depth]") {
  struct EquivalenceCase {
    poe2::Bitboard empty_squares = 0;
    int closure_depth = 1;
  };
  const std::array<EquivalenceCase, 5> cases{{
      {
          .empty_squares = poe2::square_bit({0, 0}),
          .closure_depth = 1,
      },
      {
          .empty_squares = poe2::square_bit({0, 0}) | poe2::square_bit({6, 6}),
          .closure_depth = 1,
      },
      {
          .empty_squares = poe2::square_bit({0, 1}) | poe2::square_bit({1, 4}) |
                           poe2::square_bit({2, 6}) | poe2::square_bit({4, 0}) |
                           poe2::square_bit({5, 3}) | poe2::square_bit({6, 5}),
          .closure_depth = 1,
      },
      {
          .empty_squares = poe2::square_bit({0, 1}) | poe2::square_bit({1, 4}) |
                           poe2::square_bit({2, 6}) | poe2::square_bit({4, 0}) |
                           poe2::square_bit({5, 3}) | poe2::square_bit({6, 5}),
          .closure_depth = 2,
      },
      {
          .empty_squares = poe2::square_bit({0, 1}) | poe2::square_bit({1, 4}) |
                           poe2::square_bit({2, 6}) | poe2::square_bit({3, 2}) |
                           poe2::square_bit({4, 0}) | poe2::square_bit({5, 3}) |
                           poe2::square_bit({6, 5}),
          .closure_depth = 3,
      },
  }};

  for (const EquivalenceCase& test_case : cases) {
    const poe2::Position position = position_with_empty_squares(test_case.empty_squares);
    const int ordinary_depth =
        std::min(test_case.closure_depth + 2, position.board().empty_count());
    const RootOracleResult oracle = ordinary_root_oracle(position, ordinary_depth);
    poe2::minimax::Search control{poe2::minimax::SearchOptions{
        .hash_bytes = 0,
        .use_symmetry = false,
        .evaluator = poe2::minimax::Evaluator::kStatic,
    }};
    poe2::minimax::Search closure{poe2::minimax::SearchOptions{
        .hash_bytes = 0,
        .use_symmetry = false,
        .evaluator = poe2::minimax::Evaluator::kTwoPlyClosure,
    }};
    SearchDiagnostics control_diagnostics;
    SearchDiagnostics closure_diagnostics;
    const poe2::engine::EngineResult control_result = run_fixed_depth_with_diagnostics(
        control, position, test_case.closure_depth + 2, control_diagnostics);
    const poe2::engine::EngineResult closure_result = run_fixed_depth_with_diagnostics(
        closure, position, test_case.closure_depth, closure_diagnostics);

    CAPTURE(position.board().empty_count(), test_case.closure_depth, ordinary_depth);
    REQUIRE(control_result.depth == ordinary_depth);
    REQUIRE(closure_result.depth ==
            std::min(test_case.closure_depth, position.board().empty_count()));
    REQUIRE(control_result.score == oracle.value);
    REQUIRE(closure_result.score == oracle.value);
    require_result_move_is_optimal(control_result, oracle.optimal_moves);
    require_result_move_is_optimal(closure_result, oracle.optimal_moves);
    require_legal_principal_variation(position, control_result);
    require_legal_principal_variation(position, closure_result);
    REQUIRE(control_diagnostics.static_evaluations > 0);
    REQUIRE(control_diagnostics.closure_evaluations == 0);
    REQUIRE(control_diagnostics.closure_gain_queries == 0);
    REQUIRE(closure_diagnostics.static_evaluations > 0);
    REQUIRE(closure_diagnostics.closure_evaluations == closure_diagnostics.static_evaluations);
    REQUIRE(closure_diagnostics.gain_queries ==
            closure_diagnostics.move_order_evaluations + closure_diagnostics.closure_gain_queries);
  }
}

TEST_CASE("closure depth equivalence holds with production TT and D4 pruning",
          "[minimax][closure][depth][tt][symmetry]") {
  const poe2::Bitboard empty_squares =
      poe2::square_bit({0, 1}) | poe2::square_bit({1, 4}) | poe2::square_bit({2, 6}) |
      poe2::square_bit({3, 2}) | poe2::square_bit({4, 0}) | poe2::square_bit({4, 5}) |
      poe2::square_bit({5, 3}) | poe2::square_bit({6, 0}) | poe2::square_bit({6, 5});
  const std::vector<poe2::Square> history = history_with_empty_squares(empty_squares);

  for (const poe2::Symmetry symmetry : poe2::kAllSymmetries) {
    const poe2::Position position = position_from_history(history, symmetry);
    const RootOracleResult oracle = ordinary_root_oracle(position, 4);
    poe2::minimax::Search control{poe2::minimax::SearchOptions{
        .hash_bytes = poe2::minimax::kMebibyte,
        .use_symmetry = true,
        .evaluator = poe2::minimax::Evaluator::kStatic,
    }};
    poe2::minimax::Search closure{poe2::minimax::SearchOptions{
        .hash_bytes = poe2::minimax::kMebibyte,
        .use_symmetry = true,
        .evaluator = poe2::minimax::Evaluator::kTwoPlyClosure,
    }};
    SearchDiagnostics control_diagnostics;
    SearchDiagnostics closure_diagnostics;
    const poe2::engine::EngineResult control_result =
        run_fixed_depth_with_diagnostics(control, position, 4, control_diagnostics);
    const poe2::engine::EngineResult closure_result =
        run_fixed_depth_with_diagnostics(closure, position, 2, closure_diagnostics);

    REQUIRE(control_result.depth == 4);
    REQUIRE(closure_result.depth == 2);
    REQUIRE(control_result.score == oracle.value);
    REQUIRE(closure_result.score == oracle.value);
    require_result_move_is_optimal(control_result, oracle.optimal_moves);
    require_result_move_is_optimal(closure_result, oracle.optimal_moves);
    require_legal_principal_variation(position, control_result);
    require_legal_principal_variation(position, closure_result);
    REQUIRE(control_diagnostics.tt_probes > 0);
    REQUIRE(closure_diagnostics.tt_probes > 0);
  }
}

TEST_CASE("negamax searches a small game to completion with the exact handicap", "[minimax]") {
  const poe2::Bitboard empty_squares = poe2::square_bit({0, 0}) | poe2::square_bit({3, 4});
  const poe2::Position position = position_with_empty_squares(empty_squares);
  const poe2::Player perspective = position.side_to_move();

  std::optional<poe2::Move> expected_move;
  poe2::Score expected_value = std::numeric_limits<poe2::Score>::lowest();
  poe2::Bitboard legal_moves = position.legal_moves();
  while (legal_moves != 0) {
    const int move_index = std::countr_zero(legal_moves);
    legal_moves &= legal_moves - poe2::Bitboard{1};

    poe2::Position final_position = position;
    const poe2::Move candidate{.square = poe2::square_from_index(move_index)};
    REQUIRE(final_position.play(candidate.square));

    const poe2::Bitboard reply = final_position.legal_moves();
    REQUIRE(std::popcount(reply) == 1);
    REQUIRE(final_position.play(poe2::square_from_index(std::countr_zero(reply))));

    const poe2::Score candidate_value = value_for(final_position, perspective);
    if (!expected_move.has_value() || candidate_value > expected_value) {
      expected_move = candidate;
      expected_value = candidate_value;
    }
  }

  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = poe2::minimax::kMebibyte,
      .use_symmetry = false,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};
  SearchDiagnostics diagnostics;
  const poe2::engine::EngineResult result =
      run_with_diagnostics(search, position, std::chrono::milliseconds{100}, diagnostics);

  REQUIRE(result.best_move == expected_move);
  REQUIRE(result.score == expected_value);
  REQUIRE(result.depth == 2);
  REQUIRE(result.nodes == 13);
  REQUIRE(result.principal_variation.size() == 2);
  REQUIRE(diagnostics.tt_hits > 0);
  REQUIRE(diagnostics.tt_cutoffs == 0);

  poe2::Position final_position = position;
  for (const poe2::Move move : result.principal_variation) {
    REQUIRE(final_position.play(move.square));
  }
  REQUIRE(final_position.is_full());
  REQUIRE(result.score == value_for(final_position, perspective));
}

TEST_CASE("fail-soft alpha-beta remains exact with timed and fixed-depth searches",
          "[minimax][alphabeta][move-ordering]") {
  const poe2::Bitboard empty_squares = poe2::square_bit({0, 0}) | poe2::square_bit({0, 1}) |
                                       poe2::square_bit({0, 2}) | poe2::square_bit({0, 3});
  const poe2::Position position = position_with_empty_squares(empty_squares);
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = 0,
      .use_symmetry = false,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};

  SearchDiagnostics diagnostics;
  const poe2::engine::EngineResult result =
      run_with_diagnostics(search, position, std::chrono::milliseconds{100}, diagnostics);
  const std::vector<poe2::Move> expected_principal_variation{
      poe2::Move{.square = {0, 0}},
      poe2::Move{.square = {0, 1}},
      poe2::Move{.square = {0, 2}},
      poe2::Move{.square = {0, 3}},
  };

  REQUIRE(result.depth == 4);
  REQUIRE(result.score == -41);
  REQUIRE(result.best_move == poe2::Move{.square = {0, 0}});
  REQUIRE(result.principal_variation == expected_principal_variation);
  REQUIRE(result.exact);
  REQUIRE(result.nodes == 99);
  REQUIRE(diagnostics.alpha_beta_cutoffs > 0);
  REQUIRE(diagnostics.move_order_evaluations > 0);
  REQUIRE(diagnostics.tt_probes == 0);
  REQUIRE(diagnostics.symmetry_prunes == 0);

  search.new_game();
  const auto full = search.run(position, poe2::engine::EngineLimits{.depth = 4}, {});
  REQUIRE(full.exact);
  REQUIRE(full.score == result.score);
  REQUIRE(full.principal_variation == expected_principal_variation);
  REQUIRE(full.nodes == 68);
}

TEST_CASE("cutoff history breaks move ordering ties and ages only when the root changes",
          "[minimax][alphabeta][history][move-ordering]") {
  // Reflection in the main diagonal ties g2 and b7 on both gains and open lines.
  const poe2::Position position = position_after("d5 b5 e4 e2 c6 a3 f3 c1");
  const poe2::Square row_major_move{1, 6};
  const poe2::Square learned_move{6, 1};
  REQUIRE(position.score_gain_unchecked(position.side_to_move(), row_major_move) ==
          position.score_gain_unchecked(position.side_to_move(), learned_move));

  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = 0,
      .use_symmetry = false,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};
  SearchDiagnostics first_diagnostics;
  const poe2::engine::EngineResult first =
      run_fixed_depth_with_diagnostics(search, position, 4, first_diagnostics);
  SearchDiagnostics second_diagnostics;
  const poe2::engine::EngineResult second =
      run_fixed_depth_with_diagnostics(search, position, 4, second_diagnostics);

  REQUIRE(first.depth == 4);
  REQUIRE(first.score == 17);
  REQUIRE(first.best_move == poe2::Move{.square = row_major_move});
  REQUIRE(first.nodes == 15001);
  REQUIRE(first_diagnostics.history_updates == first_diagnostics.alpha_beta_cutoffs);
  REQUIRE(first_diagnostics.history_updates > 0);
  REQUIRE(first_diagnostics.history_max == 6879);
  require_legal_principal_variation(position, first);

  REQUIRE(second.depth == first.depth);
  REQUIRE(second.score == first.score);
  REQUIRE(second.best_move == poe2::Move{.square = learned_move});
  REQUIRE(second.nodes == 13075);
  REQUIRE(second.nodes < first.nodes);
  REQUIRE(second_diagnostics.history_updates == second_diagnostics.alpha_beta_cutoffs);
  REQUIRE(second_diagnostics.history_max == 11034);
  require_legal_principal_variation(position, second);

  SearchDiagnostics same_root_diagnostics;
  static_cast<void>(run_fixed_depth_with_diagnostics(search, position, 1, same_root_diagnostics));
  REQUIRE(same_root_diagnostics.history_updates == 0);
  REQUIRE(same_root_diagnostics.history_maluses == 0);
  REQUIRE(same_root_diagnostics.history_max == second_diagnostics.history_max);

  SearchDiagnostics terminal_diagnostics;
  static_cast<void>(run_with_diagnostics(search, position_with_empty_squares(0),
                                         std::chrono::milliseconds{100}, terminal_diagnostics));
  REQUIRE(terminal_diagnostics.history_updates == 0);
  REQUIRE(terminal_diagnostics.history_maluses == 0);
  REQUIRE(terminal_diagnostics.history_max == second_diagnostics.history_max);

  poe2::Position advanced = position;
  REQUIRE(advanced.play({0, 0}));
  SearchDiagnostics changed_root_diagnostics;
  static_cast<void>(
      run_fixed_depth_with_diagnostics(search, advanced, 1, changed_root_diagnostics));
  REQUIRE(changed_root_diagnostics.history_updates == 0);
  REQUIRE(changed_root_diagnostics.history_max == second_diagnostics.history_max / 2);

  SearchDiagnostics repeated_changed_root_diagnostics;
  static_cast<void>(
      run_fixed_depth_with_diagnostics(search, advanced, 1, repeated_changed_root_diagnostics));
  REQUIRE(repeated_changed_root_diagnostics.history_updates == 0);
  REQUIRE(repeated_changed_root_diagnostics.history_max == changed_root_diagnostics.history_max);

  search.new_game();
  SearchDiagnostics reset_diagnostics;
  static_cast<void>(run_fixed_depth_with_diagnostics(search, advanced, 1, reset_diagnostics));
  REQUIRE(reset_diagnostics.history_updates == 0);
  REQUIRE(reset_diagnostics.history_max == 0);
}

TEST_CASE("cutoff history penalizes the last failed move with bounded gravity",
          "[minimax][alphabeta][history][move-ordering]") {
  const poe2::Position position = position_from_history({
      {6, 2},
      {2, 0},
      {3, 0},
      {3, 3},
      {5, 0},
      {6, 6},
      {2, 6},
      {4, 5},
      {3, 6},
      {0, 4},
  });
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = 0,
      .use_symmetry = false,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};

  SearchDiagnostics diagnostics;
  const poe2::engine::EngineResult result =
      run_fixed_depth_with_diagnostics(search, position, 5, diagnostics);

  REQUIRE(result.depth == 5);
  REQUIRE(result.score == 1);
  REQUIRE(result.best_move == poe2::Move{.square = {4, 1}});
  REQUIRE(result.nodes == 109483);
  REQUIRE(diagnostics.history_updates == diagnostics.alpha_beta_cutoffs);
  REQUIRE(diagnostics.history_maluses == 2981);
  REQUIRE(diagnostics.history_max == 15601);
  require_legal_principal_variation(position, result);
}

TEST_CASE("fail-soft bounds are cached and reused", "[minimax][alphabeta][tt]") {
  const poe2::Bitboard empty_squares = poe2::square_bit({0, 0}) | poe2::square_bit({0, 1}) |
                                       poe2::square_bit({0, 2}) | poe2::square_bit({0, 3});
  const poe2::Position position = position_with_empty_squares(empty_squares);
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = poe2::minimax::kMebibyte,
      .use_symmetry = false,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};

  const poe2::engine::EngineResult first =
      search.run(position, timed_limits(std::chrono::milliseconds{100}), {});

  const auto require_cached_move_legal = [&search](const poe2::Position& cached_position, int depth,
                                                   poe2::TranspositionBound bound) {
    const std::optional<poe2::TranspositionEntry> entry =
        search.transposition_table().probe(cached_position);
    REQUIRE(entry.has_value());
    REQUIRE(entry->value.depth == depth);
    REQUIRE(entry->value.bound == bound);
    REQUIRE(entry->value.best_move.has_value());
    REQUIRE((cached_position.legal_moves() & poe2::square_bit(*entry->value.best_move)) != 0);
    return *entry;
  };

  const poe2::TranspositionEntry root_entry =
      require_cached_move_legal(position, 4, poe2::TranspositionBound::kExact);
  REQUIRE(root_entry.value.score == -41);

  poe2::Position b1_child = position;
  REQUIRE(b1_child.play({0, 1}));
  static_cast<void>(require_cached_move_legal(b1_child, 3, poe2::TranspositionBound::kLower));

  poe2::Position b1_a1_descendant = b1_child;
  REQUIRE(b1_a1_descendant.play({0, 0}));
  static_cast<void>(
      require_cached_move_legal(b1_a1_descendant, 2, poe2::TranspositionBound::kUpper));

  const poe2::engine::EngineResult second =
      search.run(position, timed_limits(std::chrono::milliseconds{100}), {});
  REQUIRE(second.depth == 4);
  REQUIRE(second.score == first.score);
  REQUIRE(second.best_move == first.best_move);
  REQUIRE(second.principal_variation == first.principal_variation);

  const std::optional<poe2::TranspositionEntry> repeated_root_entry =
      search.transposition_table().probe(position);
  if (!repeated_root_entry.has_value()) {
    FAIL("repeated search should preserve the completed root entry");
    return;
  }
  REQUIRE(repeated_root_entry->value.depth == 4);
  REQUIRE(repeated_root_entry->value.bound == poe2::TranspositionBound::kExact);
  REQUIRE(repeated_root_entry->value.score == first.score);
}

TEST_CASE("minimax search handles a full board", "[minimax]") {
  const poe2::Position position = position_with_empty_squares(0);

  poe2::minimax::Search search;
  const poe2::engine::EngineResult result =
      search.run(position, timed_limits(std::chrono::milliseconds{10}), {});

  REQUIRE_FALSE(result.best_move.has_value());
  REQUIRE_FALSE(result.score.has_value());
  REQUIRE(result.depth == 0);
  REQUIRE(result.nodes == 0);
  REQUIRE(result.principal_variation.empty());
}

TEST_CASE("symmetry pruning works without a transposition table", "[minimax][symmetry]") {
  const poe2::Bitboard empty_squares =
      poe2::square_bit({0, 0}) | poe2::square_bit({0, poe2::kBoardSize - 1});
  const poe2::Position position = position_with_empty_squares(empty_squares);
  REQUIRE(poe2::transform_position_key(poe2::Symmetry::kReflectVertical, position.key()) ==
          position.key());

  poe2::minimax::Search symmetric_search{poe2::minimax::SearchOptions{
      .hash_bytes = 0,
      .use_symmetry = true,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};
  SearchDiagnostics symmetric_diagnostics;
  const poe2::engine::EngineResult symmetric_result = run_with_diagnostics(
      symmetric_search, position, std::chrono::milliseconds{100}, symmetric_diagnostics);

  poe2::minimax::Search raw_search{poe2::minimax::SearchOptions{
      .hash_bytes = 0,
      .use_symmetry = false,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};
  SearchDiagnostics raw_diagnostics;
  const poe2::engine::EngineResult raw_result =
      run_with_diagnostics(raw_search, position, std::chrono::milliseconds{100}, raw_diagnostics);

  REQUIRE(symmetric_result.depth == 2);
  REQUIRE(symmetric_result.nodes == 8);
  REQUIRE(symmetric_diagnostics.symmetry_prunes == 3);
  REQUIRE(symmetric_diagnostics.tt_probes == 0);
  REQUIRE(symmetric_diagnostics.hash_capacity == 0);
  REQUIRE(symmetric_diagnostics.hash_bytes == 0);
  REQUIRE(raw_result.depth == 2);
  REQUIRE(raw_result.nodes == 13);
  REQUIRE(raw_diagnostics.symmetry_prunes == 0);
  REQUIRE(raw_result.score == symmetric_result.score);
}

TEST_CASE("Player Two's replies are stored in each child's canonical orientation",
          "[minimax][symmetry][tt]") {
  // b3 fixes a unique orientation. With a1 and d4 the first player's stones
  // still tie across the diagonal, even though the whole position does not.
  for (const auto& position : {position_after("b3"), position_after("a1 b3 d4")}) {
    const poe2::PositionSymmetryTracker tracker{position.key()};
    REQUIRE(tracker.stabilizer_mask() == 1);
    REQUIRE(tracker.has_symmetry(poe2::Player::kOne) == (position.ply() == 3));
    poe2::minimax::Search search{poe2::minimax::SearchOptions{
        .hash_bytes = poe2::minimax::kMebibyte, .evaluator = poe2::minimax::Evaluator::kStatic}};
    const auto result = search.run(position, poe2::engine::EngineLimits{.depth = 1}, {});
    REQUIRE(result.depth == 1);
    poe2::Bitboard moves = position.legal_moves();
    while (moves != 0) {
      const poe2::Move move{.square = poe2::square_from_index(std::countr_zero(moves))};
      moves &= moves - 1;
      REQUIRE(search.transposition_table().probe(canonical_successor_key(position, move)));
    }
  }
}

TEST_CASE("all board orientations reuse canonical entries and remap cached moves",
          "[minimax][symmetry][tt]") {
  const poe2::Bitboard empty_squares =
      poe2::square_bit({0, 1}) | poe2::square_bit({2, 5}) | poe2::square_bit({5, 3});
  const std::vector<poe2::Square> history = history_with_empty_squares(empty_squares);
  const poe2::Position seed_position = position_from_history(history);
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = poe2::minimax::kMebibyte,
      .use_symmetry = true,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};

  SearchDiagnostics seed_diagnostics;
  const poe2::engine::EngineResult seed_result =
      run_with_diagnostics(search, seed_position, std::chrono::milliseconds{100}, seed_diagnostics);
  REQUIRE(seed_result.depth == 3);
  REQUIRE(seed_diagnostics.tt_stores > 0);

  for (const poe2::Symmetry symmetry : poe2::kAllSymmetries) {
    const poe2::Position equivalent = position_from_history(history, symmetry);
    SearchDiagnostics diagnostics;
    const poe2::engine::EngineResult result =
        run_with_diagnostics(search, equivalent, std::chrono::milliseconds{100}, diagnostics);

    REQUIRE(result.depth == 3);
    REQUIRE(result.nodes == 4);
    REQUIRE(diagnostics.tt_probes == 4);
    REQUIRE(diagnostics.tt_hits == 4);
    REQUIRE(diagnostics.tt_cutoffs == 4);
    REQUIRE(diagnostics.tt_stores == 0);
    require_legal_principal_variation(equivalent, result);
  }
}

TEST_CASE("raw-key transposition entries are reused when symmetry is disabled", "[minimax][tt]") {
  const poe2::Bitboard empty_squares =
      poe2::square_bit({0, 1}) | poe2::square_bit({2, 5}) | poe2::square_bit({5, 3});
  const poe2::Position position = position_from_history(history_with_empty_squares(empty_squares));
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = poe2::minimax::kMebibyte,
      .use_symmetry = false,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};

  SearchDiagnostics first_diagnostics;
  const poe2::engine::EngineResult first =
      run_with_diagnostics(search, position, std::chrono::milliseconds{100}, first_diagnostics);
  SearchDiagnostics second_diagnostics;
  const poe2::engine::EngineResult second =
      run_with_diagnostics(search, position, std::chrono::milliseconds{100}, second_diagnostics);

  REQUIRE(first.depth == 3);
  REQUIRE(second.depth == 3);
  REQUIRE(second.score == first.score);
  REQUIRE(second.nodes == 4);
  REQUIRE(second_diagnostics.tt_hits == 4);
  REQUIRE(second_diagnostics.tt_cutoffs == 4);
  REQUIRE(second_diagnostics.symmetry_prunes == 0);
  require_legal_principal_variation(position, second);
}

TEST_CASE("an interrupted root is not stored at its unfinished depth", "[minimax][tt]") {
  const poe2::Position position;
  poe2::minimax::Search search;

  const poe2::engine::EngineResult result =
      search.run(position, timed_limits(std::chrono::milliseconds{10}), {});

  REQUIRE(result.depth > 0);
  REQUIRE(result.depth < poe2::kCellCount);
  const poe2::PositionKey root_key = poe2::canonicalize_position_key(position.key()).key;
  const std::optional<poe2::TranspositionEntry> root_entry =
      search.transposition_table().probe(root_key);
  if (!root_entry.has_value()) {
    FAIL("completed root iteration should remain cached");
    return;
  }
  REQUIRE(root_entry->value.depth == result.depth);
  REQUIRE(root_entry->value.bound == poe2::TranspositionBound::kExact);
}

TEST_CASE("a timed search that finishes its last depth returns the exact result",
          "[minimax][reductions]") {
  const poe2::Position position = position_where_reductions_miss_the_best_move();
  const poe2::minimax::SearchOptions options{.evaluator = poe2::minimax::Evaluator::kStatic};

  poe2::minimax::Search timed_search{options};
  const poe2::engine::EngineResult timed =
      timed_search.run(position, timed_limits(std::chrono::seconds{30}), {});
  REQUIRE(timed.depth == 9);
  REQUIRE(timed.score == 15);
  if (!timed.best_move.has_value()) {
    FAIL("expected a best move");
    return;
  }

  poe2::Position after_best_move = position;
  REQUIRE(after_best_move.play(timed.best_move->square));
  poe2::minimax::Search reply_search{options};
  const poe2::engine::EngineResult reply =
      reply_search.run(after_best_move, poe2::engine::EngineLimits{.depth = 8}, {});
  REQUIRE(reply.depth == 8);
  REQUIRE(reply.score == -15);
}

TEST_CASE("a search calls its result exact only when it searched the last depth in full",
          "[minimax][reductions][exact]") {
  const poe2::Position position = position_where_reductions_miss_the_best_move();
  const poe2::minimax::SearchOptions options{.evaluator = poe2::minimax::Evaluator::kStatic};

  poe2::minimax::Search timed_search{options};
  const poe2::engine::EngineResult timed =
      timed_search.run(position, timed_limits(std::chrono::seconds{30}), {});
  REQUIRE(timed.depth == 9);
  REQUIRE(timed.exact);

  poe2::minimax::Search depth_search{options};
  REQUIRE_FALSE(depth_search.run(position, poe2::engine::EngineLimits{.depth = 8}, {}).exact);
  REQUIRE(depth_search.run(position, poe2::engine::EngineLimits{.depth = 9}, {}).exact);
  // A depth beyond the end of the game stops at the end of the game.
  const poe2::engine::EngineResult beyond =
      depth_search.run(position, poe2::engine::EngineLimits{.depth = 49}, {});
  REQUIRE(beyond.depth == 9);
  REQUIRE(beyond.exact);

  poe2::minimax::Search finished_search{options};
  const poe2::engine::EngineResult finished =
      finished_search.run(position, node_limits(10'000'000), {});
  REQUIRE(finished.depth == 9);
  REQUIRE(finished.exact);
  poe2::minimax::Search cut_short_search{options};
  const poe2::engine::EngineResult cut_short =
      cut_short_search.run(position, node_limits(finished.nodes - 1), {});
  REQUIRE(cut_short.depth == 8);
  REQUIRE_FALSE(cut_short.exact);
}

TEST_CASE("a timed analysis reports its last depth as an estimate and then as exact",
          "[minimax][reductions][exact][analysis]") {
  const poe2::Position position = position_where_reductions_miss_the_best_move();
  const poe2::minimax::SearchOptions options{.evaluator = poe2::minimax::Evaluator::kStatic};

  for (const int multi_pv : {1, 3}) {
    INFO("lines: " << multi_pv);
    poe2::minimax::Search search{options};
    std::vector<poe2::minimax::AnalysisResult> updates;
    const poe2::minimax::AnalysisResult result = search.analyze(
        position, timed_limits(std::chrono::seconds{30}), multi_pv,
        [&updates](const poe2::minimax::AnalysisResult& update) { updates.push_back(update); });

    // Depths 1 to 9 with late moves reduced, then depth 9 with every move in full.
    REQUIRE(updates.size() == 10);
    for (std::size_t index = 0; index + 1 < updates.size(); ++index) {
      REQUIRE(updates[index].completed_depth == static_cast<int>(index) + 1);
      REQUIRE_FALSE(updates[index].exact);
    }
    REQUIRE(updates.back().completed_depth == 9);
    REQUIRE(updates.back().exact);
    REQUIRE(result == updates.back());
    REQUIRE(result.lines.size() == static_cast<std::size_t>(multi_pv));

    // Each line's score is what a search of every reply to the end of the game gives.
    for (const poe2::minimax::AnalysisLine& line : result.lines) {
      poe2::Position after_move = position;
      REQUIRE(after_move.play(line.move.square));
      poe2::minimax::Search reply_search{options};
      const poe2::engine::EngineResult reply =
          reply_search.run(after_move, poe2::engine::EngineLimits{.depth = 8}, {});
      REQUIRE(reply.exact);
      REQUIRE(reply.score == -line.score);
    }
  }
}

TEST_CASE("a timed analysis stopped inside the full search of its last depth is not called exact",
          "[minimax][reductions][exact][analysis]") {
  const poe2::Bitboard empty_squares =
      poe2::square_bit({0, 0}) | poe2::square_bit({0, 1}) | poe2::square_bit({0, 4}) |
      poe2::square_bit({0, 6}) | poe2::square_bit({1, 5}) | poe2::square_bit({1, 6}) |
      poe2::square_bit({2, 0}) | poe2::square_bit({2, 3}) | poe2::square_bit({2, 4}) |
      poe2::square_bit({2, 6}) | poe2::square_bit({5, 0}) | poe2::square_bit({6, 2});
  const poe2::Position position = position_with_empty_squares(empty_squares);

  for (const int line_count : {1, 3}) {
    INFO("lines: " << line_count);
    // A machine too slow to reach the last depth within the limit gets a longer one.
    bool reached_last_depth = false;
    for (std::chrono::milliseconds limit{50};
         !reached_last_depth && limit <= std::chrono::seconds{10}; limit *= 2) {
      const StalledAnalysis analysis = analyze_stalling_at_last_depth(position, line_count, limit);
      reached_last_depth = !analysis.reports.empty() &&
                           analysis.reports.back().completed_depth == analysis.last_depth;
      if (reached_last_depth) {
        REQUIRE_FALSE(analysis.reports.back().exact);
        REQUIRE_FALSE(analysis.result.exact);
        REQUIRE(analysis.result.completed_depth == analysis.last_depth);
        REQUIRE(analysis.result.lines == analysis.reports.back().lines);
      }
    }
    REQUIRE(reached_last_depth);
  }
}

TEST_CASE(
    "threads stopped inside the full search of the last depth call a result exact only "
    "when it is",
    "[minimax][reductions][exact][analysis][threads]") {
  const poe2::Bitboard empty_squares =
      poe2::square_bit({0, 0}) | poe2::square_bit({0, 1}) | poe2::square_bit({0, 4}) |
      poe2::square_bit({0, 6}) | poe2::square_bit({1, 5}) | poe2::square_bit({1, 6}) |
      poe2::square_bit({2, 0}) | poe2::square_bit({2, 3}) | poe2::square_bit({2, 4}) |
      poe2::square_bit({2, 6}) | poe2::square_bit({5, 0}) | poe2::square_bit({6, 2});
  const poe2::Position position = position_with_empty_squares(empty_squares);

  for (const int line_count : {1, 3}) {
    INFO("lines: " << line_count);
    bool reached_last_depth = false;
    for (std::chrono::milliseconds limit{50};
         !reached_last_depth && limit <= std::chrono::seconds{10}; limit *= 2) {
      const StalledAnalysis analysis =
          analyze_stalling_at_last_depth(position, line_count, limit, 4);
      reached_last_depth = !analysis.reports.empty() &&
                           analysis.reports.back().completed_depth == analysis.last_depth;
      if (!reached_last_depth) {
        continue;
      }
      REQUIRE(analysis.result.completed_depth == analysis.last_depth);
      REQUIRE(analysis.result.lines == analysis.reports.back().lines);
      // A helper may finish the full search while the calling thread waits, and the calling
      // thread may then finish it from the table. Then each line's score is what a search of
      // every reply to the end of the game gives.
      if (analysis.result.exact) {
        for (const poe2::minimax::AnalysisLine& line : analysis.result.lines) {
          poe2::Position after_move = position;
          REQUIRE(after_move.play(line.move.square));
          poe2::minimax::Search reply_search{poe2::minimax::SearchOptions{
              .hash_bytes = 4 * poe2::minimax::kMebibyte,
              .evaluator = poe2::minimax::Evaluator::kStatic,
          }};
          const poe2::engine::EngineResult reply = reply_search.run(
              after_move, poe2::engine::EngineLimits{.depth = poe2::kCellCount}, {});
          REQUIRE(reply.exact);
          REQUIRE(reply.score == -line.score);
        }
      }
    }
    REQUIRE(reached_last_depth);
  }
}

TEST_CASE("an exact result with the built-in net is the value of the game",
          "[minimax][exact][analysis]") {
  // Nine empty squares each: the net's search ends at depth 7 and resolves the last two
  // placements itself; the static search plays out all nine.
  const std::array<std::array<int, 9>, 3> empty_sets{{
      {8, 10, 16, 25, 28, 30, 33, 36, 37},
      {0, 3, 12, 19, 24, 31, 40, 44, 48},
      {5, 6, 13, 20, 22, 23, 29, 38, 45},
  }};
  for (const std::array<int, 9>& indices : empty_sets) {
    poe2::Bitboard empty_squares = 0;
    for (const int index : indices) {
      empty_squares |= poe2::Bitboard{1} << index;
    }
    const poe2::Position position = position_with_empty_squares(empty_squares);

    poe2::minimax::Search search;
    const poe2::minimax::AnalysisResult result =
        search.analyze(position, timed_limits(std::chrono::seconds{60}), 3);
    REQUIRE(result.completed_depth == 7);
    REQUIRE(result.exact);
    REQUIRE(result.lines.size() == 3);

    for (const poe2::minimax::AnalysisLine& line : result.lines) {
      poe2::Position after_move = position;
      REQUIRE(after_move.play(line.move.square));
      poe2::minimax::Search played_out{
          poe2::minimax::SearchOptions{.evaluator = poe2::minimax::Evaluator::kStatic}};
      const poe2::engine::EngineResult reply =
          played_out.run(after_move, poe2::engine::EngineLimits{.depth = 8}, {});
      REQUIRE(reply.exact);
      REQUIRE(reply.score == -line.score);
    }
  }
}

TEST_CASE("a depth-limited search takes no scores from an earlier timed search",
          "[minimax][reductions][tt]") {
  const poe2::Position position = position_after("d4 c3 e5 b2 f6 a1");
  const poe2::minimax::SearchOptions options{.evaluator = poe2::minimax::Evaluator::kStatic};

  poe2::minimax::Search search{options};
  const poe2::engine::EngineResult timed =
      search.run(position, timed_limits(std::chrono::milliseconds{30}), {});
  REQUIRE(timed.depth > 0);
  // The timed search left reduced scores at least this deep at the root.
  const poe2::engine::EngineLimits limits{.depth = std::min(timed.depth, 7)};
  const poe2::engine::EngineResult after_timed = search.run(position, limits, {});

  poe2::minimax::Search fresh{options};
  const poe2::engine::EngineResult expected = fresh.run(position, limits, {});

  REQUIRE(after_timed.depth == expected.depth);
  REQUIRE(after_timed.score == expected.score);
}

TEST_CASE("a node-limited search looks deeper than a plain search of the same size",
          "[minimax][reductions][nodes]") {
  const poe2::Position position = position_after("d4 c3 e5 b2 f6 a1");
  const poe2::minimax::SearchOptions options{.evaluator = poe2::minimax::Evaluator::kStatic};

  poe2::minimax::Search plain_search{options};
  const poe2::engine::EngineResult plain =
      plain_search.run(position, poe2::engine::EngineLimits{.depth = 4}, {});
  REQUIRE(plain.depth == 4);

  poe2::minimax::Search limited_search{options};
  const poe2::engine::EngineResult limited =
      limited_search.run(position, node_limits(plain.nodes), {});
  REQUIRE(limited.depth > plain.depth);
}

TEST_CASE("a node-limited search reports its last depth only from a full search",
          "[minimax][reductions][nodes]") {
  const poe2::Position position = position_where_reductions_miss_the_best_move();
  const poe2::minimax::SearchOptions options{.evaluator = poe2::minimax::Evaluator::kStatic};

  poe2::minimax::Search finished_search{options};
  const poe2::engine::EngineResult finished =
      finished_search.run(position, node_limits(10'000'000), {});
  REQUIRE(finished.depth == 9);
  REQUIRE(finished.score == 15);
  REQUIRE(finished.completed_nodes == finished.nodes);
  if (!finished.previous_iteration.has_value()) {
    FAIL("expected a previous iteration");
    return;
  }
  REQUIRE(finished.previous_iteration->depth == 8);

  // One node short of the full search of the last depth, a reduced search of that depth would
  // have fitted, and its result is not exact.
  poe2::minimax::Search cut_short_search{options};
  const poe2::engine::EngineResult cut_short =
      cut_short_search.run(position, node_limits(finished.nodes - 1), {});
  REQUIRE(cut_short.depth == 8);
}

TEST_CASE("node-limited search results are pinned to the node search version",
          "[minimax][nodes][version]") {
  // Opening books and their corrections are tied to kNodeSearchVersion. When a change makes a
  // search with a node limit return another result, this fails: raise the version in that
  // change and pin the new results. The evaluator needs no net, so a new built-in net does not
  // move them.
  REQUIRE(poe2::minimax::kNodeSearchVersion == 3);

  const auto require_result = [](const std::string& moves, std::string_view best_move,
                                 poe2::Score score, int depth) {
    INFO("after: " << moves);
    poe2::minimax::Search search{poe2::minimax::SearchOptions{
        .hash_bytes = 16 * poe2::minimax::kMebibyte,
        .evaluator = poe2::minimax::Evaluator::kTwoPlyClosure,
    }};
    const poe2::engine::EngineResult result =
        search.run(position_after(moves), node_limits(20'000), {});
    if (!result.best_move.has_value()) {
      FAIL("expected a best move");
      return;
    }
    CHECK(poe2::format_move(*result.best_move) == best_move);
    CHECK(result.score == score);
    CHECK(result.depth == depth);
  };
  require_result("", "d4", -9, 8);
  require_result("d4 c3 e5 b2 f6 a1", "e4", 7, 7);
  require_result("b2 c4 c7 f5 a1 b5 e3 g2 e6 f4 d4 d3 e2 e4 c2 c5", "e5", -15, 8);
  require_result(
      "e2 f3 e4 f7 c7 g1 b2 g6 g2 c1 e6 f1 d3 a4 d4 e5 d2 d5 c2 f2 c4 f5 f4 c5 b5 b4 "
      "d6 c6 e3 g5",
      "g4", 49, 9);
}

TEST_CASE("a depth limit keeps every move at full depth under a node limit",
          "[minimax][reductions][depth]") {
  const poe2::Position position = position_after("d4 c3 e5 b2 f6 a1");
  const poe2::minimax::SearchOptions options{.evaluator = poe2::minimax::Evaluator::kStatic};

  poe2::minimax::Search depth_search{options};
  const poe2::engine::EngineResult expected =
      depth_search.run(position, poe2::engine::EngineLimits{.depth = 5}, {});

  poe2::minimax::Search capped_search{options};
  const poe2::engine::EngineResult capped =
      capped_search.run(position, node_limits(10'000'000, 5), {});

  REQUIRE(capped.depth == 5);
  REQUIRE(capped.score == expected.score);
  REQUIRE(capped.best_move == expected.best_move);
  REQUIRE(capped.nodes == expected.nodes);
}

TEST_CASE("newgame clears cached entries while per-search counters reset", "[minimax][tt]") {
  const poe2::Bitboard empty_squares = poe2::square_bit({0, 1}) | poe2::square_bit({2, 5});
  const poe2::Position position = position_from_history(history_with_empty_squares(empty_squares));
  poe2::minimax::Search search{
      poe2::minimax::SearchOptions{.hash_bytes = poe2::minimax::kMebibyte, .use_symmetry = true}};

  SearchDiagnostics populated_diagnostics;
  static_cast<void>(run_with_diagnostics(search, position, std::chrono::milliseconds{100},
                                         populated_diagnostics));
  const std::size_t populated_entries = search.transposition_table().size();
  REQUIRE(populated_entries > 0);

  const poe2::Position full_position = position_with_empty_squares(0);
  SearchDiagnostics idle_diagnostics;
  static_cast<void>(
      run_with_diagnostics(search, full_position, std::chrono::milliseconds{10}, idle_diagnostics));
  REQUIRE(idle_diagnostics.tt_probes == 0);
  REQUIRE(idle_diagnostics.tt_hits == 0);
  REQUIRE(idle_diagnostics.tt_cutoffs == 0);
  REQUIRE(idle_diagnostics.alpha_beta_cutoffs == 0);
  REQUIRE(idle_diagnostics.tt_stores == 0);
  REQUIRE(idle_diagnostics.symmetry_prunes == 0);
  REQUIRE(idle_diagnostics.move_order_evaluations == 0);
  REQUIRE(idle_diagnostics.history_updates == 0);
  REQUIRE(idle_diagnostics.history_maluses == 0);
  REQUIRE(idle_diagnostics.hash_entries == populated_entries);

  search.new_game();
  REQUIRE(search.transposition_table().empty());
  REQUIRE(search.transposition_table().capacity() == idle_diagnostics.hash_capacity);

  SearchDiagnostics cleared_diagnostics;
  static_cast<void>(run_with_diagnostics(search, full_position, std::chrono::milliseconds{10},
                                         cleared_diagnostics));
  REQUIRE(cleared_diagnostics.hash_entries == 0);
}

TEST_CASE("collision-broken cached principal variations remain legal prefixes", "[minimax][tt]") {
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = 64,
      .use_symmetry = true,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};
  REQUIRE(search.transposition_table().capacity() == 2);
  REQUIRE(search.transposition_table().storage_bytes() == 64);

  const poe2::Bitboard empty_squares = poe2::square_bit({0, 1}) | poe2::square_bit({2, 5}) |
                                       poe2::square_bit({4, 0}) | poe2::square_bit({5, 3});
  const poe2::Position position = position_from_history(history_with_empty_squares(empty_squares));
  const poe2::engine::EngineResult result =
      search.run(position, timed_limits(std::chrono::milliseconds{100}), {});

  REQUIRE(result.depth == 4);
  REQUIRE(result.principal_variation.size() < 4);
  require_legal_principal_variation(position, result);
}

TEST_CASE("single-PV analysis exactly preserves the native search result",
          "[minimax][analysis][multipv][parity]") {
  const poe2::Position position;
  const poe2::minimax::SearchOptions options{
      .hash_bytes = poe2::minimax::kMebibyte,
      .use_symmetry = true,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  };
  poe2::minimax::Search native_search{options};
  poe2::minimax::Search analysis_search{options};
  poe2::minimax::Search streamed_search{options};
  const poe2::engine::EngineLimits limits = timed_limits(std::chrono::seconds{5}, 3);

  const poe2::engine::EngineResult native = native_search.run(position, limits, {});
  const poe2::minimax::AnalysisResult analysis = analysis_search.analyze(position, limits, 1);
  std::vector<poe2::minimax::AnalysisResult> updates;
  const poe2::minimax::AnalysisResult streamed = streamed_search.analyze(
      position, limits, 1,
      [&updates](const poe2::minimax::AnalysisResult& update) { updates.push_back(update); });

  REQUIRE(analysis.completed_depth == native.depth);
  REQUIRE(analysis.nodes == native.nodes);
  REQUIRE(analysis.lines.size() == 1);
  REQUIRE(analysis.lines.front().rank == 1);
  REQUIRE(analysis.lines.front().move == native.best_move);
  REQUIRE(analysis.lines.front().score == native.score);
  REQUIRE(analysis.lines.front().principal_variation == native.principal_variation);
  require_legal_analysis_line(position, analysis.lines.front(), analysis.completed_depth);
  REQUIRE(streamed == analysis);
  REQUIRE(updates.size() == 3);
  for (std::size_t index = 0; index < updates.size(); ++index) {
    REQUIRE(updates[index].completed_depth == static_cast<int>(index) + 1);
    if (index > 0) {
      REQUIRE(updates[index - 1].nodes < updates[index].nodes);
    }
  }
}

TEST_CASE("fixed-depth Multi-PV matches a root oracle and survives a warm root entry",
          "[minimax][analysis][multipv][oracle][tt]") {
  const poe2::Bitboard empty_squares = poe2::square_bit({0, 0}) | poe2::square_bit({1, 2}) |
                                       poe2::square_bit({2, 5}) | poe2::square_bit({4, 1}) |
                                       poe2::square_bit({5, 4}) | poe2::square_bit({6, 6});
  const poe2::Position position = position_with_empty_squares(empty_squares);
  const int depth = 3;
  const std::vector<RootGroupOracleLine> oracle = root_group_oracle(position, depth);
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = poe2::minimax::kMebibyte,
      .use_symmetry = true,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};

  const poe2::engine::EngineLimits limits = timed_limits(std::chrono::seconds{5}, depth);
  const poe2::engine::EngineResult warmup = search.run(position, limits, {});
  REQUIRE(warmup.depth == depth);
  const poe2::minimax::AnalysisResult result = search.analyze(position, limits, 5);

  REQUIRE(result.completed_depth == depth);
  REQUIRE(result.lines.size() == std::min<std::size_t>(5, oracle.size()));
  std::vector<poe2::PositionKey> returned_keys;
  for (std::size_t index = 0; index < result.lines.size(); ++index) {
    const poe2::minimax::AnalysisLine& line = result.lines[index];
    REQUIRE(line.rank == static_cast<int>(index) + 1);
    require_legal_analysis_line(position, line, depth);
    if (index > 0) {
      REQUIRE(result.lines[index - 1].score >= line.score);
    }

    const poe2::PositionKey key = canonical_successor_key(position, line.move);
    REQUIRE(std::find(returned_keys.begin(), returned_keys.end(), key) == returned_keys.end());
    returned_keys.push_back(key);
    const auto expected = std::find_if(
        oracle.begin(), oracle.end(),
        [key](const RootGroupOracleLine& candidate) { return candidate.canonical_key == key; });
    REQUIRE(expected != oracle.end());
    REQUIRE(line.score == expected->value);

    poe2::Bitboard returned_moves = 0;
    for (const poe2::Move equivalent : line.equivalent_moves) {
      returned_moves |= poe2::square_bit(equivalent.square);
    }
    REQUIRE(returned_moves == expected->moves);
  }

  const poe2::minimax::AnalysisResult repeated = search.analyze(position, limits, 5);
  REQUIRE(repeated.completed_depth == result.completed_depth);
  REQUIRE(repeated.lines == result.lines);
  REQUIRE(repeated.nodes <= result.nodes);
}

TEST_CASE("a search after a multi-line analysis of the same position returns its own result",
          "[minimax][analysis][multipv][tt][exact]") {
  const poe2::Bitboard empty_squares = poe2::square_bit({0, 4}) | poe2::square_bit({1, 1}) |
                                       poe2::square_bit({3, 3}) | poe2::square_bit({3, 4}) |
                                       poe2::square_bit({5, 3}) | poe2::square_bit({5, 4});
  const poe2::Position position = position_with_empty_squares(empty_squares);

  poe2::minimax::Search fresh_search;
  const poe2::engine::EngineLimits limits{.depth = fresh_search.terminal_depth(position)};
  const poe2::engine::EngineResult expected = fresh_search.run(position, limits, {});
  REQUIRE(expected.exact);

  poe2::minimax::Search search;
  const poe2::minimax::AnalysisResult analysis = search.analyze(position, limits, 3);
  REQUIRE(analysis.lines.size() == 3);
  // Each later line is searched with the earlier lines' moves left out, so a table entry for the
  // root from such a search would hold that line's score, not the position's.
  REQUIRE(analysis.lines.back().score < analysis.lines.front().score);

  const poe2::engine::EngineResult after = search.run(position, limits, {});
  REQUIRE(after.exact);
  REQUIRE(after.score == expected.score);
}

TEST_CASE("a search takes from one thread to the most threads", "[minimax][threads]") {
  REQUIRE_THROWS_AS(poe2::minimax::Search{poe2::minimax::SearchOptions{.threads = 0}},
                    std::invalid_argument);
  REQUIRE_THROWS_AS(poe2::minimax::Search{poe2::minimax::SearchOptions{
                        .threads = poe2::minimax::kMaximumSearchThreads + 1}},
                    std::invalid_argument);
  const poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = 0, .threads = poe2::minimax::kMaximumSearchThreads}};
  REQUIRE(search.threads() == poe2::minimax::kMaximumSearchThreads);
}

TEST_CASE("a search with a node limit runs on one thread whatever the threads asked for",
          "[minimax][threads][nodes]") {
  const poe2::minimax::SearchOptions options{.hash_bytes = 16 * poe2::minimax::kMebibyte};
  poe2::minimax::SearchOptions threaded_options = options;
  threaded_options.threads = 4;
  const std::vector<poe2::engine::EngineLimits> limits{
      node_limits(5'000),
      poe2::engine::EngineLimits{.move_time = std::chrono::seconds{60}, .nodes = 5'000},
  };

  for (const std::string moves : {"", "d4 c3 e5 b2 f6 a1"}) {
    INFO("after: " << moves);
    const poe2::Position position = position_after(moves);
    // Both engines play the same searches, so their tables stay the same.
    poe2::minimax::Search one_thread{options};
    poe2::minimax::Search four_threads{threaded_options};
    for (const poe2::engine::EngineLimits& limit : limits) {
      std::string expected_diagnostics;
      std::string diagnostics;
      const poe2::engine::EngineResult expected = one_thread.run(
          position, limit, [&](std::string_view text) { expected_diagnostics = text; });
      const poe2::engine::EngineResult result =
          four_threads.run(position, limit, [&](std::string_view text) { diagnostics = text; });

      REQUIRE(result.best_move == expected.best_move);
      REQUIRE(result.score == expected.score);
      REQUIRE(result.depth == expected.depth);
      REQUIRE(result.exact == expected.exact);
      REQUIRE(result.nodes == expected.nodes);
      REQUIRE(result.completed_nodes == expected.completed_nodes);
      REQUIRE(result.principal_variation == expected.principal_variation);
      REQUIRE(diagnostics == expected_diagnostics);
      REQUIRE(parse_diagnostics(diagnostics).threads == 1);

      REQUIRE(four_threads.analyze(position, limit, 3) == one_thread.analyze(position, limit, 3));
    }
  }
}

TEST_CASE("a search with no table runs on one thread", "[minimax][threads][tt]") {
  const poe2::Position position = position_after("d4 c3 e5 b2 f6 a1");
  poe2::minimax::Search one_thread{poe2::minimax::SearchOptions{
      .hash_bytes = 0, .evaluator = poe2::minimax::Evaluator::kStatic}};
  poe2::minimax::Search four_threads{poe2::minimax::SearchOptions{
      .hash_bytes = 0, .evaluator = poe2::minimax::Evaluator::kStatic, .threads = 4}};

  std::string expected_diagnostics;
  std::string diagnostics;
  const poe2::engine::EngineResult expected =
      one_thread.run(position, poe2::engine::EngineLimits{.depth = 4},
                     [&](std::string_view text) { expected_diagnostics = text; });
  const poe2::engine::EngineResult result =
      four_threads.run(position, poe2::engine::EngineLimits{.depth = 4},
                       [&](std::string_view text) { diagnostics = text; });

  REQUIRE(result.best_move == expected.best_move);
  REQUIRE(result.score == expected.score);
  REQUIRE(result.nodes == expected.nodes);
  REQUIRE(diagnostics == expected_diagnostics);
  REQUIRE(parse_diagnostics(diagnostics).threads == 1);
}

TEST_CASE("threads that search together reach the result of perfect play",
          "[minimax][threads][exact][reductions]") {
  const poe2::Position position = position_where_reductions_miss_the_best_move();
  for (const int threads : {2, 4, poe2::minimax::kMaximumSearchThreads}) {
    for (int repeat = 0; repeat < 10; ++repeat) {
      CAPTURE(threads, repeat);
      poe2::minimax::Search search{poe2::minimax::SearchOptions{
          .evaluator = poe2::minimax::Evaluator::kStatic, .threads = threads}};
      std::string diagnostics;
      const poe2::engine::EngineResult timed =
          search.run(position, timed_limits(std::chrono::seconds{30}),
                     [&](std::string_view text) { diagnostics = text; });
      REQUIRE(parse_diagnostics(diagnostics).threads == static_cast<std::uint64_t>(threads));
      REQUIRE(timed.depth == 9);
      REQUIRE(timed.exact);
      REQUIRE(timed.score == 15);
      require_legal_principal_variation(position, timed);

      // Depth limits search every move in full, on the table the timed search left.
      const poe2::engine::EngineResult shallow =
          search.run(position, poe2::engine::EngineLimits{.depth = 8}, {});
      REQUIRE(shallow.depth == 8);
      REQUIRE_FALSE(shallow.exact);
      const poe2::engine::EngineResult full =
          search.run(position, poe2::engine::EngineLimits{.depth = 9}, {});
      REQUIRE(full.exact);
      REQUIRE(full.score == 15);
    }
  }
}

TEST_CASE("threads that search together share out the moves of a node", "[minimax][threads]") {
  // A full search to depth 6 has thousands of nodes deep enough to share out, which the threads
  // reach together, so some thread finds a move another is searching even on one processor.
  const poe2::Position position = position_after("d4 c3 e5 b2 f6 a1");
  const poe2::engine::EngineLimits limits{.depth = 6};
  for (const int threads : {1, 2, 4}) {
    CAPTURE(threads);
    poe2::minimax::Search search{poe2::minimax::SearchOptions{
        .evaluator = poe2::minimax::Evaluator::kStatic, .threads = threads}};
    std::string text;
    static_cast<void>(
        search.run(position, limits, [&text](std::string_view line) { text = line; }));
    const SearchDiagnostics diagnostics = parse_diagnostics(text);
    REQUIRE(diagnostics.threads == static_cast<std::uint64_t>(threads));
    if (threads == 1) {
      REQUIRE(diagnostics.deferred_moves == 0);
    } else {
      REQUIRE(diagnostics.deferred_moves > 0);
    }
  }
}

TEST_CASE("threads that search together start after the calling thread's first depth",
          "[minimax][threads][analysis]") {
  // Starting the other threads can take longer than a very short search, so the calling thread
  // searches its first depth alone. On a fresh engine that depth is then the one-thread search's,
  // and its report counts no other thread's positions.
  const poe2::Position position = position_after("d4 c3 e5 b2 f6 a1");
  const auto first_depth_nodes = [&position](int threads, int line_count) {
    poe2::minimax::Search search{poe2::minimax::SearchOptions{
        .evaluator = poe2::minimax::Evaluator::kStatic, .threads = threads}};
    std::uint64_t nodes = 0;
    static_cast<void>(search.analyze(position, poe2::engine::EngineLimits{.depth = 3}, line_count,
                                     [&nodes](const poe2::minimax::AnalysisResult& report) {
                                       if (report.completed_depth == 1) {
                                         nodes = report.nodes;
                                       }
                                     }));
    return nodes;
  };

  for (const int line_count : {1, 3}) {
    const std::uint64_t one_thread = first_depth_nodes(1, line_count);
    REQUIRE(one_thread > 0);
    for (int repeat = 0; repeat < 10; ++repeat) {
      CAPTURE(line_count, repeat);
      REQUIRE(first_depth_nodes(poe2::minimax::kMaximumSearchThreads, line_count) == one_thread);
    }
  }
}

TEST_CASE("an analysis by threads that search together reports from the calling thread",
          "[minimax][threads][exact][analysis]") {
  // Nine empty squares each: with the built-in net the last depth is 7.
  const std::array<std::array<int, 9>, 3> empty_sets{{
      {8, 10, 16, 25, 28, 30, 33, 36, 37},
      {0, 3, 12, 19, 24, 31, 40, 44, 48},
      {5, 6, 13, 20, 22, 23, 29, 38, 45},
  }};
  const std::thread::id calling_thread = std::this_thread::get_id();
  for (const std::array<int, 9>& indices : empty_sets) {
    poe2::Bitboard empty_squares = 0;
    for (const int index : indices) {
      empty_squares |= poe2::Bitboard{1} << index;
    }
    const poe2::Position position = position_with_empty_squares(empty_squares);

    for (const int threads : {2, 4}) {
      for (const int line_count : {1, 3}) {
        CAPTURE(indices, threads, line_count);
        poe2::minimax::Search search{poe2::minimax::SearchOptions{.threads = threads}};
        std::vector<poe2::minimax::AnalysisResult> reports;
        bool reported_from_calling_thread = true;
        const poe2::minimax::AnalysisResult result = search.analyze(
            position, timed_limits(std::chrono::seconds{60}), line_count,
            [&](const poe2::minimax::AnalysisResult& report) {
              reported_from_calling_thread =
                  reported_from_calling_thread && std::this_thread::get_id() == calling_thread;
              reports.push_back(report);
            });

        REQUIRE(reported_from_calling_thread);
        // Depths 1 to 7 with late moves reduced, then depth 7 with every move in full.
        REQUIRE(reports.size() == 8);
        for (std::size_t index = 0; index + 1 < reports.size(); ++index) {
          REQUIRE(reports[index].completed_depth == static_cast<int>(index) + 1);
          REQUIRE_FALSE(reports[index].exact);
          REQUIRE(reports[index].nodes <= reports[index + 1].nodes);
        }
        REQUIRE(reports.back().exact);
        REQUIRE(result.lines == reports.back().lines);
        REQUIRE(result.exact);
        REQUIRE(result.completed_depth == 7);
        REQUIRE(result.nodes >= reports.back().nodes);
        REQUIRE(result.lines.size() == static_cast<std::size_t>(line_count));

        for (const poe2::minimax::AnalysisLine& line : result.lines) {
          require_legal_analysis_line(position, line, result.completed_depth);
          poe2::Position after_move = position;
          REQUIRE(after_move.play(line.move.square));
          poe2::minimax::Search played_out{
              poe2::minimax::SearchOptions{.evaluator = poe2::minimax::Evaluator::kStatic}};
          const poe2::engine::EngineResult reply =
              played_out.run(after_move, poe2::engine::EngineLimits{.depth = 8}, {});
          REQUIRE(reply.exact);
          REQUIRE(reply.score == -line.score);
        }
      }
    }
  }
}

TEST_CASE("threads that search after a multi-line analysis return the position's own result",
          "[minimax][threads][analysis][multipv][tt][exact]") {
  const poe2::Bitboard empty_squares = poe2::square_bit({0, 4}) | poe2::square_bit({1, 1}) |
                                       poe2::square_bit({3, 3}) | poe2::square_bit({3, 4}) |
                                       poe2::square_bit({5, 3}) | poe2::square_bit({5, 4});
  const poe2::Position position = position_with_empty_squares(empty_squares);

  poe2::minimax::Search fresh_search;
  const poe2::engine::EngineLimits limits{.depth = fresh_search.terminal_depth(position)};
  const poe2::engine::EngineResult expected = fresh_search.run(position, limits, {});
  REQUIRE(expected.exact);

  for (int repeat = 0; repeat < 5; ++repeat) {
    CAPTURE(repeat);
    poe2::minimax::Search search{poe2::minimax::SearchOptions{.threads = 4}};
    const poe2::minimax::AnalysisResult analysis = search.analyze(position, limits, 3);
    REQUIRE(analysis.lines.size() == 3);
    REQUIRE(analysis.lines.back().score < analysis.lines.front().score);

    const poe2::engine::EngineResult after = search.run(position, limits, {});
    REQUIRE(after.exact);
    REQUIRE(after.score == expected.score);
  }
}

TEST_CASE("the table counts the entries threads that search together put in it",
          "[minimax][threads][tt]") {
  poe2::minimax::Search search{
      poe2::minimax::SearchOptions{.hash_bytes = poe2::minimax::kMebibyte, .threads = 4}};
  SearchDiagnostics diagnostics;
  static_cast<void>(
      run_with_diagnostics(search, poe2::Position{}, std::chrono::milliseconds{50}, diagnostics));

  const poe2::TranspositionTable& table = search.transposition_table();
  REQUIRE(diagnostics.threads == 4);
  REQUIRE(diagnostics.hash_entries == table.size());
  REQUIRE_FALSE(table.empty());
  REQUIRE(table.size() <= table.capacity());
  REQUIRE(diagnostics.tt_stores >= diagnostics.hash_entries);

  search.new_game();
  REQUIRE(search.transposition_table().empty());
}

namespace {

// A table of 512 buckets, which the searches below fill.
constexpr std::size_t kSmallTableBytes = std::size_t{32} * 1024;

// Searches 256 times from roots with Player Two's stone on d4, which every symmetry keeps in
// place, so that no position they reach is reached by a root with Player One's stone there. The
// first search fills the table and leaves history scores. The others, all of one position with one
// empty square, leave nearly all of its entries in place and halve its history scores only once,
// for the search after them, which is the first to come round to the first one's search number.
void search_roots_with_player_two_on_d4(poe2::minimax::Search& search) {
  static_cast<void>(search.run(position_after("a1 d4 b2"), node_limits(20'000), {}));
  REQUIRE(search.transposition_table().size() == search.transposition_table().capacity());
  // With the empty square before d4, d4 is the 24th stone placed, which is Player Two's.
  const poe2::Position one_empty_square = position_with_empty_squares(poe2::Bitboard{1} << 5);
  for (int index = 0; index < 255; ++index) {
    static_cast<void>(search.run(one_empty_square, poe2::engine::EngineLimits{.depth = 1}, {}));
  }
}

struct ReuseCase {
  std::string_view name;
  poe2::Position position;
  poe2::engine::EngineLimits limits;
  bool exact = false;
};

// Positions with Player One's stone on d4: one after eight moves, and one with 11 empty squares,
// which a timed search finishes, reductions and all.
[[nodiscard]] std::vector<ReuseCase> positions_with_player_one_on_d4() {
  const poe2::Position middle = position_after("d4 c3 e5 b2 f6 a1 g2 b6");
  poe2::Bitboard empty_squares = 0;
  for (const int index : {26, 29, 31, 33, 36, 38, 40, 41, 43, 45, 47}) {
    empty_squares |= poe2::Bitboard{1} << index;
  }
  const poe2::Position late = position_with_empty_squares(empty_squares);
  return {
      {.name = "depth", .position = middle, .limits = poe2::engine::EngineLimits{.depth = 4}},
      {.name = "nodes", .position = middle, .limits = node_limits(30'000)},
      {.name = "exact",
       .position = late,
       .limits = timed_limits(std::chrono::seconds{120}),
       .exact = true},
  };
}

}  // namespace

TEST_CASE("a search whose root reaches nothing earlier searches left searches as a new engine",
          "[minimax][tt][reuse]") {
  const poe2::minimax::SearchOptions options{.hash_bytes = kSmallTableBytes,
                                             .evaluator = poe2::minimax::Evaluator::kStatic};
  for (const ReuseCase& reuse_case : positions_with_player_one_on_d4()) {
    for (const int lines : {1, 2}) {
      INFO(reuse_case.name << ", lines " << lines);
      poe2::minimax::Search fresh{options};
      const poe2::minimax::AnalysisResult expected =
          fresh.analyze(reuse_case.position, reuse_case.limits, lines);
      REQUIRE(expected.lines.size() == static_cast<std::size_t>(lines));
      REQUIRE(expected.exact == reuse_case.exact);

      poe2::minimax::Search reused{options};
      search_roots_with_player_two_on_d4(reused);
      REQUIRE(reused.analyze(reuse_case.position, reuse_case.limits, lines) == expected);
    }
  }
}

TEST_CASE("a search after newgame searches as a new engine", "[minimax][tt][reuse]") {
  const poe2::minimax::SearchOptions options{.hash_bytes = kSmallTableBytes,
                                             .evaluator = poe2::minimax::Evaluator::kStatic};
  for (const ReuseCase& reuse_case : positions_with_player_one_on_d4()) {
    for (const int lines : {1, 2}) {
      INFO(reuse_case.name << ", lines " << lines);
      poe2::minimax::Search fresh{options};
      const poe2::minimax::AnalysisResult expected =
          fresh.analyze(reuse_case.position, reuse_case.limits, lines);

      poe2::minimax::Search search{options};
      search_roots_with_player_two_on_d4(search);
      static_cast<void>(search.analyze(reuse_case.position, node_limits(5'000), 3));
      search.new_game();
      REQUIRE(search.analyze(reuse_case.position, reuse_case.limits, lines) == expected);
    }
  }
}

TEST_CASE("symmetric placements share ranks while equal unrelated groups remain separate",
          "[minimax][analysis][multipv][symmetry]") {
  const poe2::Position position;
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = 0,
      .use_symmetry = false,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};
  const poe2::minimax::AnalysisResult result =
      search.analyze(position, timed_limits(std::chrono::seconds{5}, 1), 5);

  REQUIRE(result.completed_depth == 1);
  REQUIRE(result.lines.size() == 5);
  std::size_t physical_move_count = 0;
  std::vector<poe2::PositionKey> keys;
  for (const poe2::minimax::AnalysisLine& line : result.lines) {
    REQUIRE(line.score == result.lines.front().score);
    require_legal_analysis_line(position, line, 1);
    physical_move_count += line.equivalent_moves.size();
    const poe2::PositionKey key = canonical_successor_key(position, line.move);
    REQUIRE(std::find(keys.begin(), keys.end(), key) == keys.end());
    keys.push_back(key);
  }
  REQUIRE(physical_move_count > result.lines.size());
}

TEST_CASE("Multi-PV returns fewer lines when fewer successor groups exist",
          "[minimax][analysis][multipv][terminal]") {
  const poe2::Position position = position_with_empty_squares(poe2::square_bit({3, 4}));
  poe2::minimax::Search search;
  const poe2::minimax::AnalysisResult result =
      search.analyze(position, timed_limits(std::chrono::seconds{5}), 5);

  REQUIRE(result.completed_depth == 1);
  REQUIRE(result.lines.size() == 1);
  REQUIRE(result.lines.front().equivalent_moves == std::vector<poe2::Move>{{.square = {3, 4}}});
  require_legal_analysis_line(position, result.lines.front(), 1);
}

TEST_CASE(
    "Multi-PV progress contains only complete common depths and keeps incomplete work private",
    "[minimax][analysis][multipv][progress][timeout]") {
  // Break all symmetries so the second depth crosses a 256-node clock check.
  const poe2::Position position = position_after("b1");
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = poe2::minimax::kMebibyte,
      .use_symmetry = true,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};
  std::vector<poe2::minimax::AnalysisResult> updates;
  const poe2::minimax::AnalysisResult result =
      search.analyze(position, timed_limits(std::chrono::milliseconds{100}, 6), 5,
                     [&updates](const poe2::minimax::AnalysisResult& update) {
                       updates.push_back(update);
                       if (update.completed_depth == 1) {
                         std::this_thread::sleep_for(std::chrono::milliseconds{150});
                       }
                     });

  REQUIRE(updates.size() == 1);
  REQUIRE(updates.front().completed_depth == 1);
  REQUIRE(updates.front().lines.size() == 5);
  REQUIRE(result.completed_depth == updates.front().completed_depth);
  REQUIRE(result.lines == updates.front().lines);
  REQUIRE(result.nodes > updates.front().nodes);
}

TEST_CASE("pattern/gain search keeps residual fractions", "[minimax][pattern-gain][fixed-point]") {
  struct Candidate {
    int move_index = 0;
    poe2::Score gain = 0;
    poe2::minimax::FixedEvaluation value = 0;
  };

  poe2::Position fixture;
  Candidate expected;
  bool found_fixture = false;
  for (std::uint32_t seed = 1; seed <= 64 && !found_fixture; ++seed) {
    std::vector<int> move_order(poe2::kCellCount);
    std::iota(move_order.begin(), move_order.end(), 0);
    std::mt19937 generator(seed);
    std::shuffle(move_order.begin(), move_order.end(), generator);

    for (int ply_count = 4; ply_count <= 36 && !found_fixture; ++ply_count) {
      poe2::Position position;
      for (int ply = 0; ply < ply_count; ++ply) {
        REQUIRE(position.play(poe2::square_from_index(move_order[static_cast<std::size_t>(ply)])));
      }

      std::vector<Candidate> candidates;
      poe2::Bitboard moves = position.legal_moves();
      while (moves != 0) {
        const int move_index = std::countr_zero(moves);
        moves &= moves - poe2::Bitboard{1};
        poe2::Position child = position;
        poe2::MoveUndo undo;
        REQUIRE(child.make_move(poe2::square_from_index(move_index), undo));
        candidates.push_back(Candidate{
            .move_index = move_index,
            .gain = position.score_gain_unchecked(position.side_to_move(), move_index),
            .value = -poe2::minimax::evaluate_pattern_gain_fixed(child),
        });
      }
      std::stable_sort(
          candidates.begin(), candidates.end(),
          [](const Candidate& left, const Candidate& right) { return left.gain > right.gain; });

      const auto fixed_best = std::max_element(
          candidates.begin(), candidates.end(),
          [](const Candidate& left, const Candidate& right) { return left.value < right.value; });
      REQUIRE(fixed_best != candidates.end());
      if (std::count_if(candidates.begin(), candidates.end(), [&](const Candidate& candidate) {
            return candidate.value == fixed_best->value;
          }) != 1) {
        continue;
      }

      const poe2::Score rounded_best =
          poe2::minimax::round_pattern_gain_evaluation(fixed_best->value);
      const bool earlier_rounded_tie =
          std::any_of(candidates.begin(), fixed_best, [&](const Candidate& candidate) {
            return candidate.value < fixed_best->value &&
                   poe2::minimax::round_pattern_gain_evaluation(candidate.value) == rounded_best;
          });
      if (earlier_rounded_tie) {
        fixture = position;
        expected = *fixed_best;
        found_fixture = true;
      }
    }
  }

  REQUIRE(found_fixture);
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = 0,
      .use_symmetry = false,
      .evaluator = poe2::minimax::Evaluator::kPatternGain,
  }};
  const poe2::engine::EngineResult result =
      search.run(fixture, poe2::engine::EngineLimits{.depth = 1}, {});

  REQUIRE(result.best_move == poe2::Move{.square = poe2::square_from_index(expected.move_index)});
  REQUIRE(result.score == poe2::minimax::round_pattern_gain_evaluation(expected.value));
}

namespace {

[[nodiscard]] poe2::minimax::FixedEvaluation pattern_gain_minimax(
    poe2::Position& position, int depth, const poe2::minimax::PatternGainTables& tables) {
  poe2::Bitboard moves = position.legal_moves();
  if (depth == 0 || moves == 0) {
    return poe2::minimax::evaluate_pattern_gain_fixed(position, tables);
  }

  poe2::minimax::FixedEvaluation best = std::numeric_limits<poe2::minimax::FixedEvaluation>::min();
  while (moves != 0) {
    const int move_index = std::countr_zero(moves);
    moves &= moves - poe2::Bitboard{1};
    poe2::MoveUndo undo;
    position.make_move_unchecked(move_index, undo);
    best = std::max(best, -pattern_gain_minimax(position, depth - 1, tables));
    position.unmake_move(undo);
  }
  return best;
}

void require_search_equals_scratch_minimax(const std::shared_ptr<const poe2::minimax::Net>& net) {
  for (const std::uint32_t seed : {1U, 2U, 3U}) {
    std::vector<int> move_order(poe2::kCellCount);
    std::iota(move_order.begin(), move_order.end(), 0);
    std::mt19937 generator(seed);
    std::shuffle(move_order.begin(), move_order.end(), generator);

    for (const int ply_count : {5, 16, 27, 38, 44}) {
      poe2::Position position;
      for (int ply = 0; ply < ply_count; ++ply) {
        REQUIRE(position.play(poe2::square_from_index(move_order[static_cast<std::size_t>(ply)])));
      }
      const int depth = 3;
      poe2::Position scratch = position;
      const poe2::Score expected = poe2::minimax::round_pattern_gain_evaluation(
          pattern_gain_minimax(scratch, depth, net->pattern_gain()));

      for (const bool production : {false, true}) {
        poe2::minimax::Search search{poe2::minimax::SearchOptions{
            .hash_bytes = production ? poe2::minimax::kMebibyte : 0,
            .use_symmetry = production,
            .evaluator = poe2::minimax::Evaluator::kPatternGain,
            .net = net,
        }};
        const poe2::engine::EngineResult result =
            search.run(position, poe2::engine::EngineLimits{.depth = depth}, {});

        CAPTURE(net->design(), seed, ply_count, production);
        REQUIRE(result.depth == depth);
        REQUIRE(result.score == expected);
      }
    }
  }
}

}  // namespace

TEST_CASE("pattern/gain search equals minimax over evaluations made from scratch",
          "[minimax][pattern-gain][incremental]") {
  // The built-in net has either design, so the reference nets are what cover both.
  const std::filesystem::path fixtures =
      std::filesystem::path{POE2_SOURCE_DIR} / "tests" / "fixtures" / "nets";
  require_search_equals_scratch_minimax(poe2::minimax::default_net());
  for (const std::string_view design :
       {poe2::minimax::kPatternGainDesign, poe2::minimax::kPatternGainLayerDesign}) {
    require_search_equals_scratch_minimax(
        poe2::minimax::load_net_file(fixtures / std::string{design} / "reference.poe2net"));
  }
}
