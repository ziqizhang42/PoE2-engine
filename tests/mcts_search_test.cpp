#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "poe2/engine.hpp"
#include "poe2/mcts/net.hpp"
#include "poe2/mcts/search.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/move.hpp"

namespace {

using poe2::Bitboard;
using poe2::Position;
using poe2::Score;
using poe2::engine::EngineLimits;
using poe2::mcts::Objective;
using poe2::mcts::PuctGraphReport;
using poe2::mcts::PuctLayout;
using poe2::mcts::Search;
using poe2::mcts::SearchOptions;
using poe2::mcts::SearchResult;
using poe2::mcts::Value;

constexpr std::initializer_list<Value> kValues{Value::kPlayout, Value::kNet};

// Each search of these starts a new tree, so that a test can search one position again.
[[nodiscard]] SearchOptions small_tree(Objective objective = Objective::kWin,
                                       Value value = Value::kNet) {
  return SearchOptions{.objective = objective,
                       .value = value,
                       .tree_bytes = poe2::mcts::kMebibyte,
                       .tree_reuse = false};
}

[[nodiscard]] Position position_after(std::initializer_list<std::string_view> moves) {
  Position position;
  for (const std::string_view text : moves) {
    const std::optional<poe2::Move> move = poe2::parse_move(text);
    REQUIRE(move.has_value());
    const bool played = move.has_value() && position.play(move->square);
    REQUIRE(played);
  }
  return position;
}

[[nodiscard]] int nth_square(Bitboard squares, std::uint64_t skip) {
  for (; skip > 0; --skip) {
    squares &= squares - 1;
  }
  return std::countr_zero(squares);
}

[[nodiscard]] Position random_position(std::uint64_t seed, int stones) {
  std::mt19937_64 random{seed};
  Position position;
  while (position.ply() < stones) {
    const Bitboard legal_moves = position.legal_moves();
    const auto choices = static_cast<std::uint64_t>(std::popcount(legal_moves));
    const bool played =
        position.play(poe2::square_from_index(nth_square(legal_moves, random() % choices)));
    REQUIRE(played);
  }
  return position;
}

[[nodiscard]] Score player_one_margin(const Position& position) {
  const poe2::ScoreByPlayer scores = position.scores();
  return 2 * (scores.player_one - scores.player_two) - poe2::kStandardHandicapHalfPoints;
}

// The final margin for the side to move under perfect play by both sides.
[[nodiscard]] Score exact_margin(Position& position) {
  const Bitboard legal_moves = position.legal_moves();
  if (legal_moves == 0) {
    const Score margin = player_one_margin(position);
    return position.side_to_move() == poe2::Player::kOne ? margin : -margin;
  }

  Score best = std::numeric_limits<Score>::min();
  for (Bitboard moves = legal_moves; moves != 0; moves &= moves - 1) {
    poe2::MoveUndo undo;
    position.make_move_unchecked(std::countr_zero(moves), undo);
    best = std::max(best, -exact_margin(position));
    position.unmake_move(undo);
  }
  return best;
}

struct ExactMove {
  int square_index = 0;
  // For the side to move before it.
  Score margin = 0;
};

[[nodiscard]] std::vector<ExactMove> exact_moves(Position position) {
  std::vector<ExactMove> moves;
  for (Bitboard legal_moves = position.legal_moves(); legal_moves != 0;
       legal_moves &= legal_moves - 1) {
    const int square_index = std::countr_zero(legal_moves);
    poe2::MoveUndo undo;
    position.make_move_unchecked(square_index, undo);
    moves.push_back(ExactMove{.square_index = square_index, .margin = -exact_margin(position)});
    position.unmake_move(undo);
  }
  return moves;
}

[[nodiscard]] int best_square(const SearchResult& result) {
  REQUIRE(result.best_move.has_value());
  return result.best_move.has_value() ? poe2::square_index(result.best_move->square) : -1;
}

// Each root move's line begins with it and is legal; every node of a line was added by a
// simulation that left the tree there, so no line is longer than the selective depth.
void require_lines_and_depths(const Position& position, const SearchResult& result) {
  const auto empty_squares = std::popcount(position.legal_moves());
  REQUIRE(result.average_depth > 0.0);
  REQUIRE(result.average_depth <= result.selective_depth);
  REQUIRE(result.selective_depth <= empty_squares);
  for (const poe2::mcts::RootMove& move : result.root_moves) {
    REQUIRE_FALSE(move.principal_variation.empty());
    REQUIRE(move.principal_variation.front() == move.move);
    REQUIRE(std::cmp_less_equal(move.principal_variation.size(), result.selective_depth));
    Position line = position;
    for (const poe2::Move step : move.principal_variation) {
      REQUIRE(line.play(step.square));
    }
  }
}

void require_consistent(const Position& position, const SearchResult& result,
                        std::uint64_t simulations) {
  REQUIRE(result.simulations == simulations);
  REQUIRE(result.tree_nodes == simulations + 1);
  REQUIRE(result.root_moves.size() ==
          static_cast<std::size_t>(std::popcount(position.legal_moves())));
  REQUIRE(result.lowest_margin <= result.highest_margin);

  const int best = best_square(result);
  REQUIRE((position.legal_moves() & (Bitboard{1} << best)) != 0);
  REQUIRE(result.best_move == result.root_moves.front().move);

  const bool player_one_moves = position.side_to_move() == poe2::Player::kOne;
  const double lowest = player_one_moves ? result.lowest_margin : -result.highest_margin;
  const double highest = player_one_moves ? result.highest_margin : -result.lowest_margin;
  std::uint64_t visits = 0;
  for (std::size_t index = 0; index < result.root_moves.size(); ++index) {
    const poe2::mcts::RootMove& move = result.root_moves[index];
    visits += move.visits;
    REQUIRE(move.visits > 0);
    REQUIRE(move.win_rate >= 0.0);
    REQUIRE(move.win_rate <= 1.0);
    REQUIRE(move.mean_margin >= lowest);
    REQUIRE(move.mean_margin <= highest);
    if (index > 0) {
      REQUIRE(move.visits <= result.root_moves[index - 1].visits);
    }
  }
  REQUIRE(visits == simulations);

  REQUIRE_FALSE(result.principal_variation.empty());
  REQUIRE(result.best_move == result.principal_variation.front());
  REQUIRE(result.principal_variation == result.root_moves.front().principal_variation);
  require_lines_and_depths(position, result);
}

}  // namespace

TEST_CASE("mcts searches return legal, consistent results", "[mcts][search]") {
  constexpr std::uint64_t kSimulations = 600;
  const std::vector<Position> positions{
      Position{},
      position_after({"d4", "c3"}),
      random_position(7, 30),
  };

  for (const Value value : kValues) {
    for (const Objective objective : {Objective::kWin, Objective::kMargin}) {
      Search search{small_tree(objective, value)};
      for (const Position& position : positions) {
        require_consistent(position, search.search(position, EngineLimits{.nodes = kSimulations}),
                           kSimulations);
      }
    }
  }
}

TEST_CASE("mcts gives the same result for a position whatever was searched before",
          "[mcts][search]") {
  const Position position = position_after({"d4", "c3", "e5"});
  const EngineLimits limits{.nodes = 2000};

  for (const Value value : kValues) {
    Search first{small_tree(Objective::kWin, value)};
    const SearchResult expected = first.search(position, limits);

    Search second{small_tree(Objective::kWin, value)};
    (void)second.search(position_after({"a1"}), limits);
    REQUIRE(second.search(position, limits) == expected);
    REQUIRE(first.search(position, limits) == expected);

    SearchOptions reseeded_options = small_tree(Objective::kWin, value);
    reseeded_options.seed = 2;
    Search reseeded{reseeded_options};
    REQUIRE(reseeded.search(position, limits) != expected);
  }
}

TEST_CASE("mcts credits each simulation to the player who made the move", "[mcts][search]") {
  for (const auto& [objective, value] :
       {std::pair{Objective::kWin, Value::kPlayout}, std::pair{Objective::kMargin, Value::kPlayout},
        std::pair{Objective::kWin, Value::kNet}, std::pair{Objective::kMargin, Value::kNet}}) {
    const Position last_move = random_position(11, poe2::kCellCount - 1);
    REQUIRE(last_move.side_to_move() == poe2::Player::kOne);
    Search search{small_tree(objective, value)};
    const SearchResult result = search.search(last_move, EngineLimits{.nodes = 10});

    const std::vector<ExactMove> exact = exact_moves(last_move);
    REQUIRE(exact.size() == 1);
    REQUIRE(result.root_moves.size() == 1);
    REQUIRE(best_square(result) == exact.front().square_index);
    REQUIRE(result.root_moves.front().visits == 10);
    REQUIRE(result.root_moves.front().mean_margin == exact.front().margin);
    REQUIRE(result.root_moves.front().win_rate == (exact.front().margin > 0 ? 1.0 : 0.0));
    REQUIRE(result.lowest_margin == exact.front().margin);
    REQUIRE(result.highest_margin == exact.front().margin);

    const Position two_moves = random_position(12, poe2::kCellCount - 2);
    REQUIRE(two_moves.side_to_move() == poe2::Player::kTwo);
    const SearchResult pair = search.search(two_moves, EngineLimits{.nodes = 200});
    REQUIRE(pair.root_moves.size() == 2);
    for (const ExactMove& move : exact_moves(two_moves)) {
      const auto root_move =
          std::ranges::find_if(pair.root_moves, [&](const poe2::mcts::RootMove& candidate) {
            return poe2::square_index(candidate.move.square) == move.square_index;
          });
      REQUIRE(root_move != pair.root_moves.end());
      REQUIRE(root_move->mean_margin == move.margin);
    }
  }
}

TEST_CASE("mcts finds the one winning move of a late position", "[mcts][search]") {
  int found = 0;
  for (std::uint64_t seed = 1; found < 4 && seed < 2000; ++seed) {
    const int empty_squares = 4 + static_cast<int>(seed % 2);
    const Position position = random_position(seed, poe2::kCellCount - empty_squares);
    const std::vector<ExactMove> moves = exact_moves(position);
    if (std::ranges::count_if(moves, [](const ExactMove& move) { return move.margin > 0; }) != 1) {
      continue;
    }
    ++found;

    const auto winner =
        std::ranges::find_if(moves, [](const ExactMove& move) { return move.margin > 0; });
    for (const Value value : kValues) {
      Search search{small_tree(Objective::kWin, value)};
      REQUIRE(best_square(search.search(position, EngineLimits{.nodes = 5000})) ==
              winner->square_index);
    }
  }
  REQUIRE(found == 4);
}

TEST_CASE("mcts with the margin objective finds the one best move of a late position",
          "[mcts][search]") {
  int found = 0;
  for (std::uint64_t seed = 1; found < 4 && seed < 2000; ++seed) {
    const int empty_squares = 4 + static_cast<int>(seed % 2);
    const Position position = random_position(seed, poe2::kCellCount - empty_squares);
    const std::vector<ExactMove> moves = exact_moves(position);
    const auto best = std::ranges::max_element(moves, {}, &ExactMove::margin);
    if (std::ranges::count(moves, best->margin, &ExactMove::margin) != 1) {
      continue;
    }
    ++found;

    for (const Value value : kValues) {
      Search search{small_tree(Objective::kMargin, value)};
      REQUIRE(best_square(search.search(position, EngineLimits{.nodes = 5000})) ==
              best->square_index);
    }
  }
  REQUIRE(found == 4);
}

TEST_CASE("mcts keeps its tree within its capacity", "[mcts][search]") {
  Search search{SearchOptions{.tree_bytes = 10 * sizeof(poe2::mcts::TreeNode)}};
  REQUIRE(search.node_capacity() == 10);
  REQUIRE(search.tree_storage_bytes() == 10 * sizeof(poe2::mcts::TreeNode));

  const SearchResult result = search.search(Position{}, EngineLimits{.nodes = 1000});
  REQUIRE(result.simulations == 1000);
  REQUIRE(result.tree_nodes == 10);
  REQUIRE(result.prunings == 0);
  REQUIRE(result.root_moves.size() == 9);
  REQUIRE(result.best_move == result.root_moves.front().move);
}

TEST_CASE("mcts prunes a full tree and keeps searching deeper", "[mcts][search]") {
  const Position position = position_after({"d4", "c3"});
  constexpr std::size_t kCapacity = 2000;
  Search search{
      SearchOptions{.tree_bytes = kCapacity * sizeof(poe2::mcts::TreeNode), .tree_reuse = false}};

  const SearchResult full = search.search(position, EngineLimits{.nodes = kCapacity - 1});
  REQUIRE(full.tree_nodes == kCapacity);
  REQUIRE(full.prunings == 0);

  const SearchResult result = search.search(position, EngineLimits{.nodes = 50000});
  REQUIRE(result.prunings > 1);
  REQUIRE(result.tree_nodes <= kCapacity);
  REQUIRE(result.root_moves.size() ==
          static_cast<std::size_t>(std::popcount(position.legal_moves())));
  std::uint64_t visits = 0;
  for (const poe2::mcts::RootMove& move : result.root_moves) {
    visits += move.visits;
  }
  REQUIRE(visits == result.simulations);
  REQUIRE(result.principal_variation == result.root_moves.front().principal_variation);
  require_lines_and_depths(position, result);
  REQUIRE(result.selective_depth > full.selective_depth);
  REQUIRE(search.search(position, EngineLimits{.nodes = 50000}) == result);
}

TEST_CASE("mcts prunes only once its tree is full", "[mcts][search]") {
  const Position position = position_after({"d4", "c3"});
  constexpr std::uint64_t kSimulations = 3000;
  Search roomy{SearchOptions{.tree_bytes = poe2::mcts::kMebibyte}};
  Search exact{SearchOptions{.tree_bytes = (kSimulations + 1) * sizeof(poe2::mcts::TreeNode),
                             .tree_reuse = false}};

  const SearchResult filled = exact.search(position, EngineLimits{.nodes = kSimulations});
  REQUIRE(filled.tree_nodes == kSimulations + 1);
  REQUIRE(filled.prunings == 0);
  REQUIRE(filled == roomy.search(position, EngineLimits{.nodes = kSimulations}));

  const SearchResult pruned = exact.search(position, EngineLimits{.nodes = kSimulations + 1});
  REQUIRE(pruned.prunings == 1);
  REQUIRE(pruned.tree_nodes <= (kSimulations + 2) / 2);
}

TEST_CASE("mcts with room for the root alone names the first legal move", "[mcts][search]") {
  Search search{SearchOptions{.tree_bytes = 1}};
  REQUIRE(search.node_capacity() == 1);

  const Position position = position_after({"a1", "b1"});
  const SearchResult result = search.search(position, EngineLimits{.nodes = 100});
  REQUIRE(result.simulations == 100);
  REQUIRE(result.tree_nodes == 1);
  REQUIRE(result.root_moves.empty());
  REQUIRE(result.principal_variation.empty());
  REQUIRE(best_square(result) == 2);
}

TEST_CASE("mcts needs a simulation or time limit", "[mcts][search]") {
  Search search{small_tree()};
  const Position position = position_after({"a1"});

  for (const EngineLimits limits : {EngineLimits{}, EngineLimits{.depth = 3}}) {
    const SearchResult result = search.search(position, limits);
    REQUIRE(result.simulations == 0);
    REQUIRE(result.root_moves.empty());
    REQUIRE(best_square(result) == 1);
  }
}

TEST_CASE("mcts has no move on a full board", "[mcts][search]") {
  Search search{small_tree()};
  const SearchResult result =
      search.search(random_position(3, poe2::kCellCount), EngineLimits{.nodes = 100});
  REQUIRE_FALSE(result.best_move.has_value());
  REQUIRE(result.simulations == 0);
  REQUIRE(result.tree_nodes == 0);
}

TEST_CASE("mcts stops at its time limit", "[mcts][search]") {
  Search search{small_tree()};
  const auto start = std::chrono::steady_clock::now();
  const SearchResult result =
      search.search(Position{}, EngineLimits{.move_time = std::chrono::milliseconds{20}});
  const auto elapsed = std::chrono::steady_clock::now() - start;

  REQUIRE(result.simulations > 0);
  REQUIRE(result.best_move.has_value());
  REQUIRE(elapsed < std::chrono::seconds{5});
}

TEST_CASE("mcts treats a time too long for the clock as no time limit", "[mcts][search]") {
  Search search{small_tree()};
  const SearchResult result = search.search(
      Position{}, EngineLimits{.move_time = std::chrono::milliseconds::max(), .nodes = 100});
  REQUIRE(result.simulations == 100);
}

TEST_CASE("mcts judges a position by the net it is given", "[mcts][search]") {
  const Search built_in{small_tree()};
  REQUIRE(&built_in.net() == poe2::minimax::default_net().get());

  const std::shared_ptr<const poe2::minimax::Net> reference = poe2::minimax::load_net_file(
      std::filesystem::path{POE2_SOURCE_DIR} / "tests" / "fixtures" / "nets" /
      std::string{poe2::minimax::kPatternGainDesign} / "reference.poe2net");
  SearchOptions options = small_tree();
  options.net = reference;
  Search search{options};
  REQUIRE(&search.net() == reference.get());

  const Position position = position_after({"d4", "c3", "e5"});
  const EngineLimits limits{.nodes = 2000};
  REQUIRE(search.search(position, limits) != Search{small_tree()}.search(position, limits));
}

TEST_CASE("mcts turns a higher net score into a higher chance, and surer late in the game",
          "[mcts][search]") {
  for (int empty_squares = 3; empty_squares <= poe2::kCellCount; ++empty_squares) {
    double previous = 0.0;
    for (const double score : {-20.0, -5.0, -0.5, 0.0, 0.5, 5.0, 20.0}) {
      const double chance = poe2::mcts::win_chance(score, empty_squares);
      REQUIRE(chance > previous);
      REQUIRE(chance < 1.0);
      previous = chance;
    }
    REQUIRE(std::abs(poe2::mcts::win_chance(0.0, empty_squares) - 0.5) < 0.2);
  }
  REQUIRE(poe2::mcts::win_chance(5.0, 3) > poe2::mcts::win_chance(5.0, 25));
  REQUIRE(poe2::mcts::win_chance(-5.0, 3) < poe2::mcts::win_chance(-5.0, 25));
}

namespace {

[[nodiscard]] std::shared_ptr<const poe2::mcts::MctsNet> reference_mcts_net(
    std::string_view design = poe2::mcts::kMctsV0Design) {
  return poe2::mcts::load_any_net_file(std::filesystem::path{POE2_SOURCE_DIR} / "tests" /
                                       "fixtures" / "mcts-nets" / std::string{design} /
                                       "reference.poe2net")
      .mcts;
}

[[nodiscard]] SearchOptions ucb1_with_mcts_net() {
  return SearchOptions{
      .value = Value::kNet,
      .mcts_net = reference_mcts_net(poe2::mcts::kMctsV1Design),
      .tree_bytes = poe2::mcts::kMebibyte,
      .tree_reuse = false,
  };
}

[[nodiscard]] SearchOptions puct(std::size_t tree_bytes = poe2::mcts::kMebibyte) {
  return SearchOptions{
      .value = Value::kNet,
      .selection = poe2::mcts::Selection::kPuct,
      .mcts_net = reference_mcts_net(),
      .tree_bytes = tree_bytes,
      .tree_reuse = false,
  };
}

}  // namespace

TEST_CASE("mcts with puct returns legal, consistent results", "[mcts][search][puct]") {
  constexpr std::uint64_t kSimulations = 600;
  Search search{puct()};
  REQUIRE(search.node_capacity() == poe2::mcts::puct_layout(poe2::mcts::kMebibyte).node_limit);
  for (const Position& position :
       {Position{}, position_after({"d4", "c3"}), random_position(7, 30), random_position(8, 46)}) {
    const SearchResult result = search.search(position, EngineLimits{.nodes = kSimulations});
    REQUIRE(result.simulations == kSimulations);
    REQUIRE(result.tree_nodes <= search.node_capacity());
    REQUIRE((position.legal_moves() & (Bitboard{1} << best_square(result))) != 0);
    REQUIRE(result.best_move == result.root_moves.front().move);
    REQUIRE(result.lowest_margin == 0.0);
    REQUIRE(result.highest_margin == 0.0);

    const auto score = [](const poe2::mcts::RootMove& move) {
      return move.win_rate - 1.0 / std::sqrt(static_cast<double>(move.visits));
    };
    const auto& best = result.root_moves.front();
    // The first simulation judges the root itself.
    std::uint64_t visits = 0;
    for (std::size_t index = 0; index < result.root_moves.size(); ++index) {
      const poe2::mcts::RootMove& move = result.root_moves[index];
      visits += move.visits;
      REQUIRE(move.visits > 0);
      REQUIRE(move.win_rate >= 0.0);
      REQUIRE(move.win_rate <= 1.0);
      REQUIRE(move.mean_margin == 0.0);
      REQUIRE(score(best) >= score(move));
      if (index > 0 && score(best) == score(move)) {
        REQUIRE(poe2::mcts::RootMove::by_visits(best, move));
      }
      if (index > 1) {
        const poe2::mcts::RootMove& previous = result.root_moves[index - 1];
        REQUIRE(move.visits <= previous.visits);
        if (move.visits == previous.visits) {
          REQUIRE(poe2::square_index(move.move.square) > poe2::square_index(previous.move.square));
        }
      }
    }
    REQUIRE(visits == kSimulations - 1);

    REQUIRE(result.best_move == result.principal_variation.front());
    REQUIRE(result.principal_variation == result.root_moves.front().principal_variation);
    require_lines_and_depths(position, result);
  }
}

TEST_CASE("puct can play a move that leads neither in visits nor in mean win rate",
          "[mcts][search][puct]") {
  SearchOptions options = puct(8 * poe2::mcts::kMebibyte);
  options.mcts_net = reference_mcts_net(poe2::mcts::kMctsV4Design);
  options.first_play_reduction = 0.2;
  options.tree_reuse = true;
  const Position position = position_after({"d4", "a1", "c4"});
  constexpr std::uint64_t kVisits = 1107;
  Search play{options};
  (void)play.search(position, EngineLimits{.nodes = kVisits - 1});
  std::vector<SearchResult> reports;
  SearchResult result =
      play.search(position, EngineLimits{.nodes = kVisits}, poe2::kStandardHandicapHalfPoints,
                  [&reports](const SearchResult& report) { reports.push_back(report); });
  REQUIRE(result.reused_visits == kVisits - 1);
  REQUIRE(reports.size() == 1);
  REQUIRE(reports.front() == result);
  REQUIRE(result.root_moves.size() > 2);
  REQUIRE(result.best_move == poe2::parse_move("c7"));
  REQUIRE(result.principal_variation == result.root_moves.front().principal_variation);
  REQUIRE_FALSE(result.principal_variation.empty());
  REQUIRE(result.principal_variation.front() == result.best_move);
  REQUIRE(result.root_moves.front().visits == 273);
  REQUIRE(result.root_moves[1].visits == 293);
  const auto highest =
      std::ranges::max_element(result.root_moves, {}, &poe2::mcts::RootMove::win_rate);
  CHECK(highest->move == poe2::parse_move("e7"));
  CHECK(highest->visits == 12);

  // The same simulations, with self-play's decision, keep every count, value and line.
  options.puct_root_choice = poe2::mcts::PuctRootChoice::kMostVisited;
  const SearchResult visits = Search{options}.search(position, EngineLimits{.nodes = kVisits});
  REQUIRE(visits.best_move == poe2::parse_move("e2"));
  REQUIRE(std::ranges::is_sorted(result.root_moves.begin() + 1, result.root_moves.end(),
                                 poe2::mcts::RootMove::by_visits));
  std::ranges::sort(result.root_moves, poe2::mcts::RootMove::by_visits);
  CHECK(result.root_moves == visits.root_moves);
}

TEST_CASE("mcts with puct gives the same result for a position whatever was searched before",
          "[mcts][search][puct]") {
  const Position position = position_after({"d4", "c3", "e5"});
  const EngineLimits limits{.nodes = 2000};

  Search first{puct()};
  const SearchResult expected = first.search(position, limits);
  Search second{puct()};
  (void)second.search(position_after({"a1"}), limits);
  REQUIRE(second.search(position, limits) == expected);
  REQUIRE(first.search(position, limits) == expected);

  // It draws no random numbers.
  SearchOptions reseeded = puct();
  reseeded.seed = 2;
  REQUIRE(Search{reseeded}.search(position, limits) == expected);
}

TEST_CASE("mcts with puct finds the one winning move of a late position", "[mcts][search][puct]") {
  int found = 0;
  for (std::uint64_t seed = 1; found < 4 && seed < 2000; ++seed) {
    const int empty_squares = 4 + static_cast<int>(seed % 2);
    const Position position = random_position(seed, poe2::kCellCount - empty_squares);
    const std::vector<ExactMove> moves = exact_moves(position);
    if (std::ranges::count_if(moves, [](const ExactMove& move) { return move.margin > 0; }) != 1) {
      continue;
    }
    ++found;

    const auto winner =
        std::ranges::find_if(moves, [](const ExactMove& move) { return move.margin > 0; });
    Search search{puct()};
    REQUIRE(best_square(search.search(position, EngineLimits{.nodes = 5000})) ==
            winner->square_index);
  }
  REQUIRE(found == 4);
}

TEST_CASE("mcts with puct scores the last move exactly", "[mcts][search][puct]") {
  const Position last_move = random_position(11, poe2::kCellCount - 1);
  const std::vector<ExactMove> exact = exact_moves(last_move);
  Search search{puct()};
  const SearchResult result = search.search(last_move, EngineLimits{.nodes = 10});
  REQUIRE(result.root_moves.size() == 1);
  REQUIRE(best_square(result) == exact.front().square_index);
  REQUIRE(result.root_moves.front().visits == 9);
  REQUIRE(result.root_moves.front().win_rate == (exact.front().margin > 0 ? 1.0 : 0.0));
}

TEST_CASE("mcts with puct adds a position's edges only when they all fit", "[mcts][search][puct]") {
  const Position position = position_after({"a1", "b1"});
  const auto moves = static_cast<std::size_t>(std::popcount(position.legal_moves()));

  // The smallest table, whose node limit is 10, and an arena for the root, its edges with their
  // header, and nine more nodes, but for no more edges.
  constexpr std::size_t kTableBytes = PuctLayout::kMinimumSlots * sizeof(std::uint64_t);
  const std::size_t arena =
      (10 * PuctLayout::kBytesPerNode) + ((moves + 1) * sizeof(poe2::mcts::PuctEdge));
  Search roomy{puct(kTableBytes + arena)};
  REQUIRE(roomy.node_capacity() == 10);
  const SearchResult result = roomy.search(position, EngineLimits{.nodes = 1000});
  REQUIRE(result.simulations == 1000);
  REQUIRE(result.tree_nodes == 10);
  REQUIRE(result.root_moves.size() == 9);
  // The one pruning finds nothing to remove and is the last.
  REQUIRE(result.prunings == 1);
  const PuctGraphReport report = roomy.check_graph();
  REQUIRE(report.failure.empty());
  REQUIRE(report.expanded == 1);
  REQUIRE(report.arena_bytes_used == arena);

  Search root_only{puct(1)};
  REQUIRE(root_only.node_capacity() == 1);
  const SearchResult alone = root_only.search(position, EngineLimits{.nodes = 100});
  REQUIRE(alone.simulations == 100);
  REQUIRE(alone.tree_nodes == 1);
  REQUIRE(alone.root_moves.empty());
  REQUIRE(alone.principal_variation.empty());
  REQUIRE(best_square(alone) == 2);
  REQUIRE(root_only.check_graph().failure.empty());
}

TEST_CASE("mcts with puct prunes a full tree and keeps searching deeper", "[mcts][search][puct]") {
  const Position position = position_after({"d4", "c3"});
  Search search{puct()};

  const SearchResult early = search.search(position, EngineLimits{.nodes = 100});
  REQUIRE(early.prunings == 0);

  const SearchResult result = search.search(position, EngineLimits{.nodes = 40000});
  REQUIRE(result.prunings > 1);
  REQUIRE(result.tree_nodes <= search.node_capacity());
  REQUIRE(search.check_graph().failure.empty());
  std::uint64_t visits = 0;
  for (const poe2::mcts::RootMove& move : result.root_moves) {
    visits += move.visits;
  }
  // The first simulation judges the root itself.
  REQUIRE(visits == result.simulations - 1);
  REQUIRE(result.principal_variation == result.root_moves.front().principal_variation);
  require_lines_and_depths(position, result);
  REQUIRE(result.selective_depth > early.selective_depth);
  REQUIRE(search.search(position, EngineLimits{.nodes = 40000}) == result);
}

namespace {

// The smallest budget whose arena holds `arena_bytes`.
[[nodiscard]] std::size_t budget_for_arena(std::size_t arena_bytes) {
  std::size_t bytes = arena_bytes;
  while (poe2::mcts::puct_layout(bytes).arena_bytes < arena_bytes) {
    bytes += PuctLayout::kBytesPerNode;
  }
  return bytes;
}

}  // namespace

TEST_CASE("mcts with puct prunes only when the room left might not hold a simulation's",
          "[mcts][search][puct]") {
  const Position position = position_after({"d4", "c3"});
  constexpr std::uint64_t kSimulations = 40;
  const EngineLimits limits{.nodes = kSimulations};
  Search roomy{puct()};
  const SearchResult expected = roomy.search(position, limits);
  REQUIRE(expected.prunings == 0);

  // What the graph holds before the last simulation.
  Search before_last{puct()};
  (void)before_last.search(position, EngineLimits{.nodes = kSimulations - 1});
  const auto report = before_last.check_graph();
  const std::size_t used = report.arena_bytes_used;
  REQUIRE(report.arena_bytes_stored < used);

  const std::size_t enough = budget_for_arena(used + PuctLayout::kSimulationBytes);
  const std::size_t short_of_it = enough - PuctLayout::kBytesPerNode;
  REQUIRE(poe2::mcts::puct_layout(short_of_it).arena_bytes + PuctLayout::kBytesPerNode ==
          poe2::mcts::puct_layout(enough).arena_bytes);
  REQUIRE(poe2::mcts::puct_layout(short_of_it).node_limit > expected.tree_nodes + 1);

  Search exact{puct(enough)};
  REQUIRE(exact.search(position, limits) == expected);
  Search short_of_room{puct(short_of_it)};
  REQUIRE(short_of_room.search(position, limits).prunings == 1);
}

TEST_CASE("mcts with puct plays the net's favourite move after one simulation",
          "[mcts][search][puct]") {
  const std::shared_ptr<const poe2::mcts::MctsNet> net = reference_mcts_net();
  for (const Position& position : {Position{}, random_position(9, 20)}) {
    poe2::mcts::NetOutput output;
    net->evaluate(std::span{&position, 1}, std::span{&output, 1});
    const std::array<float, poe2::kCellCount> priors =
        poe2::mcts::policy_priors(output, position.legal_moves());
    const auto favourite = std::ranges::max_element(priors);

    Search search{puct()};
    const SearchResult result = search.search(position, EngineLimits{.nodes = 1});
    REQUIRE(result.root_moves.empty());
    REQUIRE(best_square(result) == static_cast<int>(favourite - priors.begin()));
  }
}

TEST_CASE("puct applies policy temperature at the root and below it", "[mcts][search][puct]") {
  SearchOptions options = puct();
  const Position position = random_position(10, 12);
  const EngineLimits limits{.nodes = 1000};
  const SearchResult raw = Search{options}.search(position, limits);
  options.policy_temperature = 1.25;
  Search search{options};
  const SearchResult warm = search.search(position, limits);
  CHECK(warm != raw);
  CHECK(warm == Search{options}.search(position, limits));
  CHECK(search.check_graph().failure.empty());
  for (const double invalid : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()}) {
    options.policy_temperature = invalid;
    REQUIRE_THROWS_AS(Search{options}, std::invalid_argument);
  }
}

TEST_CASE("mcts with puct visits a move the net likes more first", "[mcts][search][puct]") {
  SearchOptions options = puct();
  const Position position = random_position(10, 12);
  const SearchResult few = Search{options}.search(position, EngineLimits{.nodes = 2});
  REQUIRE(few.root_moves.size() == 1);
  REQUIRE(few.root_moves.front().move ==
          Search{options}.search(position, EngineLimits{.nodes = 1}).best_move);

  // A large first-play reduction makes the search stay with what it has tried.
  options.first_play_reduction = 1.0;
  const SearchResult narrow = Search{options}.search(position, EngineLimits{.nodes = 200});
  options.first_play_reduction = 0.0;
  const SearchResult wide = Search{options}.search(position, EngineLimits{.nodes = 200});
  REQUIRE(narrow.root_moves.size() < wide.root_moves.size());
}

TEST_CASE(
    "mcts refuses puct without its net, and an mcts net without the net value and the win "
    "objective",
    "[mcts][search][puct]") {
  SearchOptions no_net = puct();
  no_net.mcts_net = nullptr;
  REQUIRE_THROWS_AS(Search{no_net}, std::invalid_argument);

  SearchOptions playouts = puct();
  playouts.value = Value::kPlayout;
  REQUIRE_THROWS_AS(Search{playouts}, std::invalid_argument);

  SearchOptions margin = puct();
  margin.objective = Objective::kMargin;
  REQUIRE_THROWS_AS(Search{margin}, std::invalid_argument);

  SearchOptions ucb1_playouts = ucb1_with_mcts_net();
  ucb1_playouts.value = Value::kPlayout;
  REQUIRE_THROWS_AS(Search{ucb1_playouts}, std::invalid_argument);

  SearchOptions ucb1_margin = ucb1_with_mcts_net();
  ucb1_margin.objective = Objective::kMargin;
  REQUIRE_THROWS_AS(Search{ucb1_margin}, std::invalid_argument);
}

TEST_CASE("mcts with ucb1 judges positions by an mcts net's value", "[mcts][search]") {
  constexpr std::uint64_t kSimulations = 600;
  Search search{ucb1_with_mcts_net()};
  for (const Position& position :
       {Position{}, position_after({"d4", "c3"}), random_position(7, 30)}) {
    const SearchResult result = search.search(position, EngineLimits{.nodes = kSimulations});
    require_consistent(position, result, kSimulations);
    REQUIRE(result.lowest_margin == 0.0);
    REQUIRE(result.highest_margin == 0.0);
    REQUIRE(Search{ucb1_with_mcts_net()}.search(position, EngineLimits{.nodes = kSimulations}) ==
            result);
  }

  const Position position = position_after({"d4", "c3", "e5"});
  const EngineLimits limits{.nodes = 2000};
  REQUIRE(search.search(position, limits) != Search{small_tree()}.search(position, limits));
  SearchOptions other_net = ucb1_with_mcts_net();
  other_net.mcts_net = reference_mcts_net();
  REQUIRE(search.search(position, limits) != Search{other_net}.search(position, limits));
}

TEST_CASE("mcts with ucb1 and an mcts net finds the one winning move of a late position",
          "[mcts][search]") {
  int found = 0;
  for (std::uint64_t seed = 1; found < 4 && seed < 2000; ++seed) {
    const int empty_squares = 4 + static_cast<int>(seed % 2);
    const Position position = random_position(seed, poe2::kCellCount - empty_squares);
    const std::vector<ExactMove> moves = exact_moves(position);
    if (std::ranges::count_if(moves, [](const ExactMove& move) { return move.margin > 0; }) != 1) {
      continue;
    }
    ++found;

    const auto winner =
        std::ranges::find_if(moves, [](const ExactMove& move) { return move.margin > 0; });
    Search search{ucb1_with_mcts_net()};
    REQUIRE(best_square(search.search(position, EngineLimits{.nodes = 5000})) ==
            winner->square_index);
  }
  REQUIRE(found == 4);
}

TEST_CASE("mcts judges a game against the handicap it is given", "[mcts][search][handicap]") {
  const Position position = random_position(11, 30);
  const EngineLimits limits{.nodes = 3000};
  for (const Value value : kValues) {
    Search search{small_tree(Objective::kWin, value)};
    REQUIRE(search.search(position, limits, poe2::kStandardHandicapHalfPoints) ==
            search.search(position, limits));

    // With the margin objective selection reads only differences of margins, so a handicap
    // shifts every mean margin and moves no visit.
    Search margin{small_tree(Objective::kMargin, value)};
    const SearchResult standard = margin.search(position, limits);
    const SearchResult shifted = margin.search(position, limits, 31);
    REQUIRE(shifted.root_moves.size() == standard.root_moves.size());
    const double to_player_two = 31.0 - poe2::kStandardHandicapHalfPoints;
    const double shift =
        position.side_to_move() == poe2::Player::kOne ? -to_player_two : to_player_two;
    for (std::size_t index = 0; index < standard.root_moves.size(); ++index) {
      REQUIRE(shifted.root_moves[index].move == standard.root_moves[index].move);
      REQUIRE(shifted.root_moves[index].visits == standard.root_moves[index].visits);
      REQUIRE(std::abs(shifted.root_moves[index].mean_margin -
                       (standard.root_moves[index].mean_margin + shift)) < 1e-9);
    }

    // No game can be won against a handicap of 1000 half-points, nor lost with -1000.
    for (const int handicap : {1000, -1000}) {
      const SearchResult decided = search.search(position, limits, handicap);
      const bool player_one = position.side_to_move() == poe2::Player::kOne;
      const double expected = (handicap > 0) == player_one ? 0.0 : 1.0;
      for (const poe2::mcts::RootMove& move : decided.root_moves) {
        REQUIRE(std::abs(move.win_rate - expected) < 1e-6);
      }
    }
  }

  // An MCTS net reads the handicap in the side to move's margin, up to the largest it takes.
  constexpr int kLargest = poe2::mcts::kLargestNetHandicapHalfPoints;
  for (const SearchOptions& options : {ucb1_with_mcts_net(), puct()}) {
    Search with_mcts_net{options};
    REQUIRE(with_mcts_net.search(position, limits, poe2::kStandardHandicapHalfPoints) ==
            with_mcts_net.search(position, limits));
    for (const int handicap : {12, kLargest, -kLargest}) {
      REQUIRE(with_mcts_net.search(position, limits, handicap).simulations == 3000);
    }
    REQUIRE_THROWS_AS(with_mcts_net.search(position, limits, kLargest + 1), std::invalid_argument);
    REQUIRE_THROWS_AS(with_mcts_net.search(position, limits, -kLargest - 1), std::invalid_argument);
  }
}

TEST_CASE("mcts reports what it would return, without changing the search", "[mcts][search]") {
  const Position position = position_after({"d4", "c3", "e5"});
  const EngineLimits limits{.nodes = 2000};
  for (const SearchOptions& options :
       {small_tree(Objective::kWin, Value::kPlayout), small_tree(Objective::kWin, Value::kNet),
        small_tree(Objective::kMargin, Value::kPlayout), ucb1_with_mcts_net(), puct()}) {
    Search search{options};
    const SearchResult unreported = search.search(position, limits);

    std::vector<SearchResult> reports;
    const SearchResult reported =
        search.search(position, limits, poe2::kStandardHandicapHalfPoints,
                      [&reports](const SearchResult& report) { reports.push_back(report); });
    REQUIRE(reported == unreported);

    // A search this short reports on changes of visit leader. PUCT can choose a different
    // move, even when the leader stays the same.
    const auto leader = [](const SearchResult& result) {
      return std::ranges::min_element(result.root_moves, poe2::mcts::RootMove::by_visits)->move;
    };
    REQUIRE_FALSE(reports.empty());
    REQUIRE(reports.front().simulations <= 2);
    REQUIRE(reports.front().root_moves.size() == 1);
    REQUIRE(leader(reports.back()) == leader(reported));
    for (std::size_t index = 0; index < reports.size(); ++index) {
      const SearchResult& report = reports[index];
      REQUIRE(report.best_move == report.root_moves.front().move);
      REQUIRE(search.search(position, EngineLimits{.nodes = report.simulations}) == report);
      if (index > 0) {
        REQUIRE(report.simulations > reports[index - 1].simulations);
        REQUIRE(leader(report) != leader(reports[index - 1]));
      }
    }
  }
}

TEST_CASE("mcts reports at least every progress interval", "[mcts][search]") {
  const Position position = position_after({"d4", "c3"});
  Search search{small_tree(Objective::kWin, Value::kPlayout)};
  std::vector<std::chrono::steady_clock::time_point> times;
  const auto start = std::chrono::steady_clock::now();
  const SearchResult result = search.search(
      position, EngineLimits{.move_time = std::chrono::milliseconds{1300}},
      poe2::kStandardHandicapHalfPoints,
      [&times](const SearchResult&) { times.push_back(std::chrono::steady_clock::now()); });
  const auto end = std::chrono::steady_clock::now();
  REQUIRE(result.simulations > 0);
  REQUIRE(times.size() >= 2);
  // No more than the interval passes without a report, from the start to the end of the search,
  // give or take the 64 simulations between looks at the clock and a busy machine. The interval
  // runs from the last report of either kind, so when the reports by time come depends on when the
  // best move last changed.
  constexpr auto kSlack = std::chrono::milliseconds{250};
  auto previous = start;
  for (const auto time : times) {
    REQUIRE(time - previous < poe2::mcts::kProgressInterval + kSlack);
    previous = time;
  }
  REQUIRE(end - previous < poe2::mcts::kProgressInterval + kSlack);
}

TEST_CASE("mcts counts the draws a handicap allows", "[mcts][search][handicap]") {
  // The last move of a game: a handicap that makes its final margin 0 makes every simulation a
  // draw, by playout and by the net value, which is exact there.
  const Position last_move = random_position(11, poe2::kCellCount - 1);
  const std::vector<ExactMove> exact = exact_moves(last_move);
  REQUIRE(exact.size() == 1);
  const bool player_one = last_move.side_to_move() == poe2::Player::kOne;
  const int drawn = poe2::kStandardHandicapHalfPoints +
                    (player_one ? exact.front().margin : -exact.front().margin);
  for (const SearchOptions& options :
       {small_tree(Objective::kWin, Value::kPlayout), small_tree(Objective::kWin, Value::kNet),
        ucb1_with_mcts_net(), puct()}) {
    Search search{options};
    const SearchResult result = search.search(last_move, EngineLimits{.nodes = 10}, drawn);
    REQUIRE(result.root_moves.front().draw_rate == 1.0);
    REQUIRE(result.root_moves.front().win_rate == 0.5);
    REQUIRE(result.root_moves.front().mean_margin == 0.0);
    const SearchResult decided = search.search(last_move, EngineLimits{.nodes = 10}, drawn + 1);
    REQUIRE(decided.root_moves.front().draw_rate == 0.0);
  }

  // Margins are odd numbers of half-points against an odd handicap, so no game draws; against an
  // even one some random games do. A playout's result is a win, a draw, or a loss, so the win
  // rate is the share of wins and half the share of draws.
  const Position position = random_position(7, 30);
  const EngineLimits limits{.nodes = 3000};
  Search search{small_tree(Objective::kWin, Value::kPlayout)};
  for (const poe2::mcts::RootMove& move :
       search.search(position, limits, poe2::kReferenceHandicapHalfPoints).root_moves) {
    REQUIRE(move.draw_rate == 0.0);
  }
  const SearchResult even = search.search(position, limits, 10);
  std::uint64_t draws = 0;
  for (const poe2::mcts::RootMove& move : even.root_moves) {
    const double visits = static_cast<double>(move.visits);
    const double drawn_games = move.draw_rate * visits;
    REQUIRE(std::abs(drawn_games - std::round(drawn_games)) < 1e-6);
    draws += static_cast<std::uint64_t>(std::llround(drawn_games));
    const double won_games = (move.win_rate - (move.draw_rate / 2.0)) * visits;
    REQUIRE(won_games > -1e-6);
    REQUIRE(std::abs(won_games - std::round(won_games)) < 1e-6);
  }
  REQUIRE(draws > 0);

  Search with_puct{puct()};
  for (const poe2::mcts::RootMove& move :
       with_puct.search(position, limits, poe2::kReferenceHandicapHalfPoints).root_moves) {
    REQUIRE(move.draw_rate == 0.0);
  }

  // PUCT counts the finished games of a late position that end level: against a handicap that
  // makes perfect play a draw, some of them do.
  const Position late = random_position(5, poe2::kCellCount - 5);
  const std::vector<ExactMove> late_moves = exact_moves(late);
  const Score best = std::ranges::max(late_moves, {}, &ExactMove::margin).margin;
  const int level = poe2::kStandardHandicapHalfPoints +
                    (late.side_to_move() == poe2::Player::kOne ? best : -best);
  std::uint64_t late_draws = 0;
  for (const poe2::mcts::RootMove& move :
       with_puct.search(late, EngineLimits{.nodes = 5000}, level).root_moves) {
    const double drawn_games = move.draw_rate * static_cast<double>(move.visits);
    REQUIRE(std::abs(drawn_games - std::round(drawn_games)) < 1e-6);
    late_draws += static_cast<std::uint64_t>(std::llround(drawn_games));
  }
  REQUIRE(late_draws > 0);
}

TEST_CASE("mcts stops once its simulations reach a depth on average", "[mcts][search]") {
  const Position position = position_after({"d4", "c3"});
  constexpr std::uint64_t kMany = 1'000'000;
  for (const SearchOptions& options : {small_tree(Objective::kWin, Value::kPlayout), puct()}) {
    Search search{options};
    const SearchResult deep = search.search(position, EngineLimits{.depth = 2, .nodes = kMany});
    REQUIRE(deep.simulations < kMany);
    REQUIRE(deep.average_depth >= 2.0);
    // It stops at the first simulation that brings the average there.
    REQUIRE(search.search(position, EngineLimits{.nodes = deep.simulations}) == deep);
    REQUIRE(search.search(position, EngineLimits{.nodes = deep.simulations - 1}).average_depth <
            2.0);
  }

  // A depth the simulations cannot reach leaves the search to its other limits.
  const Position late = random_position(5, poe2::kCellCount - 4);
  Search search{small_tree(Objective::kWin, Value::kPlayout)};
  REQUIRE(search.search(late, EngineLimits{.depth = 4, .nodes = 500}).simulations == 500);
}

TEST_CASE("mcts measures how deep its simulations go", "[mcts][search]") {
  const Position position = position_after({"d4", "c3"});
  Search search{small_tree(Objective::kWin, Value::kPlayout)};
  const SearchResult one = search.search(position, EngineLimits{.nodes = 1});
  REQUIRE(one.average_depth == 1.0);
  REQUIRE(one.selective_depth == 1);

  // Every move of the root is added before any goes deeper.
  const int moves = std::popcount(position.legal_moves());
  const SearchResult sweep =
      search.search(position, EngineLimits{.nodes = static_cast<std::uint64_t>(moves)});
  REQUIRE(sweep.average_depth == 1.0);
  REQUIRE(sweep.selective_depth == 1);
  const SearchResult deeper =
      search.search(position, EngineLimits{.nodes = static_cast<std::uint64_t>(moves) + 1});
  REQUIRE(deeper.selective_depth == 2);
  REQUIRE(deeper.average_depth == static_cast<double>(moves + 2) / (moves + 1));

  // A full tree adds nothing: once the root and two moves fill it, simulations leave the tree at
  // the root, which still has moves to add, at depth 0.
  SearchOptions tiny = small_tree(Objective::kWin, Value::kPlayout);
  tiny.tree_bytes = 3 * sizeof(poe2::mcts::TreeNode);
  Search full{tiny};
  const SearchResult stopped = full.search(position, EngineLimits{.nodes = 100});
  REQUIRE(stopped.selective_depth == 1);
  REQUIRE(stopped.average_depth == 2.0 / 100.0);
}

namespace {

[[nodiscard]] SearchOptions reusing(SearchOptions options = small_tree()) {
  options.tree_reuse = true;
  return options;
}

[[nodiscard]] std::uint64_t root_move_visits(const SearchResult& result) {
  std::uint64_t visits = 0;
  for (const poe2::mcts::RootMove& move : result.root_moves) {
    visits += move.visits;
  }
  return visits;
}

[[nodiscard]] Position after_line(Position position, const std::vector<poe2::Move>& line,
                                  std::size_t moves) {
  REQUIRE(line.size() >= moves);
  for (std::size_t index = 0; index < moves; ++index) {
    REQUIRE(position.play(line[index].square));
  }
  return position;
}

}  // namespace

TEST_CASE("mcts continues the tree of the position before", "[mcts][search][reuse]") {
  const Position before = position_after({"d4", "c3"});
  for (const SearchOptions& options :
       {reusing(small_tree(Objective::kWin, Value::kPlayout)), reusing(), reusing(puct())}) {
    Search search{options};
    const SearchResult first = search.search(before, EngineLimits{.nodes = 4000});
    const poe2::mcts::RootMove& best = first.root_moves.front();
    const Position after = after_line(before, first.principal_variation, 1);

    const SearchResult second = search.search(after, EngineLimits{.nodes = 6000});
    REQUIRE(second.reused_visits == best.visits);
    REQUIRE(second.simulations == 6000 - best.visits);
    // The simulation that reached the reused root first ended there.
    REQUIRE(root_move_visits(second) == 6000 - 1);
    require_lines_and_depths(after, second);

    // Two moves on, a bot's next search finds the position below the reply it expected.
    const Position two_on = after_line(after, second.principal_variation, 2);
    const SearchResult third = search.search(two_on, EngineLimits{.nodes = 6000});
    REQUIRE(third.reused_visits > 0);
    REQUIRE(third.reused_visits < second.reused_visits + second.simulations);
    REQUIRE(third.reused_visits + third.simulations == 6000);

    // The same searches give the same results on a new engine.
    Search again{options};
    REQUIRE(again.search(before, EngineLimits{.nodes = 4000}) == first);
    REQUIRE(again.search(after, EngineLimits{.nodes = 6000}) == second);
    REQUIRE(again.search(two_on, EngineLimits{.nodes = 6000}) == third);
  }
}

TEST_CASE("mcts counts a reused root's visits toward its simulation limit",
          "[mcts][search][reuse]") {
  const Position position = position_after({"d4", "c3"});
  Search search{reusing()};
  const SearchResult first = search.search(position, EngineLimits{.nodes = 3000});

  const SearchResult same = search.search(position, EngineLimits{.nodes = 3000});
  REQUIRE(same.reused_visits == 3000);
  REQUIRE(same.simulations == 0);
  REQUIRE(same.root_moves == first.root_moves);
  REQUIRE(same.best_move == first.best_move);

  const SearchResult more = search.search(position, EngineLimits{.nodes = 5000});
  REQUIRE(more.reused_visits == 3000);
  REQUIRE(more.simulations == 2000);
  REQUIRE(root_move_visits(more) == 5000);
}

TEST_CASE("mcts starts a new tree for a position its tree does not hold", "[mcts][search][reuse]") {
  const Position before = position_after({"d4", "c3"});
  const EngineLimits limits{.nodes = 2000};
  const auto new_search = [&](const Position& position, int handicap) {
    return Search{reusing()}.search(position, limits, handicap);
  };
  for (const Position& other :
       {position_after({"a1"}), position_after({"d4"}), position_after({"c3", "d4"})}) {
    Search search{reusing()};
    (void)search.search(before, limits);
    const SearchResult result = search.search(other, limits);
    REQUIRE(result.reused_visits == 0);
    REQUIRE(result == new_search(other, poe2::kStandardHandicapHalfPoints));
  }

  // After one simulation the tree holds one move, so a position after any other is new.
  Search search{reusing()};
  const SearchResult one = search.search(before, EngineLimits{.nodes = 1});
  REQUIRE(one.best_move.has_value());
  const Bitboard others =
      before.legal_moves() &
      ~(Bitboard{1} << poe2::square_index(one.best_move.value_or(poe2::Move{}).square));
  Position elsewhere = before;
  REQUIRE(elsewhere.play(poe2::square_from_index(std::countr_zero(others))));
  const SearchResult fresh = search.search(elsewhere, limits);
  REQUIRE(fresh.reused_visits == 0);
  REQUIRE(fresh == new_search(elsewhere, poe2::kStandardHandicapHalfPoints));

  (void)search.search(before, limits);
  REQUIRE(search.search(before, limits, 12) == new_search(before, 12));
}

TEST_CASE("mcts without tree reuse, or after a new game, searches as a new engine does",
          "[mcts][search][reuse]") {
  const Position before = position_after({"d4", "c3"});
  const EngineLimits limits{.nodes = 2000};
  Search reference{reusing()};
  const SearchResult first = reference.search(before, limits);
  const Position after = after_line(before, first.principal_variation, 1);
  const SearchResult expected = Search{reusing()}.search(after, limits);

  Search off{small_tree()};
  (void)off.search(before, limits);
  REQUIRE(off.search(after, limits) == expected);

  reference.new_game();
  REQUIRE(reference.search(after, limits) == expected);
}

TEST_CASE("mcts reports a reused tree after its first simulation", "[mcts][search][reuse]") {
  const Position position = position_after({"d4", "c3"});
  Search search{reusing()};
  const SearchResult first = search.search(position, EngineLimits{.nodes = 1000});

  std::vector<SearchResult> reports;
  const SearchResult result =
      search.search(position, EngineLimits{.nodes = 2000}, poe2::kStandardHandicapHalfPoints,
                    [&reports](const SearchResult& report) { reports.push_back(report); });
  REQUIRE_FALSE(reports.empty());
  REQUIRE(reports.front().simulations == 1);
  REQUIRE(reports.front().reused_visits == 1000);
  REQUIRE(root_move_visits(reports.front()) == root_move_visits(first) + 1);
  REQUIRE(result.reused_visits == 1000);
  REQUIRE(result.simulations == 1000);
}

namespace {

void require_sound_graph(const Search& search, const SearchResult& result) {
  const PuctGraphReport report = search.check_graph();
  INFO(report.failure);
  REQUIRE(report.failure.empty());
  REQUIRE(report.nodes == result.tree_nodes);
  REQUIRE(report.nodes <= search.node_capacity());
  REQUIRE(report.expanded <= report.nodes);
  REQUIRE(report.arena_bytes_stored <= report.arena_bytes_used);
  REQUIRE(report.arena_bytes_used <= search.tree_storage_bytes());
  REQUIRE(report.largest_win_error < 1e-9);
}

}  // namespace

TEST_CASE("mcts packs move lists on the current path without pruning a shared child",
          "[mcts][search][puct][reuse]") {
  // With the reference net, visit 1029 opens a list while another parent of a
  // shared child moves into its old slot. The simulation adds no new position.
  const Position position = random_position(22, poe2::kCellCount - 7);
  SearchOptions options = puct();
  options.tree_reuse = true;
  Search search{options};
  const auto first = search.search(position, EngineLimits{.nodes = 1028});
  require_sound_graph(search, first);
  const auto before = search.check_graph();
  const auto next = search.search(position, EngineLimits{.nodes = 1029});
  REQUIRE(next.reused_visits == 1028);
  REQUIRE(next.simulations == 1);
  REQUIRE(next.prunings == 0);
  require_sound_graph(search, next);
  const auto after = search.check_graph();
  REQUIRE(after.transpositions > before.transpositions);
  REQUIRE(after.arena_bytes_used == before.arena_bytes_used);
  REQUIRE(after.arena_bytes_stored < before.arena_bytes_stored);
  require_sound_graph(search, search.search(position, EngineLimits{.nodes = 2000}));
}

TEST_CASE("mcts with puct keeps one node for a position that several lines reach",
          "[mcts][search][puct]") {
  const Position position = position_after({"d4", "c3"});
  Search search{puct(64 * poe2::mcts::kMebibyte)};
  const SearchResult result = search.search(position, EngineLimits{.nodes = 20000});
  REQUIRE(result.prunings == 0);
  require_sound_graph(search, result);
  const PuctGraphReport report = search.check_graph();
  REQUIRE(report.transpositions > 0);
  REQUIRE(report.shared_edges >= 2 * report.transpositions);
}

// Each edge holds its child's win sum for the edge's visits as last seen, and a node's win sum is
// its own judgements plus what its edges' shares give it. A simulation through another parent
// changes a shared child behind the edge's back; a selection that reads the edge brings it, and
// its parent's win sum, up to date first, so that no parent keeps a value its child no longer has.
// check_graph() requires an edge whose child has one parent to agree with it exactly, and every
// node's win sum to agree with its edges, those brought up to date included.
TEST_CASE("mcts with puct brings a parent up to date with a child that other lines changed",
          "[mcts][search][puct]") {
  for (const Position& position : {position_after({"d4", "c3"}), random_position(12, 20)}) {
    Search search{puct(64 * poe2::mcts::kMebibyte)};
    for (const std::uint64_t simulations : {1, 2, 50, 3000, 12000}) {
      const SearchResult result = search.search(position, EngineLimits{.nodes = simulations});
      require_sound_graph(search, result);
    }
  }
}

TEST_CASE("mcts with puct prunes a graph of a mebibyte and keeps it sound",
          "[mcts][search][puct]") {
  const Position position = position_after({"d4", "c3"});
  Search search{reusing(puct())};
  const SearchResult first = search.search(position, EngineLimits{.nodes = 20000});
  REQUIRE(first.prunings > 2);
  require_sound_graph(search, first);
  REQUIRE(search.tree_storage_bytes() <= poe2::mcts::kMebibyte);

  const Position after = after_line(position, first.principal_variation, 1);
  const SearchResult second = search.search(after, EngineLimits{.nodes = 20000});
  REQUIRE(second.reused_visits == first.root_moves.front().visits);
  require_sound_graph(search, second);
  REQUIRE(Search{reusing(puct())}.search(position, EngineLimits{.nodes = 20000}) == first);
}

TEST_CASE("puct keeps descendants reached through an earlier allocation on a change of root",
          "[mcts][search][puct][reuse]") {
  Position position = random_position(4, poe2::kCellCount - 5);
  Search search{reusing(puct())};
  const SearchResult first = search.search(position, EngineLimits{.nodes = 12000});
  REQUIRE(first.prunings == 0);
  const auto move = poe2::parse_move("g6");
  const bool played = move.has_value() && position.play(move->square);
  REQUIRE(played);

  // The reference net visited every position below g6. A forward scan that skips the
  // children of earlier allocations keeps only 28 of the 1 + 4 + 12 + 12 + 6 positions.
  const SearchResult next = search.search(position, EngineLimits{.nodes = 0});
  REQUIRE(next.simulations == 0);
  REQUIRE(next.reused_visits > 0);
  REQUIRE(next.tree_nodes == 35);
  require_sound_graph(search, next);
}

TEST_CASE("mcts with puct keeps a continued graph sound", "[mcts][search][puct]") {
  const Position before = position_after({"d4", "c3"});
  Search search{reusing(puct(64 * poe2::mcts::kMebibyte))};
  SearchResult result = search.search(before, EngineLimits{.nodes = 8000});
  require_sound_graph(search, result);
  Position position = before;
  for (int move = 0; move < 4; ++move) {
    position = after_line(position, result.principal_variation, 1);
    const SearchResult next = search.search(position, EngineLimits{.nodes = 8000});
    REQUIRE(next.reused_visits > 0);
    REQUIRE(next.reused_visits + next.simulations == 8000);
    require_sound_graph(search, next);
    result = next;
  }
  // A position the graph does not hold starts a new one.
  const SearchResult fresh = search.search(before, EngineLimits{.nodes = 100});
  REQUIRE(fresh.reused_visits == 0);
  require_sound_graph(search, fresh);
}

TEST_CASE("mcts with puct chooses an edge by vector code as by portable code",
          "[mcts][search][puct]") {
  // The engine's random numbers are its own; these only make test cases, the same on both sides.
  std::mt19937_64 random{11};  // NOLINT(bugprone-random-generator-seed)
  const auto below = [&random](std::uint64_t bound) { return random() % bound; };
  const auto unit = [&random] { return static_cast<double>(random() >> 11U) * 0x1.0p-53; };
  std::array<std::uint8_t, poe2::kCellCount> squares{};
  std::iota(squares.begin(), squares.end(), std::uint8_t{0});
  for (int trial = 0; trial < 20000; ++trial) {
    const auto count = static_cast<std::size_t>(1 + below(poe2::kCellCount));
    std::ranges::shuffle(squares, random);
    // Ties: priors from a few values, visits and win sums repeated.
    const bool coarse = below(3) == 0;
    const std::size_t visited = below(count + 1);
    std::vector<poe2::mcts::PuctEdge> edges(count);
    for (std::size_t index = 0; index < count; ++index) {
      poe2::mcts::PuctEdge& edge = edges[index];
      edge.move = squares[index];
      edge.prior = coarse ? static_cast<float>(below(4)) / 8.0F : static_cast<float>(unit());
      if (below(20) == 0) {
        edge.prior = 0.0F;
      }
      if (index < visited || below(8) == 0) {
        edge.visits = coarse ? 1 + below(3) : 1 + below(below(2) == 0 ? 10 : 100000);
        const double share = coarse ? static_cast<double>(below(3)) / 2.0 : unit();
        edge.win_sum = static_cast<std::int64_t>(
            std::llrint(static_cast<double>(edge.visits) * share *
                        static_cast<double>(poe2::mcts::PuctEdge::kWinScale)));
      }
    }
    const bool sorted = below(2) == 0;
    if (sorted) {
      std::stable_sort(edges.begin() + 1, edges.end(),
                       [](const poe2::mcts::PuctEdge& left, const poe2::mcts::PuctEdge& right) {
                         return left.prior > right.prior;
                       });
    }
    const double puct = 0.5 + (3.0 * unit());
    std::uint64_t parent_visits = 1;
    for (const poe2::mcts::PuctEdge& edge : edges) {
      parent_visits += edge.visits;
    }
    const double exploration = puct * std::sqrt(static_cast<double>(parent_visits));
    const double first_play = coarse ? 0.25 : (1.5 * unit()) - 0.5;
    INFO("trial " << trial);
    REQUIRE(poe2::mcts::choose_puct_edge(edges, puct, exploration, first_play, sorted) ==
            poe2::mcts::choose_puct_edge_portable(edges, puct, exploration, first_play, sorted));
  }
}

namespace {

[[nodiscard]] SearchOptions on_threads(int threads, SearchOptions options = small_tree()) {
  options.threads = threads;
  return options;
}

// What threads sharing a tree must keep: the visit limit exactly, every visit at the root through
// one of its moves but at most `at_root` (UCB1's first, and simulations that found no room), a
// tree within its capacity, and legal lines.
void require_consistent_on_threads(const Position& position, const SearchResult& result,
                                   std::uint64_t visits, std::size_t capacity,
                                   std::uint64_t at_root = 4) {
  REQUIRE(result.reused_visits + result.simulations == visits);
  REQUIRE(root_move_visits(result) <= visits);
  REQUIRE(root_move_visits(result) + at_root >= visits);
  REQUIRE(result.tree_nodes <= capacity);
  REQUIRE(result.best_move == result.root_moves.front().move);
  for (const poe2::mcts::RootMove& move : result.root_moves) {
    REQUIRE(move.visits > 0);
    REQUIRE(move.win_rate >= 0.0);
    REQUIRE(move.win_rate <= 1.0);
    REQUIRE(move.draw_rate >= 0.0);
    REQUIRE(move.draw_rate <= 1.0);
  }
  require_lines_and_depths(position, result);
}

}  // namespace

TEST_CASE("mcts on threads returns legal, consistent results", "[mcts][search][threads]") {
  for (const SearchOptions& options :
       {on_threads(4, small_tree(Objective::kWin, Value::kPlayout)), on_threads(3),
        on_threads(2, small_tree(Objective::kMargin, Value::kPlayout))}) {
    Search search{options};
    for (const Position& position :
         {Position{}, position_after({"d4", "c3"}), random_position(7, 30)}) {
      const SearchResult result = search.search(position, EngineLimits{.nodes = 20000});
      require_consistent_on_threads(position, result, 20000, search.node_capacity());
      REQUIRE(result.tree_nodes <= 20001);
      REQUIRE(result.prunings == 0);
    }
  }
}

TEST_CASE("mcts on threads finds the one winning move of a late position",
          "[mcts][search][threads]") {
  int found = 0;
  for (std::uint64_t seed = 1; found < 4 && seed < 2000; ++seed) {
    const int empty_squares = 4 + static_cast<int>(seed % 2);
    const Position position = random_position(seed, poe2::kCellCount - empty_squares);
    const std::vector<ExactMove> moves = exact_moves(position);
    if (std::ranges::count_if(moves, [](const ExactMove& move) { return move.margin > 0; }) != 1) {
      continue;
    }
    ++found;

    const auto winner =
        std::ranges::find_if(moves, [](const ExactMove& move) { return move.margin > 0; });
    Search search{on_threads(4, small_tree(Objective::kWin, Value::kPlayout))};
    REQUIRE(best_square(search.search(position, EngineLimits{.nodes = 5000})) ==
            winner->square_index);
  }
  REQUIRE(found == 4);
}

TEST_CASE("mcts on threads prunes a full tree and keeps it consistent", "[mcts][search][threads]") {
  const Position position = position_after({"d4", "c3"});
  constexpr std::size_t kCapacity = 3000;
  SearchOptions options = on_threads(4, small_tree(Objective::kWin, Value::kPlayout));
  options.tree_bytes = kCapacity * sizeof(poe2::mcts::TreeNode);
  Search search{options};
  const SearchResult result = search.search(position, EngineLimits{.nodes = 60000});
  REQUIRE(result.prunings > 0);
  require_consistent_on_threads(position, result, 60000, kCapacity);
  REQUIRE(result.root_moves.size() ==
          static_cast<std::size_t>(std::popcount(position.legal_moves())));
}

namespace {

// A PUCT simulation that reaches a node while another thread adds its children judges the node
// itself, so a node's visits may exceed its children's by more than the first. These are rare:
// a hundredth of the visits bounds them.
[[nodiscard]] std::uint64_t puct_at_root(std::uint64_t visits) { return visits / 100; }

[[nodiscard]] SearchOptions puct_v1(std::size_t tree_bytes) {
  SearchOptions options = puct(tree_bytes);
  options.mcts_net = reference_mcts_net(poe2::mcts::kMctsV1Design);
  return options;
}

}  // namespace

TEST_CASE("mcts with puct on threads returns legal, consistent results",
          "[mcts][search][threads][puct]") {
  constexpr std::size_t kTreeBytes = 64 * poe2::mcts::kMebibyte;
  for (const SearchOptions& options :
       {on_threads(4, puct(kTreeBytes)), on_threads(2, puct_v1(kTreeBytes))}) {
    Search search{options};
    for (const Position& position :
         {Position{}, position_after({"d4", "c3"}), random_position(7, 30)}) {
      const SearchResult result = search.search(position, EngineLimits{.nodes = 20000});
      require_consistent_on_threads(position, result, 20000, search.node_capacity(),
                                    puct_at_root(20000));
      REQUIRE(result.prunings == 0);
      require_sound_graph(search, result);
    }
  }
}

TEST_CASE("mcts with puct on threads prunes a full tree and keeps it consistent",
          "[mcts][search][threads][puct]") {
  const Position position = position_after({"d4", "c3"});
  Search search{on_threads(4, puct(poe2::mcts::kMebibyte / 4))};
  const SearchResult result = search.search(position, EngineLimits{.nodes = 60000});
  REQUIRE(result.prunings > 0);
  require_consistent_on_threads(position, result, 60000, search.node_capacity(),
                                puct_at_root(60000));
  REQUIRE(search.check_graph().failure.empty());
}

TEST_CASE("mcts with puct on threads continues the tree of the position before",
          "[mcts][search][threads][puct]") {
  const Position before = position_after({"d4", "c3"});
  Search search{reusing(on_threads(4, puct(64 * poe2::mcts::kMebibyte)))};
  const SearchResult first = search.search(before, EngineLimits{.nodes = 8000});
  const Position after = after_line(before, first.principal_variation, 1);
  const SearchResult second = search.search(after, EngineLimits{.nodes = 12000});
  REQUIRE(second.reused_visits == first.root_moves.front().visits);
  require_consistent_on_threads(after, second, 12000, search.node_capacity(), puct_at_root(12000));
  require_sound_graph(search, second);
}

TEST_CASE("mcts with puct on threads prunes and continues a graph and keeps it sound",
          "[mcts][search][threads][puct]") {
  const Position before = position_after({"d4", "c3"});
  Search search{reusing(on_threads(4, puct(poe2::mcts::kMebibyte / 2)))};
  const SearchResult first = search.search(before, EngineLimits{.nodes = 30000});
  REQUIRE(first.prunings > 0);
  require_consistent_on_threads(before, first, 30000, search.node_capacity(), puct_at_root(30000));
  require_sound_graph(search, first);
  const Position after = after_line(before, first.principal_variation, 1);
  const SearchResult second = search.search(after, EngineLimits{.nodes = 30000});
  REQUIRE(second.reused_visits == first.root_moves.front().visits);
  REQUIRE(second.prunings > 0);
  // A pruning may have taken the reused root's edges, and their visits with them.
  require_consistent_on_threads(after, second, 30000, search.node_capacity(),
                                puct_at_root(30000) + second.reused_visits);
  require_sound_graph(search, second);
}

TEST_CASE("mcts on threads continues the tree of the position before", "[mcts][search][threads]") {
  const Position before = position_after({"d4", "c3"});
  Search search{reusing(on_threads(4))};
  const SearchResult first = search.search(before, EngineLimits{.nodes = 8000});
  const Position after = after_line(before, first.principal_variation, 1);
  const SearchResult second = search.search(after, EngineLimits{.nodes = 12000});
  REQUIRE(second.reused_visits == first.root_moves.front().visits);
  require_consistent_on_threads(after, second, 12000, search.node_capacity());
}

TEST_CASE("mcts on threads reports its progress and stops at its time limit",
          "[mcts][search][threads]") {
  const Position position = position_after({"d4", "c3"});
  for (const SearchOptions& options :
       {on_threads(4, small_tree(Objective::kWin, Value::kPlayout)), on_threads(4, puct())}) {
    Search search{options};
    std::vector<SearchResult> reports;
    const auto start = std::chrono::steady_clock::now();
    const SearchResult result =
        search.search(position, EngineLimits{.move_time = std::chrono::milliseconds{300}},
                      poe2::kStandardHandicapHalfPoints,
                      [&reports](const SearchResult& report) { reports.push_back(report); });
    REQUIRE(std::chrono::steady_clock::now() - start < std::chrono::milliseconds{2000});
    REQUIRE(result.simulations > 1000);
    REQUIRE_FALSE(reports.empty());
    for (std::size_t index = 1; index < reports.size(); ++index) {
      REQUIRE(reports[index].simulations >= reports[index - 1].simulations);
    }
    REQUIRE(reports.back().simulations <= result.simulations);
    require_lines_and_depths(position, result);
  }
}

TEST_CASE("mcts on threads counts the draws a handicap allows", "[mcts][search][threads]") {
  const Position position = position_after({"d4", "c3"});
  Search search{on_threads(4, small_tree(Objective::kWin, Value::kPlayout))};
  const SearchResult result = search.search(position, EngineLimits{.nodes = 20000}, 10);
  double draws = 0.0;
  for (const poe2::mcts::RootMove& move : result.root_moves) {
    draws += move.draw_rate * static_cast<double>(move.visits);
  }
  REQUIRE(draws > 0.0);
  require_consistent_on_threads(position, result, 20000, search.node_capacity());
}

TEST_CASE("mcts on threads stops once its simulations reach a depth on average",
          "[mcts][search][threads]") {
  const Position position = position_after({"d4", "c3"});
  constexpr std::uint64_t kMany = 1'000'000;
  for (const SearchOptions& options :
       {on_threads(4, small_tree(Objective::kWin, Value::kPlayout)), on_threads(4, puct())}) {
    Search search{options};
    const SearchResult result = search.search(position, EngineLimits{.depth = 2, .nodes = kMany});
    REQUIRE(result.simulations < kMany);
    REQUIRE(result.average_depth >= 2.0);
    require_lines_and_depths(position, result);
  }
}

TEST_CASE("mcts refuses a number of threads it cannot search with", "[mcts][search][threads]") {
  REQUIRE_THROWS_AS(Search{on_threads(0)}, std::invalid_argument);
  REQUIRE_THROWS_AS(Search{on_threads(poe2::mcts::kMaximumThreads + 1)}, std::invalid_argument);
  REQUIRE_NOTHROW(Search{on_threads(poe2::mcts::kMaximumThreads)});
  REQUIRE_NOTHROW(Search{on_threads(poe2::mcts::kMaximumThreads, puct())});
}

TEST_CASE("mcts on threads stops its helpers when a report throws", "[mcts][search][threads]") {
  const Position position = position_after({"d4", "c3"});
  for (const SearchOptions& options :
       {on_threads(4, small_tree(Objective::kWin, Value::kPlayout)), on_threads(4, puct())}) {
    Search search{options};
    REQUIRE_THROWS_AS(
        search.search(position, EngineLimits{.nodes = 1000000}, poe2::kStandardHandicapHalfPoints,
                      [](const SearchResult&) { throw std::runtime_error{"stop"}; }),
        std::runtime_error);
    const SearchResult result = search.search(position, EngineLimits{.nodes = 2000});
    require_consistent_on_threads(position, result, 2000, search.node_capacity(),
                                  options.selection == poe2::mcts::Selection::kPuct ? 20 : 4);
  }
}

namespace {

// A search reads its stop signal where it reads its clock, after every this many simulations.
constexpr std::uint64_t kSimulationsPerStopCheck = 64;

[[nodiscard]] EngineLimits stoppable(EngineLimits limits, const std::atomic<std::int32_t>& word,
                                     std::int32_t runs_while) {
  limits.stop = poe2::engine::StopSignal{.word = &word, .runs_while = runs_while};
  return limits;
}

}  // namespace

TEST_CASE("mcts searches as before while its stop signal holds its value", "[mcts][search][stop]") {
  const Position position = position_after({"d4", "c3", "e5"});
  const std::atomic<std::int32_t> word{7};
  for (const SearchOptions& options : {small_tree(Objective::kWin, Value::kPlayout), puct()}) {
    Search plain{options};
    Search signalled{options};
    REQUIRE(signalled.search(position, stoppable(EngineLimits{.nodes = 2000}, word, 7)) ==
            plain.search(position, EngineLimits{.nodes = 2000}));
  }
}

TEST_CASE("mcts stops as when its time runs out once its stop signal changes",
          "[mcts][search][stop]") {
  const Position position = position_after({"d4", "c3"});
  for (const SearchOptions& options :
       {small_tree(Objective::kWin, Value::kPlayout), puct(),
        on_threads(4, small_tree(Objective::kWin, Value::kPlayout)), on_threads(4, puct())}) {
    Search search{options};
    std::atomic<std::int32_t> word{1};
    std::optional<std::uint64_t> stopped_after;
    const auto start = std::chrono::steady_clock::now();
    const SearchResult result = search.search(
        position, stoppable(EngineLimits{.move_time = std::chrono::minutes{1}}, word, 1),
        poe2::kStandardHandicapHalfPoints, [&](const SearchResult& report) {
          if (!stopped_after.has_value()) {
            word.store(2);
            stopped_after = report.simulations;
          }
        });
    REQUIRE(std::chrono::steady_clock::now() - start < std::chrono::seconds{10});
    REQUIRE(stopped_after.has_value());
    if (options.threads == 1 && stopped_after.has_value()) {
      REQUIRE(result.simulations >= *stopped_after);
      REQUIRE(result.simulations <= *stopped_after + kSimulationsPerStopCheck);
    }
    require_lines_and_depths(position, result);
  }
}

TEST_CASE("mcts stopped before it starts names the first legal move", "[mcts][search][stop]") {
  const std::atomic<std::int32_t> word{2};
  Search search{small_tree(Objective::kWin, Value::kPlayout)};
  const SearchResult result =
      search.search(Position{}, stoppable(EngineLimits{.nodes = 2000}, word, 1));
  REQUIRE(result.simulations == 0);
  REQUIRE(result.root_moves.empty());
  REQUIRE(result.best_move == poe2::Move{.square = poe2::square_from_index(0)});
}

namespace {

[[nodiscard]] std::array<std::uint64_t, poe2::kCellCount> visits_by_square(
    const SearchResult& result) {
  std::array<std::uint64_t, poe2::kCellCount> visits{};
  for (const poe2::mcts::RootMove& move : result.root_moves) {
    visits[static_cast<std::size_t>(poe2::square_index(move.move.square))] = move.visits;
  }
  return visits;
}

[[nodiscard]] std::array<double, poe2::kCellCount> net_priors(const poe2::mcts::MctsNet& net,
                                                              const Position& position,
                                                              int handicap_half_points) {
  poe2::mcts::LeafEvaluation evaluation{};
  net.evaluate_leaf(position.board().bits(poe2::Player::kOne),
                    position.board().bits(poe2::Player::kTwo), position.side_to_move(),
                    position.ply(), handicap_half_points, true, evaluation);
  std::array<double, poe2::kCellCount> priors{};
  for (std::size_t index = 0; index < evaluation.move_count; ++index) {
    priors[evaluation.moves[index]] = static_cast<double>(evaluation.priors[index]);
  }
  return priors;
}

}  // namespace

TEST_CASE("an explored search that explores nothing searches as search() does",
          "[mcts][search][puct][explore]") {
  constexpr std::uint64_t kSimulations = 600;
  constexpr int kHandicap = 14;
  for (const double first_play_reduction : {0.0, 0.2}) {
    SearchOptions options = puct();
    options.first_play_reduction = first_play_reduction;
    Search plain{options};
    Search explored{options};
    for (const Position& position : {Position{}, position_after({"d4", "c3"}),
                                     random_position(7, 30), random_position(8, 46)}) {
      const SearchResult expected =
          plain.search(position, EngineLimits{.nodes = kSimulations}, kHandicap);
      const poe2::mcts::ExploredSearchResult result = explored.search_explored(
          position, kSimulations, kHandicap,
          poe2::mcts::RootExploration{.first_play_reduction = first_play_reduction});
      CHECK(result.result == expected);
      CHECK(result.priors == net_priors(*options.mcts_net, position, kHandicap));
      CHECK(explored.check_graph().failure.empty());
    }
  }
}

TEST_CASE("root noise steers an explored search and leaves the net's priors in the graph",
          "[mcts][search][puct][explore]") {
  constexpr std::uint64_t kSimulations = 800;
  constexpr int kHandicap = 14;
  const Position position = position_after({"d4", "c3"});
  const SearchOptions options = puct();
  const std::array<double, poe2::kCellCount> priors =
      net_priors(*options.mcts_net, position, kHandicap);
  // All the noise on the legal move the net likes least.
  int least = -1;
  for (int square = 0; square < poe2::kCellCount; ++square) {
    if ((position.legal_moves() & (Bitboard{1} << square)) != 0 &&
        (least < 0 ||
         priors[static_cast<std::size_t>(square)] < priors[static_cast<std::size_t>(least)])) {
      least = square;
    }
  }
  REQUIRE(least >= 0);
  poe2::mcts::RootExploration exploration{.noise_weight = 0.25};
  exploration.noise[static_cast<std::size_t>(least)] = 1.0;

  Search search{options};
  const SearchResult plain =
      search.search(position, EngineLimits{.nodes = kSimulations}, kHandicap);
  const poe2::mcts::ExploredSearchResult noisy =
      search.search_explored(position, kSimulations, kHandicap, exploration);
  CHECK(noisy.result.simulations == kSimulations);
  CHECK(visits_by_square(noisy.result)[static_cast<std::size_t>(least)] >
        10 * std::max<std::uint64_t>(visits_by_square(plain)[static_cast<std::size_t>(least)], 1));
  CHECK(noisy.priors == priors);
  const PuctGraphReport report = search.check_graph();
  CHECK(report.failure.empty());
  CHECK(report.largest_win_error < 1e-9);
  CHECK(search.search_explored(position, kSimulations, kHandicap, exploration) == noisy);
}

TEST_CASE("ordinary PUCT keeps each explored root move linked to its child",
          "[mcts][search][puct][explore][reuse]") {
  constexpr int kHandicap = 14;
  constexpr std::uint64_t kVisits = 4000;
  const Position position = position_after({"d4", "c3"});
  SearchOptions options = puct();
  options.tree_reuse = true;
  options.first_play_reduction = 0.2;
  poe2::mcts::RootExploration exploration{.noise_weight = 0.25, .forced_playouts = 2.0};
  const Bitboard legal = position.legal_moves();
  for (std::size_t i = 0; i < exploration.noise.size(); ++i) {
    if ((legal & (Bitboard{1} << i)) != 0) {
      exploration.noise[i] = 1.0 / std::popcount(legal);
    }
  }

  Search search{options};
  const auto explored = search.search_explored(position, kVisits, kHandicap, exploration);
  require_sound_graph(search, explored.result);
  const auto before = visits_by_square(explored.result);
  const auto continued = search.search(position, EngineLimits{.nodes = kVisits + 1}, kHandicap);
  REQUIRE(continued.reused_visits == kVisits);
  REQUIRE(continued.simulations == 1);
  require_sound_graph(search, continued);
  const auto after = visits_by_square(continued);
  for (std::size_t i = 0; i < before.size(); ++i) {
    REQUIRE(after[i] >= before[i]);
  }
}

TEST_CASE("ordinary PUCT considers an explored move beyond the first unvisited move",
          "[mcts][search][puct][explore][reuse]") {
  constexpr int kHandicap = 14;
  const Position position;
  SearchOptions options = puct();
  options.tree_reuse = true;
  options.puct = 0.01;
  options.first_play_reduction = 1.0;
  const auto priors = net_priors(*options.mcts_net, position, kHandicap);
  const auto least = std::ranges::min_element(priors);
  REQUIRE(*least < *std::ranges::max_element(priors));
  const auto square = static_cast<std::size_t>(least - priors.begin());
  poe2::mcts::RootExploration noise{.noise_weight = 1.0};
  noise.noise[square] = 1.0;

  Search search{options};
  const auto explored = search.search_explored(position, 2, kHandicap, noise);
  REQUIRE(visits_by_square(explored.result)[square] == 1);
  // With a reduction of 1 the unvisited moves score at most c * sqrt(2).
  REQUIRE(explored.result.root_moves.front().win_rate > options.puct * std::sqrt(2.0));
  const auto next = search.search(position, EngineLimits{.nodes = 3}, kHandicap);
  REQUIRE(next.reused_visits == 2);
  REQUIRE(visits_by_square(next)[square] == 2);
  require_sound_graph(search, next);
}

TEST_CASE("forced playouts visit each root move by its prior", "[mcts][search][puct][explore]") {
  constexpr std::uint64_t kSimulations = 600;
  constexpr int kHandicap = 14;
  // The reference net's priors are nearly even, so a factor this large is needed to force a move
  // that the search would not have visited as often anyway.
  constexpr double kForced = 8.0;
  constexpr double kFirstPlayReduction = 0.2;
  SearchOptions options = puct();
  options.first_play_reduction = kFirstPlayReduction;
  for (const Position& position : {Position{}, random_position(7, 30)}) {
    Search search{options};
    const poe2::mcts::ExploredSearchResult free = search.search_explored(
        position, kSimulations, kHandicap,
        poe2::mcts::RootExploration{.first_play_reduction = kFirstPlayReduction});
    const poe2::mcts::ExploredSearchResult forced = search.search_explored(
        position, kSimulations, kHandicap,
        poe2::mcts::RootExploration{.forced_playouts = kForced,
                                    .first_play_reduction = kFirstPlayReduction});
    const std::array<std::uint64_t, poe2::kCellCount> visits = visits_by_square(forced.result);
    const std::array<std::uint64_t, poe2::kCellCount> free_visits = visits_by_square(free.result);
    int raised = 0;
    for (int square = 0; square < poe2::kCellCount; ++square) {
      const auto index = static_cast<std::size_t>(square);
      if ((position.legal_moves() & (Bitboard{1} << square)) == 0) {
        CHECK(visits[index] == 0);
        continue;
      }
      // Forcing is decided before each simulation, from the root moves' visits so far, the last
      // decided with kSimulations - 2 of them.
      const auto floor = static_cast<std::uint64_t>(std::floor(
          std::sqrt(kForced * forced.priors[index] * static_cast<double>(kSimulations - 2))));
      CHECK(visits[index] >= floor);
      raised += visits[index] > free_visits[index] ? 1 : 0;
    }
    CHECK(raised > 0);
    CHECK(forced.priors == free.priors);
  }
}

TEST_CASE("an explored search's root has a first-play reduction of its own",
          "[mcts][search][puct][explore]") {
  constexpr std::uint64_t kSimulations = 400;
  constexpr int kHandicap = 14;
  SearchOptions options = puct();
  options.first_play_reduction = 0.2;
  Search search{options};
  const Position position = random_position(7, 30);
  const SearchResult reduced =
      search.search(position, EngineLimits{.nodes = kSimulations}, kHandicap);
  const poe2::mcts::ExploredSearchResult root_unreduced = search.search_explored(
      position, kSimulations, kHandicap, poe2::mcts::RootExploration{.first_play_reduction = 0.0});
  CHECK(root_unreduced.result.root_moves.size() > reduced.root_moves.size());
  CHECK(search.check_graph().failure.empty());

  // Below the root, nodes keep the options' reduction.
  options.first_play_reduction = 0.0;
  Search unreduced{options};
  CHECK(unreduced.search(position, EngineLimits{.nodes = kSimulations}, kHandicap) !=
        root_unreduced.result);
}

TEST_CASE("an explored search needs PUCT on one thread, simulations, and a move",
          "[mcts][search][puct][explore]") {
  Search ucb1{small_tree()};
  CHECK_THROWS_AS(ucb1.search_explored(Position{}, 10, 14, {}), std::invalid_argument);
  SearchOptions threaded = puct();
  threaded.threads = 2;
  Search two{threaded};
  CHECK_THROWS_AS(two.search_explored(Position{}, 10, 14, {}), std::invalid_argument);
  Search search{puct()};
  CHECK_THROWS_AS(search.search_explored(Position{}, 0, 14, {}), std::invalid_argument);
  CHECK_THROWS_AS(search.search_explored(random_position(3, poe2::kCellCount), 10, 14, {}),
                  std::invalid_argument);
  CHECK_NOTHROW(search.search_explored(Position{}, 10, 14, {}));
}
