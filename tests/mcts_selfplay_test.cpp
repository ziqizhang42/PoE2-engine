#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/mcts/selfplay.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/symmetry.hpp"

namespace fs = std::filesystem;
namespace selfplay = poe2::mcts::selfplay;
using Catch::Matchers::ContainsSubstring;
using poe2::Bitboard;
using poe2::kCellCount;
using poe2::Position;
using poe2::Symmetry;

namespace {

class TemporaryDirectory final {
 public:
  explicit TemporaryDirectory(const std::string& name)
      : path_(fs::temp_directory_path() / (name + "-" + std::to_string(::getpid()))) {
    fs::remove_all(path_);
  }
  TemporaryDirectory(const TemporaryDirectory&) = delete;
  TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
  ~TemporaryDirectory() { fs::remove_all(path_); }

  [[nodiscard]] const fs::path& path() const noexcept { return path_; }

 private:
  fs::path path_;
};

[[nodiscard]] selfplay::SelfplayOptions playout_options(std::uint64_t games) {
  return selfplay::SelfplayOptions{
      .corpus_id = "test",
      .seed = 11,
      .games = games,
      .simulations = 40,
      .temperature_plies = 12,
      .workers = 1,
      .search = poe2::mcts::SearchOptions{.tree_bytes = poe2::mcts::kMebibyte},
  };
}

[[nodiscard]] std::shared_ptr<const poe2::mcts::MctsNet> reference_net() {
  return poe2::mcts::load_any_net_file(fs::path{POE2_SOURCE_DIR} / "tests" / "fixtures" /
                                       "mcts-nets" / "mcts-v0" / "reference.poe2net")
      .mcts;
}

[[nodiscard]] selfplay::SelfplayOptions puct_options(std::uint64_t games) {
  selfplay::SelfplayOptions options = playout_options(games);
  options.simulations = 60;
  options.search = poe2::mcts::SearchOptions{.value = poe2::mcts::Value::kNet,
                                             .selection = poe2::mcts::Selection::kPuct,
                                             .mcts_net = reference_net(),
                                             .tree_bytes = poe2::mcts::kMebibyte};
  return options;
}

// Every setting of mcts6's self-play, at a test's size.
[[nodiscard]] selfplay::SelfplayOptions explored_options(std::uint64_t games) {
  selfplay::SelfplayOptions options = puct_options(games);
  options.start_plies = 12;
  options.start_mix = selfplay::StartMix::kEngines;
  options.handicap_min_half_points = 8;
  options.handicap_max_half_points = 20;
  options.handicap_core_min_half_points = 12;
  options.handicap_core_max_half_points = 16;
  options.handicap_core_percent = 80;
  options.fast_simulations = 20;
  options.fast_temperature = 0.5;
  options.root_noise_weight = 0.25;
  options.forced_playouts = 2.0;
  options.root_first_play_reduction = 0.0;
  options.search.first_play_reduction = 0.2;
  return options;
}

// Each game's records, in order of game.
[[nodiscard]] std::vector<std::span<const selfplay::GameRecord>> games_of(
    std::span<const selfplay::GameRecord> records, std::uint64_t games) {
  std::vector<std::span<const selfplay::GameRecord>> result;
  std::size_t begin = 0;
  for (std::uint64_t game = 0; game < games; ++game) {
    std::size_t end = begin;
    while (end < records.size() && records[end].game == game) {
      ++end;
    }
    result.push_back(records.subspan(begin, end - begin));
    begin = end;
  }
  REQUIRE(begin == records.size());
  return result;
}

[[nodiscard]] Bitboard turned(Symmetry symmetry, Bitboard bits) {
  return poe2::transform_bitboard(symmetry, bits);
}

[[nodiscard]] int turned_square(Symmetry symmetry, int square) {
  return poe2::square_index(poe2::transform_square(symmetry, poe2::square_from_index(square)));
}

// The same game played on a turned board.
[[nodiscard]] std::vector<selfplay::GameRecord> turned_game(
    std::span<const selfplay::GameRecord> records, Symmetry symmetry, std::uint64_t game) {
  std::vector<selfplay::GameRecord> result;
  for (const selfplay::GameRecord& record : records) {
    selfplay::GameRecord copy = record;
    copy.game = game;
    copy.player_one = turned(symmetry, record.player_one);
    copy.player_two = turned(symmetry, record.player_two);
    copy.move = static_cast<std::uint8_t>(turned_square(symmetry, record.move));
    for (int square = 0; square < kCellCount; ++square) {
      copy.visits[static_cast<std::size_t>(turned_square(symmetry, square))] =
          record.visits[static_cast<std::size_t>(square)];
    }
    result.push_back(copy);
  }
  return result;
}

[[nodiscard]] selfplay::Chunk chunk_of(std::uint64_t begin, std::uint64_t end,
                                       std::vector<selfplay::GameRecord> records) {
  return selfplay::Chunk{
      .game_begin = begin, .game_end = end, .git_commit = "commit", .records = std::move(records)};
}

[[nodiscard]] std::uint64_t visit_total(std::span<const std::uint32_t> visits) {
  return std::accumulate(visits.begin(), visits.end(), std::uint64_t{0});
}

}  // namespace

TEST_CASE("a self-play game records every move with its search and the result",
          "[mcts][selfplay]") {
  const selfplay::SelfplayOptions options = playout_options(1);
  const std::vector<selfplay::GameRecord> records = selfplay::play_game(options, 0);
  REQUIRE(records.size() == static_cast<std::size_t>(kCellCount));

  Position position;
  for (const selfplay::GameRecord& record : records) {
    CHECK(record.ply == position.ply());
    CHECK(record.player_one == position.board().bits(poe2::Player::kOne));
    CHECK(record.player_two == position.board().bits(poe2::Player::kTwo));
    CHECK(visit_total(record.visits) > 0);
    CHECK(record.root_value >= 0.0);
    CHECK(record.root_value <= 1.0);
    for (int square = 0; square < kCellCount; ++square) {
      if ((position.legal_moves() & (Bitboard{1} << square)) == 0) {
        CHECK(record.visits[static_cast<std::size_t>(square)] == 0);
      }
    }
    REQUIRE(position.play(poe2::square_from_index(record.move)));
  }
  const poe2::ScoreByPlayer scores = position.scores();
  const int margin = (2 * (scores.player_one - scores.player_two)) -
                     poe2::mcts::selfplay::kSelfPlayHandicapHalfPoints;
  CHECK(records.front().final_margin == margin);
  CHECK(records[1].final_margin == -margin);
  CHECK(records.front().result == (margin > 0 ? 2 : 0));
  CHECK(records[1].result == (margin > 0 ? 0 : 2));
}

TEST_CASE("self-play plays the same games whatever the workers", "[mcts][selfplay][workers]") {
  selfplay::SelfplayOptions options = playout_options(6);
  const selfplay::Chunk serial = selfplay::play_chunk(options, 0, 6);
  options.workers = 4;
  const selfplay::Chunk parallel = selfplay::play_chunk(options, 0, 6);
  CHECK(serial.records == parallel.records);
  CHECK(serial.records.size() == 6 * static_cast<std::size_t>(kCellCount));

  const std::vector<selfplay::GameRecord> alone = selfplay::play_game(options, 3);
  CHECK(std::equal(alone.begin(), alone.end(),
                   serial.records.begin() + (std::ptrdiff_t{3} * kCellCount)));
}

TEST_CASE("temperature draws differ between games and seeds", "[mcts][selfplay]") {
  selfplay::SelfplayOptions options = playout_options(2);
  const std::vector<selfplay::GameRecord> first = selfplay::play_game(options, 0);
  const std::vector<selfplay::GameRecord> second = selfplay::play_game(options, 1);
  options.seed = 12;
  const std::vector<selfplay::GameRecord> reseeded = selfplay::play_game(options, 0);
  const auto moves = [](std::span<const selfplay::GameRecord> records) {
    std::vector<int> result;
    for (const selfplay::GameRecord& record : records) {
      result.push_back(record.move);
    }
    return result;
  };
  CHECK(moves(first) != moves(second));
  CHECK(moves(first) != moves(reseeded));

  options.temperature_plies = 0;
  CHECK(moves(selfplay::play_game(options, 0)) == moves(selfplay::play_game(options, 1)));
}

TEST_CASE("PUCT self-play with an MCTS net is reproducible", "[mcts][selfplay][puct]") {
  selfplay::SelfplayOptions options = puct_options(3);
  const selfplay::Chunk serial = selfplay::play_chunk(options, 0, 3);
  options.workers = 3;
  CHECK(selfplay::play_chunk(options, 0, 3).records == serial.records);
  CHECK_THAT(selfplay::settings_text(options),
             ContainsSubstring("selection=puct\n") &&
                 ContainsSubstring("mcts_net=" + std::string{reference_net()->sha256()}));
}

TEST_CASE("a corpus does not depend on how its games were chunked", "[mcts][selfplay]") {
  const selfplay::SelfplayOptions options = playout_options(7);
  const std::array whole{selfplay::play_chunk(options, 0, 7)};
  const std::array pieces{selfplay::play_chunk(options, 4, 7), selfplay::play_chunk(options, 0, 2),
                          selfplay::play_chunk(options, 2, 4)};
  const selfplay::Corpus corpus = selfplay::assemble(options, whole);
  CHECK(selfplay::assemble(options, pieces).positions == corpus.positions);
  CHECK(corpus.game_records == 7 * static_cast<std::uint64_t>(kCellCount));

  std::uint64_t copies = 0;
  std::uint64_t visits = 0;
  for (const selfplay::PositionRecord& position : corpus.positions) {
    copies += position.count;
    visits += visit_total(position.visits);
    CHECK(position.split == selfplay::split_of(position.player_one, position.player_two));
  }
  std::uint64_t recorded_visits = 0;
  for (const selfplay::GameRecord& record : whole.front().records) {
    recorded_visits += visit_total(record.visits);
  }
  CHECK(copies == corpus.game_records);
  CHECK(visits == recorded_visits);

  const selfplay::PositionRecord& empty = corpus.positions.front();
  CHECK(empty.player_one == 0);
  CHECK(empty.player_two == 0);
  CHECK(empty.count == 7);
  CHECK(std::ranges::is_sorted(corpus.positions, [](const auto& left, const auto& right) {
    return left.player_one != right.player_one ? left.player_one < right.player_one
                                               : left.player_two < right.player_two;
  }));
  CHECK(std::ranges::adjacent_find(corpus.positions, [](const auto& left, const auto& right) {
          return left.player_one == right.player_one && left.player_two == right.player_two;
        }) == corpus.positions.end());
}

TEST_CASE("turned and mirrored copies of a position merge in its canonical orientation",
          "[mcts][selfplay][symmetry]") {
  selfplay::SelfplayOptions options = playout_options(3);
  const std::vector<selfplay::GameRecord> game = selfplay::play_game(options, 0);
  const std::array chunks{
      chunk_of(0, 1, game),
      chunk_of(1, 2, turned_game(game, Symmetry::kRotate90, 1)),
      chunk_of(2, 3, turned_game(game, Symmetry::kReflectAntiDiagonal, 2)),
  };
  const selfplay::Corpus corpus = selfplay::assemble(options, chunks);
  REQUIRE(corpus.positions.size() == game.size());
  int asymmetric = 0;
  for (const selfplay::PositionRecord& position : corpus.positions) {
    const selfplay::GameRecord& original = game[position.ply];
    const poe2::CanonicalPositionKey canonical = poe2::canonicalize_position_key(
        poe2::make_position_key(original.player_one, original.player_two,
                                original.ply % 2 == 0 ? poe2::Player::kOne : poe2::Player::kTwo));
    CHECK(position.count == 3);
    CHECK(position.result_sum == 3U * original.result);
    CHECK(position.final_margin_sum == 3 * original.final_margin);
    CHECK(visit_total(position.visits) == 3 * visit_total(original.visits));
    // A position that a turn or mirror leaves unchanged has more than one canonical orientation,
    // and its copies' visits may land on squares that the turn exchanges.
    const bool symmetric =
        std::ranges::count_if(poe2::kAllSymmetries, [&](Symmetry symmetry) {
          return poe2::transform_position_key(symmetry, canonical.key) == canonical.key;
        }) > 1;
    if (symmetric) {
      continue;
    }
    ++asymmetric;
    for (int square = 0; square < kCellCount; ++square) {
      CHECK(position.visits[static_cast<std::size_t>(turned_square(canonical.transform, square))] ==
            3 * original.visits[static_cast<std::size_t>(square)]);
    }
  }
  CHECK(asymmetric > 40);
}

TEST_CASE("assembly refuses chunks that do not make a corpus", "[mcts][selfplay]") {
  const selfplay::SelfplayOptions options = playout_options(2);
  const std::vector<selfplay::GameRecord> game = selfplay::play_game(options, 0);
  const std::vector<selfplay::GameRecord> other = selfplay::play_game(options, 1);

  const std::array missing{chunk_of(0, 1, game)};
  CHECK_THROWS_WITH(selfplay::assemble(options, missing),
                    ContainsSubstring("do not cover each game once"));

  std::array builds{chunk_of(0, 1, game), chunk_of(1, 2, other)};
  builds[1].git_commit = "another";
  CHECK_THROWS_WITH(selfplay::assemble(options, builds), ContainsSubstring("more than one build"));

  std::vector<selfplay::GameRecord> wrong_result = other;
  for (selfplay::GameRecord& record : wrong_result) {
    record.final_margin = -record.final_margin;
    record.result = static_cast<std::uint8_t>(2 - record.result);
  }
  const std::array lying{chunk_of(0, 1, game), chunk_of(1, 2, wrong_result)};
  CHECK_THROWS_WITH(selfplay::assemble(options, lying),
                    ContainsSubstring("records a result that its moves do not give"));

  std::vector<selfplay::GameRecord> skipped = other;
  skipped[5].move = skipped[4].move;
  const std::array broken{chunk_of(0, 1, game), chunk_of(1, 2, skipped)};
  CHECK_THROWS_WITH(selfplay::assemble(options, broken), ContainsSubstring("inconsistent"));
}

TEST_CASE("self-play records serialize at their documented sizes", "[mcts][selfplay][format]") {
  const selfplay::SelfplayOptions options = playout_options(2);
  const std::array chunks{selfplay::play_chunk(options, 0, 2)};
  const std::vector<selfplay::GameRecord>& games = chunks.front().records;
  const std::vector<std::uint8_t> game_bytes = selfplay::serialize_game_records(games);
  CHECK(game_bytes.size() == games.size() * selfplay::kGameRecordBytes);
  CHECK(selfplay::parse_game_records(game_bytes) == games);

  const selfplay::Corpus corpus = selfplay::assemble(options, chunks);
  const std::vector<std::uint8_t> position_bytes = selfplay::serialize_positions(corpus.positions);
  CHECK(position_bytes.size() == corpus.positions.size() * selfplay::kPositionRecordBytes);
  CHECK(selfplay::parse_positions(position_bytes) == corpus.positions);

  std::vector<selfplay::FeatureRecord> features;
  features.reserve(corpus.positions.size());
  for (const selfplay::PositionRecord& position : corpus.positions) {
    features.push_back(selfplay::features_of(position));
  }
  const std::vector<std::uint8_t> feature_bytes = selfplay::serialize_features(features);
  CHECK(feature_bytes.size() == features.size() * selfplay::kFeatureRecordBytes);
  CHECK(selfplay::parse_features(feature_bytes) == features);

  const std::span<const std::uint8_t> truncated{position_bytes.data(), position_bytes.size() - 1};
  CHECK_THROWS(selfplay::parse_positions(truncated));
}

TEST_CASE("feature records hold each empty square's gains and the side to move's margin",
          "[mcts][selfplay][features]") {
  const selfplay::SelfplayOptions options = playout_options(1);
  for (const selfplay::GameRecord& record : selfplay::play_game(options, 0)) {
    const selfplay::PositionRecord position{
        .player_one = record.player_one, .player_two = record.player_two, .ply = record.ply};
    const selfplay::FeatureRecord features = selfplay::features_of(position);
    const Position game_position = selfplay::position_of(record.player_one, record.player_two);
    const bool first = game_position.side_to_move() == poe2::Player::kOne;
    CHECK(features.margin == poe2::mcts::side_to_move_margin(
                                 game_position, poe2::mcts::selfplay::kSelfPlayHandicapHalfPoints));
    for (int square = 0; square < kCellCount; ++square) {
      const auto index = static_cast<std::size_t>(square);
      if ((game_position.legal_moves() & (Bitboard{1} << square)) == 0) {
        CHECK(features.own_gains[index] == selfplay::kOccupiedGain);
        CHECK(features.opponent_gains[index] == selfplay::kOccupiedGain);
        continue;
      }
      const poe2::ScoreByPlayer gains = game_position.score_gains_unchecked(square);
      CHECK(features.own_gains[index] == (first ? gains.player_one : gains.player_two));
      CHECK(features.opponent_gains[index] == (first ? gains.player_two : gains.player_one));
    }
  }
  CHECK(selfplay::features_of(selfplay::PositionRecord{}).margin ==
        -poe2::mcts::selfplay::kSelfPlayHandicapHalfPoints);
  CHECK_THROWS_AS(selfplay::position_of(0, 1), std::invalid_argument);
}

TEST_CASE("splits come from the canonical position alone", "[mcts][selfplay][splits]") {
  const selfplay::SelfplayOptions options = playout_options(8);
  const std::array chunks{selfplay::play_chunk(options, 0, 8)};
  const selfplay::Corpus corpus = selfplay::assemble(options, chunks);
  std::array<std::size_t, 3> counts{};
  for (const selfplay::PositionRecord& position : corpus.positions) {
    ++counts[static_cast<std::size_t>(position.split)];
  }
  CHECK(counts[0] > counts[1]);
  CHECK(counts[0] > counts[2]);
  CHECK(counts[1] > 0);
  CHECK(counts[2] > 0);
}

TEST_CASE("self-play artifacts are create-only and checked when read", "[mcts][selfplay][files]") {
  const TemporaryDirectory root{"poe2-mcts-selfplay-test"};
  selfplay::SelfplayOptions options = playout_options(3);
  const selfplay::Chunk first = selfplay::play_chunk(options, 0, 2);
  const selfplay::Chunk second = selfplay::play_chunk(options, 2, 3);
  const fs::path chunks = root.path() / "chunks";
  selfplay::reserve_chunk(chunks / "a");
  selfplay::write_chunk(chunks / "a", options, first);
  selfplay::reserve_chunk(chunks / "b");
  selfplay::write_chunk(chunks / "b", options, second);
  CHECK_THROWS_WITH(selfplay::reserve_chunk(chunks / "a"), ContainsSubstring("already exists"));

  const selfplay::Chunk read = selfplay::read_chunk(chunks / "a", options);
  CHECK(read.records == first.records);
  CHECK(read.game_begin == 0);
  CHECK(read.game_end == 2);
  CHECK(read.git_commit == first.git_commit);

  selfplay::SelfplayOptions other = options;
  other.simulations = 41;
  CHECK_THROWS_WITH(selfplay::read_chunk(chunks / "a", other), ContainsSubstring("other settings"));

  const std::array both{read, selfplay::read_chunk(chunks / "b", options)};
  const selfplay::Corpus corpus = selfplay::assemble(options, both);
  selfplay::write_corpus(root.path() / "corpus", options, corpus);
  CHECK(selfplay::read_corpus(root.path() / "corpus") == corpus.positions);
  CHECK_THROWS(selfplay::write_corpus(root.path() / "corpus", options, corpus));

  CHECK(selfplay::write_features(root.path() / "features", root.path() / "corpus") ==
        corpus.positions.size());
  CHECK(fs::is_regular_file(root.path() / "features" / "COMPLETE"));
  CHECK_FALSE(fs::exists(root.path() / "features" / "INCOMPLETE"));

  {
    std::fstream file{chunks / "b" / "chunk.bin", std::ios::in | std::ios::out | std::ios::binary};
    file.seekp(-1, std::ios::end);
    file.put('\x7f');
  }
  CHECK_THROWS_WITH(selfplay::read_chunk(chunks / "b", options),
                    ContainsSubstring("does not match its digest"));

  selfplay::reserve_chunk(chunks / "c");
  CHECK_THROWS_WITH(selfplay::read_chunk(chunks / "c", options),
                    ContainsSubstring("not a completed artifact"));
}

TEST_CASE("a game with start plies records the moves after them", "[mcts][selfplay][start]") {
  selfplay::SelfplayOptions options = playout_options(24);
  options.start_plies = 30;
  std::array<bool, kCellCount> started{};
  for (std::uint64_t game = 0; game < options.games; ++game) {
    const std::vector<selfplay::GameRecord> records = selfplay::play_game(options, game);
    REQUIRE_FALSE(records.empty());
    const int start = records.front().ply;
    CHECK(start <= 30);
    CHECK(records.size() == static_cast<std::size_t>(kCellCount - start));
    CHECK(std::popcount(records.front().player_one) == (start + 1) / 2);
    CHECK(std::popcount(records.front().player_two) == start / 2);
    CHECK(selfplay::play_game(options, game) == records);
    started[static_cast<std::size_t>(start)] = true;
  }
  CHECK(std::ranges::count(started, true) >= 10);

  const selfplay::Chunk serial = selfplay::play_chunk(options, 0, options.games);
  options.workers = 3;
  CHECK(selfplay::play_chunk(options, 0, options.games).records == serial.records);
  const std::array whole{serial};
  CHECK(selfplay::assemble(options, whole).game_records == serial.records.size());

  std::vector<selfplay::GameRecord> shortened = serial.records;
  const auto later = std::ranges::find_if(
      shortened, [](const selfplay::GameRecord& record) { return record.ply > 0; });
  REQUIRE(later != shortened.end());
  shortened.erase(later);
  const std::array cut{chunk_of(0, options.games, std::move(shortened))};
  CHECK_THROWS_AS(selfplay::assemble(options, cut), std::runtime_error);

  CHECK(selfplay::settings_text(options).find("\nstart_plies=30\n") != std::string::npos);
  options.start_plies = 0;
  CHECK(selfplay::settings_text(options).find("start_plies") == std::string::npos);
  CHECK_THROWS_AS(selfplay::assemble(options, whole), std::runtime_error);
}

TEST_CASE("games are played to handicaps drawn from a range", "[mcts][selfplay][handicap]") {
  selfplay::SelfplayOptions options = playout_options(16);
  options.handicap_min_half_points = 8;
  options.handicap_max_half_points = 20;
  std::array<int, selfplay::kLargestSelfPlayHandicapHalfPoints + 1> drawn{};
  for (std::uint64_t game = 0; game < 64; ++game) {
    const int handicap = selfplay::game_handicap(options, game);
    CHECK(handicap >= 8);
    CHECK(handicap <= 20);
    ++drawn[static_cast<std::size_t>(handicap)];
  }
  CHECK(std::ranges::count_if(drawn, [](int count) { return count > 0; }) >= 10);

  const selfplay::Chunk serial = selfplay::play_chunk(options, 0, options.games);
  options.workers = 3;
  CHECK(selfplay::play_chunk(options, 0, options.games).records == serial.records);
  for (const selfplay::GameRecord& record : serial.records) {
    REQUIRE(record.handicap_half_points == selfplay::game_handicap(options, record.game));
    if (record.ply != kCellCount - 1) {
      continue;
    }
    Position position = selfplay::position_of(record.player_one, record.player_two);
    REQUIRE(position.play(poe2::square_from_index(record.move)));
    const poe2::ScoreByPlayer scores = position.scores();
    const int margin = (2 * (scores.player_one - scores.player_two)) - record.handicap_half_points;
    // The last move is player one's.
    CHECK(record.final_margin == margin);
    CHECK(record.result == (margin > 0 ? 2 : (margin == 0 ? 1 : 0)));
  }

  const std::array whole{serial};
  const selfplay::Corpus corpus = selfplay::assemble(options, whole);
  std::uint64_t empty_copies = 0;
  std::array<int, selfplay::kLargestSelfPlayHandicapHalfPoints + 1> empty_handicaps{};
  for (const selfplay::PositionRecord& position : corpus.positions) {
    CHECK(selfplay::features_of(position).margin ==
          poe2::mcts::side_to_move_margin(
              selfplay::position_of(position.player_one, position.player_two),
              position.handicap_half_points));
    if (position.player_one == 0 && position.player_two == 0) {
      empty_copies += position.count;
      ++empty_handicaps[static_cast<std::size_t>(position.handicap_half_points)];
    }
  }
  CHECK(empty_copies == options.games);
  for (std::uint64_t game = 0; game < options.games; ++game) {
    CHECK(empty_handicaps[static_cast<std::size_t>(selfplay::game_handicap(options, game))] == 1);
  }
  CHECK(std::ranges::adjacent_find(corpus.positions, [](const auto& left, const auto& right) {
          return left.player_one == right.player_one && left.player_two == right.player_two &&
                 left.handicap_half_points >= right.handicap_half_points;
        }) == corpus.positions.end());
  CHECK(selfplay::parse_positions(selfplay::serialize_positions(corpus.positions)) ==
        corpus.positions);
  CHECK(selfplay::parse_game_records(selfplay::serialize_game_records(serial.records)) ==
        serial.records);

  std::vector<selfplay::GameRecord> other_handicap = serial.records;
  other_handicap[3].handicap_half_points += 1;
  const std::array lying{chunk_of(0, options.games, std::move(other_handicap))};
  CHECK_THROWS_WITH(selfplay::assemble(options, lying), ContainsSubstring("inconsistent"));

  CHECK(selfplay::settings_text(options).find(
            "\nhandicap_min_half_points=8\nhandicap_max_half_points=20\n") != std::string::npos);
  CHECK_THROWS_WITH(selfplay::read_chunk(fs::path{"missing"}, options),
                    ContainsSubstring("not a completed artifact"));
  options.handicap_min_half_points = selfplay::kSelfPlayHandicapHalfPoints;
  options.handicap_max_half_points = selfplay::kSelfPlayHandicapHalfPoints;
  CHECK(selfplay::settings_text(options).find("handicap") == std::string::npos);
  CHECK_THROWS_AS(selfplay::assemble(options, whole), std::runtime_error);
}

TEST_CASE("a record stores its handicap less 5.5 points in one byte", "[mcts][selfplay][format]") {
  selfplay::GameRecord game{.handicap_half_points = selfplay::kSelfPlayHandicapHalfPoints};
  selfplay::PositionRecord position{.handicap_half_points = selfplay::kSelfPlayHandicapHalfPoints};
  constexpr std::size_t kGameHandicapByte = 27;
  constexpr std::size_t kPositionHandicapByte = 30;
  CHECK(selfplay::serialize_game_records(std::span{&game, 1})[kGameHandicapByte] == 0);
  CHECK(selfplay::serialize_positions(std::span{&position, 1})[kPositionHandicapByte] == 0);
  for (const int handicap : {0, 8, 14, 20, selfplay::kLargestSelfPlayHandicapHalfPoints}) {
    game.handicap_half_points = handicap;
    position.handicap_half_points = handicap;
    const std::vector<std::uint8_t> game_bytes =
        selfplay::serialize_game_records(std::span{&game, 1});
    const std::vector<std::uint8_t> position_bytes =
        selfplay::serialize_positions(std::span{&position, 1});
    const auto offset = static_cast<std::uint8_t>(handicap - selfplay::kSelfPlayHandicapHalfPoints);
    CHECK(game_bytes[kGameHandicapByte] == offset);
    CHECK(position_bytes[kPositionHandicapByte] == offset);
    CHECK(position_bytes[kPositionHandicapByte + 1] == 0);
    CHECK(selfplay::parse_game_records(game_bytes).front().handicap_half_points == handicap);
    CHECK(selfplay::parse_positions(position_bytes).front().handicap_half_points == handicap);
  }
}

TEST_CASE("self-play options are checked", "[mcts][selfplay]") {
  selfplay::SelfplayOptions options = playout_options(1);
  CHECK_NOTHROW(selfplay::validate(options));
  options.corpus_id = "a b";
  CHECK_THROWS_AS(selfplay::validate(options), std::invalid_argument);
  options = playout_options(0);
  CHECK_THROWS_AS(selfplay::validate(options), std::invalid_argument);
  options = playout_options(1);
  options.simulations = 0;
  CHECK_THROWS_AS(selfplay::validate(options), std::invalid_argument);
  options = playout_options(1);
  options.temperature_plies = 50;
  CHECK_THROWS_AS(selfplay::validate(options), std::invalid_argument);
  options = playout_options(1);
  options.start_plies = 48;
  CHECK_NOTHROW(selfplay::validate(options));
  options.start_plies = 49;
  CHECK_THROWS_AS(selfplay::validate(options), std::invalid_argument);
  options = playout_options(1);
  options.handicap_min_half_points = 0;
  options.handicap_max_half_points = selfplay::kLargestSelfPlayHandicapHalfPoints;
  CHECK_NOTHROW(selfplay::validate(options));
  options.handicap_min_half_points = -1;
  CHECK_THROWS_AS(selfplay::validate(options), std::invalid_argument);
  options.handicap_min_half_points = 0;
  options.handicap_max_half_points = selfplay::kLargestSelfPlayHandicapHalfPoints + 1;
  CHECK_THROWS_AS(selfplay::validate(options), std::invalid_argument);
  options.handicap_min_half_points = 15;
  options.handicap_max_half_points = 14;
  CHECK_THROWS_AS(selfplay::validate(options), std::invalid_argument);
  options = playout_options(2);
  CHECK_THROWS_AS(selfplay::play_chunk(options, 1, 3), std::invalid_argument);
}

TEST_CASE("a handicap core takes its share of games and the tails the rest",
          "[mcts][selfplay][handicap]") {
  selfplay::SelfplayOptions options = playout_options(6);
  options.handicap_min_half_points = 8;
  options.handicap_max_half_points = 20;
  options.handicap_core_min_half_points = 12;
  options.handicap_core_max_half_points = 16;
  const selfplay::SelfplayOptions uniform = options;
  for (std::uint64_t game = 0; game < 200; ++game) {
    REQUIRE(selfplay::game_handicap(options, game) == selfplay::game_handicap(uniform, game));
  }
  CHECK(selfplay::settings_text(options).find("handicap_core") == std::string::npos);

  options.handicap_core_percent = 80;
  constexpr std::uint64_t kGames = 20000;
  std::array<std::uint64_t, 21> drawn{};
  for (std::uint64_t game = 0; game < kGames; ++game) {
    const int handicap = selfplay::game_handicap(options, game);
    REQUIRE(handicap >= 8);
    REQUIRE(handicap <= 20);
    ++drawn[static_cast<std::size_t>(handicap)];
  }
  // Each count within about five standard deviations of its expectation.
  for (int handicap = 8; handicap <= 20; ++handicap) {
    const bool core = handicap >= 12 && handicap <= 16;
    const double expected = static_cast<double>(kGames) * (core ? 0.8 / 5 : 0.2 / 8);
    CHECK(std::abs(static_cast<double>(drawn[static_cast<std::size_t>(handicap)]) - expected) <
          5.0 * std::sqrt(expected));
  }

  const selfplay::Chunk serial = selfplay::play_chunk(options, 0, options.games);
  for (const selfplay::GameRecord& record : serial.records) {
    REQUIRE(record.handicap_half_points == selfplay::game_handicap(options, record.game));
  }
  const std::array whole{serial};
  CHECK(selfplay::assemble(options, whole).game_records == serial.records.size());
  CHECK(selfplay::settings_text(options).find(
            "\nhandicap_min_half_points=8\nhandicap_max_half_points=20\n"
            "handicap_core_min_half_points=12\nhandicap_core_max_half_points=16\n"
            "handicap_core_percent=80\n") != std::string::npos);

  CHECK_NOTHROW(selfplay::validate(options));
  for (const auto& [low, high, percent] :
       {std::array{7, 16, 80}, std::array{12, 21, 80}, std::array{17, 16, 80},
        std::array{8, 20, 80}, std::array{12, 16, 101}}) {
    selfplay::SelfplayOptions wrong = options;
    wrong.handicap_core_min_half_points = low;
    wrong.handicap_core_max_half_points = high;
    wrong.handicap_core_percent = static_cast<std::uint32_t>(percent);
    CHECK_THROWS_AS(selfplay::validate(wrong), std::invalid_argument);
  }
  options.handicap_core_min_half_points = 8;
  options.handicap_core_max_half_points = 20;
  options.handicap_core_percent = 100;
  CHECK_NOTHROW(selfplay::validate(options));
}

TEST_CASE("the engines' start mix draws a player for each game's start plies",
          "[mcts][selfplay][start]") {
  selfplay::SelfplayOptions options = puct_options(4);
  options.start_plies = 12;
  options.start_mix = selfplay::StartMix::kEngines;
  constexpr std::uint64_t kGames = 40000;
  std::array<std::uint64_t, selfplay::kStartSourceWeights.size()> drawn{};
  for (std::uint64_t game = 0; game < kGames; ++game) {
    ++drawn[static_cast<std::size_t>(selfplay::start_source(options, game))];
  }
  for (std::size_t source = 0; source < drawn.size(); ++source) {
    const double expected =
        static_cast<double>(kGames * selfplay::kStartSourceWeights[source]) / 1000.0;
    CHECK(std::abs(static_cast<double>(drawn[source]) - expected) < 5.0 * std::sqrt(expected));
  }

  // A game from each source, started at least six plies in.
  std::array<bool, selfplay::kStartSourceWeights.size()> played{};
  for (std::uint64_t game = 0; std::ranges::count(played, false) > 0; ++game) {
    REQUIRE(game < 400);
    const auto source = static_cast<std::size_t>(selfplay::start_source(options, game));
    if (played[source]) {
      continue;
    }
    const std::vector<selfplay::GameRecord> records = selfplay::play_game(options, game);
    REQUIRE_FALSE(records.empty());
    const int start = records.front().ply;
    CHECK(start <= 12);
    CHECK(records.size() == static_cast<std::size_t>(kCellCount - start));
    if (start < 6) {
      continue;
    }
    played[source] = true;
    CHECK(selfplay::play_game(options, game) == records);
  }

  const selfplay::Chunk serial = selfplay::play_chunk(options, 0, options.games);
  options.workers = 3;
  CHECK(selfplay::play_chunk(options, 0, options.games).records == serial.records);

  CHECK(selfplay::settings_text(options).find("\nstart_mix=engines\nstart_net=" +
                                              std::string{poe2::minimax::default_net()->sha256()} +
                                              "\n") != std::string::npos);
  options.start_mix = selfplay::StartMix::kPositionSources;
  CHECK(selfplay::settings_text(options).find("start_mix") == std::string::npos);
  options.start_mix = selfplay::StartMix::kEngines;
  options.start_plies = 0;
  CHECK_THROWS_AS(selfplay::validate(options), std::invalid_argument);
}

TEST_CASE("with playout caps, a game records its full searches alone", "[mcts][selfplay][caps]") {
  selfplay::SelfplayOptions options = puct_options(8);
  options.fast_simulations = 20;
  // Every move after a decided search is a full one, and none after a close one: not the first,
  // which counts as close, nor the many in the middle of a game, so most games are partial.
  options.full_search_percent_close = 0;
  options.full_search_percent_decided = 100;
  options.decided_root_value = 0.4;
  const selfplay::Chunk serial = selfplay::play_chunk(options, 0, options.games);
  int followed = 0;
  int unfollowed = 0;
  int ended = 0;
  for (const std::span<const selfplay::GameRecord> game : games_of(serial.records, options.games)) {
    REQUIRE_FALSE(game.empty());
    CHECK(game.front().ply > 0);
    for (std::size_t index = 0; index < game.size(); ++index) {
      const selfplay::GameRecord& record = game[index];
      CHECK(record.visits[record.move] > 0);
      CHECK(visit_total(record.visits) == options.simulations - 1);
      if (record.ply == kCellCount - 1) {
        ++ended;
        continue;
      }
      const bool next_recorded = index + 1 < game.size() && game[index + 1].ply == record.ply + 1;
      const bool close = record.root_value >= 0.4 && record.root_value <= 0.6;
      CHECK(next_recorded == !close);
      ++(next_recorded ? followed : unfollowed);
    }
  }
  CHECK(followed > 0);
  CHECK(unfollowed > 0);
  REQUIRE(ended > 0);
  CHECK(serial.records.size() < options.games * static_cast<std::uint64_t>(kCellCount));

  selfplay::SelfplayOptions parallel = options;
  parallel.workers = 3;
  CHECK(selfplay::play_chunk(parallel, 0, options.games).records == serial.records);
  const std::array whole{serial};
  const std::array pieces{selfplay::play_chunk(options, 5, 8), selfplay::play_chunk(options, 0, 3),
                          selfplay::play_chunk(options, 3, 5)};
  const selfplay::Corpus corpus = selfplay::assemble(options, whole);
  CHECK(corpus.game_records == serial.records.size());
  CHECK(selfplay::assemble(options, pieces).positions == corpus.positions);
  selfplay::SelfplayOptions uncapped = options;
  uncapped.fast_simulations = 0;
  CHECK_THROWS_AS(selfplay::assemble(uncapped, whole), std::runtime_error);

  const std::vector<std::span<const selfplay::GameRecord>> games =
      games_of(serial.records, options.games);
  const auto offset_of = [&](std::span<const selfplay::GameRecord> game) {
    return static_cast<std::size_t>(game.data() - serial.records.data());
  };
  const auto refused = [&](std::vector<selfplay::GameRecord> records) {
    const std::array chunks{chunk_of(0, options.games, std::move(records))};
    return selfplay::assemble(options, chunks);
  };
  const auto followed_at = std::ranges::find_if(serial.records, [&](const auto& record) {
    const std::size_t index = static_cast<std::size_t>(&record - serial.records.data());
    return index + 1 < serial.records.size() && serial.records[index + 1].game == record.game &&
           serial.records[index + 1].ply == record.ply + 1;
  });
  REQUIRE(followed_at != serial.records.end());
  const auto followed_index = static_cast<std::size_t>(followed_at - serial.records.begin());

  std::vector<selfplay::GameRecord> swapped = serial.records;
  std::swap(swapped[followed_index], swapped[followed_index + 1]);
  CHECK_THROWS_WITH(refused(swapped), ContainsSubstring("inconsistent"));

  std::vector<selfplay::GameRecord> other_handicap = serial.records;
  other_handicap[followed_index].handicap_half_points += 2;
  CHECK_THROWS_WITH(refused(other_handicap), ContainsSubstring("inconsistent"));

  // The record after a move without that move's stone, which another stone of the mover replaces.
  std::vector<selfplay::GameRecord> moved_stone = serial.records;
  selfplay::GameRecord& after = moved_stone[followed_index + 1];
  const Bitboard played = Bitboard{1} << serial.records[followed_index].move;
  Bitboard& mover = (after.player_one & played) != 0 ? after.player_one : after.player_two;
  const Bitboard empty = ~(after.player_one | after.player_two | (Bitboard{1} << after.move)) &
                         ((Bitboard{1} << kCellCount) - 1);
  REQUIRE(empty != 0);
  mover = (mover & ~played) | (Bitboard{1} << std::countr_zero(empty));
  CHECK_THROWS_WITH(refused(moved_stone), ContainsSubstring("inconsistent"));

  // A game recorded to its last move whose every record claims the other result.
  const auto finished = std::ranges::find_if(
      games, [](const auto& game) { return game.back().ply == kCellCount - 1; });
  REQUIRE(finished != games.end());
  std::vector<selfplay::GameRecord> lying = serial.records;
  for (std::size_t index = offset_of(*finished); index < offset_of(*finished) + finished->size();
       ++index) {
    lying[index].final_margin = -lying[index].final_margin;
    lying[index].result = static_cast<std::uint8_t>(2 - lying[index].result);
  }
  CHECK_THROWS_WITH(refused(lying),
                    ContainsSubstring("records a result that its moves do not give"));

  std::vector<selfplay::GameRecord> reordered = serial.records;
  std::rotate(reordered.begin(), reordered.begin() + static_cast<std::ptrdiff_t>(games[0].size()),
              reordered.begin() + static_cast<std::ptrdiff_t>(games[0].size() + games[1].size()));
  CHECK_THROWS_AS(refused(reordered), std::runtime_error);

  CHECK(selfplay::settings_text(options).find(
            "\nfast_simulations=20\nfull_search_percent_close=0\nfull_search_percent_decided=100\n"
            "decided_root_value=0.4\nfast_temperature=1\n") != std::string::npos);
  CHECK(selfplay::settings_text(uncapped).find("fast_") == std::string::npos);
}

TEST_CASE("a move is drawn in proportion to its visits at a temperature", "[mcts][selfplay]") {
  std::array<std::uint32_t, kCellCount> visits{};
  visits[3] = 1;
  visits[10] = 3;
  constexpr std::uint64_t kDraws = 20000;
  for (const auto& [temperature, share] :
       {std::array{1.0, 0.75}, std::array{0.5, 0.9},
        std::array{2.0, std::sqrt(3.0) / (1.0 + std::sqrt(3.0))}}) {
    std::uint64_t tens = 0;
    for (std::uint64_t seed = 0; seed < kDraws; ++seed) {
      const int square = selfplay::draw_square(visits, temperature, seed);
      REQUIRE((square == 3 || square == 10));
      tens += square == 10 ? 1 : 0;
    }
    CHECK(std::abs((static_cast<double>(tens) / kDraws) - share) < 0.015);
  }
  CHECK(selfplay::draw_square(visits, 0.5, 7) == selfplay::draw_square(visits, 0.5, 7));
  const std::array<std::uint32_t, kCellCount> none{};
  CHECK_THROWS_AS(selfplay::draw_square(none, 1.0, 1), std::invalid_argument);
  CHECK_THROWS_AS(selfplay::draw_square(none, 0.5, 1), std::invalid_argument);
}

TEST_CASE("policy target pruning takes back the visits that forced playouts added",
          "[mcts][selfplay][prune]") {
  const auto root_move = [](int square, std::uint64_t visits, double win_rate) {
    return poe2::mcts::RootMove{.move = poe2::Move{poe2::square_from_index(square)},
                                .visits = visits,
                                .win_rate = win_rate};
  };
  // sqrt(64 + 36) = 10 with PUCT's constant 1, so the best move's value is 0.6 + 10 * 0.5 / 61.
  const poe2::mcts::SearchResult result{
      .root_moves = {root_move(24, 60, 0.6), root_move(10, 30, 0.5), root_move(11, 5, 0.65),
                     root_move(15, 3, 0.58), root_move(12, 2, 0.1), root_move(14, 2, 0.55),
                     root_move(13, 1, 0.7)},
      .simulations = 64,
      .reused_visits = 36,
  };
  std::array<double, kCellCount> priors{};
  priors[24] = 0.5;
  priors[10] = 0.3;
  priors[11] = 0.05;
  priors[15] = 0.2;
  priors[12] = 0.1;
  priors[14] = 0.01;
  priors[13] = 0.04;
  std::array<std::uint32_t, kCellCount> expected{};
  expected[24] = 60;
  // 10 * 0.3 / (0.6 + 5 / 61 - 0.5) - 1 = 15.49, rounded up.
  expected[10] = 16;
  // A better mean than the best move's keeps every visit.
  expected[11] = 5;
  // Fewer visits than PUCT would give it keep them all.
  expected[15] = 3;
  // 0.72 visits rounds up to 1, which is pruned; the others are below 0 or have one visit.
  CHECK(selfplay::pruned_visits(result, priors, 1.0) == expected);
  auto reordered = result;
  std::swap(reordered.root_moves[0], reordered.root_moves[2]);
  CHECK(selfplay::pruned_visits(reordered, priors, 1.0) == expected);

  const poe2::mcts::SearchResult lone{.root_moves = {root_move(5, 1, 0.3)}, .simulations = 2};
  std::array<std::uint32_t, kCellCount> kept{};
  kept[5] = 1;
  CHECK(selfplay::pruned_visits(lone, priors, 1.0) == kept);
}

TEST_CASE("explored self-play plays the same games whatever the workers and chunks",
          "[mcts][selfplay][workers][explore]") {
  selfplay::SelfplayOptions options = explored_options(6);
  const selfplay::Chunk serial = selfplay::play_chunk(options, 0, options.games);
  for (const std::span<const selfplay::GameRecord> game : games_of(serial.records, options.games)) {
    for (const selfplay::GameRecord& record : game) {
      CHECK(record.visits[record.move] > 0);
      CHECK(visit_total(record.visits) <= options.simulations - 1);
      CHECK(record.handicap_half_points == selfplay::game_handicap(options, record.game));
    }
  }
  const std::array pieces{selfplay::play_chunk(options, 4, 6), selfplay::play_chunk(options, 0, 2),
                          selfplay::play_chunk(options, 2, 4)};
  const std::vector<selfplay::GameRecord> alone = selfplay::play_game(options, 3);
  CHECK(std::ranges::equal(alone, games_of(serial.records, options.games)[3]));
  const std::array whole{serial};
  const selfplay::Corpus corpus = selfplay::assemble(options, whole);
  CHECK(selfplay::assemble(options, pieces).positions == corpus.positions);
  options.workers = 3;
  CHECK(selfplay::play_chunk(options, 0, options.games).records == serial.records);

  CHECK(selfplay::settings_text(options).find(
            "\nroot_noise_weight=0.25\nroot_noise_alpha=10.83\nforced_playouts=2\n"
            "root_first_play_reduction=0\n") != std::string::npos);
  options.root_noise_weight = 0.0;
  options.forced_playouts = 0.0;
  options.root_first_play_reduction.reset();
  CHECK(selfplay::settings_text(options).find("\nroot_") == std::string::npos);
  CHECK(selfplay::settings_text(options).find("forced") == std::string::npos);
}

TEST_CASE("the new self-play settings are checked and off by default", "[mcts][selfplay]") {
  const std::string plain = selfplay::settings_text(playout_options(1));
  for (const std::string_view key :
       {"handicap_core", "start_mix", "fast_", "full_search", "decided", "\nroot_", "forced"}) {
    CHECK(plain.find(key) == std::string::npos);
  }
  CHECK_NOTHROW(selfplay::validate(explored_options(1)));
  const auto refused = [](auto change) {
    selfplay::SelfplayOptions options = explored_options(1);
    change(options);
    try {
      selfplay::validate(options);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  CHECK(refused([](auto& options) { options.fast_temperature = 0.0; }));
  CHECK(refused([](auto& options) { options.full_search_percent_close = 101; }));
  CHECK(refused([](auto& options) { options.full_search_percent_decided = 101; }));
  CHECK(refused([](auto& options) { options.decided_root_value = 0.6; }));
  CHECK(refused([](auto& options) {
    options.fast_simulations = std::uint64_t{std::numeric_limits<std::uint32_t>::max()} + 1;
  }));
  CHECK(refused([](auto& options) { options.root_noise_weight = 1.5; }));
  CHECK(refused([](auto& options) { options.root_noise_alpha = 0.0; }));
  CHECK(refused([](auto& options) { options.forced_playouts = -1.0; }));
  CHECK(refused([](auto& options) { options.root_first_play_reduction = 1.5; }));
  CHECK(refused([](auto& options) { options.search.policy_temperature = 1.25; }));
  CHECK(refused([](auto& options) { options.search.threads = 2; }));
  CHECK(refused([](auto& options) { options.search = playout_options(1).search; }));
  CHECK_FALSE(refused([](auto& options) {
    options.search = playout_options(1).search;
    options.root_noise_weight = 0.0;
    options.forced_playouts = 0.0;
    options.root_first_play_reduction.reset();
  }));
}

namespace {

// mcts7's self-play at a test's size: mcts6's, with its start mix and moves widened.
[[nodiscard]] selfplay::SelfplayOptions widened_options(std::uint64_t games) {
  selfplay::SelfplayOptions options = explored_options(games);
  options.start_source_weights = {625, 150, 100, 100, 25};
  options.start_search_temperature = 2.0;
  options.start_search_noise_weight = 0.25;
  options.start_search_first_play_reduction = 0.0;
  options.full_search_percent_decided = 20;
  options.fast_temperature = 1.0;
  options.move_visits = selfplay::MoveVisits::kRaw;
  options.late_temperature = 0.25;
  options.late_temperature_halflife = 3.0;
  return options;
}

// Games whose start plies the fast search plays, every move after them recorded.
[[nodiscard]] selfplay::SelfplayOptions fast_start_options(std::uint64_t games) {
  selfplay::SelfplayOptions options = puct_options(games);
  options.start_plies = 12;
  options.start_mix = selfplay::StartMix::kEngines;
  options.start_source_weights = {1, 0, 0, 0, 0};
  return options;
}

[[nodiscard]] std::size_t count_of(std::string_view text, std::string_view part) {
  std::size_t count = 0;
  for (std::size_t at = text.find(part); at != std::string_view::npos;
       at = text.find(part, at + 1)) {
    ++count;
  }
  return count;
}

}  // namespace

TEST_CASE("start source weights set the engines' start mix", "[mcts][selfplay][start]") {
  selfplay::SelfplayOptions options = puct_options(4);
  options.start_plies = 12;
  options.start_mix = selfplay::StartMix::kEngines;
  CHECK(selfplay::settings_text(options).find("start_source_weights") == std::string::npos);
  options.start_source_weights = {625, 150, 100, 100, 25};
  constexpr std::uint64_t kGames = 40000;
  std::array<std::uint64_t, selfplay::kStartSourceWeights.size()> drawn{};
  for (std::uint64_t game = 0; game < kGames; ++game) {
    ++drawn[static_cast<std::size_t>(selfplay::start_source(options, game))];
  }
  for (std::size_t source = 0; source < drawn.size(); ++source) {
    const double expected =
        static_cast<double>(kGames * options.start_source_weights[source]) / 1000.0;
    CHECK(std::abs(static_cast<double>(drawn[source]) - expected) < 5.0 * std::sqrt(expected));
  }
  CHECK_THAT(selfplay::settings_text(options),
             ContainsSubstring("\nstart_source_weights=625,150,100,100,25\n"));

  options.start_source_weights = {0, 0, 1, 0, 0};
  for (std::uint64_t game = 0; game < 200; ++game) {
    CHECK(selfplay::start_source(options, game) == selfplay::StartSource::kPatternGain);
  }
}

TEST_CASE("the start search explores its root, or the net's policy plays the start plies",
          "[mcts][selfplay][start]") {
  selfplay::SelfplayOptions options = fast_start_options(6);
  const std::vector<selfplay::GameRecord> plain = selfplay::play_chunk(options, 0, 6).records;
  const std::string plain_text = selfplay::settings_text(options);
  for (const std::string_view key : {"start_search", "root_noise_alpha"}) {
    CHECK(plain_text.find(key) == std::string::npos);
  }

  options.start_search_temperature = 2.0;
  options.start_search_noise_weight = 0.25;
  options.start_search_first_play_reduction = 0.0;
  const selfplay::Chunk explored = selfplay::play_chunk(options, 0, 6);
  CHECK(explored.records != plain);
  CHECK(std::ranges::equal(selfplay::play_game(options, 2), games_of(explored.records, 6)[2]));
  options.workers = 3;
  CHECK(selfplay::play_chunk(options, 0, 6).records == explored.records);
  CHECK_THAT(selfplay::settings_text(options),
             ContainsSubstring("\nstart_search_temperature=2\nstart_search_noise_weight=0.25\n"
                               "root_noise_alpha=10.83\nstart_search_first_play_reduction=0\n"));
  options.root_noise_weight = 0.25;
  CHECK(count_of(selfplay::settings_text(options), "root_noise_alpha=") == 1);
  options.root_noise_weight = 0.0;

  options.start_search_noise_weight = 0.0;
  options.start_search_first_play_reduction.reset();
  options.start_search_simulations = 0;
  options.start_search_temperature = 1.4;
  const selfplay::Chunk policy = selfplay::play_chunk(options, 0, 6);
  CHECK(policy.records != plain);
  options.workers = 1;
  CHECK(selfplay::play_chunk(options, 0, 6).records == policy.records);
  CHECK_THAT(selfplay::settings_text(options),
             ContainsSubstring("\nstart_search_simulations=0\nstart_search_temperature=1.4\n"));

  // Nearly at temperature 0, the policy's start move is one of its most likely.
  options.start_search_temperature = 1e-3;
  const Position empty;
  int checked = 0;
  for (std::uint64_t game = 0; game < 200 && checked < 3; ++game) {
    const std::vector<selfplay::GameRecord> records = selfplay::play_game(options, game);
    if (records.front().ply != 1) {
      continue;
    }
    poe2::mcts::NetOutput output;
    options.search.mcts_net->evaluate(std::span{&empty, 1}, std::span{&output, 1},
                                      selfplay::game_handicap(options, game));
    const int square = std::countr_zero(records.front().player_one);
    CHECK(output.policy_logits[static_cast<std::size_t>(square)] ==
          *std::ranges::max_element(output.policy_logits));
    ++checked;
  }
  CHECK(checked == 3);
}

TEST_CASE("full searches' moves can come from their raw visits", "[mcts][selfplay][explore]") {
  selfplay::SelfplayOptions options = explored_options(6);
  const std::vector<selfplay::GameRecord> target = selfplay::play_chunk(options, 0, 6).records;
  options.move_visits = selfplay::MoveVisits::kRaw;
  const selfplay::Chunk raw = selfplay::play_chunk(options, 0, 6);
  CHECK(raw.records != target);
  for (const selfplay::GameRecord& record : raw.records) {
    CHECK(visit_total(record.visits) <= options.simulations - 1);
  }
  options.workers = 3;
  CHECK(selfplay::play_chunk(options, 0, 6).records == raw.records);
  CHECK_THAT(selfplay::settings_text(options), ContainsSubstring("\nmove_visits=raw\n"));
  options.move_visits = selfplay::MoveVisits::kTarget;
  CHECK(selfplay::settings_text(options).find("move_visits") == std::string::npos);
}

TEST_CASE("a late temperature decays to its floor and draws the later moves",
          "[mcts][selfplay][temperature]") {
  selfplay::SelfplayOptions options = puct_options(8);
  options.temperature_plies = 12;
  CHECK(selfplay::late_temperature_at(options, 30) == 0.0);
  options.late_temperature = 0.25;
  CHECK(selfplay::late_temperature_at(options, 12) == 0.25);
  CHECK(selfplay::late_temperature_at(options, 48) == 0.25);
  options.late_temperature_halflife = 3.0;
  CHECK(std::abs(selfplay::late_temperature_at(options, 14) - 0.625) < 1e-12);
  CHECK(std::abs(selfplay::late_temperature_at(options, 17) - 0.4375) < 1e-12);
  CHECK(selfplay::late_temperature_at(options, 12) > 0.625);
  CHECK(selfplay::late_temperature_at(options, 12) < 1.0);
  CHECK(std::abs(selfplay::late_temperature_at(options, 48) - 0.25) < 0.001);
  CHECK_THAT(selfplay::settings_text(options),
             ContainsSubstring("\nlate_temperature=0.25\nlate_temperature_halflife=3\n"));

  const auto late_moves_not_most_visited = [](const selfplay::SelfplayOptions& settings) {
    int count = 0;
    for (const selfplay::GameRecord& record :
         selfplay::play_chunk(settings, 0, settings.games).records) {
      if (record.ply >= settings.temperature_plies &&
          record.visits[record.move] < *std::ranges::max_element(record.visits)) {
        ++count;
      }
    }
    return count;
  };
  options.late_temperature = 0.0;
  options.late_temperature_halflife = 0.0;
  CHECK(late_moves_not_most_visited(options) == 0);
  CHECK(selfplay::settings_text(options).find("late_") == std::string::npos);
  options.late_temperature = 1.0;
  CHECK(late_moves_not_most_visited(options) > 0);
  const std::vector<selfplay::GameRecord> serial =
      selfplay::play_chunk(options, 0, options.games).records;
  options.workers = 3;
  CHECK(selfplay::play_chunk(options, 0, options.games).records == serial);
}

TEST_CASE("widened self-play plays the same games whatever the workers and chunks",
          "[mcts][selfplay][workers][explore]") {
  selfplay::SelfplayOptions options = widened_options(6);
  CHECK_NOTHROW(selfplay::validate(options));
  const selfplay::Chunk serial = selfplay::play_chunk(options, 0, options.games);
  const std::array pieces{selfplay::play_chunk(options, 3, 6), selfplay::play_chunk(options, 0, 3)};
  CHECK(std::ranges::equal(selfplay::play_game(options, 4),
                           games_of(serial.records, options.games)[4]));
  const std::array whole{serial};
  CHECK(selfplay::assemble(options, pieces).positions ==
        selfplay::assemble(options, whole).positions);
  options.workers = 3;
  CHECK(selfplay::play_chunk(options, 0, options.games).records == serial.records);
}

TEST_CASE("the start mix and move settings are checked and off by default", "[mcts][selfplay]") {
  const std::string plain = selfplay::settings_text(explored_options(1));
  for (const std::string_view key : {"start_source", "start_search", "move_visits", "late_"}) {
    CHECK(plain.find(key) == std::string::npos);
  }
  const auto refused = [](auto change) {
    selfplay::SelfplayOptions options = widened_options(1);
    change(options);
    try {
      selfplay::validate(options);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  CHECK_FALSE(refused([](auto&) {}));
  CHECK(refused([](auto& options) { options.start_source_weights = {0, 0, 0, 0, 0}; }));
  CHECK(refused([](auto& options) { options.start_source_weights = {1'000'000, 1, 0, 0, 0}; }));
  CHECK(refused([](auto& options) { options.start_mix = selfplay::StartMix::kPositionSources; }));
  CHECK(refused([](auto& options) { options.start_search_temperature = 0.0; }));
  CHECK(refused([](auto& options) { options.start_search_noise_weight = 1.5; }));
  CHECK(refused([](auto& options) { options.start_search_first_play_reduction = 1.5; }));
  CHECK(refused([](auto& options) {
    options.start_search_simulations = std::uint64_t{std::numeric_limits<std::uint32_t>::max()} + 1;
  }));
  CHECK(refused([](auto& options) { options.start_search_simulations = 0; }));
  CHECK_FALSE(refused([](auto& options) {
    options.start_search_simulations = 0;
    options.start_search_noise_weight = 0.0;
    options.start_search_first_play_reduction.reset();
  }));
  CHECK(refused([](auto& options) { options.late_temperature = -1.0; }));
  CHECK(refused([](auto& options) { options.late_temperature_halflife = -1.0; }));
  CHECK(refused([](auto& options) { options.late_temperature = 0.0; }));
  CHECK(refused([](auto& options) {
    options.late_temperature = 0.0;
    options.late_temperature_halflife = 0.0;
    options.late_temperature_positions = selfplay::LateTemperaturePositions::kClose;
  }));
  CHECK_FALSE(refused([](auto& options) {
    options.late_temperature = 0.0;
    options.late_temperature_halflife = 0.0;
  }));
  const auto without_root_exploration = [](selfplay::SelfplayOptions& options) {
    options.root_noise_weight = 0.0;
    options.forced_playouts = 0.0;
    options.root_first_play_reduction.reset();
  };
  CHECK(refused([&](auto& options) {
    without_root_exploration(options);
    options.search.threads = 2;
  }));
  CHECK(refused([&](auto& options) {
    without_root_exploration(options);
    options.start_search_noise_weight = 0.0;
    options.start_search_first_play_reduction.reset();
    options.start_search_simulations = 0;
    options.search = playout_options(1).search;
  }));
}

TEST_CASE(
    "late_temperature_positions=close plays argmax on decided positions and handles tiny "
    "temperatures",
    "[mcts][selfplay]") {
  // Very small temperatures must not overflow pow(count, 1 / T) to infinity and return the last
  // square.
  std::array<std::uint32_t, poe2::kCellCount> visits{};
  visits[3] = 6000;
  visits[40] = 50;
  for (std::uint64_t seed = 1; seed <= 20; ++seed) {
    CHECK(selfplay::draw_square(visits, 0.001, seed) == 3);
  }

  selfplay::SelfplayOptions options = widened_options(6);
  options.late_temperature_positions = selfplay::LateTemperaturePositions::kClose;
  CHECK_THAT(selfplay::settings_text(options),
             ContainsSubstring("\nlate_temperature_positions=close\n"));
  CHECK(count_of(selfplay::settings_text(options), "decided_root_value=") == 1);

  // Without fast_simulations, decided_root_value is still recorded for close-only late temperature.
  selfplay::SelfplayOptions no_fast = options;
  no_fast.fast_simulations = 0;
  CHECK_THAT(selfplay::settings_text(no_fast),
             ContainsSubstring("\nlate_temperature_positions=close\ndecided_root_value=0.15\n"));

  // Every decided recorded move at or after temperature_plies plays the most-visited square (not
  // a random suboptimal move).
  const selfplay::Chunk close_only = selfplay::play_chunk(options, 0, options.games);
  int checked_decided = 0;
  for (const selfplay::GameRecord& record : close_only.records) {
    const bool decided = record.root_value < options.decided_root_value ||
                         record.root_value > 1.0 - options.decided_root_value;
    if (record.ply >= options.temperature_plies && decided) {
      const auto best = static_cast<std::uint8_t>(
          std::distance(record.visits.begin(), std::ranges::max_element(record.visits)));
      CHECK(record.visits[record.move] == record.visits[best]);
      ++checked_decided;
    }
  }
  CHECK(checked_decided > 0);
  options.workers = 3;
  CHECK(selfplay::play_chunk(options, 0, options.games).records == close_only.records);
}
