#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/mcts/selfplay.hpp"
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
  selfplay::SelfplayOptions options = playout_options(3);
  options.simulations = 60;
  options.search = poe2::mcts::SearchOptions{.value = poe2::mcts::Value::kNet,
                                             .selection = poe2::mcts::Selection::kPuct,
                                             .mcts_net = reference_net(),
                                             .tree_bytes = poe2::mcts::kMebibyte};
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
