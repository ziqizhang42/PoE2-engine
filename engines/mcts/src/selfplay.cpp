#include "poe2/mcts/selfplay.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/mcts/selfplay_build.hpp"
#include "poe2/minimax/durable_file.hpp"
#include "poe2/minimax/evaluation.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/minimax/search.hpp"
#include "poe2/minimax/sha256.hpp"
#include "poe2/symmetry.hpp"
#include "search_internal.hpp"

namespace poe2::mcts::selfplay {

namespace {

namespace fs = std::filesystem;
namespace labeling = minimax::labeling;
using detail::Random;

constexpr std::string_view kChunkType = "poe2-mcts-selfplay-chunk";
constexpr std::string_view kCorpusType = "poe2-mcts-selfplay";
constexpr std::string_view kFeaturesType = "poe2-mcts-features";
constexpr std::string_view kIncompleteName = "INCOMPLETE";
constexpr std::string_view kCompleteName = "COMPLETE";
constexpr std::string_view kChunkFileName = "chunk.bin";
constexpr std::string_view kRecordsFileName = "records.bin";
constexpr std::string_view kFeaturesFileName = "features.bin";
constexpr std::string_view kManifestFileName = "manifest.json";

constexpr std::uint64_t kGameSalt = 0x2545f4914f6cdd1dULL;
constexpr std::uint64_t kSplitSalt = 0x6a09e667f3bcc909ULL;
constexpr std::uint64_t kHandicapSalt = 0xbb67ae8584caa73bULL;
// Of 100 buckets of the canonical key's hash, the first 10 are test and the next 10 validation.
constexpr std::uint64_t kSplitBuckets = 100;
constexpr std::uint64_t kTestBuckets = 10;
constexpr std::uint64_t kValidationBuckets = 10;
constexpr std::size_t kMaximumCorpusIdBytes = 128;
constexpr std::uint8_t kWin = 2;
constexpr std::uint8_t kDraw = 1;
constexpr std::uint8_t kLoss = 0;

// The players of a game's start plies and their weights in 100, minimax's position-source mix
// (docs/position-source.md): uniformly random moves, the largest immediate gain, that gain less
// the opponent's best reply gain, and the self-play search with some moves random.
enum class StartPlayer : std::uint8_t { kRandom, kImmediateGain, kOpponentAware, kNoisySearch };
constexpr std::uint32_t kRandomWeight = 30;
constexpr std::uint32_t kImmediateGainWeight = 20;
constexpr std::uint32_t kOpponentAwareWeight = 20;
constexpr std::uint32_t kNoisySearchPercent = 15;

[[nodiscard]] std::uint64_t mix(std::uint64_t value) noexcept { return Random{value}.next(); }

[[nodiscard]] Player side_to_move_at(int ply) noexcept {
  return ply % 2 == 0 ? Player::kOne : Player::kTwo;
}

[[nodiscard]] std::string decimal(double value) {
  std::array<char, 64> buffer{};
  const auto [end, error] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  if (error != std::errc{}) {
    throw std::logic_error{"a setting could not be written"};
  }
  return {buffer.data(), end};
}

[[nodiscard]] std::string_view boolean(bool value) noexcept { return value ? "true" : "false"; }

class ByteWriter final {
 public:
  explicit ByteWriter(std::size_t capacity) { bytes_.reserve(capacity); }

  void u8(std::uint8_t value) { bytes_.push_back(value); }
  void u16(std::uint16_t value) { little_endian(value, 2); }
  void u32(std::uint32_t value) { little_endian(value, 4); }
  void u64(std::uint64_t value) { little_endian(value, 8); }
  void i16(std::int16_t value) { u16(static_cast<std::uint16_t>(value)); }
  void i32(std::int32_t value) { u32(static_cast<std::uint32_t>(value)); }
  void f64(double value) { u64(std::bit_cast<std::uint64_t>(value)); }

  [[nodiscard]] std::vector<std::uint8_t> take() noexcept { return std::move(bytes_); }

 private:
  void little_endian(std::uint64_t value, int bytes) {
    for (int index = 0; index < bytes; ++index) {
      bytes_.push_back(static_cast<std::uint8_t>(value >> (8 * index)));
    }
  }

  std::vector<std::uint8_t> bytes_;
};

class ByteReader final {
 public:
  explicit ByteReader(std::span<const std::uint8_t> bytes) noexcept : bytes_{bytes} {}

  [[nodiscard]] std::uint8_t u8() { return static_cast<std::uint8_t>(little_endian(1)); }
  [[nodiscard]] std::uint16_t u16() { return static_cast<std::uint16_t>(little_endian(2)); }
  [[nodiscard]] std::uint32_t u32() { return static_cast<std::uint32_t>(little_endian(4)); }
  [[nodiscard]] std::uint64_t u64() { return little_endian(8); }
  [[nodiscard]] std::int16_t i16() { return static_cast<std::int16_t>(u16()); }
  [[nodiscard]] std::int32_t i32() { return static_cast<std::int32_t>(u32()); }
  [[nodiscard]] double f64() { return std::bit_cast<double>(u64()); }

 private:
  [[nodiscard]] std::uint64_t little_endian(int bytes) {
    if (static_cast<std::size_t>(bytes) > bytes_.size() - offset_) {
      throw std::runtime_error{"self-play record is truncated"};
    }
    std::uint64_t value = 0;
    for (int index = 0; index < bytes; ++index) {
      value |= std::uint64_t{bytes_[offset_ + static_cast<std::size_t>(index)]} << (8 * index);
    }
    offset_ += static_cast<std::size_t>(bytes);
    return value;
  }

  std::span<const std::uint8_t> bytes_;
  std::size_t offset_ = 0;
};

// A record stores its handicap as a signed byte less the handicap of a corpus that names none, so
// that the records of such a corpus are the bytes they were when the byte was reserved.
[[nodiscard]] std::uint8_t handicap_byte(int handicap_half_points) {
  const int offset = handicap_half_points - kSelfPlayHandicapHalfPoints;
  if (offset < std::numeric_limits<std::int8_t>::min() ||
      offset > std::numeric_limits<std::int8_t>::max()) {
    throw std::invalid_argument{"a self-play handicap does not fit its record"};
  }
  return static_cast<std::uint8_t>(static_cast<std::int8_t>(offset));
}

[[nodiscard]] int handicap_of_byte(std::uint8_t byte) noexcept {
  return kSelfPlayHandicapHalfPoints + static_cast<std::int8_t>(byte);
}

void write_game_record(ByteWriter& writer, const GameRecord& record) {
  writer.u64(record.player_one);
  writer.u64(record.player_two);
  writer.u64(record.game);
  writer.u8(record.ply);
  writer.u8(record.move);
  writer.u8(record.result);
  writer.u8(handicap_byte(record.handicap_half_points));
  writer.i32(record.final_margin);
  writer.f64(record.root_value);
  for (const std::uint32_t visits : record.visits) {
    writer.u32(visits);
  }
}

[[nodiscard]] GameRecord read_game_record(ByteReader& reader) {
  GameRecord record;
  record.player_one = reader.u64();
  record.player_two = reader.u64();
  record.game = reader.u64();
  record.ply = reader.u8();
  record.move = reader.u8();
  record.result = reader.u8();
  record.handicap_half_points = handicap_of_byte(reader.u8());
  record.final_margin = reader.i32();
  record.root_value = reader.f64();
  for (std::uint32_t& visits : record.visits) {
    visits = reader.u32();
  }
  return record;
}

void write_position_record(ByteWriter& writer, const PositionRecord& record) {
  writer.u64(record.player_one);
  writer.u64(record.player_two);
  writer.u32(record.count);
  writer.u32(record.result_sum);
  writer.i32(record.final_margin_sum);
  writer.u8(record.ply);
  writer.u8(static_cast<std::uint8_t>(record.split));
  writer.u8(handicap_byte(record.handicap_half_points));
  writer.u8(0);
  writer.f64(record.root_value_sum);
  for (const std::uint32_t visits : record.visits) {
    writer.u32(visits);
  }
}

[[nodiscard]] PositionRecord read_position_record(ByteReader& reader) {
  PositionRecord record;
  record.player_one = reader.u64();
  record.player_two = reader.u64();
  record.count = reader.u32();
  record.result_sum = reader.u32();
  record.final_margin_sum = reader.i32();
  record.ply = reader.u8();
  const std::uint8_t split = reader.u8();
  record.handicap_half_points = handicap_of_byte(reader.u8());
  if (split > static_cast<std::uint8_t>(Split::kTest) || reader.u8() != 0) {
    throw std::runtime_error{"self-play position record is malformed"};
  }
  record.split = static_cast<Split>(split);
  record.root_value_sum = reader.f64();
  for (std::uint32_t& visits : record.visits) {
    visits = reader.u32();
  }
  return record;
}

template <typename Record, std::size_t RecordBytes, typename Read>
[[nodiscard]] std::vector<Record> parse_records(std::span<const std::uint8_t> bytes, Read read) {
  if (bytes.size() % RecordBytes != 0) {
    throw std::runtime_error{"self-play data is not a whole number of records"};
  }
  std::vector<Record> records;
  records.reserve(bytes.size() / RecordBytes);
  ByteReader reader{bytes};
  for (std::size_t index = 0; index < bytes.size() / RecordBytes; ++index) {
    records.push_back(read(reader));
  }
  return records;
}

[[nodiscard]] std::string read_file(const fs::path& path) {
  std::ifstream input{path, std::ios::binary};
  if (!input) {
    throw std::runtime_error{"failed to read " + path.string()};
  }
  return {std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
}

[[nodiscard]] std::span<const std::uint8_t> as_bytes(std::string_view text) noexcept {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

void write_file(const fs::path& path, std::span<const std::uint8_t> bytes) {
  std::ofstream output{path, std::ios::binary | std::ios::trunc};
  if (!output) {
    throw std::runtime_error{"failed to open " + path.string()};
  }
  output.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  output.close();
  if (!output) {
    throw std::runtime_error{"failed to write " + path.string()};
  }
}

// Writes a file under a temporary name and renames it once it is on disk.
void write_durably(const fs::path& path, std::span<const std::uint8_t> bytes) {
  const fs::path temporary = path.string() + ".tmp";
  write_file(temporary, bytes);
  minimax::sync_path(temporary);
  fs::rename(temporary, path);
}

void reserve_directory(const fs::path& directory, std::string_view type) {
  if (directory.empty()) {
    throw std::invalid_argument{std::string{type} + " output directory must not be empty"};
  }
  if (directory.has_parent_path()) {
    fs::create_directories(directory.parent_path());
  }
  std::error_code error;
  if (!fs::create_directory(directory, error)) {
    if (error) {
      throw fs::filesystem_error{"failed to reserve " + std::string{type} + " output", directory,
                                 error};
    }
    throw std::invalid_argument{std::string{type} +
                                " output directory already exists: " + directory.string()};
  }
  const std::string marker = std::string{type} + "\n";
  write_file(directory / kIncompleteName, as_bytes(marker));
}

void require_reserved(const fs::path& directory, std::string_view type,
                      std::span<const std::string_view> files) {
  bool clean =
      fs::is_regular_file(directory / kIncompleteName) && !fs::exists(directory / kCompleteName);
  for (const std::string_view file : files) {
    clean = clean && !fs::exists(directory / file) &&
            !fs::exists(directory / (std::string{file} + ".tmp"));
  }
  if (!clean) {
    throw std::runtime_error{std::string{type} +
                             " reservation is not empty and incomplete: " + directory.string()};
  }
}

[[nodiscard]] std::string complete_marker(std::string_view type, std::string_view key,
                                          const labeling::Sha256Digest& digest) {
  return std::string{type} + "\n" + std::string{key} + "=" + labeling::sha256_text(digest) + "\n";
}

// Returns the data file of a COMPLETE artifact whose marker names its digest.
[[nodiscard]] std::string read_completed(const fs::path& directory, std::string_view type,
                                         std::string_view key, std::string_view file) {
  const fs::path complete = directory / kCompleteName;
  const fs::path path = directory / file;
  if (!fs::is_directory(directory) || !fs::is_regular_file(complete) ||
      fs::exists(directory / kIncompleteName) || !fs::is_regular_file(path)) {
    throw std::runtime_error{std::string{type} +
                             " is not a completed artifact: " + directory.string()};
  }
  std::string bytes = read_file(path);
  if (read_file(complete) != complete_marker(type, key, labeling::sha256(bytes))) {
    throw std::runtime_error{std::string{type} +
                             " does not match its digest: " + directory.string()};
  }
  return bytes;
}

[[nodiscard]] std::string chunk_header(const SelfplayOptions& options, std::uint64_t game_begin,
                                       std::uint64_t game_end, std::string_view git_commit,
                                       bool git_dirty, std::size_t records) {
  return std::string{kChunkType} + " " + std::to_string(kSchemaVersion) +
         "\ngit_commit=" + std::string{git_commit} +
         "\ngit_dirty=" + std::string{boolean(git_dirty)} +
         "\ngame_begin=" + std::to_string(game_begin) + "\ngame_end=" + std::to_string(game_end) +
         "\nrecords=" + std::to_string(records) + "\n" + settings_text(options) + "\n";
}

[[nodiscard]] std::string_view header_value(std::string_view header, std::string_view key) {
  const std::string prefix = "\n" + std::string{key} + "=";
  const std::size_t begin = header.find(prefix);
  if (begin == std::string_view::npos) {
    throw std::runtime_error{"self-play chunk header has no " + std::string{key}};
  }
  const std::size_t value = begin + prefix.size();
  return header.substr(value, header.find('\n', value) - value);
}

[[nodiscard]] std::uint64_t header_number(std::string_view header, std::string_view key) {
  const std::string_view text = header_value(header, key);
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    throw std::runtime_error{"self-play chunk header has a malformed " + std::string{key}};
  }
  return value;
}

// The position with these stones, played alternately in square order; the score depends only on
// the stones.
[[nodiscard]] Position position_of_stones(Bitboard player_one, Bitboard player_two) {
  if (((player_one | player_two) & ~kBoardMask) != 0 || (player_one & player_two) != 0) {
    throw std::invalid_argument{"a self-play position has invalid or overlapping stones"};
  }
  const int ply = std::popcount(player_one | player_two);
  if (std::popcount(player_one) != (ply + 1) / 2 || std::popcount(player_two) != ply / 2) {
    throw std::invalid_argument{"a self-play position's stones do not alternate"};
  }
  Position position;
  Bitboard remaining_one = player_one;
  Bitboard remaining_two = player_two;
  for (int move_number = 0; move_number < ply; ++move_number) {
    Bitboard& remaining = move_number % 2 == 0 ? remaining_one : remaining_two;
    const int square = std::countr_zero(remaining);
    remaining &= remaining - 1;
    if (!position.play(square_from_index(square))) {
      throw std::logic_error{"a validated self-play position has an illegal move"};
    }
  }
  return position;
}

// The random numbers of one game, from the seed and the game alone.
[[nodiscard]] Random game_random(const SelfplayOptions& options, std::uint64_t game) noexcept {
  return Random{mix(options.seed ^ mix(game ^ kGameSalt))};
}

// The ply of a game's first recorded position: the first number its random numbers give.
[[nodiscard]] std::uint32_t start_ply(const SelfplayOptions& options, std::uint64_t game) noexcept {
  if (options.start_plies == 0) {
    return 0;
  }
  Random random = game_random(options, game);
  return random.below(options.start_plies + 1);
}

// One game's records must be the moves of one game from a position of the game at its start ply
// to the full board, each with the visits of a search and the game's result for the side to move.
void check_game(std::span<const GameRecord> records, std::uint64_t game, std::uint32_t start_at,
                int handicap_half_points) {
  if (records.size() != static_cast<std::size_t>(kCellCount) - start_at ||
      records.front().ply != start_at) {
    throw std::runtime_error{"self-play game " + std::to_string(game) + " is incomplete"};
  }
  const GameRecord& start = records.front();
  Bitboard player_one = start.player_one;
  Bitboard player_two = start.player_two;
  if (std::popcount(player_one) != (start.ply + 1) / 2 ||
      std::popcount(player_two) != start.ply / 2 || (player_one & player_two) != 0 ||
      ((player_one | player_two) >> kCellCount) != 0) {
    throw std::runtime_error{"self-play game " + std::to_string(game) +
                             " starts from a position that is not one of the game"};
  }
  const std::int32_t player_one_margin =
      start.ply % 2 == 0 ? start.final_margin : -start.final_margin;
  for (std::size_t index = 0; index < records.size(); ++index) {
    const GameRecord& record = records[index];
    const std::size_t ply = start.ply + index;
    const bool first = ply % 2 == 0;
    const std::int32_t expected_margin = first ? player_one_margin : -player_one_margin;
    std::uint8_t expected_result = kDraw;
    if (expected_margin != 0) {
      expected_result = expected_margin > 0 ? kWin : kLoss;
    }
    const Bitboard move = Bitboard{1} << (record.move % kCellCount);
    std::uint64_t total = 0;
    for (const std::uint32_t visits : record.visits) {
      total += visits;
    }
    if (record.game != game || record.ply != ply || record.player_one != player_one ||
        record.player_two != player_two || record.move >= kCellCount ||
        record.handicap_half_points != handicap_half_points ||
        ((player_one | player_two) & move) != 0 || record.final_margin != expected_margin ||
        record.result != expected_result || total == 0 ||
        !(record.root_value >= 0.0 && record.root_value <= 1.0)) {
      throw std::runtime_error{"self-play game " + std::to_string(game) +
                               " is inconsistent at ply " + std::to_string(ply)};
    }
    (first ? player_one : player_two) |= move;
  }
  const Score margin =
      detail::final_margin(position_of_stones(player_one, player_two), handicap_half_points);
  if (margin != player_one_margin) {
    throw std::runtime_error{"self-play game " + std::to_string(game) +
                             " records a result that its moves do not give"};
  }
}

// One game's records when only its full searches are recorded: none, or positions of one game in
// order of ply from its start ply on, each holding the stones of the one before and its move, with
// the visits of a search and the game's result for the side to move. The result is checked against
// the moves only when the last record is the game's last move; otherwise only that it is one
// result, which a handicap of its parity can give.
void check_recorded_moves(std::span<const GameRecord> records, std::uint64_t game,
                          std::uint32_t start_at, int handicap_half_points) {
  if (records.empty()) {
    return;
  }
  const GameRecord& first_record = records.front();
  const std::int32_t player_one_margin =
      first_record.ply % 2 == 0 ? first_record.final_margin : -first_record.final_margin;
  if ((player_one_margin + handicap_half_points) % 2 != 0) {
    throw std::runtime_error{"self-play game " + std::to_string(game) +
                             " records a result that its moves do not give"};
  }
  Bitboard player_one = 0;
  Bitboard player_two = 0;
  int previous_ply = static_cast<int>(start_at) - 1;
  for (const GameRecord& record : records) {
    const int ply = record.ply;
    const bool first = ply % 2 == 0;
    const std::int32_t expected_margin = first ? player_one_margin : -player_one_margin;
    std::uint8_t expected_result = kDraw;
    if (expected_margin != 0) {
      expected_result = expected_margin > 0 ? kWin : kLoss;
    }
    const Bitboard move = Bitboard{1} << (record.move % kCellCount);
    std::uint64_t total = 0;
    for (const std::uint32_t visits : record.visits) {
      total += visits;
    }
    if (record.game != game || ply <= previous_ply || ply >= kCellCount ||
        std::popcount(record.player_one) != (ply + 1) / 2 ||
        std::popcount(record.player_two) != ply / 2 ||
        (record.player_one & record.player_two) != 0 ||
        ((record.player_one | record.player_two) >> kCellCount) != 0 ||
        (player_one & ~record.player_one) != 0 || (player_two & ~record.player_two) != 0 ||
        record.move >= kCellCount || ((record.player_one | record.player_two) & move) != 0 ||
        record.handicap_half_points != handicap_half_points ||
        record.final_margin != expected_margin || record.result != expected_result || total == 0 ||
        !(record.root_value >= 0.0 && record.root_value <= 1.0)) {
      throw std::runtime_error{"self-play game " + std::to_string(game) +
                               " is inconsistent at ply " + std::to_string(ply)};
    }
    player_one = record.player_one | (first ? move : Bitboard{0});
    player_two = record.player_two | (first ? Bitboard{0} : move);
    previous_ply = ply;
  }
  if (previous_ply == kCellCount - 1 &&
      detail::final_margin(position_of_stones(player_one, player_two), handicap_half_points) !=
          player_one_margin) {
    throw std::runtime_error{"self-play game " + std::to_string(game) +
                             " records a result that its moves do not give"};
  }
}

[[nodiscard]] int random_move(const Position& position, Random& random) {
  Bitboard moves = position.legal_moves();
  for (std::uint32_t skipped = random.below(static_cast<std::uint32_t>(std::popcount(moves)));
       skipped > 0; --skipped) {
    moves &= moves - Bitboard{1};
  }
  return std::countr_zero(moves);
}

// The legal move of the largest key, ties drawn at random.
template <typename Key>
[[nodiscard]] int best_move_by(const Position& position, Random& random, const Key& key) {
  std::array<int, kCellCount> ties{};
  std::uint32_t tie_count = 0;
  Score best = std::numeric_limits<Score>::lowest();
  for (Bitboard moves = position.legal_moves(); moves != 0; moves &= moves - Bitboard{1}) {
    const int square = std::countr_zero(moves);
    const Score value = key(square);
    if (value > best) {
      best = value;
      tie_count = 0;
    }
    if (value == best) {
      ties[tie_count++] = square;
    }
  }
  return ties[random.below(tie_count)];
}

[[nodiscard]] Score own_gain(const Position& position, int square) {
  const ScoreByPlayer gains = position.score_gains_unchecked(square);
  return position.side_to_move() == Player::kOne ? gains.player_one : gains.player_two;
}

// The opponent's best gain in this position on a square other than the move's, as minimax's
// opponent-aware player reads it.
[[nodiscard]] Score opponent_aware_key(const Position& position, int square) {
  Score reply = 0;
  for (Bitboard moves = position.legal_moves(); moves != 0; moves &= moves - Bitboard{1}) {
    const int other = std::countr_zero(moves);
    if (other != square) {
      const ScoreByPlayer gains = position.score_gains_unchecked(other);
      reply = std::max(
          reply, position.side_to_move() == Player::kOne ? gains.player_two : gains.player_one);
    }
  }
  return own_gain(position, square) - reply;
}

[[nodiscard]] StartPlayer draw_start_player(Random& random) {
  std::uint32_t draw = random.below(100);
  if (draw < kRandomWeight) {
    return StartPlayer::kRandom;
  }
  draw -= kRandomWeight;
  if (draw < kImmediateGainWeight) {
    return StartPlayer::kImmediateGain;
  }
  draw -= kImmediateGainWeight;
  return draw < kOpponentAwareWeight ? StartPlayer::kOpponentAware : StartPlayer::kNoisySearch;
}

[[nodiscard]] int start_move(const Position& position, StartPlayer player, Random& random,
                             Search& search, const engine::EngineLimits& limits,
                             int handicap_half_points) {
  switch (player) {
    case StartPlayer::kRandom:
      return random_move(position, random);
    case StartPlayer::kImmediateGain:
      return best_move_by(position, random,
                          [&position](int square) { return own_gain(position, square); });
    case StartPlayer::kOpponentAware:
      return best_move_by(position, random,
                          [&position](int square) { return opponent_aware_key(position, square); });
    case StartPlayer::kNoisySearch:
      break;
  }
  if (random.below(100) < kNoisySearchPercent) {
    return random_move(position, random);
  }
  const SearchResult result = search.search(position, limits, handicap_half_points);
  if (!result.best_move.has_value()) {
    throw std::runtime_error{"a self-play search visited no move; give it more simulations"};
  }
  return square_index(result.best_move->square);
}

// A uniform double in [0, 1) from the top 53 bits of the next number.
[[nodiscard]] double uniform(Random& random) noexcept {
  constexpr double kUnit = 0x1.0p-53;
  return static_cast<double>(random.next() >> 11U) * kUnit;
}

// A standard normal deviate by Marsaglia's polar method (1964).
[[nodiscard]] double normal(Random& random) noexcept {
  while (true) {
    const double u = (2.0 * uniform(random)) - 1.0;
    const double v = (2.0 * uniform(random)) - 1.0;
    const double s = (u * u) + (v * v);
    if (s > 0.0 && s < 1.0) {
      return u * std::sqrt(-2.0 * std::log(s) / s);
    }
  }
}

// A Gamma(shape, 1) deviate by Marsaglia and Tsang's method ("A Simple Method for Generating Gamma
// Variables", 2000), with their boost U^(1 / shape) for shapes below 1.
[[nodiscard]] double gamma_deviate(double shape, Random& random) noexcept {
  if (shape < 1.0) {
    const double deviate = gamma_deviate(shape + 1.0, random);
    return deviate * std::pow(1.0 - uniform(random), 1.0 / shape);
  }
  constexpr double kSqueeze = 0.0331;
  const double d = shape - (1.0 / 3.0);
  const double c = 1.0 / std::sqrt(9.0 * d);
  while (true) {
    double x = 0.0;
    double v = 0.0;
    do {
      x = normal(random);
      v = 1.0 + (c * x);
    } while (v <= 0.0);
    v = v * v * v;
    const double u = uniform(random);
    if (u < 1.0 - (kSqueeze * x * x * x * x) ||
        std::log(u) < (0.5 * x * x) + (d * (1.0 - v + std::log(v)))) {
      return d * v;
    }
  }
}

// Dirichlet noise over the legal moves, by square, as normalized Gamma deviates drawn in square
// order, of concentration `alpha` over the number of legal moves within the bounds.
[[nodiscard]] std::array<double, kCellCount> root_noise(const Position& position, double alpha,
                                                        Random& random) {
  const Bitboard moves = position.legal_moves();
  const int count = std::popcount(moves);
  const double concentration = std::clamp(alpha / static_cast<double>(count),
                                          kSmallestNoiseConcentration, kLargestNoiseConcentration);
  std::array<double, kCellCount> noise{};
  double sum = 0.0;
  for (Bitboard left = moves; left != 0; left &= left - 1) {
    const auto square = static_cast<std::size_t>(std::countr_zero(left));
    noise[square] = gamma_deviate(concentration, random);
    sum += noise[square];
  }
  for (Bitboard left = moves; left != 0; left &= left - 1) {
    const auto square = static_cast<std::size_t>(std::countr_zero(left));
    noise[square] = sum > 0.0 ? noise[square] / sum : 1.0 / static_cast<double>(count);
  }
  return noise;
}

// One of the scores' indices drawn in proportion to exp(score / temperature).
[[nodiscard]] std::size_t draw_softmax(std::span<const double> scores, double temperature,
                                       Random& random) {
  const double highest = *std::ranges::max_element(scores);
  std::array<double, kCellCount> weights{};
  double sum = 0.0;
  for (std::size_t index = 0; index < scores.size(); ++index) {
    weights[index] = std::exp((scores[index] - highest) / temperature);
    sum += weights[index];
  }
  double target = uniform(random) * sum;
  for (std::size_t index = 0; index + 1 < scores.size(); ++index) {
    if (target < weights[index]) {
      return index;
    }
    target -= weights[index];
  }
  return scores.size() - 1;
}

[[nodiscard]] StartSource draw_start_source(const std::array<std::uint32_t, 5>& weights,
                                            Random& random) noexcept {
  std::uint32_t draw = random.below(std::reduce(weights.begin(), weights.end(), std::uint32_t{0}));
  for (std::size_t index = 0; index + 1 < weights.size(); ++index) {
    if (draw < weights[index]) {
      return static_cast<StartSource>(index);
    }
    draw -= weights[index];
  }
  return static_cast<StartSource>(weights.size() - 1);
}

constexpr std::size_t kStartPlayoutTreeBytes = std::size_t{4} << 20U;

// A corpus depends on neither the previous search nor the engine's final move rule.
[[nodiscard]] SearchOptions selfplay_search_options(SearchOptions options) {
  options.tree_reuse = false;
  options.puct_root_choice = PuctRootChoice::kMostVisited;
  return options;
}

// The searches one worker plays its games with: the self-play search, and with the engines' start
// mix, minimax and random playouts.
struct Players {
  explicit Players(const SelfplayOptions& options)
      : search{selfplay_search_options(options.search)} {
    if (options.start_mix == StartMix::kEngines && options.start_plies > 0) {
      minimax = std::make_unique<minimax::Search>(
          minimax::SearchOptions{.hash_bytes = kStartMinimaxHashBytes});
      playouts = std::make_unique<Search>(
          SearchOptions{.tree_bytes = kStartPlayoutTreeBytes, .tree_reuse = false});
    }
  }

  Search search;
  std::unique_ptr<minimax::Search> minimax;
  std::unique_ptr<Search> playouts;
};

[[nodiscard]] std::array<std::uint32_t, kCellCount> visits_by_square(const SearchResult& result) {
  std::array<std::uint32_t, kCellCount> visits{};
  for (const RootMove& root_move : result.root_moves) {
    visits[static_cast<std::size_t>(square_index(root_move.move.square))] =
        static_cast<std::uint32_t>(root_move.visits);
  }
  return visits;
}

[[nodiscard]] int playout_start_move(Search& search, const Position& position,
                                     int handicap_half_points, Random& random) {
  const SearchResult result = search.search(
      position, engine::EngineLimits{.nodes = kStartPlayoutSimulations}, handicap_half_points);
  if (result.root_moves.empty()) {
    throw std::runtime_error{"a self-play start search visited no move"};
  }
  return draw_square(visits_by_square(result), kStartPlayoutTemperature, random.next());
}

[[nodiscard]] bool explores_start_root(const SelfplayOptions& options) noexcept {
  return options.start_search_noise_weight > 0.0 ||
         options.start_search_first_play_reduction.has_value();
}

// A move drawn in proportion to the net's priors^(1 / temperature): a softmax of its integer
// logits, which are in units of 2^-10.
[[nodiscard]] int policy_start_move(const MctsNet& net, const Position& position,
                                    int handicap_half_points, double temperature, Random& random) {
  NetOutput output;
  net.evaluate(std::span{&position, 1}, std::span{&output, 1}, handicap_half_points);
  std::array<int, kCellCount> squares{};
  std::array<double, kCellCount> scores{};
  std::size_t count = 0;
  for (Bitboard moves = position.legal_moves(); moves != 0; moves &= moves - 1) {
    const int square = std::countr_zero(moves);
    squares[count] = square;
    scores[count] =
        static_cast<double>(output.policy_logits[static_cast<std::size_t>(square)]) / 1024.0;
    ++count;
  }
  return squares[draw_softmax(std::span{scores}.first(count), temperature, random)];
}

[[nodiscard]] int fast_start_move(Search& search, const SelfplayOptions& options,
                                  const Position& position, int handicap_half_points,
                                  Random& random) {
  if (options.start_search_simulations == 0) {
    return policy_start_move(*options.search.mcts_net, position, handicap_half_points,
                             options.start_search_temperature, random);
  }
  SearchResult result;
  if (explores_start_root(options)) {
    RootExploration exploration{
        .noise_weight = options.start_search_noise_weight,
        .first_play_reduction = options.start_search_first_play_reduction.value_or(
            options.search.first_play_reduction)};
    if (options.start_search_noise_weight > 0.0) {
      exploration.noise = root_noise(position, options.root_noise_alpha, random);
    }
    result = search
                 .search_explored(position, options.start_search_simulations, handicap_half_points,
                                  exploration)
                 .result;
  } else {
    result =
        search.search(position, engine::EngineLimits{.nodes = options.start_search_simulations},
                      handicap_half_points);
  }
  if (result.root_moves.empty()) {
    throw std::runtime_error{"a self-play start search visited no move"};
  }
  return draw_square(visits_by_square(result), options.start_search_temperature, random.next());
}

// Minimax's best lines from an empty table, so that a search does not depend on those before it;
// a line drawn by its score, and one of its equivalent moves uniformly.
[[nodiscard]] int minimax_start_move(minimax::Search& search, const Position& position,
                                     Random& random) {
  search.new_game();
  const minimax::AnalysisResult analysis = search.analyze(
      position, engine::EngineLimits{.nodes = kStartMinimaxNodes}, kStartMinimaxLines);
  if (analysis.lines.empty()) {
    throw std::runtime_error{"a self-play start minimax search found no line"};
  }
  std::vector<double> scores;
  scores.reserve(analysis.lines.size());
  for (const minimax::AnalysisLine& line : analysis.lines) {
    scores.push_back(static_cast<double>(line.score));
  }
  const minimax::AnalysisLine& line =
      analysis.lines[draw_softmax(scores, kStartMinimaxTemperature, random)];
  if (line.equivalent_moves.empty()) {
    return square_index(line.move.square);
  }
  const std::uint32_t pick = random.below(static_cast<std::uint32_t>(line.equivalent_moves.size()));
  return square_index(line.equivalent_moves[pick].square);
}

// A legal move drawn by the side to move's pattern-gain score after it, with minimax's built-in
// net.
[[nodiscard]] int pattern_gain_start_move(const Position& position, Random& random) {
  const minimax::PatternGainTables& tables = minimax::default_net()->pattern_gain();
  std::array<int, kCellCount> squares{};
  std::array<double, kCellCount> scores{};
  std::size_t count = 0;
  for (Bitboard moves = position.legal_moves(); moves != 0; moves &= moves - 1) {
    const int square = std::countr_zero(moves);
    Position next = position;
    if (!next.play(square_from_index(square))) {
      throw std::logic_error{"a legal move could not be played"};
    }
    squares[count] = square;
    scores[count] = -static_cast<double>(minimax::evaluate_pattern_gain_fixed(next, tables)) /
                    minimax::kPatternGainScale;
    ++count;
  }
  return squares[draw_softmax(std::span{scores}.first(count), kStartPatternGainTemperature,
                              random)];
}

[[nodiscard]] int engine_start_move(StartSource source, const SelfplayOptions& options,
                                    const Position& position, Players& players, Random& random,
                                    int handicap_half_points) {
  switch (source) {
    case StartSource::kFastSearch:
      return fast_start_move(players.search, options, position, handicap_half_points, random);
    case StartSource::kMinimax:
      return minimax_start_move(*players.minimax, position, random);
    case StartSource::kPatternGain:
      return pattern_gain_start_move(position, random);
    case StartSource::kPlayouts:
      return playout_start_move(*players.playouts, position, handicap_half_points, random);
    case StartSource::kRandom:
      break;
  }
  return random_move(position, random);
}

[[nodiscard]] bool explores_root(const SelfplayOptions& options) noexcept {
  return options.root_noise_weight > 0.0 || options.forced_playouts > 0.0 ||
         options.root_first_play_reduction.has_value();
}

// Whether the next move is a full search, from the root value of the search before it.
[[nodiscard]] bool draw_full_search(const SelfplayOptions& options, double previous_root_value,
                                    Random& random) {
  if (options.fast_simulations == 0) {
    return true;
  }
  const bool decided = previous_root_value < options.decided_root_value ||
                       previous_root_value > 1.0 - options.decided_root_value;
  return random.below(100) <
         (decided ? options.full_search_percent_decided : options.full_search_percent_close);
}

struct MoveSearch {
  SearchResult result;
  // The visits a record keeps, the policy target.
  std::array<std::uint32_t, kCellCount> target{};
};

[[nodiscard]] MoveSearch search_move(Search& search, const SelfplayOptions& options,
                                     const Position& position, int handicap_half_points, bool full,
                                     Random& random) {
  MoveSearch searched;
  if (!full) {
    searched.result = search.search(
        position, engine::EngineLimits{.nodes = options.fast_simulations}, handicap_half_points);
  } else if (explores_root(options)) {
    RootExploration exploration{.noise_weight = options.root_noise_weight,
                                .forced_playouts = options.forced_playouts,
                                .first_play_reduction = options.root_first_play_reduction.value_or(
                                    options.search.first_play_reduction)};
    if (options.root_noise_weight > 0.0) {
      exploration.noise = root_noise(position, options.root_noise_alpha, random);
    }
    ExploredSearchResult explored =
        search.search_explored(position, options.simulations, handicap_half_points, exploration);
    searched.result = std::move(explored.result);
    if (options.forced_playouts > 0.0) {
      searched.target = pruned_visits(searched.result, explored.priors, options.search.puct);
      return searched;
    }
  } else {
    searched.result = search.search(position, engine::EngineLimits{.nodes = options.simulations},
                                    handicap_half_points);
  }
  searched.target = visits_by_square(searched.result);
  return searched;
}

[[nodiscard]] std::vector<GameRecord> play_with(Players& players, const SelfplayOptions& options,
                                                std::uint64_t game) {
  Search& search = players.search;
  Random random = game_random(options, game);
  const engine::EngineLimits limits{.nodes = options.simulations};
  const int handicap = game_handicap(options, game);
  Position position;
  if (options.start_plies > 0) {
    const std::uint32_t start = random.below(options.start_plies + 1);
    if (options.start_mix == StartMix::kEngines) {
      const StartSource source = draw_start_source(options.start_source_weights, random);
      while (std::cmp_less(position.ply(), start)) {
        if (!position.play(square_from_index(
                engine_start_move(source, options, position, players, random, handicap)))) {
          throw std::logic_error{"a self-play start source chose an illegal move"};
        }
      }
    } else {
      const StartPlayer player = draw_start_player(random);
      while (std::cmp_less(position.ply(), start)) {
        if (!position.play(square_from_index(
                start_move(position, player, random, search, limits, handicap)))) {
          throw std::logic_error{"a self-play start player chose an illegal move"};
        }
      }
    }
  }
  std::vector<GameRecord> records;
  records.reserve(static_cast<std::size_t>(kCellCount - position.ply()));
  double previous_root_value = 0.5;
  while (!position.is_full()) {
    const bool full = draw_full_search(options, previous_root_value, random);
    const MoveSearch searched = search_move(search, options, position, handicap, full, random);
    const SearchResult& result = searched.result;
    std::uint64_t total = 0;
    double value_sum = 0.0;
    for (const RootMove& root_move : result.root_moves) {
      total += root_move.visits;
      value_sum += static_cast<double>(root_move.visits) * root_move.win_rate;
    }
    if (total == 0 || !result.best_move.has_value()) {
      throw std::runtime_error{"a self-play search visited no move; give it more simulations"};
    }
    int move = square_index(result.best_move->square);
    const double root_value = value_sum / static_cast<double>(total);
    const bool decided =
        root_value < options.decided_root_value || root_value > 1.0 - options.decided_root_value;
    const bool early = std::cmp_less(position.ply(), options.temperature_plies);
    const bool apply_late =
        options.late_temperature > 0.0 &&
        (options.late_temperature_positions == LateTemperaturePositions::kAll || !decided);
    if (early || apply_late) {
      const std::array<std::uint32_t, kCellCount> visits =
          full && options.move_visits == MoveVisits::kRaw ? visits_by_square(result)
                                                          : searched.target;
      const double temperature = !early ? late_temperature_at(options, position.ply())
                                        : (full ? 1.0 : options.fast_temperature);
      move = draw_square(visits, temperature, random.next());
    }
    previous_root_value = root_value;
    if (full) {
      records.push_back(GameRecord{
          .player_one = position.board().bits(Player::kOne),
          .player_two = position.board().bits(Player::kTwo),
          .game = game,
          .ply = static_cast<std::uint8_t>(position.ply()),
          .move = static_cast<std::uint8_t>(move),
          .handicap_half_points = handicap,
          .root_value = previous_root_value,
          .visits = searched.target,
      });
    }
    if (!position.play(square_from_index(move))) {
      throw std::logic_error{"a self-play search chose an illegal move"};
    }
  }

  const Score margin = detail::final_margin(position, handicap);
  for (GameRecord& record : records) {
    const Score own = record.ply % 2 == 0 ? margin : -margin;
    record.final_margin = own;
    record.result = own > 0 ? kWin : (own == 0 ? kDraw : kLoss);
  }
  return records;
}

struct Copy {
  PositionKey key;
  std::uint64_t game = 0;
  Symmetry transform = Symmetry::kIdentity;
  const GameRecord* record = nullptr;
};

[[nodiscard]] bool same_position(const Copy& left, const Copy& right) noexcept {
  return left.key == right.key &&
         left.record->handicap_half_points == right.record->handicap_half_points;
}

// By player one's stones, then player two's, which together determine the side to move, then the
// handicap.
[[nodiscard]] bool key_less(const Copy& left, const Copy& right) noexcept {
  if (left.key.low != right.key.low) {
    return left.key.low < right.key.low;
  }
  const Bitboard left_two = position_key_bits(left.key, Player::kTwo);
  const Bitboard right_two = position_key_bits(right.key, Player::kTwo);
  if (left_two != right_two) {
    return left_two < right_two;
  }
  if (left.record->handicap_half_points != right.record->handicap_half_points) {
    return left.record->handicap_half_points < right.record->handicap_half_points;
  }
  return left.game < right.game;
}

[[nodiscard]] PositionRecord merge(std::span<const Copy> copies) {
  const PositionKey key = copies.front().key;
  PositionRecord position{
      .player_one = position_key_bits(key, Player::kOne),
      .player_two = position_key_bits(key, Player::kTwo),
      .ply = copies.front().record->ply,
      .handicap_half_points = copies.front().record->handicap_half_points,
  };
  position.split = split_of(position.player_one, position.player_two);
  std::uint64_t result_sum = 0;
  std::int64_t margin_sum = 0;
  std::array<std::uint64_t, kCellCount> visits{};
  for (const Copy& copy : copies) {
    const GameRecord& record = *copy.record;
    result_sum += record.result;
    margin_sum += record.final_margin;
    position.root_value_sum += record.root_value;
    for (int square = 0; square < kCellCount; ++square) {
      const int turned = square_index(transform_square(copy.transform, square_from_index(square)));
      visits[static_cast<std::size_t>(turned)] += record.visits[static_cast<std::size_t>(square)];
    }
  }
  constexpr std::uint64_t kMaximum = std::numeric_limits<std::uint32_t>::max();
  if (copies.size() > kMaximum || result_sum > kMaximum ||
      margin_sum > std::numeric_limits<std::int32_t>::max() ||
      margin_sum < std::numeric_limits<std::int32_t>::min() ||
      std::ranges::any_of(visits, [](std::uint64_t value) { return value > kMaximum; })) {
    throw std::runtime_error{"a position's sums do not fit its record; use fewer games"};
  }
  position.count = static_cast<std::uint32_t>(copies.size());
  position.result_sum = static_cast<std::uint32_t>(result_sum);
  position.final_margin_sum = static_cast<std::int32_t>(margin_sum);
  for (std::size_t square = 0; square < visits.size(); ++square) {
    position.visits[square] = static_cast<std::uint32_t>(visits[square]);
  }
  return position;
}

struct SplitCounts {
  std::uint64_t train = 0;
  std::uint64_t validation = 0;
  std::uint64_t test = 0;
};

template <typename Records, typename PositionOf>
[[nodiscard]] SplitCounts count_splits(const Records& records, PositionOf position_of_record) {
  SplitCounts counts;
  for (const auto& record : records) {
    switch (position_of_record(record).split) {
      case Split::kTrain:
        ++counts.train;
        break;
      case Split::kValidation:
        ++counts.validation;
        break;
      case Split::kTest:
        ++counts.test;
        break;
    }
  }
  return counts;
}

[[nodiscard]] std::string splits_json(const SplitCounts& counts) {
  return "{\"train\": " + std::to_string(counts.train) +
         ", \"validation\": " + std::to_string(counts.validation) +
         ", \"test\": " + std::to_string(counts.test) + "}";
}

[[nodiscard]] std::string build_json(std::string_view git_commit, bool git_dirty) {
  return "{\"git_commit\": \"" + std::string{git_commit} +
         "\", \"git_dirty\": " + std::string{boolean(git_dirty)} + "}";
}

// The settings as a JSON object of strings, in the order settings_text writes them.
[[nodiscard]] std::string settings_json(std::string_view settings) {
  std::string json = "{";
  std::size_t begin = 0;
  while (begin < settings.size()) {
    const std::size_t end = settings.find('\n', begin);
    const std::string_view line = settings.substr(begin, end - begin);
    const std::size_t separator = line.find('=');
    if (json.size() > 1) {
      json += ", ";
    }
    json += "\"" + std::string{line.substr(0, separator)} + "\": \"" +
            std::string{line.substr(separator + 1)} + "\"";
    begin = end + 1;
  }
  return json + "}";
}

[[nodiscard]] std::string manifest_string(std::string_view manifest, std::string_view key) {
  const std::string prefix = "\"" + std::string{key} + "\": \"";
  const std::size_t begin = manifest.find(prefix);
  if (begin == std::string_view::npos) {
    throw std::runtime_error{"self-play manifest has no " + std::string{key}};
  }
  const std::size_t value = begin + prefix.size();
  return std::string{manifest.substr(value, manifest.find('"', value) - value)};
}

}  // namespace

std::string_view split_name(Split split) noexcept {
  switch (split) {
    case Split::kTrain:
      return "train";
    case Split::kValidation:
      return "validation";
    case Split::kTest:
      return "test";
  }
  return "train";
}

void validate(const SelfplayOptions& options) {
  const std::string_view id = options.corpus_id;
  if (id.empty() || id.size() > kMaximumCorpusIdBytes ||
      !std::ranges::all_of(id, [](char character) {
        return (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
               (character >= '0' && character <= '9') || character == '-' || character == '_' ||
               character == '.';
      })) {
    throw std::invalid_argument{"a corpus ID is 1 to 128 letters, digits, '-', '_', or '.'"};
  }
  if (options.games == 0) {
    throw std::invalid_argument{"a self-play corpus needs at least one game"};
  }
  if (options.simulations == 0 || options.simulations > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument{"self-play simulations must be 1 to 4294967295"};
  }
  if (std::cmp_greater(options.temperature_plies, kCellCount)) {
    throw std::invalid_argument{"temperature plies must be 0 to 49"};
  }
  if (std::cmp_greater_equal(options.start_plies, kCellCount)) {
    throw std::invalid_argument{"start plies must be 0 to 48"};
  }
  if (options.handicap_min_half_points < 0 ||
      options.handicap_min_half_points > options.handicap_max_half_points ||
      options.handicap_max_half_points > kLargestSelfPlayHandicapHalfPoints) {
    throw std::invalid_argument{
        "self-play handicaps must be 0 to 100 half-points, the smallest no larger than the "
        "largest"};
  }
  if (options.workers == 0) {
    throw std::invalid_argument{"self-play needs at least one worker"};
  }
  if (options.search.policy_temperature != 1.0) {
    throw std::invalid_argument{"self-play uses the net's policy at temperature 1"};
  }
  if (options.handicap_core_percent > 0 &&
      (options.handicap_core_percent > 100 ||
       options.handicap_core_min_half_points < options.handicap_min_half_points ||
       options.handicap_core_min_half_points > options.handicap_core_max_half_points ||
       options.handicap_core_max_half_points > options.handicap_max_half_points ||
       (options.handicap_core_percent < 100 &&
        options.handicap_core_max_half_points - options.handicap_core_min_half_points ==
            options.handicap_max_half_points - options.handicap_min_half_points))) {
    throw std::invalid_argument{
        "a handicap core is a range within the handicaps, drawn for 1 to 100 percent of games, "
        "with handicaps outside it for the rest"};
  }
  if (options.start_mix == StartMix::kEngines && options.start_plies == 0) {
    throw std::invalid_argument{"the engines' start mix needs start plies"};
  }
  if (options.start_source_weights != kStartSourceWeights) {
    std::uint64_t sum = 0;
    for (const std::uint32_t weight : options.start_source_weights) {
      sum += weight;
    }
    if (options.start_mix != StartMix::kEngines || sum == 0 || sum > kLargestStartSourceWeightSum) {
      throw std::invalid_argument{
          "start source weights belong to the engines' start mix and sum to 1 to 1000000"};
    }
  }
  const bool default_start_search = options.start_search_simulations == kStartSearchSimulations &&
                                    options.start_search_temperature == kStartSearchTemperature &&
                                    !explores_start_root(options);
  if (!default_start_search && options.start_mix != StartMix::kEngines) {
    throw std::invalid_argument{"start search settings belong to the engines' start mix"};
  }
  if (options.start_search_simulations > std::numeric_limits<std::uint32_t>::max() ||
      !(options.start_search_temperature > 0.0 &&
        std::isfinite(options.start_search_temperature)) ||
      !(options.start_search_noise_weight >= 0.0 && options.start_search_noise_weight <= 1.0) ||
      (options.start_search_first_play_reduction.has_value() &&
       !(*options.start_search_first_play_reduction >= 0.0 &&
         *options.start_search_first_play_reduction <= 1.0))) {
    throw std::invalid_argument{
        "the start search takes 0 to 4294967295 simulations, a positive temperature, root noise "
        "weighing 0 to 1, and a first-play reduction of 0 to 1"};
  }
  if (options.start_search_simulations == 0 &&
      (explores_start_root(options) || options.search.selection != Selection::kPuct ||
       options.search.mcts_net == nullptr)) {
    throw std::invalid_argument{
        "start moves drawn from the policy need PUCT's net and no start search exploration"};
  }
  if (explores_start_root(options) &&
      (options.search.selection != Selection::kPuct || options.search.threads != 1)) {
    throw std::invalid_argument{"the start search explores the root of PUCT on one thread only"};
  }
  if (!(options.late_temperature >= 0.0 && std::isfinite(options.late_temperature)) ||
      !(options.late_temperature_halflife >= 0.0 &&
        std::isfinite(options.late_temperature_halflife)) ||
      (options.late_temperature_halflife > 0.0 && options.late_temperature == 0.0) ||
      (options.late_temperature_positions != LateTemperaturePositions::kAll &&
       options.late_temperature == 0.0)) {
    throw std::invalid_argument{
        "the late temperature is 0 or more, and its half-life and positions require a late "
        "temperature"};
  }
  if (options.fast_simulations > std::numeric_limits<std::uint32_t>::max() ||
      options.full_search_percent_close > 100 || options.full_search_percent_decided > 100 ||
      !(options.decided_root_value >= 0.0 && options.decided_root_value <= 0.5) ||
      !(options.fast_temperature > 0.0 && std::isfinite(options.fast_temperature))) {
    throw std::invalid_argument{
        "fast searches take 0 to 4294967295 simulations, full-search chances 0 to 100 percent, a "
        "decided root value from 0 to 0.5, and a positive temperature"};
  }
  if (!(options.root_noise_weight >= 0.0 && options.root_noise_weight <= 1.0) ||
      !(options.root_noise_alpha > 0.0 && std::isfinite(options.root_noise_alpha)) ||
      !(options.forced_playouts >= 0.0 && std::isfinite(options.forced_playouts)) ||
      (options.root_first_play_reduction.has_value() &&
       !(*options.root_first_play_reduction >= 0.0 && *options.root_first_play_reduction <= 1.0))) {
    throw std::invalid_argument{
        "root noise weighs 0 to 1 with a positive alpha, forced playouts take a factor of 0 or "
        "more, and the root's first-play reduction is 0 to 1"};
  }
  if (explores_root(options) &&
      (options.search.selection != Selection::kPuct || options.search.threads != 1)) {
    throw std::invalid_argument{"self-play explores the root of PUCT on one thread only"};
  }
}

std::string_view move_visits_name(MoveVisits visits) noexcept {
  return visits == MoveVisits::kRaw ? "raw" : "target";
}

std::string_view late_temperature_positions_name(LateTemperaturePositions positions) noexcept {
  return positions == LateTemperaturePositions::kClose ? "close" : "all";
}

std::string_view start_mix_name(StartMix mix) noexcept {
  return mix == StartMix::kEngines ? "engines" : "position-sources";
}

std::string settings_text(const SelfplayOptions& options) {
  const SearchOptions& search = options.search;
  std::string text = "corpus_id=" + options.corpus_id + "\nseed=" + std::to_string(options.seed) +
                     "\ngames=" + std::to_string(options.games) +
                     "\nsimulations=" + std::to_string(options.simulations) +
                     "\ntemperature_plies=" + std::to_string(options.temperature_plies) + "\n";
  // Absent at 0, so that corpora made before start plies existed keep their settings.
  if (options.start_plies > 0) {
    text += "start_plies=" + std::to_string(options.start_plies) + "\n";
  }
  // Absent at 5.5 points, so that corpora made before handicaps were drawn keep their settings.
  if (options.handicap_min_half_points != kSelfPlayHandicapHalfPoints ||
      options.handicap_max_half_points != kSelfPlayHandicapHalfPoints) {
    text += "handicap_min_half_points=" + std::to_string(options.handicap_min_half_points) +
            "\nhandicap_max_half_points=" + std::to_string(options.handicap_max_half_points) + "\n";
  }
  // Each of the settings below is absent while it is off, so that corpora made before it existed
  // keep their settings.
  if (options.handicap_core_percent > 0) {
    text +=
        "handicap_core_min_half_points=" + std::to_string(options.handicap_core_min_half_points) +
        "\nhandicap_core_max_half_points=" + std::to_string(options.handicap_core_max_half_points) +
        "\nhandicap_core_percent=" + std::to_string(options.handicap_core_percent) + "\n";
  }
  if (options.start_mix != StartMix::kPositionSources) {
    text += "start_mix=" + std::string{start_mix_name(options.start_mix)} +
            "\nstart_net=" + std::string{minimax::default_net()->sha256()} + "\n";
  }
  if (options.start_source_weights != kStartSourceWeights) {
    text += "start_source_weights=";
    for (std::size_t index = 0; index < options.start_source_weights.size(); ++index) {
      text += (index == 0 ? "" : ",") + std::to_string(options.start_source_weights[index]);
    }
    text += "\n";
  }
  if (options.start_search_simulations != kStartSearchSimulations) {
    text += "start_search_simulations=" + std::to_string(options.start_search_simulations) + "\n";
  }
  if (options.start_search_temperature != kStartSearchTemperature) {
    text += "start_search_temperature=" + decimal(options.start_search_temperature) + "\n";
  }
  if (options.start_search_noise_weight > 0.0) {
    text += "start_search_noise_weight=" + decimal(options.start_search_noise_weight) + "\n";
    // The concentration is root_noise_alpha's, which full searches' noise names otherwise.
    if (options.root_noise_weight == 0.0) {
      text += "root_noise_alpha=" + decimal(options.root_noise_alpha) + "\n";
    }
  }
  if (options.start_search_first_play_reduction.has_value()) {
    text +=
        "start_search_first_play_reduction=" + decimal(*options.start_search_first_play_reduction) +
        "\n";
  }
  if (options.fast_simulations > 0) {
    text += "fast_simulations=" + std::to_string(options.fast_simulations) +
            "\nfull_search_percent_close=" + std::to_string(options.full_search_percent_close) +
            "\nfull_search_percent_decided=" + std::to_string(options.full_search_percent_decided) +
            "\ndecided_root_value=" + decimal(options.decided_root_value) +
            "\nfast_temperature=" + decimal(options.fast_temperature) + "\n";
  }
  if (options.root_noise_weight > 0.0) {
    text += "root_noise_weight=" + decimal(options.root_noise_weight) +
            "\nroot_noise_alpha=" + decimal(options.root_noise_alpha) + "\n";
  }
  if (options.forced_playouts > 0.0) {
    text += "forced_playouts=" + decimal(options.forced_playouts) + "\n";
  }
  if (options.root_first_play_reduction.has_value()) {
    text += "root_first_play_reduction=" + decimal(*options.root_first_play_reduction) + "\n";
  }
  if (options.move_visits != MoveVisits::kTarget) {
    text += "move_visits=" + std::string{move_visits_name(options.move_visits)} + "\n";
  }
  if (options.late_temperature > 0.0) {
    text += "late_temperature=" + decimal(options.late_temperature) + "\n";
  }
  if (options.late_temperature_halflife > 0.0) {
    text += "late_temperature_halflife=" + decimal(options.late_temperature_halflife) + "\n";
  }
  if (options.late_temperature_positions != LateTemperaturePositions::kAll) {
    text += "late_temperature_positions=" +
            std::string{late_temperature_positions_name(options.late_temperature_positions)} + "\n";
    if (options.fast_simulations == 0) {
      text += "decided_root_value=" + decimal(options.decided_root_value) + "\n";
    }
  }
  text += "selection=" + std::string{selection_name(search.selection)} +
          "\nobjective=" + std::string{objective_name(search.objective)} +
          "\nvalue=" + std::string{value_name(search.value)} + "\n";
  if (search.selection == Selection::kPuct) {
    text += "mcts_net=" +
            (search.mcts_net != nullptr ? std::string{search.mcts_net->sha256()} : "none") +
            "\npuct=" + decimal(search.puct) +
            "\nfirst_play_reduction=" + decimal(search.first_play_reduction) + "\n";
  } else {
    if (search.mcts_net != nullptr) {
      text += "mcts_net=" + std::string{search.mcts_net->sha256()} + "\n";
    } else if (search.value == Value::kNet) {
      const std::shared_ptr<const minimax::Net> net =
          search.net != nullptr ? search.net : minimax::default_net();
      text += "value_net=" + std::string{net->sha256()} + "\n";
    }
    text += "exploration=" + decimal(search.exploration) +
            "\nsearch_seed=" + std::to_string(search.seed) + "\n";
  }
  return text + "tree_bytes=" + std::to_string(search.tree_bytes) + "\n";
}

int game_handicap(const SelfplayOptions& options, std::uint64_t game) noexcept {
  const int span = options.handicap_max_half_points - options.handicap_min_half_points;
  if (span <= 0) {
    return options.handicap_min_half_points;
  }
  // From a stream of its own, so that the game's other random numbers are those of a corpus played
  // to one handicap.
  Random random{mix(options.seed ^ mix(game ^ kHandicapSalt))};
  if (options.handicap_core_percent == 0) {
    return options.handicap_min_half_points +
           static_cast<int>(random.below(static_cast<std::uint32_t>(span + 1)));
  }
  const int core =
      options.handicap_core_max_half_points - options.handicap_core_min_half_points + 1;
  const int tails = span + 1 - core;
  if (tails == 0 || random.below(100) < options.handicap_core_percent) {
    return options.handicap_core_min_half_points +
           static_cast<int>(random.below(static_cast<std::uint32_t>(core)));
  }
  const int draw = static_cast<int>(random.below(static_cast<std::uint32_t>(tails)));
  const int below_core = options.handicap_core_min_half_points - options.handicap_min_half_points;
  return draw < below_core ? options.handicap_min_half_points + draw
                           : options.handicap_core_max_half_points + 1 + (draw - below_core);
}

StartSource start_source(const SelfplayOptions& options, std::uint64_t game) noexcept {
  Random random = game_random(options, game);
  static_cast<void>(random.below(options.start_plies + 1));
  return draw_start_source(options.start_source_weights, random);
}

double late_temperature_at(const SelfplayOptions& options, int ply) noexcept {
  if (options.late_temperature_halflife == 0.0) {
    return options.late_temperature;
  }
  const double plies =
      static_cast<double>(ply + 1) - static_cast<double>(options.temperature_plies);
  return options.late_temperature +
         ((1.0 - options.late_temperature) * std::exp2(-plies / options.late_temperature_halflife));
}

int draw_square(const std::array<std::uint32_t, kCellCount>& visits, double temperature,
                std::uint64_t seed) {
  Random random{seed};
  if (temperature == 1.0) {
    const std::uint64_t total = std::reduce(visits.begin(), visits.end(), std::uint64_t{0});
    if (total == 0 || total > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument{"a square is drawn from 1 to 4294967295 visits"};
    }
    std::uint32_t draw = random.below(static_cast<std::uint32_t>(total));
    for (int square = 0; square < kCellCount; ++square) {
      const std::uint32_t count = visits[static_cast<std::size_t>(square)];
      if (draw < count) {
        return square;
      }
      draw -= count;
    }
  }
  std::array<double, kCellCount> weights{};
  double sum = 0.0;
  std::uint32_t largest = 0;
  int last = -1;
  for (int square = 0; square < kCellCount; ++square) {
    const std::uint32_t count = visits[static_cast<std::size_t>(square)];
    if (count > 0) {
      largest = std::max(largest, count);
      weights[static_cast<std::size_t>(square)] =
          std::pow(static_cast<double>(count), 1.0 / temperature);
      sum += weights[static_cast<std::size_t>(square)];
      last = square;
    }
  }
  if (last < 0) {
    throw std::invalid_argument{"a square is drawn from 1 to 4294967295 visits"};
  }
  if (!std::isfinite(sum)) {
    sum = 0.0;
    const double scale = static_cast<double>(largest);
    for (int square = 0; square < kCellCount; ++square) {
      const std::uint32_t count = visits[static_cast<std::size_t>(square)];
      if (count > 0) {
        weights[static_cast<std::size_t>(square)] =
            std::pow(static_cast<double>(count) / scale, 1.0 / temperature);
        sum += weights[static_cast<std::size_t>(square)];
      }
    }
  }
  double target = uniform(random) * sum;
  for (int square = 0; square < last; ++square) {
    const double weight = weights[static_cast<std::size_t>(square)];
    if (weight > 0.0 && target < weight) {
      return square;
    }
    target -= weight;
  }
  return last;
}

std::array<std::uint32_t, kCellCount> pruned_visits(const SearchResult& result,
                                                    const std::array<double, kCellCount>& priors,
                                                    double puct) {
  std::array<std::uint32_t, kCellCount> visits{};
  if (result.root_moves.empty()) {
    return visits;
  }
  const RootMove& best = *std::ranges::min_element(result.root_moves, RootMove::by_visits);
  const auto prior_of = [&priors](const RootMove& move) {
    return priors[static_cast<std::size_t>(square_index(move.move.square))];
  };
  const double exploration =
      puct * std::sqrt(static_cast<double>(result.simulations + result.reused_visits));
  const double best_value =
      best.win_rate + (exploration * prior_of(best) / (1.0 + static_cast<double>(best.visits)));
  for (const RootMove& move : result.root_moves) {
    std::uint64_t kept = move.visits;
    if (&move != &best) {
      if (move.win_rate < best.win_rate) {
        // PUCT's value with w visits, mean + exploration * prior / (1 + w), equals the best's at:
        const double wanted = (exploration * prior_of(move) / (best_value - move.win_rate)) - 1.0;
        if (wanted < static_cast<double>(kept)) {
          kept = wanted <= 0.0 ? 0 : static_cast<std::uint64_t>(std::ceil(wanted));
        }
      }
      if (kept <= 1) {
        kept = 0;
      }
    }
    visits[static_cast<std::size_t>(square_index(move.move.square))] =
        static_cast<std::uint32_t>(kept);
  }
  return visits;
}

std::vector<GameRecord> play_game(const SelfplayOptions& options, std::uint64_t game) {
  validate(options);
  Players players{options};
  return play_with(players, options, game);
}

Chunk play_chunk(const SelfplayOptions& options, std::uint64_t game_begin, std::uint64_t game_end,
                 const Progress& progress) {
  validate(options);
  if (game_begin >= game_end || game_end > options.games) {
    throw std::invalid_argument{"a chunk's games must be a nonempty range of the corpus's games"};
  }
  const std::uint64_t count = game_end - game_begin;
  std::vector<std::vector<GameRecord>> games(static_cast<std::size_t>(count));
  std::atomic<std::uint64_t> next{0};
  std::mutex mutex;
  std::uint64_t finished = 0;
  std::exception_ptr failure;
  const auto work = [&] {
    try {
      Players players{options};
      for (std::uint64_t index = next++; index < count; index = next++) {
        games[static_cast<std::size_t>(index)] = play_with(players, options, game_begin + index);
        const std::scoped_lock lock{mutex};
        ++finished;
        if (progress) {
          progress(finished);
        }
      }
    } catch (...) {
      const std::scoped_lock lock{mutex};
      if (!failure) {
        failure = std::current_exception();
      }
      next = count;
    }
  };
  {
    std::vector<std::jthread> threads;
    const auto workers = static_cast<std::size_t>(std::min<std::uint64_t>(options.workers, count));
    threads.reserve(workers);
    for (std::size_t worker = 0; worker < workers; ++worker) {
      threads.emplace_back(work);
    }
  }
  if (failure) {
    std::rethrow_exception(failure);
  }

  Chunk chunk{
      .game_begin = game_begin,
      .game_end = game_end,
      .git_commit = std::string{build::kGitCommit},
      .git_dirty = build::kGitDirty,
  };
  chunk.records.reserve(static_cast<std::size_t>(count) * kCellCount);
  for (const std::vector<GameRecord>& game : games) {
    chunk.records.insert(chunk.records.end(), game.begin(), game.end());
  }
  return chunk;
}

Corpus assemble(const SelfplayOptions& options, std::span<const Chunk> chunks) {
  validate(options);
  std::vector<const Chunk*> ordered;
  ordered.reserve(chunks.size());
  for (const Chunk& chunk : chunks) {
    ordered.push_back(&chunk);
  }
  std::ranges::sort(ordered, {}, &Chunk::game_begin);
  std::uint64_t next_game = 0;
  std::size_t record_count = 0;
  for (const Chunk* chunk : ordered) {
    if (chunk->game_begin != next_game || chunk->game_end <= chunk->game_begin) {
      throw std::runtime_error{"self-play chunks do not cover each game once"};
    }
    if (chunk->git_commit != ordered.front()->git_commit ||
        chunk->git_dirty != ordered.front()->git_dirty) {
      throw std::runtime_error{"self-play chunks come from more than one build"};
    }
    const std::span<const GameRecord> records{chunk->records};
    std::size_t begin = 0;
    for (std::uint64_t game = chunk->game_begin; game < chunk->game_end; ++game) {
      const std::uint32_t start_at = start_ply(options, game);
      if (options.fast_simulations > 0) {
        std::size_t end = begin;
        while (end < records.size() && records[end].game == game) {
          ++end;
        }
        check_recorded_moves(records.subspan(begin, end - begin), game, start_at,
                             game_handicap(options, game));
        begin = end;
        continue;
      }
      const std::size_t length = static_cast<std::size_t>(kCellCount) - start_at;
      if (length > records.size() - begin) {
        throw std::runtime_error{"a self-play chunk does not hold its games"};
      }
      check_game(records.subspan(begin, length), game, start_at, game_handicap(options, game));
      begin += length;
    }
    if (begin != records.size()) {
      throw std::runtime_error{"a self-play chunk does not hold its games"};
    }
    next_game = chunk->game_end;
    record_count += records.size();
  }
  if (next_game != options.games || ordered.empty()) {
    throw std::runtime_error{"self-play chunks do not cover each game once"};
  }

  std::vector<Copy> copies;
  copies.reserve(record_count);
  for (const Chunk* chunk : ordered) {
    for (const GameRecord& record : chunk->records) {
      const CanonicalPositionKey canonical = canonicalize_position_key(
          make_position_key(record.player_one, record.player_two, side_to_move_at(record.ply)));
      copies.push_back(Copy{.key = canonical.key,
                            .game = record.game,
                            .transform = canonical.transform,
                            .record = &record});
    }
  }
  std::ranges::sort(copies, key_less);

  Corpus corpus{
      .git_commit = ordered.front()->git_commit,
      .git_dirty = ordered.front()->git_dirty,
      .game_records = record_count,
  };
  const std::span<const Copy> all{copies};
  for (std::size_t begin = 0; begin < all.size();) {
    std::size_t end = begin + 1;
    while (end < all.size() && same_position(all[end], all[begin])) {
      ++end;
    }
    corpus.positions.push_back(merge(all.subspan(begin, end - begin)));
    begin = end;
  }
  return corpus;
}

Split split_of(Bitboard player_one, Bitboard player_two) noexcept {
  const std::uint64_t bucket = mix(player_one ^ mix(player_two ^ kSplitSalt)) % kSplitBuckets;
  if (bucket < kTestBuckets) {
    return Split::kTest;
  }
  return bucket < kTestBuckets + kValidationBuckets ? Split::kValidation : Split::kTrain;
}

Position position_of(Bitboard player_one, Bitboard player_two) {
  const int ply = std::popcount(player_one | player_two);
  if (ply == kCellCount) {
    throw std::invalid_argument{"a self-play position has no move to make"};
  }
  return position_of_stones(player_one, player_two);
}

FeatureRecord features_of(const PositionRecord& position_record) {
  const Position position = position_of(position_record.player_one, position_record.player_two);
  if (position.ply() != position_record.ply) {
    throw std::runtime_error{"a self-play position record has the wrong ply"};
  }
  const bool player_one = position.side_to_move() == Player::kOne;
  FeatureRecord features{.position = position_record};
  features.own_gains.fill(kOccupiedGain);
  features.opponent_gains.fill(kOccupiedGain);
  for (Bitboard empty = position.legal_moves(); empty != 0; empty &= empty - 1) {
    const int square = std::countr_zero(empty);
    const ScoreByPlayer gains = position.score_gains_unchecked(square);
    const Score own = player_one ? gains.player_one : gains.player_two;
    const Score opponent = player_one ? gains.player_two : gains.player_one;
    if (own < 0 || own > std::numeric_limits<std::int16_t>::max() || opponent < 0 ||
        opponent > std::numeric_limits<std::int16_t>::max()) {
      throw std::logic_error{"a gain does not fit a feature record"};
    }
    features.own_gains[static_cast<std::size_t>(square)] = static_cast<std::int16_t>(own);
    features.opponent_gains[static_cast<std::size_t>(square)] = static_cast<std::int16_t>(opponent);
  }
  features.margin = side_to_move_margin(position, position_record.handicap_half_points);
  return features;
}

std::vector<std::uint8_t> serialize_game_records(std::span<const GameRecord> records) {
  ByteWriter writer{records.size() * kGameRecordBytes};
  for (const GameRecord& record : records) {
    write_game_record(writer, record);
  }
  return writer.take();
}

std::vector<GameRecord> parse_game_records(std::span<const std::uint8_t> bytes) {
  return parse_records<GameRecord, kGameRecordBytes>(bytes, read_game_record);
}

std::vector<std::uint8_t> serialize_positions(std::span<const PositionRecord> records) {
  ByteWriter writer{records.size() * kPositionRecordBytes};
  for (const PositionRecord& record : records) {
    write_position_record(writer, record);
  }
  return writer.take();
}

std::vector<PositionRecord> parse_positions(std::span<const std::uint8_t> bytes) {
  return parse_records<PositionRecord, kPositionRecordBytes>(bytes, read_position_record);
}

std::vector<std::uint8_t> serialize_features(std::span<const FeatureRecord> records) {
  ByteWriter writer{records.size() * kFeatureRecordBytes};
  for (const FeatureRecord& record : records) {
    write_position_record(writer, record.position);
    for (const std::int16_t gain : record.own_gains) {
      writer.i16(gain);
    }
    for (const std::int16_t gain : record.opponent_gains) {
      writer.i16(gain);
    }
    writer.i32(record.margin);
  }
  return writer.take();
}

std::vector<FeatureRecord> parse_features(std::span<const std::uint8_t> bytes) {
  return parse_records<FeatureRecord, kFeatureRecordBytes>(bytes, [](ByteReader& reader) {
    FeatureRecord record{.position = read_position_record(reader)};
    for (std::int16_t& gain : record.own_gains) {
      gain = reader.i16();
    }
    for (std::int16_t& gain : record.opponent_gains) {
      gain = reader.i16();
    }
    record.margin = reader.i32();
    return record;
  });
}

void reserve_chunk(const fs::path& directory) { reserve_directory(directory, kChunkType); }

void write_chunk(const fs::path& directory, const SelfplayOptions& options, const Chunk& chunk) {
  constexpr std::array<std::string_view, 1> kFiles{kChunkFileName};
  require_reserved(directory, kChunkType, kFiles);
  std::string bytes = chunk_header(options, chunk.game_begin, chunk.game_end, chunk.git_commit,
                                   chunk.git_dirty, chunk.records.size());
  const std::vector<std::uint8_t> records = serialize_game_records(chunk.records);
  bytes.append(reinterpret_cast<const char*>(records.data()), records.size());
  write_durably(directory / kChunkFileName, as_bytes(bytes));
  minimax::commit_marker(directory / kIncompleteName, directory / kCompleteName,
                         complete_marker(kChunkType, "sha256", labeling::sha256(bytes)));
}

Chunk read_chunk(const fs::path& directory, const SelfplayOptions& options) {
  const std::string bytes = read_completed(directory, kChunkType, "sha256", kChunkFileName);
  const std::size_t header_end = bytes.find("\n\n");
  if (header_end == std::string::npos) {
    throw std::runtime_error{"self-play chunk has no header: " + directory.string()};
  }
  const std::string_view header = std::string_view{bytes}.substr(0, header_end + 2);
  const std::string_view dirty = header_value(header, "git_dirty");
  Chunk chunk{
      .game_begin = header_number(header, "game_begin"),
      .game_end = header_number(header, "game_end"),
      .git_commit = std::string{header_value(header, "git_commit")},
      .git_dirty = dirty == "true",
  };
  const std::uint64_t records = header_number(header, "records");
  if (header != chunk_header(options, chunk.game_begin, chunk.game_end, chunk.git_commit,
                             chunk.git_dirty, records) ||
      (dirty != "true" && dirty != "false")) {
    throw std::runtime_error{"self-play chunk was played with other settings: " +
                             directory.string()};
  }
  chunk.records = parse_game_records(as_bytes(std::string_view{bytes}.substr(header.size())));
  if (chunk.records.size() != records) {
    throw std::runtime_error{"self-play chunk does not hold the records it names: " +
                             directory.string()};
  }
  return chunk;
}

void write_corpus(const fs::path& directory, const SelfplayOptions& options, const Corpus& corpus) {
  reserve_directory(directory, kCorpusType);
  const std::vector<std::uint8_t> records = serialize_positions(corpus.positions);
  const std::string settings = settings_text(options);
  const std::string manifest =
      "{\n  \"schema\": \"" + std::string{kCorpusType} +
      "\",\n  \"schema_version\": " + std::to_string(kSchemaVersion) + ",\n  \"corpus_id\": \"" +
      options.corpus_id +
      "\",\n  \"games_build\": " + build_json(corpus.git_commit, corpus.git_dirty) +
      ",\n  \"assembly_build\": " + build_json(build::kGitCommit, build::kGitDirty) +
      ",\n  \"settings\": " + settings_json(settings) + ",\n  \"settings_sha256\": \"" +
      labeling::sha256_text(labeling::sha256(settings)) +
      "\",\n  \"games\": " + std::to_string(options.games) +
      ",\n  \"game_records\": " + std::to_string(corpus.game_records) +
      ",\n  \"positions\": " + std::to_string(corpus.positions.size()) + ",\n  \"splits\": " +
      splits_json(
          count_splits(corpus.positions, [](const PositionRecord& record) { return record; })) +
      ",\n  \"records\": {\"file\": \"" + std::string{kRecordsFileName} +
      "\", \"record_bytes\": " + std::to_string(kPositionRecordBytes) + ", \"sha256\": \"" +
      labeling::sha256_text(labeling::sha256(records)) + "\"}\n}\n";
  write_durably(directory / kRecordsFileName, records);
  write_durably(directory / kManifestFileName, as_bytes(manifest));
  minimax::commit_marker(
      directory / kIncompleteName, directory / kCompleteName,
      complete_marker(kCorpusType, "manifest_sha256", labeling::sha256(manifest)));
}

std::vector<PositionRecord> read_corpus(const fs::path& directory) {
  const std::string manifest =
      read_completed(directory, kCorpusType, "manifest_sha256", kManifestFileName);
  const std::string records = read_file(directory / kRecordsFileName);
  if (manifest_string(manifest, "schema") != kCorpusType ||
      manifest.find("\"schema_version\": " + std::to_string(kSchemaVersion) + ",") ==
          std::string::npos ||
      manifest.find("\"sha256\": \"" + labeling::sha256_text(labeling::sha256(records)) + "\"") ==
          std::string::npos) {
    throw std::runtime_error{"self-play corpus records do not match its manifest: " +
                             directory.string()};
  }
  return parse_positions(as_bytes(records));
}

std::size_t write_features(const fs::path& directory, const fs::path& corpus_directory) {
  const std::vector<PositionRecord> positions = read_corpus(corpus_directory);
  const std::string corpus_manifest = read_file(corpus_directory / kManifestFileName);
  reserve_directory(directory, kFeaturesType);
  std::vector<FeatureRecord> features;
  features.reserve(positions.size());
  for (const PositionRecord& position : positions) {
    features.push_back(features_of(position));
  }
  const std::vector<std::uint8_t> bytes = serialize_features(features);
  const std::string manifest =
      "{\n  \"schema\": \"" + std::string{kFeaturesType} +
      "\",\n  \"schema_version\": " + std::to_string(kSchemaVersion) +
      ",\n  \"build\": " + build_json(build::kGitCommit, build::kGitDirty) +
      ",\n  \"corpus\": {\"corpus_id\": \"" + manifest_string(corpus_manifest, "corpus_id") +
      "\", \"manifest_sha256\": \"" + labeling::sha256_text(labeling::sha256(corpus_manifest)) +
      "\"},\n  \"records\": " + std::to_string(features.size()) + ",\n  \"splits\": " +
      splits_json(
          count_splits(features, [](const FeatureRecord& record) { return record.position; })) +
      ",\n  \"occupied_gain\": " + std::to_string(kOccupiedGain) +
      ",\n  \"features\": {\"file\": \"" + std::string{kFeaturesFileName} +
      "\", \"record_bytes\": " + std::to_string(kFeatureRecordBytes) + ", \"sha256\": \"" +
      labeling::sha256_text(labeling::sha256(bytes)) + "\"}\n}\n";
  write_durably(directory / kFeaturesFileName, bytes);
  write_durably(directory / kManifestFileName, as_bytes(manifest));
  minimax::commit_marker(
      directory / kIncompleteName, directory / kCompleteName,
      complete_marker(kFeaturesType, "manifest_sha256", labeling::sha256(manifest)));
  return features.size();
}

}  // namespace poe2::mcts::selfplay
