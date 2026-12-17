#ifndef POE2_MCTS_SELFPLAY_HPP
#define POE2_MCTS_SELFPLAY_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/board.hpp"
#include "poe2/mcts/search.hpp"

// Self-play data for MCTS's nets (docs/mcts-data.md): games of the engine against itself, the
// search's visits at every move, and the result.
namespace poe2::mcts::selfplay {

inline constexpr std::uint32_t kSchemaVersion = 1;
inline constexpr std::size_t kGameRecordBytes = 236;
inline constexpr std::size_t kPositionRecordBytes = 236;
inline constexpr std::size_t kFeatureRecordBytes = 436;
// A square that is not empty has this gain in a feature record.
inline constexpr std::int16_t kOccupiedGain = -32768;

enum class Split : std::uint8_t {
  kTrain = 0,
  kValidation = 1,
  kTest = 2,
};

[[nodiscard]] std::string_view split_name(Split split) noexcept;

// The handicap of a corpus that names none, 5.5 points: every corpus made before self-play drew
// handicaps was played to it. A record stores its game's handicap less this, so that their records
// stay what they were.
inline constexpr int kSelfPlayHandicapHalfPoints = kReferenceHandicapHalfPoints;
inline constexpr int kLargestSelfPlayHandicapHalfPoints = 100;

// Who plays a game's start plies (docs/mcts-data.md, Games).
enum class StartMix : std::uint8_t {
  // Minimax's position sources: random moves, two greedy players, and the noisy search.
  kPositionSources,
  // Engines: fast searches of the self-play net, minimax, the pattern-gain evaluator, random
  // playouts, and random moves.
  kEngines,
};

[[nodiscard]] std::string_view start_mix_name(StartMix mix) noexcept;

// The player of one game's start plies with StartMix::kEngines.
enum class StartSource : std::uint8_t {
  kFastSearch,
  kMinimax,
  kPatternGain,
  kPlayouts,
  kRandom,
};

// What a game with StartMix::kEngines asks of each source, and their weights in 1,000. The fast
// search's simulations and temperature are the defaults of settings.
inline constexpr std::uint64_t kStartSearchSimulations = 200;
inline constexpr std::uint64_t kStartPlayoutSimulations = 400;
inline constexpr double kStartSearchTemperature = 1.2;
inline constexpr double kStartPlayoutTemperature = 1.2;
inline constexpr std::uint64_t kStartMinimaxNodes = 3000;
inline constexpr int kStartMinimaxLines = 5;
inline constexpr std::size_t kStartMinimaxHashBytes = std::size_t{1} << 20U;
// Softmax temperatures, in half-points of the side to move's score.
inline constexpr double kStartMinimaxTemperature = 2.0;
inline constexpr double kStartPatternGainTemperature = 2.0;
inline constexpr std::array<std::uint32_t, 5> kStartSourceWeights{800, 75, 50, 50, 25};
// A weight of 0 leaves a source out; their sum must be 1 to this.
inline constexpr std::uint32_t kLargestStartSourceWeightSum = 1'000'000;

// The visits a full search's move is drawn from before temperature_plies, or later with a late
// temperature.
enum class MoveVisits : std::uint8_t {
  // The visits the record keeps: pruned ones with forced playouts.
  kTarget,
  // All of the search's visits, forced and noisy ones included.
  kRaw,
};

[[nodiscard]] std::string_view move_visits_name(MoveVisits visits) noexcept;

// Which positions from temperature_plies on draw their move with late_temperature.
enum class LateTemperaturePositions : std::uint8_t {
  // Every position from temperature_plies on.
  kAll,
  // Only close positions (root value within [decided_root_value, 1 - decided_root_value]);
  // decided positions play the most-visited move.
  kClose,
};

[[nodiscard]] std::string_view late_temperature_positions_name(
    LateTemperaturePositions positions) noexcept;

// Root noise's Dirichlet concentration is the alpha setting over the legal moves, within these.
inline constexpr double kSmallestNoiseConcentration = 0.15;
inline constexpr double kLargestNoiseConcentration = 2.0;

struct SelfplayOptions {
  std::string corpus_id;
  std::uint64_t seed = 0;
  std::uint64_t games = 0;
  // The simulations of a full search, which every move is without fast_simulations.
  std::uint64_t simulations = 0;
  // Moves before this ply are drawn in proportion to the root's visits; later ones are the most
  // visited.
  std::uint32_t temperature_plies = 0;
  // A game's first moves, a number drawn uniformly from 0 through this, are played by a player
  // drawn for the game from start_mix and are not recorded; the search plays the rest. With 0
  // every game starts from the empty board.
  std::uint32_t start_plies = 0;
  StartMix start_mix = StartMix::kPositionSources;
  // The weights of the engines' start mix, by StartSource.
  std::array<std::uint32_t, 5> start_source_weights = kStartSourceWeights;
  // StartSource::kFastSearch's moves: drawn in proportion to visits^(1 / start_search_temperature)
  // of a search of this many simulations, or with 0 to the net's priors^(1 / that temperature).
  // The search can explore its root with Dirichlet noise of this weight and the concentration of
  // root_noise_alpha, and a first-play reduction of the root's own (RootExploration).
  std::uint64_t start_search_simulations = kStartSearchSimulations;
  double start_search_temperature = kStartSearchTemperature;
  double start_search_noise_weight = 0.0;
  std::optional<double> start_search_first_play_reduction;
  // Each game's handicap, drawn uniformly from this range of half-points for the game; its
  // searches, margins, and results use it.
  int handicap_min_half_points = kSelfPlayHandicapHalfPoints;
  int handicap_max_half_points = kSelfPlayHandicapHalfPoints;
  // With a percent above 0, that share of games draws its handicap uniformly from the core, a
  // range within the one above, and the others uniformly from the range's handicaps outside it.
  int handicap_core_min_half_points = 0;
  int handicap_core_max_half_points = 0;
  std::uint32_t handicap_core_percent = 0;
  // Playout cap randomization (Wu, 2019): with fast_simulations above 0, each move after the start
  // plies is a full search with the chance below and otherwise a fast search of these simulations,
  // which plays its move and is not recorded. A position is close while the root value of the
  // search before it, 0.5 before the first, is within [decided_root_value, 1 - decided_root_value].
  std::uint64_t fast_simulations = 0;
  std::uint32_t full_search_percent_close = 50;
  std::uint32_t full_search_percent_decided = 10;
  double decided_root_value = 0.15;
  // Before temperature_plies, a fast search's move is drawn in proportion to visits^(1 / this).
  double fast_temperature = 1.0;
  MoveVisits move_visits = MoveVisits::kTarget;
  // From temperature_plies on, every move is drawn in proportion to visits^(1 / this); at 0 it is
  // the most visited.
  double late_temperature = 0.0;
  // With a half-life above 0, the late temperature starts at 1 and halves its distance to
  // late_temperature every this many plies: at ply p it is late_temperature + (1 -
  // late_temperature) * 2^(-(p + 1 - temperature_plies) / half-life).
  double late_temperature_halflife = 0.0;
  LateTemperaturePositions late_temperature_positions = LateTemperaturePositions::kAll;
  // Root exploration of full searches (RootExploration, docs/mcts-data.md): Dirichlet noise of this
  // weight and concentration root_noise_alpha / legal moves, forced playouts with this factor, and
  // a first-play reduction of the root's own. Each is off at 0, or without a value. Forced
  // playouts also prune the policy target (pruned_visits()).
  double root_noise_weight = 0.0;
  double root_noise_alpha = 10.83;
  double forced_playouts = 0.0;
  std::optional<double> root_first_play_reduction;
  std::size_t workers = 1;
  // The search that plays both sides, without a time limit. A search's result depends only on the
  // position and these options, so a position is searched alike in every game.
  SearchOptions search;
};

// Called with the number of games finished so far.
using Progress = std::function<void(std::uint64_t)>;

// One move of one game, from the point of view of the side to move. A game's records run from
// its first recorded position, the empty board unless it has start plies, to the full board; with
// playout caps, only its full searches are recorded, in order of ply.
struct GameRecord {
  Bitboard player_one = 0;
  Bitboard player_two = 0;
  std::uint64_t game = 0;
  std::uint8_t ply = 0;
  std::uint8_t move = 0;
  // Half-points: 2 for a win, 1 for a draw, 0 for a loss.
  std::uint8_t result = 0;
  // The game's handicap in half-points.
  int handicap_half_points = kSelfPlayHandicapHalfPoints;
  // The final margin in half-points after the handicap.
  std::int32_t final_margin = 0;
  // The root's mean chance of a win over its children's visits.
  double root_value = 0.0;
  std::array<std::uint32_t, kCellCount> visits{};

  friend bool operator==(const GameRecord&, const GameRecord&) = default;
};

// Every copy of one position played to one handicap, turned and mirrored ones included, merged in
// the orientation of its canonical key.
struct PositionRecord {
  Bitboard player_one = 0;
  Bitboard player_two = 0;
  std::uint32_t count = 0;
  std::uint32_t result_sum = 0;
  std::int32_t final_margin_sum = 0;
  std::uint8_t ply = 0;
  Split split = Split::kTrain;
  int handicap_half_points = kSelfPlayHandicapHalfPoints;
  double root_value_sum = 0.0;
  std::array<std::uint32_t, kCellCount> visits{};

  friend bool operator==(const PositionRecord&, const PositionRecord&) = default;
};

struct FeatureRecord {
  PositionRecord position;
  // The points the side to move, or the opponent, would gain on each square.
  std::array<std::int16_t, kCellCount> own_gains{};
  std::array<std::int16_t, kCellCount> opponent_gains{};
  // The side to move's margin in half-points after the handicap, the value's input.
  std::int32_t margin = 0;

  friend bool operator==(const FeatureRecord&, const FeatureRecord&) = default;
};

struct Chunk {
  std::uint64_t game_begin = 0;
  std::uint64_t game_end = 0;
  std::string git_commit;
  bool git_dirty = false;
  std::vector<GameRecord> records;
};

struct Corpus {
  std::string git_commit;
  bool git_dirty = false;
  std::uint64_t game_records = 0;
  std::vector<PositionRecord> positions;
};

// The settings that decide the games, as recorded in every chunk and the manifest.
[[nodiscard]] std::string settings_text(const SelfplayOptions& options);

// Throws std::invalid_argument for options that cannot make a corpus.
void validate(const SelfplayOptions& options);

// Plays games [game_begin, game_end) on options.workers threads; the records are the same for any
// number of workers.
[[nodiscard]] Chunk play_chunk(const SelfplayOptions& options, std::uint64_t game_begin,
                               std::uint64_t game_end, const Progress& progress = {});
// Plays one game.
[[nodiscard]] std::vector<GameRecord> play_game(const SelfplayOptions& options, std::uint64_t game);
// The handicap a game is played to, from the seed and the game alone.
[[nodiscard]] int game_handicap(const SelfplayOptions& options, std::uint64_t game) noexcept;
// Who plays a game's start plies with StartMix::kEngines, from the seed and the game alone.
[[nodiscard]] StartSource start_source(const SelfplayOptions& options, std::uint64_t game) noexcept;

// The temperature a move at this ply, temperature_plies or later, is drawn with; 0 plays the most
// visited move.
[[nodiscard]] double late_temperature_at(const SelfplayOptions& options, int ply) noexcept;

// A square drawn in proportion to visits^(1 / temperature) with the random numbers of `seed`; at
// temperature 1, in proportion to the visits, as self-play has always drawn. Requires a visit.
[[nodiscard]] int draw_square(const std::array<std::uint32_t, kCellCount>& visits,
                              double temperature, std::uint64_t seed);

// KataGo's policy target pruning (Wu, 2019) of a full search's visits, by square, with the net's
// priors by square and the search's PUCT constant: each move other than the most visited whose
// mean is below the most visited's keeps the visits PUCT would have given it with these priors
// before its value fell below the most visited move's, rounded up, and a move left with one visit
// or none keeps none.
[[nodiscard]] std::array<std::uint32_t, kCellCount> pruned_visits(
    const SearchResult& result, const std::array<double, kCellCount>& priors, double puct);

// Merges the copies of each position and assigns its split. The chunks must cover every game
// once and come from one build; the result does not depend on how the games were chunked.
[[nodiscard]] Corpus assemble(const SelfplayOptions& options, std::span<const Chunk> chunks);
[[nodiscard]] FeatureRecord features_of(const PositionRecord& position);
// The position with these stones, which must be a position of the game with a move left; throws
// std::invalid_argument otherwise.
[[nodiscard]] Position position_of(Bitboard player_one, Bitboard player_two);
// The split of a canonical position, the same in every corpus.
[[nodiscard]] Split split_of(Bitboard player_one, Bitboard player_two) noexcept;

[[nodiscard]] std::vector<std::uint8_t> serialize_game_records(std::span<const GameRecord> records);
[[nodiscard]] std::vector<GameRecord> parse_game_records(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::vector<std::uint8_t> serialize_positions(
    std::span<const PositionRecord> records);
[[nodiscard]] std::vector<PositionRecord> parse_positions(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::vector<std::uint8_t> serialize_features(std::span<const FeatureRecord> records);
[[nodiscard]] std::vector<FeatureRecord> parse_features(std::span<const std::uint8_t> bytes);

// Create-only artifacts: a directory is reserved with an INCOMPLETE marker and committed with a
// COMPLETE marker that names the SHA-256 of its data file.
// Reserves a chunk's directory before its games are played, so that two runs cannot write it.
void reserve_chunk(const std::filesystem::path& directory);
void write_chunk(const std::filesystem::path& directory, const SelfplayOptions& options,
                 const Chunk& chunk);
// Reads a COMPLETE chunk whose settings are `options`'s, verifying its digest.
[[nodiscard]] Chunk read_chunk(const std::filesystem::path& directory,
                               const SelfplayOptions& options);
void write_corpus(const std::filesystem::path& directory, const SelfplayOptions& options,
                  const Corpus& corpus);
// Reads a COMPLETE corpus, verifying its digest; returns its positions.
[[nodiscard]] std::vector<PositionRecord> read_corpus(const std::filesystem::path& directory);
// Writes the features of a COMPLETE corpus; returns how many records it wrote.
std::size_t write_features(const std::filesystem::path& directory,
                           const std::filesystem::path& corpus_directory);

}  // namespace poe2::mcts::selfplay

#endif  // POE2_MCTS_SELFPLAY_HPP
