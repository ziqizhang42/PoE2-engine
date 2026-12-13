#include "poe2/mcts/net.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "poe2/mcts/built_in_net_bytes.hpp"
#include "poe2/minimax/net_container.hpp"
#include "poe2/symmetry.hpp"

namespace poe2::mcts {

namespace {

using Failure = std::unexpected<std::string>;
using minimax::net_container::Reader;
using minimax::net_container::Writer;

constexpr std::array<std::string_view, 2> kSupportedDesigns{{kMctsV0Design, kMctsV1Design}};

// mcts-v0's tables in file order: square-class weights (i16, phase-major), own-gain weights
// (i16), opponent-gain weights (i16), value intercepts (i32), value slopes (i16).
constexpr std::array<std::uint32_t, 5> kV0TableSizes{{
    kPhaseCount * kSquareClassCount,
    kPhaseCount,
    kPhaseCount,
    kValuePlyCount,
    kValuePlyCount,
}};
// mcts-v1's are mcts-v0's, then line weights and gain weights (i16, knot-major).
constexpr std::array<std::uint32_t, 7> kV1TableSizes{{
    kPhaseCount * kSquareClassCount,
    kPhaseCount,
    kPhaseCount,
    kValuePlyCount,
    kValuePlyCount,
    kLineKnots.size() * kLinePatternOrbitCount,
    kGainKnots.size() * kGainSummaryCount,
}};

// The bounds that keep every logit inside 32 bits whatever the 16-bit weights are. A player's
// score is at most 1,325 points: the lines of one direction score at most what full lines would,
// 448 for rows, 448 for columns, and 190 for each diagonal direction, and a piece in no line
// adds 1; a margin is at most twice that plus the largest handicap. A square's gain is at most 255
// points (docs/nets.md). An interpolated weight is at most a knot's weight in magnitude, and
// mcts-v1's value adds one line weight for each scoring line and 19 gain weights times their
// summaries: eight gains, eight counts of squares, two flags, and a difference of two gains.
constexpr std::int64_t kMaximumScore = 448 + 448 + 190 + 190 + kCellCount;
constexpr std::int64_t kMaximumMarginHalfPoints =
    (2 * kMaximumScore) + kLargestNetHandicapHalfPoints;
constexpr std::int64_t kMaximumGain = 255;
constexpr std::int64_t kMaximumSummaryTotal =
    (8 * kMaximumGain) + (8 * std::int64_t{kCellCount}) + 2 + kMaximumGain;
constexpr std::int64_t kWeightMagnitude = 32768;
static_assert(kMaximumValueIntercept +
                  (kWeightMagnitude *
                   (kMaximumMarginHalfPoints + kScoringLineCount + kMaximumSummaryTotal)) <=
              std::numeric_limits<std::int32_t>::max());
static_assert(kWeightMagnitude * (1 + (2 * kMaximumGain)) <=
              std::numeric_limits<std::int32_t>::max());

constexpr std::array<std::uint8_t, kCellCount> kSquareClasses = [] {
  std::array<std::uint8_t, kCellCount> classes{};
  std::array<int, kCellCount> class_of_first_square{};
  class_of_first_square.fill(-1);
  int next_class = 0;
  for (int index = 0; index < kCellCount; ++index) {
    int first = index;
    for (const Symmetry symmetry : kAllSymmetries) {
      first = std::min(first, square_index(transform_square(symmetry, square_from_index(index))));
    }
    if (class_of_first_square[first] < 0) {
      class_of_first_square[first] = next_class++;
    }
    classes[index] = static_cast<std::uint8_t>(class_of_first_square[first]);
  }
  return classes;
}();

static_assert(std::ranges::max(kSquareClasses) + 1 == kSquareClassCount);

[[nodiscard]] MctsNetParameters read_parameters(Reader& reader, bool value_patterns) noexcept {
  MctsNetParameters parameters;
  for (std::int16_t& value : parameters.square_class) {
    value = reader.i16();
  }
  for (std::int16_t& value : parameters.own_gain) {
    value = reader.i16();
  }
  for (std::int16_t& value : parameters.opponent_gain) {
    value = reader.i16();
  }
  for (std::int32_t& value : parameters.value_intercept) {
    value = reader.i32();
  }
  for (std::int16_t& value : parameters.value_slope) {
    value = reader.i16();
  }
  if (value_patterns) {
    ValuePatternParameters& patterns = parameters.value_patterns.emplace();
    for (std::int16_t& value : patterns.line) {
      value = reader.i16();
    }
    for (std::int16_t& value : patterns.gain) {
      value = reader.i16();
    }
  }
  return parameters;
}

// Returns why these parameters cannot make a net, or an empty string.
[[nodiscard]] std::string contents_error(const MctsNetParameters& parameters) {
  if (std::ranges::any_of(parameters.value_intercept, [](std::int32_t value) {
        return value < -kMaximumValueIntercept || value > kMaximumValueIntercept;
      })) {
    return "net value intercepts must lie within +/-2^24";
  }
  return {};
}

[[nodiscard]] MctsNetParameters checked_contents(const MctsNetParameters& parameters) {
  if (const std::string error = contents_error(parameters); !error.empty()) {
    throw minimax::NetError{error};
  }
  return parameters;
}

struct ScoringLine {
  std::array<std::uint8_t, kBoardSize> cells{};
  std::uint8_t length = 0;
};

// Every line of two or more squares in the four directions. Their order and direction do not
// matter: the value sums over them, and a pattern and its reverse share a weight.
consteval std::array<ScoringLine, kScoringLineCount> make_scoring_lines() {
  std::array<ScoringLine, kScoringLineCount> lines{};
  std::size_t next = 0;
  const auto add = [&lines, &next](int row, int column, int row_step, int column_step) {
    ScoringLine line;
    while (row >= 0 && row < kBoardSize && column >= 0 && column < kBoardSize) {
      line.cells[line.length++] = static_cast<std::uint8_t>(square_index(Square{row, column}));
      row += row_step;
      column += column_step;
    }
    lines[next++] = line;
  };
  for (int index = 0; index < kBoardSize; ++index) {
    add(index, 0, 0, 1);
    add(0, index, 1, 0);
  }
  for (int start = 0; start < kBoardSize - 1; ++start) {
    add(0, start, 1, 1);
    add(0, kBoardSize - 1 - start, 1, -1);
  }
  for (int start = 1; start < kBoardSize - 1; ++start) {
    add(start, 0, 1, 1);
    add(start, kBoardSize - 1, 1, -1);
  }
  return lines;
}

constexpr auto kScoringLines = make_scoring_lines();

// The first pattern number of each line length: the patterns of shorter lines come first.
consteval std::array<std::uint16_t, kBoardSize + 1> make_first_patterns() {
  std::array<std::uint16_t, kBoardSize + 1> first{};
  int next = 0;
  int count = 9;
  for (int length = 2; length <= kBoardSize; ++length) {
    first[static_cast<std::size_t>(length)] = static_cast<std::uint16_t>(next);
    next += count;
    count *= 3;
  }
  return first;
}

constexpr auto kFirstPatterns = make_first_patterns();

constexpr int reverse_ternary(int code, int length) noexcept {
  int reversed = 0;
  for (int digit = 0; digit < length; ++digit) {
    reversed = (reversed * 3) + (code % 3);
    code /= 3;
  }
  return reversed;
}

// Orbits are numbered by line length, then by the smaller of a pattern's number and its
// reverse's, as minimax's pattern-gain numbers them.
consteval std::array<std::uint16_t, kLinePatternCount> make_line_pattern_orbits() {
  constexpr std::uint16_t kUnassigned = std::numeric_limits<std::uint16_t>::max();
  std::array<std::uint16_t, kLinePatternCount> orbits{};
  orbits.fill(kUnassigned);
  std::uint16_t next = 0;
  int count = 9;
  for (int length = 2; length <= kBoardSize; ++length) {
    const std::size_t first = kFirstPatterns[static_cast<std::size_t>(length)];
    for (int code = 0; code < count; ++code) {
      const auto representative =
          static_cast<std::size_t>(std::min(code, reverse_ternary(code, length)));
      if (orbits[first + representative] == kUnassigned) {
        orbits[first + representative] = next++;
      }
      orbits[first + static_cast<std::size_t>(code)] = orbits[first + representative];
    }
    count *= 3;
  }
  return orbits;
}

constexpr auto kLinePatternOrbits = make_line_pattern_orbits();
static_assert(std::ranges::max(kLinePatternOrbits) + 1 == kLinePatternOrbitCount);

// What a stone on a square adds to the pattern number of each line through it: its place value
// along the line, times 1 for the side to move and 2 for the opponent. A square on fewer than
// four lines has entries of place 0, which add nothing.
struct LinePlace {
  std::uint16_t place = 0;
  std::uint8_t line = 0;
};

consteval std::array<std::array<LinePlace, 4>, kCellCount> make_square_line_places() {
  std::array<std::array<LinePlace, 4>, kCellCount> places{};
  std::array<std::size_t, kCellCount> counts{};
  for (std::size_t line = 0; line < kScoringLines.size(); ++line) {
    std::uint16_t place = 1;
    for (std::uint8_t offset = 0; offset < kScoringLines[line].length; ++offset) {
      const std::uint8_t cell = kScoringLines[line].cells[offset];
      places[cell][counts[cell]++] =
          LinePlace{.place = place, .line = static_cast<std::uint8_t>(line)};
      place = static_cast<std::uint16_t>(place * 3);
    }
  }
  return places;
}

constexpr auto kSquareLinePlaces = make_square_line_places();

[[nodiscard]] std::array<std::uint16_t, kScoringLineCount> line_orbits(
    const Position& position) noexcept {
  std::array<std::uint16_t, kScoringLineCount> patterns{};
  for (std::size_t line = 0; line < kScoringLines.size(); ++line) {
    patterns[line] = kFirstPatterns[kScoringLines[line].length];
  }
  const Player player = position.side_to_move();
  for (const auto [stones, digit] : {std::pair{position.board().bits(player), 1},
                                     std::pair{position.board().bits(opponent(player)), 2}}) {
    for (Bitboard squares = stones; squares != 0; squares &= squares - 1) {
      for (const LinePlace& entry :
           kSquareLinePlaces[static_cast<std::size_t>(std::countr_zero(squares))]) {
        patterns[entry.line] =
            static_cast<std::uint16_t>(patterns[entry.line] + (digit * entry.place));
      }
    }
  }
  for (std::uint16_t& pattern : patterns) {
    pattern = kLinePatternOrbits[pattern];
  }
  return patterns;
}

constexpr std::array<Score, 4> kGainThresholds{{2, 4, 8, 16}};

// One player's gains over the legal moves, as the summaries read them.
struct RankedGains {
  // The four largest gains, largest first, and 0 for ranks beyond the legal moves.
  std::array<Score, 4> top{};
  Bitboard best_moves = 0;
  // The number of moves that gain each threshold or more.
  std::array<std::int64_t, kGainThresholds.size()> reaching{};

  void add(Score gain, Bitboard move) noexcept {
    if (gain > top[0]) {
      best_moves = move;
    } else if (gain == top[0]) {
      best_moves |= move;
    }
    Score sinking = gain;
    for (Score& rank : top) {
      const Score larger = std::max(rank, sinking);
      sinking = std::min(rank, sinking);
      rank = larger;
    }
    for (std::size_t threshold = 0; threshold < kGainThresholds.size(); ++threshold) {
      reaching[threshold] += gain >= kGainThresholds[threshold] ? 1 : 0;
    }
  }
};

// How much the two-ply closure's choice (the move that gains the most for the side to move, less
// the opponent's best reply after it) takes from the opponent's best reply. Only taking the
// opponent's one best square lowers that reply. Where several moves tie in the closure's
// value, the least denial counts, so that a turned or mirrored board gives the same summary.
[[nodiscard]] std::int64_t denied_reply(const RankedGains& own, const RankedGains& opponent,
                                        Bitboard legal_moves,
                                        Score own_gain_at_best_reply) noexcept {
  if (!std::has_single_bit(opponent.best_moves)) {
    return 0;
  }
  const std::int64_t denial = opponent.top[0] - opponent.top[1];
  if (legal_moves == opponent.best_moves) {
    return denial;
  }
  // The side to move's best gain elsewhere: its best, unless that is only on this square.
  const Score best_elsewhere =
      (own.best_moves & ~opponent.best_moves) != 0 ? own.top[0] : own.top[1];
  const Score taking_best_reply = own_gain_at_best_reply - opponent.top[1];
  const Score taking_elsewhere = best_elsewhere - opponent.top[0];
  return taking_best_reply > taking_elsewhere ? denial : 0;
}

// The 19 summaries in the order of their weights: the side to move's four largest gains, the
// opponent's, the number of moves that gain each threshold or more for the side to move, then
// for the opponent, whether a move is best for both, whether the opponent's best move is
// unique, and the closure's denial.
[[nodiscard]] std::array<std::int64_t, kGainSummaryCount> gain_summaries(
    const RankedGains& own, const RankedGains& opponent, Bitboard legal_moves,
    Score own_gain_at_best_reply) noexcept {
  std::array<std::int64_t, kGainSummaryCount> summaries{};
  std::size_t next = 0;
  for (const Score gain : own.top) {
    summaries[next++] = gain;
  }
  for (const Score gain : opponent.top) {
    summaries[next++] = gain;
  }
  for (const std::int64_t count : own.reaching) {
    summaries[next++] = count;
  }
  for (const std::int64_t count : opponent.reaching) {
    summaries[next++] = count;
  }
  summaries[next++] = (own.best_moves & opponent.best_moves) != 0 ? 1 : 0;
  summaries[next++] = std::has_single_bit(opponent.best_moves) ? 1 : 0;
  summaries[next++] = denied_reply(own, opponent, legal_moves, own_gain_at_best_reply);
  assert(next == summaries.size());
  return summaries;
}

// The knots around a ply, and the ply's distance to each.
struct Bracket {
  std::size_t lower = 0;
  std::int64_t to_upper = 0;
  std::int64_t from_lower = 0;
  std::int64_t span = 0;
};

template <std::size_t KnotCount>
[[nodiscard]] constexpr Bracket bracket(const std::array<std::uint8_t, KnotCount>& knots,
                                        int ply) noexcept {
  std::size_t upper = 1;
  while (ply > knots[upper]) {
    ++upper;
  }
  return Bracket{.lower = upper - 1,
                 .to_upper = knots[upper] - ply,
                 .from_lower = ply - knots[upper - 1],
                 .span = knots[upper] - knots[upper - 1]};
}

// Rounds to the nearest integer, ties away from zero.
[[nodiscard]] constexpr std::int64_t rounded_divide(std::int64_t numerator,
                                                    std::int64_t denominator) noexcept {
  const bool negative = numerator < 0;
  const std::int64_t magnitude = negative ? -numerator : numerator;
  const std::int64_t rounded = (magnitude + (denominator / 2)) / denominator;
  return negative ? -rounded : rounded;
}

// mcts-v1's addition to the value logit. Each part sums its inputs times the weights of the two
// knots around the ply, each weight scaled by the ply's distance to the other knot, and divides
// the sum by the knots' distance once, as minimax's pattern-gain does.
[[nodiscard]] std::int64_t pattern_value(
    const Position& position, const std::array<std::int64_t, kGainSummaryCount>& summaries,
    const ValuePatternParameters& weights) noexcept {
  const int ply = position.ply();
  const Bracket lines = bracket(kLineKnots, ply);
  const std::size_t lower_line = lines.lower * kLinePatternOrbitCount;
  const std::size_t upper_line = lower_line + kLinePatternOrbitCount;
  std::int64_t line_sum = 0;
  for (const std::uint16_t orbit : line_orbits(position)) {
    line_sum += (lines.to_upper * weights.line[lower_line + orbit]) +
                (lines.from_lower * weights.line[upper_line + orbit]);
  }

  const Bracket gains = bracket(kGainKnots, ply);
  const std::size_t lower_gain = gains.lower * kGainSummaryCount;
  const std::size_t upper_gain = lower_gain + kGainSummaryCount;
  std::int64_t gain_sum = 0;
  for (std::size_t summary = 0; summary < summaries.size(); ++summary) {
    gain_sum += summaries[summary] * ((gains.to_upper * weights.gain[lower_gain + summary]) +
                                      (gains.from_lower * weights.gain[upper_gain + summary]));
  }
  return rounded_divide(line_sum, lines.span) + rounded_divide(gain_sum, gains.span);
}

// mcts-v0's evaluation, and with ValuePatterns mcts-v1's, which also ranks the gains it computes
// for the policy and adds the value patterns' weights.
template <bool ValuePatterns>
[[nodiscard]] NetOutput evaluate_one(const Position& position, int handicap_half_points,
                                     const MctsNetParameters& parameters,
                                     const ValuePatternParameters* value_patterns) noexcept {
  const Bitboard legal_moves = position.legal_moves();
  assert(legal_moves != 0);
  const int ply = position.ply();
  const std::size_t phase = phase_of_ply(ply);
  const bool player_one = position.side_to_move() == Player::kOne;

  NetOutput output;
  [[maybe_unused]] RankedGains own_ranked;
  [[maybe_unused]] RankedGains opponent_ranked;
  [[maybe_unused]] std::array<Score, kCellCount> own_gains;
  for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
    const int square = std::countr_zero(squares);
    const ScoreByPlayer gains = position.score_gains_unchecked(square);
    const Score own = player_one ? gains.player_one : gains.player_two;
    const Score opponent = player_one ? gains.player_two : gains.player_one;
    output.policy_logits[static_cast<std::size_t>(square)] =
        parameters.square_class[(phase * kSquareClassCount) +
                                kSquareClasses[static_cast<std::size_t>(square)]] +
        (parameters.own_gain[phase] * own) + (parameters.opponent_gain[phase] * opponent);
    if constexpr (ValuePatterns) {
      const Bitboard move = Bitboard{1} << square;
      own_ranked.add(own, move);
      opponent_ranked.add(opponent, move);
      own_gains[static_cast<std::size_t>(square)] = own;
    }
  }
  const auto value_ply = static_cast<std::size_t>(ply);
  if constexpr (ValuePatterns) {
    const Score own_gain_at_best_reply =
        own_gains[static_cast<std::size_t>(std::countr_zero(opponent_ranked.best_moves))];
    const std::int64_t value = parameters.value_intercept[value_ply] +
                               (std::int64_t{parameters.value_slope[value_ply]} *
                                side_to_move_margin(position, handicap_half_points)) +
                               pattern_value(position,
                                             gain_summaries(own_ranked, opponent_ranked,
                                                            legal_moves, own_gain_at_best_reply),
                                             *value_patterns);
    output.value_logit = static_cast<std::int32_t>(value);
  } else {
    output.value_logit =
        parameters.value_intercept[value_ply] +
        (parameters.value_slope[value_ply] * side_to_move_margin(position, handicap_half_points));
  }
  return output;
}

}  // namespace

const std::array<std::uint8_t, kCellCount>& square_classes() noexcept { return kSquareClasses; }

const std::array<std::uint16_t, kLinePatternCount>& line_pattern_orbits() noexcept {
  return kLinePatternOrbits;
}

MctsNet::MctsNet(std::string sha256, minimax::NetMetadata metadata,
                 const MctsNetParameters& parameters)
    : sha256_(std::move(sha256)),
      metadata_(std::move(metadata)),
      parameters_(checked_contents(parameters)) {}

std::string_view MctsNet::name() const noexcept { return metadata_value("name"); }

std::string_view MctsNet::metadata_value(std::string_view key) const noexcept {
  const auto entry =
      std::ranges::find_if(metadata_, [key](const auto& item) { return item.first == key; });
  return entry == metadata_.end() ? std::string_view{} : std::string_view{entry->second};
}

void MctsNet::evaluate(std::span<const Position> positions, std::span<NetOutput> outputs,
                       int handicap_half_points) const {
  assert(positions.size() == outputs.size());
  assert(std::abs(handicap_half_points) <= kLargestNetHandicapHalfPoints);
  if (const std::optional<ValuePatternParameters>& patterns = parameters_.value_patterns;
      patterns.has_value()) {
    for (std::size_t index = 0; index < positions.size(); ++index) {
      outputs[index] =
          evaluate_one<true>(positions[index], handicap_half_points, parameters_, &*patterns);
    }
  } else {
    for (std::size_t index = 0; index < positions.size(); ++index) {
      outputs[index] =
          evaluate_one<false>(positions[index], handicap_half_points, parameters_, nullptr);
    }
  }
}

Score side_to_move_margin(const Position& position, int handicap_half_points) noexcept {
  const ScoreByPlayer scores = position.scores();
  const Score player_one_margin =
      (2 * (scores.player_one - scores.player_two)) - handicap_half_points;
  return position.side_to_move() == Player::kOne ? player_one_margin : -player_one_margin;
}

std::array<float, kCellCount> policy_priors(const NetOutput& output,
                                            Bitboard legal_moves) noexcept {
  std::int32_t highest = std::numeric_limits<std::int32_t>::min();
  for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
    highest = std::max(highest,
                       output.policy_logits[static_cast<std::size_t>(std::countr_zero(squares))]);
  }

  std::array<double, kCellCount> weights{};
  double total = 0.0;
  for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
    const auto square = static_cast<std::size_t>(std::countr_zero(squares));
    weights[square] =
        std::exp(static_cast<double>(output.policy_logits[square] - highest) / kLogitScale);
    total += weights[square];
  }

  std::array<float, kCellCount> priors{};
  for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
    const auto square = static_cast<std::size_t>(std::countr_zero(squares));
    priors[square] = static_cast<float>(weights[square] / total);
  }
  return priors;
}

double value_win_chance(std::int32_t value_logit) noexcept {
  return 1.0 / (1.0 + std::exp(-static_cast<double>(value_logit) / kLogitScale));
}

std::span<const std::string_view> supported_mcts_net_designs() noexcept {
  return kSupportedDesigns;
}

bool is_mcts_net_design(std::string_view design) noexcept {
  return std::ranges::find(kSupportedDesigns, design) != kSupportedDesigns.end();
}

std::expected<std::shared_ptr<const MctsNet>, std::string> try_parse_mcts_net(
    std::span<const std::uint8_t> bytes) {
  const std::expected<minimax::net_container::Header, std::string> header =
      minimax::net_container::read_header(bytes, kSupportedDesigns);
  if (!header.has_value()) {
    return Failure{header.error()};
  }
  if (header->fractional_bits != static_cast<std::uint32_t>(kLogitFractionalBits)) {
    return Failure{"net design " + header->design + " requires " +
                   std::to_string(kLogitFractionalBits) + " fractional bits; the file has " +
                   std::to_string(header->fractional_bits)};
  }
  const bool value_patterns = header->design == kMctsV1Design;
  const std::span<const std::uint32_t> table_sizes =
      value_patterns ? std::span<const std::uint32_t>{kV1TableSizes}
                     : std::span<const std::uint32_t>{kV0TableSizes};
  if (!std::ranges::equal(header->table_sizes, table_sizes)) {
    return Failure{"net table sizes do not match design " + header->design};
  }

  const std::span<const std::uint8_t> body = minimax::net_container::body(bytes);
  Reader reader{body};
  static_cast<void>(reader.take(header->header_bytes));
  const MctsNetParameters parameters = read_parameters(reader, value_patterns);
  std::expected<minimax::NetMetadata, std::string> metadata =
      minimax::net_container::read_metadata(reader, body.size(), *header);
  if (!metadata.has_value()) {
    return Failure{metadata.error()};
  }
  if (std::string error = contents_error(parameters); !error.empty()) {
    return Failure{std::move(error)};
  }
  return std::make_shared<const MctsNet>(minimax::net_container::file_sha256(bytes),
                                         std::move(*metadata), parameters);
}

std::shared_ptr<const MctsNet> parse_mcts_net(std::span<const std::uint8_t> bytes) {
  std::expected<std::shared_ptr<const MctsNet>, std::string> net = try_parse_mcts_net(bytes);
  if (!net.has_value()) {
    throw minimax::NetError{net.error()};
  }
  return std::move(*net);
}

const std::shared_ptr<const MctsNet>& built_in_net() {
  static const std::shared_ptr<const MctsNet> net = parse_mcts_net(kBuiltInNetBytes);
  return net;
}

std::vector<std::uint8_t> serialize_mcts_net(const minimax::NetMetadata& metadata,
                                             const MctsNetParameters& parameters) {
  Writer writer;
  const bool value_patterns = parameters.value_patterns.has_value();
  minimax::net_container::write_header(writer, value_patterns ? kMctsV1Design : kMctsV0Design,
                                       static_cast<std::uint32_t>(kLogitFractionalBits),
                                       value_patterns
                                           ? std::span<const std::uint32_t>{kV1TableSizes}
                                           : std::span<const std::uint32_t>{kV0TableSizes},
                                       metadata);
  for (const std::int16_t value : parameters.square_class) {
    writer.i16(value);
  }
  for (const std::int16_t value : parameters.own_gain) {
    writer.i16(value);
  }
  for (const std::int16_t value : parameters.opponent_gain) {
    writer.i16(value);
  }
  for (const std::int32_t value : parameters.value_intercept) {
    writer.i32(value);
  }
  for (const std::int16_t value : parameters.value_slope) {
    writer.i16(value);
  }
  if (value_patterns) {
    for (const std::int16_t value : parameters.value_patterns->line) {
      writer.i16(value);
    }
    for (const std::int16_t value : parameters.value_patterns->gain) {
      writer.i16(value);
    }
  }
  return minimax::net_container::finish(writer, metadata);
}

LoadedNet load_any_net_file(const std::filesystem::path& path) {
  const std::vector<std::uint8_t> bytes = minimax::net_container::read_file(path);
  std::vector<std::string_view> designs;
  for (const std::string_view design : minimax::supported_net_designs()) {
    designs.push_back(design);
  }
  for (const std::string_view design : kSupportedDesigns) {
    designs.push_back(design);
  }

  LoadedNet loaded;
  std::string error;
  if (const auto header = minimax::net_container::read_header(bytes, designs);
      !header.has_value()) {
    error = header.error();
  } else if (is_mcts_net_design(header->design)) {
    auto net = try_parse_mcts_net(bytes);
    if (net.has_value()) {
      loaded.mcts = std::move(*net);
    } else {
      error = std::move(net.error());
    }
  } else {
    auto net = minimax::try_parse_net(bytes);
    if (net.has_value()) {
      loaded.minimax = std::move(*net);
    } else {
      error = std::move(net.error());
    }
  }
  if (!error.empty()) {
    throw minimax::NetError{minimax::net_container::file_label(path) + ": " + error};
  }
  return loaded;
}

}  // namespace poe2::mcts
