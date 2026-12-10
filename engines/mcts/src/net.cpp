#include "poe2/mcts/net.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "poe2/minimax/net_container.hpp"
#include "poe2/symmetry.hpp"

namespace poe2::mcts {

namespace {

using Failure = std::unexpected<std::string>;
using minimax::net_container::Reader;
using minimax::net_container::Writer;

constexpr std::array<std::string_view, 1> kSupportedDesigns{{kMctsV0Design}};

// mcts-v0's tables in file order: square-class weights (i16, phase-major), own-gain weights
// (i16), opponent-gain weights (i16), value intercepts (i32), value slopes (i16).
constexpr std::array<std::uint32_t, 5> kTableSizes{{
    kPhaseCount * kSquareClassCount,
    kPhaseCount,
    kPhaseCount,
    kValuePlyCount,
    kValuePlyCount,
}};

// The bounds that keep every logit inside 32 bits whatever the 16-bit weights are. A player's
// score is at most 1,325 points: the lines of one direction score at most what full lines would,
// 448 for rows, 448 for columns, and 190 for each diagonal direction, and a piece in no line
// adds 1. A square's gain is at most 255 points (docs/nets.md).
constexpr std::int64_t kMaximumScore = 448 + 448 + 190 + 190 + kCellCount;
constexpr std::int64_t kMaximumMarginHalfPoints =
    (2 * kMaximumScore) + kPlayerTwoHandicapHalfPoints;
constexpr std::int64_t kMaximumGain = 255;
constexpr std::int64_t kWeightMagnitude = 32768;
static_assert(kMaximumValueIntercept + (kWeightMagnitude * kMaximumMarginHalfPoints) <=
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

[[nodiscard]] MctsV0Parameters read_parameters(Reader& reader) noexcept {
  MctsV0Parameters parameters;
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
  return parameters;
}

// Returns why these parameters cannot make a net, or an empty string.
[[nodiscard]] std::string contents_error(const MctsV0Parameters& parameters) {
  if (std::ranges::any_of(parameters.value_intercept, [](std::int32_t value) {
        return value < -kMaximumValueIntercept || value > kMaximumValueIntercept;
      })) {
    return "net value intercepts must lie within +/-2^24";
  }
  return {};
}

[[nodiscard]] MctsV0Parameters checked_contents(const MctsV0Parameters& parameters) {
  if (const std::string error = contents_error(parameters); !error.empty()) {
    throw minimax::NetError{error};
  }
  return parameters;
}

[[nodiscard]] NetOutput evaluate_one(const Position& position,
                                     const MctsV0Parameters& parameters) noexcept {
  assert(position.legal_moves() != 0);
  const int ply = position.ply();
  const std::size_t phase = phase_of_ply(ply);
  const bool player_one = position.side_to_move() == Player::kOne;

  NetOutput output;
  for (Bitboard legal_moves = position.legal_moves(); legal_moves != 0;
       legal_moves &= legal_moves - 1) {
    const int square = std::countr_zero(legal_moves);
    const ScoreByPlayer gains = position.score_gains_unchecked(square);
    const Score own = player_one ? gains.player_one : gains.player_two;
    const Score opponent = player_one ? gains.player_two : gains.player_one;
    output.policy_logits[static_cast<std::size_t>(square)] =
        parameters.square_class[(phase * kSquareClassCount) +
                                kSquareClasses[static_cast<std::size_t>(square)]] +
        (parameters.own_gain[phase] * own) + (parameters.opponent_gain[phase] * opponent);
  }
  const auto value_ply = static_cast<std::size_t>(ply);
  output.value_logit = parameters.value_intercept[value_ply] +
                       (parameters.value_slope[value_ply] * side_to_move_margin(position));
  return output;
}

}  // namespace

const std::array<std::uint8_t, kCellCount>& square_classes() noexcept { return kSquareClasses; }

MctsNet::MctsNet(std::string sha256, minimax::NetMetadata metadata,
                 const MctsV0Parameters& parameters)
    : sha256_(std::move(sha256)),
      metadata_(std::move(metadata)),
      parameters_(checked_contents(parameters)) {}

std::string_view MctsNet::name() const noexcept { return metadata_value("name"); }

std::string_view MctsNet::metadata_value(std::string_view key) const noexcept {
  const auto entry =
      std::ranges::find_if(metadata_, [key](const auto& item) { return item.first == key; });
  return entry == metadata_.end() ? std::string_view{} : std::string_view{entry->second};
}

void MctsNet::evaluate(std::span<const Position> positions, std::span<NetOutput> outputs) const {
  assert(positions.size() == outputs.size());
  for (std::size_t index = 0; index < positions.size(); ++index) {
    outputs[index] = evaluate_one(positions[index], parameters_);
  }
}

Score side_to_move_margin(const Position& position) noexcept {
  const ScoreByPlayer scores = position.scores();
  const Score player_one_margin =
      (2 * (scores.player_one - scores.player_two)) - kPlayerTwoHandicapHalfPoints;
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
  if (!std::ranges::equal(header->table_sizes, kTableSizes)) {
    return Failure{"net table sizes do not match design " + header->design};
  }

  const std::span<const std::uint8_t> body = minimax::net_container::body(bytes);
  Reader reader{body};
  static_cast<void>(reader.take(header->header_bytes));
  const MctsV0Parameters parameters = read_parameters(reader);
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

std::vector<std::uint8_t> serialize_mcts_net(const minimax::NetMetadata& metadata,
                                             const MctsV0Parameters& parameters) {
  Writer writer;
  minimax::net_container::write_header(writer, kMctsV0Design,
                                       static_cast<std::uint32_t>(kLogitFractionalBits),
                                       kTableSizes, metadata);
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
