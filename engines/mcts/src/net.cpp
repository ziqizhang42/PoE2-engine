#include "poe2/mcts/net.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#include "poe2/mcts/built_in_net_bytes.hpp"
#include "poe2/minimax/gain_layer.hpp"
#include "poe2/minimax/net_container.hpp"
#include "poe2/symmetry.hpp"

namespace poe2::mcts {

namespace {

using Failure = std::unexpected<std::string>;
using minimax::net_container::Reader;
using minimax::net_container::Writer;

constexpr std::array<std::string_view, 6> kSupportedDesigns{
    {kMctsV0Design, kMctsV1Design, kMctsV2Design, kMctsV3Design, kMctsV4Design, kMctsV5Design}};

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
// mcts-v2's are mcts-v1's, then policy line weights (i16, phase-major).
constexpr std::array<std::uint32_t, 8> kV2TableSizes{{
    kPhaseCount * kSquareClassCount,
    kPhaseCount,
    kPhaseCount,
    kValuePlyCount,
    kValuePlyCount,
    kLineKnots.size() * kLinePatternOrbitCount,
    kGainKnots.size() * kGainSummaryCount,
    kPolicyLineWeightCount,
}};
// mcts-v3's tables in file order: mcts-v2's 4 policy tables, then the 9 NNUE value tables.
constexpr std::array<std::uint32_t, 13> kV3TableSizes{{
    kPhaseCount * kSquareClassCount,
    kPhaseCount,
    kPhaseCount,
    kPolicyLineWeightCount,
    kV3LineEmbeddingWeightCount,
    kV3W1LineWeightCount,
    kV3W1BoardWeightCount,
    kV3B1PlyWeightCount,
    kV3W2WeightCount,
    kV3Hidden2,
    kV3Hidden2,
    1,
    1,
}};
// mcts-v4's are mcts-v3's, then the policy residual's rows (i8, class-major) and its int16 layer
// table (base, own gain, opponent gain, context, out).
constexpr std::array<std::uint32_t, 15> kV4TableSizes{{
    kPhaseCount * kSquareClassCount,
    kPhaseCount,
    kPhaseCount,
    kPolicyLineWeightCount,
    kV3LineEmbeddingWeightCount,
    kV3W1LineWeightCount,
    kV3W1BoardWeightCount,
    kV3B1PlyWeightCount,
    kV3W2WeightCount,
    kV3Hidden2,
    kV3Hidden2,
    1,
    1,
    kV4RowWeightCount,
    kV4LayerWeightCount,
}};
constexpr auto kV5TableSizes = [] {
  std::array<std::uint32_t, kV4TableSizes.size() + 1> sizes{};
  std::ranges::copy(kV4TableSizes, sizes.begin());
  sizes.back() = kV5MixSize;
  return sizes;
}();
static_assert(kV5TableSizes.size() <= minimax::net_container::kMaximumTables);

// The bounds that keep every logit inside 32 bits whatever the 16-bit weights are. A player's
// score is at most 1,325 points: the lines of one direction score at most what full lines would,
// 448 for rows, 448 for columns, and 190 for each diagonal direction, and a piece in no line
// adds 1; a margin is at most twice that plus the largest handicap. A square's gain is at most 255
// points (docs/nets.md). An interpolated weight is at most a knot's weight in magnitude, and
// mcts-v1's value adds one line weight for each scoring line and 19 gain weights times their
// summaries: eight gains, eight counts of squares, two flags, and a difference of two gains.
// mcts-v2's policy adds one weight for each scoring line through the square, at most four.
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
constexpr std::int64_t kMostLinesThroughASquare = 4;
static_assert(kWeightMagnitude * (1 + (2 * kMaximumGain) + kMostLinesThroughASquare) <=
              std::numeric_limits<std::int32_t>::max());

// Compile-time overflow proof for mcts-v3's int16/int32 NNUE value head across all legal boards,
// handicaps up to +/-kLargestNetHandicapHalfPoints, and any weights passing contents_error().
constexpr std::int64_t kV3MaxAcc =
    std::int64_t{kScoringLineCount} * std::int64_t{kV3MaxLineEmbedding};
static_assert(kV3MaxAcc <= std::numeric_limits<std::int16_t>::max());
constexpr std::int64_t kV3MaxH1LineRaw =
    std::int64_t{kV3EmbeddingDim} * kV3MaxAcc * std::int64_t{kV3MaxW1Line};
static_assert(kV3MaxH1LineRaw + 64 <= std::numeric_limits<std::int32_t>::max());
// Board features L1 bound: 19 gain summaries (kMaximumSummaryTotal) + 6 swings (<= 510 each) +
// 3 alternating gain sums (<= 4 * 255 each) + 3 alternating swing sums (<= 510 each) +
// 3 clamped margin bands (16 + 48 + 128).
constexpr std::int64_t kV3MaxBoardL1 = kMaximumSummaryTotal + (12 * kMaximumGain) +
                                       (12 * kMaximumGain) + (6 * kMaximumGain) + 16 + 48 + 128;
constexpr std::int64_t kV3MaxH1Pre =
    ((kV3MaxH1LineRaw + 64) >> 7) + (kV3MaxBoardL1 * kWeightMagnitude) + kMaximumValueIntercept;
static_assert(kV3MaxH1Pre + 8 <= std::numeric_limits<std::int32_t>::max());
constexpr std::int64_t kV3MaxH2Pre =
    (std::int64_t{kV3Hidden1} * 256 * kWeightMagnitude) + kV3MaxHiddenBias;
static_assert(kV3MaxH2Pre + 512 <= std::numeric_limits<std::int32_t>::max());
constexpr std::int64_t kV3MaxOutPre =
    (std::int64_t{kV3Hidden2} * 256 * kWeightMagnitude) + kV3MaxHiddenBias;
static_assert(kV3MaxOutPre + 128 <= std::numeric_limits<std::int32_t>::max());
static_assert((kMaximumMarginHalfPoints * kWeightMagnitude) + 16 <=
              std::numeric_limits<std::int32_t>::max());

// mcts-v4's policy residual computes each pre-activation in 16-bit lanes, so every partial sum
// must fit them for any weights contents_error() accepts: a base weight, the context (clamped to
// +/-kV4ContextLimit), the rows of the at most four lines through the square, each within
// +/-kV4MaxRow and shifted to the pre-activation's scale, and two gain weights times gains capped
// at kV4GainCap. Each term's bound holds for any subset of the terms, so the order of the
// additions does not matter.
static_assert(std::int64_t{kV4MaxBase} + kV4ContextLimit +
                  ((kMostLinesThroughASquare * kV4MaxRow) << kV4RowShift) +
                  (2 * std::int64_t{kV4MaxGainWeight} * kV4GainCap) <=
              std::numeric_limits<std::int16_t>::max());
// The context's dot product reads the value's first layer (0 to 256) and any 16-bit weights; the
// output's reads activations of at most (255 * 255) >> 8 = 254.
constexpr std::int64_t kV4MaxActivation = (255 * 255) >> 8;
static_assert((std::int64_t{kV3Hidden1} * 256 * kWeightMagnitude) + 128 <=
              std::numeric_limits<std::int32_t>::max());
constexpr std::int64_t kV4MaxResidual =
    ((std::int64_t{kV4PolicyHidden} * kV4MaxActivation * kWeightMagnitude) + 128) >> 8;
// Before removing the square itself there are at most 4 * 7 projected vectors in
// the four line totals. The local projection counts eight times and we subtract four copies.
constexpr std::int64_t kV5MaxProjection = kV4PolicyHidden * kV4MaxActivation * 128;
static_assert(((4 * 7 + 8 + 4) * kV5MaxProjection) + 256 <=
              std::numeric_limits<std::int32_t>::max());
constexpr std::int64_t kV5MaxCorrection =
    ((std::int64_t{kV5Hidden} * kV4MaxActivation * kWeightMagnitude) + 128) >> 8;
static_assert((kWeightMagnitude * (1 + (2 * kMaximumGain) + kMostLinesThroughASquare)) +
                  kV4MaxResidual + kV5MaxCorrection <=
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

[[nodiscard]] MctsNetParameters read_parameters(Reader& reader, bool value_patterns,
                                                bool policy_patterns, bool value_nnue,
                                                bool policy_residual) noexcept {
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
  if (value_nnue) {
    for (std::int16_t& value : parameters.policy_patterns.emplace().line) {
      value = reader.i16();
    }
    ValueNnueParameters& nnue = parameters.value_nnue.emplace();
    for (std::int16_t& value : nnue.line_emb) {
      value = reader.i16();
    }
    for (std::int16_t& value : nnue.w1_line) {
      value = reader.i16();
    }
    for (std::int16_t& value : nnue.w1_board) {
      value = reader.i16();
    }
    for (std::int32_t& value : nnue.b1_ply) {
      value = reader.i32();
    }
    for (std::int16_t& value : nnue.w2) {
      value = reader.i16();
    }
    for (std::int32_t& value : nnue.b2) {
      value = reader.i32();
    }
    for (std::int16_t& value : nnue.w3) {
      value = reader.i16();
    }
    nnue.b3 = reader.i32();
    nnue.margin_slope = reader.i16();
    if (policy_residual) {
      PolicyResidualParameters& residual = parameters.policy_residual.emplace();
      for (std::int8_t& value : residual.rows) {
        value = static_cast<std::int8_t>(reader.u8());
      }
      for (std::int16_t& value : residual.base) {
        value = reader.i16();
      }
      for (std::int16_t& value : residual.own_gain) {
        value = reader.i16();
      }
      for (std::int16_t& value : residual.opponent_gain) {
        value = reader.i16();
      }
      for (std::int16_t& value : residual.context) {
        value = reader.i16();
      }
      for (std::int16_t& value : residual.out) {
        value = reader.i16();
      }
    }
    return parameters;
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
  if (policy_patterns) {
    for (std::int16_t& value : parameters.policy_patterns.emplace().line) {
      value = reader.i16();
    }
  }
  return parameters;
}

// Returns why these parameters cannot make a net, or an empty string.
[[nodiscard]] std::string policy_residual_error(const PolicyResidualParameters& residual) {
  if (residual.rows.size() != kV4RowWeightCount || residual.base.size() != kV4BaseWeightCount ||
      residual.context.size() != kV4ContextWeightCount) {
    return "mcts-v4 policy residual sizes do not match design mcts-v4";
  }
  if (std::ranges::any_of(residual.rows, [](std::int8_t value) { return value < -kV4MaxRow; })) {
    return "mcts-v4 policy rows must lie within +/-127";
  }
  if (std::ranges::any_of(residual.base, [](std::int16_t value) {
        return value < -kV4MaxBase || value > kV4MaxBase;
      })) {
    return "mcts-v4 policy base weights must lie within +/-4096";
  }
  const auto gain_out_of_range = [](std::int16_t value) {
    return value < -kV4MaxGainWeight || value > kV4MaxGainWeight;
  };
  if (std::ranges::any_of(residual.own_gain, gain_out_of_range) ||
      std::ranges::any_of(residual.opponent_gain, gain_out_of_range)) {
    return "mcts-v4 policy gain weights must lie within +/-128";
  }
  return {};
}

[[nodiscard]] std::string contents_error(const MctsNetParameters& parameters) {
  if (parameters.policy_mix.has_value()) {
    if (!parameters.policy_residual.has_value()) {
      return "an mcts-v5 net needs the policy residual";
    }
    if (std::ranges::any_of(parameters.policy_mix->matrix,
                            [](std::int16_t v) { return v < -128 || v > 127; })) {
      return "mcts-v5 policy mix matrix must fit int8";
    }
  }
  if (parameters.policy_residual.has_value()) {
    if (!parameters.value_nnue.has_value()) {
      return "an mcts-v4 net needs mcts-v3's NNUE value weights";
    }
    if (std::string error = policy_residual_error(*parameters.policy_residual); !error.empty()) {
      return error;
    }
  }
  if (parameters.value_nnue.has_value()) {
    if (parameters.value_patterns.has_value()) {
      return "an mcts-v3 net cannot also carry mcts-v1's line and gain weights";
    }
    if (!parameters.policy_patterns.has_value()) {
      return "an mcts-v3 net needs mcts-v2's policy line weights";
    }
    if (parameters.policy_patterns->line.size() != kPolicyLineWeightCount) {
      return "an mcts-v3 net needs " + std::to_string(kPolicyLineWeightCount) +
             " policy line weights";
    }
    if (std::ranges::any_of(parameters.value_intercept, [](std::int32_t v) { return v != 0; }) ||
        std::ranges::any_of(parameters.value_slope, [](std::int16_t v) { return v != 0; })) {
      return "an mcts-v3 net must leave value_intercept and value_slope at zero";
    }
    const ValueNnueParameters& nnue = *parameters.value_nnue;
    if (nnue.line_emb.size() != kV3LineEmbeddingWeightCount ||
        nnue.w1_line.size() != kV3W1LineWeightCount ||
        nnue.w1_board.size() != kV3W1BoardWeightCount ||
        nnue.b1_ply.size() != kV3B1PlyWeightCount || nnue.w2.size() != kV3W2WeightCount) {
      return "mcts-v3 NNUE parameter sizes do not match design mcts-v3";
    }
    if (std::ranges::any_of(nnue.line_emb, [](std::int16_t value) {
          return value < -kV3MaxLineEmbedding || value > kV3MaxLineEmbedding;
        })) {
      return "mcts-v3 line embeddings must lie within +/-900";
    }
    if (std::ranges::any_of(nnue.w1_line, [](std::int16_t value) {
          return value < -kV3MaxW1Line || value > kV3MaxW1Line;
        })) {
      return "mcts-v3 w1_line weights must lie within +/-4096";
    }
    if (std::ranges::any_of(nnue.b1_ply, [](std::int32_t value) {
          return value < -kMaximumValueIntercept || value > kMaximumValueIntercept;
        })) {
      return "mcts-v3 b1_ply biases must lie within +/-2^24";
    }
    if (std::ranges::any_of(nnue.b2,
                            [](std::int32_t value) {
                              return value < -kV3MaxHiddenBias || value > kV3MaxHiddenBias;
                            }) ||
        nnue.b3 < -kV3MaxHiddenBias || nnue.b3 > kV3MaxHiddenBias) {
      return "mcts-v3 hidden biases must lie within +/-2^26";
    }
    if (nnue.margin_slope < 0) {
      return "mcts-v3 margin_slope must be non-negative";
    }
    return {};
  }
  if (parameters.policy_patterns.has_value() && !parameters.value_patterns.has_value()) {
    return "an mcts-v2 net needs mcts-v1's line and gain weights";
  }
  if (parameters.policy_patterns.has_value() &&
      parameters.policy_patterns->line.size() != kPolicyLineWeightCount) {
    return "an mcts-v2 net needs " + std::to_string(kPolicyLineWeightCount) +
           " policy line weights";
  }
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

constexpr std::size_t kLineMaskCount = std::size_t{1} << kBoardSize;

// Maps a 7-bit occupancy mask on a line to its base-3 pattern contribution (digit 1 per set bit).
consteval std::array<std::uint16_t, kLineMaskCount> make_bits_to_ternary() {
  std::array<std::uint16_t, kLineMaskCount> table{};
  for (std::size_t mask = 0; mask < kLineMaskCount; ++mask) {
    std::uint16_t value = 0;
    std::uint16_t place = 1;
    for (int bit = 0; bit < kBoardSize; ++bit) {
      if ((mask & (std::size_t{1} << bit)) != 0) {
        value = static_cast<std::uint16_t>(value + place);
      }
      place = static_cast<std::uint16_t>(place * 3);
    }
    table[mask] = value;
  }
  return table;
}

constexpr auto kBitsToTernary = make_bits_to_ternary();

// For an empty cell at `offset` on a line with player occupancy mask `mask` (bit `offset` = 0):
// `gain` is the score added along this line assuming no adjacent length-1 piece was a singleton,
// and `unit_neighbors` marks any adjacent length-1 piece (at most 2 bits) whose singleton point
// is lost if that piece was not already in another line.
struct LineGainEntry {
  std::uint8_t gain = 0;
  std::uint8_t unit_neighbors = 0;
};

consteval std::array<std::array<LineGainEntry, kLineMaskCount>, kBoardSize> make_line_gain_table() {
  std::array<std::array<LineGainEntry, kLineMaskCount>, kBoardSize> table{};
  for (int offset = 0; offset < kBoardSize; ++offset) {
    for (std::size_t mask = 0; mask < kLineMaskCount; ++mask) {
      if ((mask & (std::size_t{1} << offset)) != 0) {
        continue;
      }
      int left = 0;
      while (offset - 1 - left >= 0 && (mask & (std::size_t{1} << (offset - 1 - left))) != 0) {
        ++left;
      }
      int right = 0;
      while (offset + 1 + right < kBoardSize &&
             (mask & (std::size_t{1} << (offset + 1 + right))) != 0) {
        ++right;
      }
      if (left + right == 0) {
        continue;
      }
      const int new_score = 1 << (left + right);
      const int old_left = left >= 2 ? (1 << (left - 1)) : 0;
      const int old_right = right >= 2 ? (1 << (right - 1)) : 0;
      unsigned units = 0;
      if (left == 1) {
        units |= 1U << (offset - 1);
      }
      if (right == 1) {
        units |= 1U << (offset + 1);
      }
      table[static_cast<std::size_t>(offset)][mask] = LineGainEntry{
          .gain = static_cast<std::uint8_t>(new_score - old_left - old_right),
          .unit_neighbors = static_cast<std::uint8_t>(units),
      };
    }
  }
  return table;
}

constexpr auto kLineGainTable = make_line_gain_table();

constexpr Bitboard kFirstColumn = []() consteval {
  Bitboard column = 0;
  for (int row = 0; row < kBoardSize; ++row) {
    column |= Bitboard{1} << (row * kBoardSize);
  }
  return column;
}();
constexpr Bitboard kNotFirstColumn = kBoardMask & ~kFirstColumn;
constexpr Bitboard kNotLastColumn = kBoardMask & ~(kFirstColumn << (kBoardSize - 1));

// Collision-free magic multipliers that gather strided bits along columns (stride 7), main
// diagonals (stride 8), and up-to-6-cell anti-diagonals (stride 6) into the high bits of a word.
constexpr Bitboard kColMagic = 0x0208208208200000ULL;
constexpr Bitboard kMainDiagMagic = 0x0204081020408000ULL;
constexpr Bitboard kAntiDiagMagic6 = 0x0421084200000000ULL;

consteval std::array<Bitboard, kBoardSize + 1> make_stride_masks(int stride) {
  std::array<Bitboard, kBoardSize + 1> masks{};
  for (int len = 1; len <= kBoardSize; ++len) {
    Bitboard mask = 0;
    for (int i = 0; i < len; ++i) {
      mask |= Bitboard{1} << (i * stride);
    }
    masks[static_cast<std::size_t>(len)] = mask;
  }
  return masks;
}

constexpr auto kMainDiagMasks = make_stride_masks(kBoardSize + 1);
constexpr auto kAntiDiagMasks = make_stride_masks(kBoardSize - 1);

struct BitDirection {
  int shift = 0;
  Bitboard forward_mask = 0;
  Bitboard backward_mask = 0;

  [[nodiscard]] constexpr Bitboard forward(Bitboard squares) const noexcept {
    return (squares << shift) & forward_mask;
  }
  [[nodiscard]] constexpr Bitboard backward(Bitboard squares) const noexcept {
    return (squares >> shift) & backward_mask;
  }
};

constexpr std::array<BitDirection, 4> kBitDirections{{
    {.shift = 1, .forward_mask = kNotFirstColumn, .backward_mask = kNotLastColumn},
    {.shift = kBoardSize, .forward_mask = kBoardMask, .backward_mask = kBoardMask},
    {.shift = kBoardSize + 1, .forward_mask = kNotFirstColumn, .backward_mask = kNotLastColumn},
    {.shift = kBoardSize - 1, .forward_mask = kNotLastColumn, .backward_mask = kNotFirstColumn},
}};

struct PiecesScore {
  Score total = 0;
  Bitboard singletons = 0;
};

[[nodiscard]] inline PiecesScore score_and_singletons(Bitboard pieces) noexcept {
  Score total = 0;
  Bitboard pieces_in_lines = 0;
  for (const BitDirection& direction : kBitDirections) {
    const Bitboard before_next = pieces & direction.backward(pieces);
    const Bitboard ends = pieces & ~before_next;
    Bitboard windows = pieces & direction.forward(pieces);
    pieces_in_lines |= windows | before_next;
    total += 2 * std::popcount(windows & ends);
    windows = pieces & direction.forward(windows);
    for (Score weight = 2; windows != 0; weight *= 2) {
      total += weight * std::popcount(windows & ends);
      windows = pieces & direction.forward(windows);
    }
  }
  const Bitboard singletons = pieces & ~pieces_in_lines;
  return PiecesScore{.total = total + std::popcount(singletons), .singletons = singletons};
}

[[nodiscard]] inline unsigned extract_row(Bitboard bits, int row) noexcept {
  return static_cast<unsigned>((bits >> (row * kBoardSize)) & 0x7FU);
}

[[nodiscard]] inline unsigned extract_col(Bitboard bits, int col) noexcept {
  return static_cast<unsigned>((((bits >> col) & kFirstColumn) * kColMagic) >> 57U);
}

[[nodiscard]] inline unsigned extract_main_diag(Bitboard bits, int start, int length) noexcept {
  return static_cast<unsigned>(
      (((bits >> start) & kMainDiagMasks[static_cast<std::size_t>(length)]) * kMainDiagMagic) >>
      57U);
}

[[nodiscard]] inline unsigned extract_anti_diag6(Bitboard bits, int start, int length) noexcept {
  return static_cast<unsigned>(
      (((bits >> start) & kAntiDiagMasks[static_cast<std::size_t>(length)]) * kAntiDiagMagic6) >>
      58U);
}

[[nodiscard]] inline unsigned extract_anti_diag7(Bitboard bits) noexcept {
  return extract_anti_diag6(bits, 6, 6) | static_cast<unsigned>(((bits >> 42U) & 1U) << 6U);
}

// One player's gains over the legal moves, as the summaries read them.
struct RankedGains {
  std::array<Score, 4> top{};
  Bitboard best_moves = 0;
  std::array<std::int64_t, 4> reaching{};
};

// Computes the 4 threshold bitmasks (gains >= 2, 4, 8, 16) over the 64-byte zero-padded gain
// array (bytes 49..63 and occupied squares are always 0).
[[nodiscard]] inline std::array<Bitboard, 4> threshold_masks(
    const std::array<std::uint8_t, 64>& gains) noexcept {
  std::array<Bitboard, 4> masks{};
  // NOLINTBEGIN(portability-simd-intrinsics): scalar fallback covers other architectures.
#if defined(__AVX2__)
  const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(gains.data()));
  const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(gains.data() + 32));
  const auto ge_mask = [&](std::uint8_t threshold) noexcept -> Bitboard {
    const __m256i t = _mm256_set1_epi8(static_cast<char>(threshold));
    const auto lo = static_cast<std::uint32_t>(
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(v0, t), v0)));
    const auto hi = static_cast<std::uint32_t>(
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(v1, t), v1)));
    return static_cast<Bitboard>(lo) | (static_cast<Bitboard>(hi) << 32U);
  };
  masks[0] = ge_mask(2);
  masks[1] = ge_mask(4);
  masks[2] = ge_mask(8);
  masks[3] = ge_mask(16);
#elif defined(__wasm_simd128__)
  const v128_t v0 = wasm_v128_load(gains.data());
  const v128_t v1 = wasm_v128_load(gains.data() + 16);
  const v128_t v2 = wasm_v128_load(gains.data() + 32);
  const v128_t v3 = wasm_v128_load(gains.data() + 48);
  const auto ge_mask = [&](std::uint8_t threshold) noexcept -> Bitboard {
    const v128_t t = wasm_u8x16_splat(threshold);
    const auto m0 = static_cast<std::uint64_t>(wasm_i8x16_bitmask(wasm_u8x16_ge(v0, t)));
    const auto m1 = static_cast<std::uint64_t>(wasm_i8x16_bitmask(wasm_u8x16_ge(v1, t)));
    const auto m2 = static_cast<std::uint64_t>(wasm_i8x16_bitmask(wasm_u8x16_ge(v2, t)));
    const auto m3 = static_cast<std::uint64_t>(wasm_i8x16_bitmask(wasm_u8x16_ge(v3, t)));
    return m0 | (m1 << 16U) | (m2 << 32U) | (m3 << 48U);
  };
  masks[0] = ge_mask(2);
  masks[1] = ge_mask(4);
  masks[2] = ge_mask(8);
  masks[3] = ge_mask(16);
#elif defined(__SSE2__)
  const __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(gains.data()));
  const __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(gains.data() + 16));
  const __m128i v2 = _mm_load_si128(reinterpret_cast<const __m128i*>(gains.data() + 32));
  const __m128i v3 = _mm_load_si128(reinterpret_cast<const __m128i*>(gains.data() + 48));
  const auto ge_mask = [&](std::uint8_t threshold) noexcept -> Bitboard {
    const __m128i t = _mm_set1_epi8(static_cast<char>(threshold));
    const auto m0 =
        static_cast<std::uint64_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(v0, t), v0)));
    const auto m1 =
        static_cast<std::uint64_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(v1, t), v1)));
    const auto m2 =
        static_cast<std::uint64_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(v2, t), v2)));
    const auto m3 =
        static_cast<std::uint64_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(v3, t), v3)));
    return m0 | (m1 << 16U) | (m2 << 32U) | (m3 << 48U);
  };
  masks[0] = ge_mask(2);
  masks[1] = ge_mask(4);
  masks[2] = ge_mask(8);
  masks[3] = ge_mask(16);
#else
  for (int sq = 0; sq < kCellCount; ++sq) {
    const std::uint8_t g = gains[static_cast<std::size_t>(sq)];
    if (g >= 2) {
      const Bitboard bit = Bitboard{1} << sq;
      masks[0] |= bit;
      if (g >= 4) {
        masks[1] |= bit;
      }
      if (g >= 8) {
        masks[2] |= bit;
      }
      if (g >= 16) {
        masks[3] |= bit;
      }
    }
  }
#endif
  // NOLINTEND(portability-simd-intrinsics)
  return masks;
}

// Ranks one player's gains from the 64-byte zero-padded gain array: only squares in the highest
// threshold mask with at least 4 candidates (or all squares with gain >= 2) need scanning.
[[nodiscard]] inline RankedGains rank_gains_simd(const std::array<std::uint8_t, 64>& gains,
                                                 Bitboard legal_moves, int legal_count) noexcept {
  const std::array<Bitboard, 4> masks = threshold_masks(gains);
  RankedGains ranked;
  for (std::size_t t = 0; t < 4; ++t) {
    ranked.reaching[t] = std::popcount(masks[t]);
  }
  Bitboard candidates = masks[0];
  if (ranked.reaching[3] >= 4) {
    candidates = masks[3];
  } else if (ranked.reaching[2] >= 4) {
    candidates = masks[2];
  } else if (ranked.reaching[1] >= 4) {
    candidates = masks[1];
  }

  if (candidates == 0) {
    ranked.best_moves = legal_moves;
  } else {
    for (Bitboard sqs = candidates; sqs != 0; sqs &= sqs - 1) {
      const int sq = std::countr_zero(sqs);
      const Bitboard move = Bitboard{1} << sq;
      const Score gain = gains[static_cast<std::size_t>(sq)];
      ranked.best_moves = (gain > ranked.top[0] ? Bitboard{0} : ranked.best_moves) |
                          (gain >= ranked.top[0] ? move : Bitboard{0});
      Score sinking = gain;
      for (Score& rank : ranked.top) {
        const Score larger = std::max(rank, sinking);
        sinking = std::min(rank, sinking);
        rank = larger;
      }
    }
  }
  const int filled = static_cast<int>(ranked.reaching[0]);
  const int ranked_count = std::min(legal_count, 4);
  for (int rank = filled; rank < ranked_count; ++rank) {
    ranked.top[static_cast<std::size_t>(rank)] = 1;
  }
  return ranked;
}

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

// Cache the common temperatures. Use the same arithmetic in and beyond the table.
constexpr std::size_t kExpNegTableSize = 4096;

template <bool Soft>
[[nodiscard]] inline double logit_weight(std::int64_t delta) noexcept {
  constexpr double multiplier = Soft ? 1.0 / kSoftPolicyTemperature : 1.0;
  return std::exp((-static_cast<double>(delta) / kLogitScale) * multiplier);
}

template <bool Soft = false>
[[nodiscard]] inline double exp_neg_logit(std::int64_t delta) noexcept {
  if (delta >= 0 && delta < static_cast<std::int64_t>(kExpNegTableSize)) [[likely]] {
    static const std::array<double, kExpNegTableSize> table = [] {
      std::array<double, kExpNegTableSize> values{};
      for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = logit_weight<Soft>(static_cast<std::int64_t>(i));
      }
      return values;
    }();
    return table[static_cast<std::size_t>(delta)];
  }
  return logit_weight<Soft>(delta);
}

// Accumulates directional gains for empty cells in `adj` adjacent to `stones_line` along a line.
inline void accumulate_line_gains(unsigned stones_line, unsigned adj, unsigned singletons_line,
                                  int start, int stride,
                                  std::array<std::uint8_t, 64>& gains) noexcept {
  while (adj != 0) {
    const int offset = std::countr_zero(adj);
    adj &= adj - 1U;
    const LineGainEntry entry = kLineGainTable[static_cast<std::size_t>(offset)][stones_line];
    const int lost_singletons = std::popcount(singletons_line & entry.unit_neighbors);
    const std::size_t cell = static_cast<std::size_t>(start) +
                             (static_cast<std::size_t>(offset) * static_cast<std::size_t>(stride));
    gains[cell] = static_cast<std::uint8_t>(gains[cell] + entry.gain - lost_singletons);
  }
}

struct LineSums {
  std::int32_t lo = 0;
  std::int32_t hi = 0;
};

// The places of mcts-v2's policy weights for one phase: [pattern * kBoardSize + place].
constexpr std::size_t kPolicyLinePhaseSize = kLinePatternCount * kBoardSize;

// The scoring lines in the order scan_all_lines reads them, which this list must follow, each as
// its first square, the step to the next, and its length; a line's places count from its first
// square.
struct ScanLine {
  int start = 0;
  int stride = 0;
  int length = 0;
};

consteval std::array<ScanLine, kScoringLineCount> make_scan_lines() {
  std::array<ScanLine, kScoringLineCount> lines{};
  std::size_t next = 0;
  for (int row = 0; row < kBoardSize; ++row) {
    lines[next++] = {.start = row * kBoardSize, .stride = 1, .length = kBoardSize};
  }
  for (int col = 0; col < kBoardSize; ++col) {
    lines[next++] = {.start = col, .stride = kBoardSize, .length = kBoardSize};
  }
  for (int start = 0; start < kBoardSize - 1; ++start) {
    lines[next++] = {.start = start, .stride = kBoardSize + 1, .length = kBoardSize - start};
  }
  for (int row = 1; row < kBoardSize - 1; ++row) {
    lines[next++] = {
        .start = row * kBoardSize, .stride = kBoardSize + 1, .length = kBoardSize - row};
  }
  lines[next++] = {.start = kBoardSize - 1, .stride = kBoardSize - 1, .length = kBoardSize};
  for (int start = 1; start < kBoardSize - 1; ++start) {
    lines[next++] = {
        .start = kBoardSize - 1 - start, .stride = kBoardSize - 1, .length = kBoardSize - start};
  }
  for (int row = 1; row < kBoardSize - 1; ++row) {
    lines[next++] = {.start = (row * kBoardSize) + (kBoardSize - 1),
                     .stride = kBoardSize - 1,
                     .length = kBoardSize - row};
  }
  return lines;
}

// Each square's lines, by their index in scan order, and its place on each. A corner lies on 3
// lines; its fourth entry reads line kPolicyLineSlots - 1, which the scan sets to a pattern whose
// weights there are 0, so that every square sums 4 weights without a branch.
constexpr std::size_t kPolicyLinesPerSquare = 4;
constexpr std::size_t kPolicyLineSlots = kScoringLineCount + 1;

struct SquarePolicyLines {
  std::array<std::uint8_t, kPolicyLinesPerSquare> line{};
  std::array<std::uint8_t, kPolicyLinesPerSquare> place{};
};

consteval std::array<SquarePolicyLines, kCellCount> make_square_policy_lines() {
  constexpr auto kLines = make_scan_lines();
  std::array<SquarePolicyLines, kCellCount> squares{};
  std::array<std::size_t, kCellCount> counts{};
  for (std::size_t index = 0; index < kLines.size(); ++index) {
    const ScanLine& line = kLines[index];
    for (int place = 0; place < line.length; ++place) {
      const int cell = line.start + (place * line.stride);
      const auto square = static_cast<std::size_t>(cell);
      squares[square].line[counts[square]] = static_cast<std::uint8_t>(index);
      squares[square].place[counts[square]] = static_cast<std::uint8_t>(place);
      ++counts[square];
    }
  }
  for (std::size_t square = 0; square < kCellCount; ++square) {
    if (counts[square] < 3 || counts[square] > kPolicyLinesPerSquare) {
      throw "every square lies on 3 or 4 scoring lines";
    }
    if (counts[square] == 3) {
      squares[square].line[3] = static_cast<std::uint8_t>(kPolicyLineSlots - 1);
      squares[square].place[3] = 0;
    }
  }
  return squares;
}

constexpr auto kSquarePolicyLines = make_square_policy_lines();

// Both places of a line of two of the opponent's stones are occupied, so its weights are 0.
constexpr std::uint16_t kZeroPolicyLineOffset =
    static_cast<std::uint16_t>((kFirstPatterns[2] + 8) * kBoardSize);

// Each scanned line's pattern as the offset of its weights within a phase.
using PolicyLineOffsets = std::array<std::uint16_t, kPolicyLineSlots>;

// The sum of an empty square's mcts-v2 policy weights over the lines through it. Gathering a
// square's weights cost less than adding each line's weights to its empty squares.
[[nodiscard, gnu::always_inline]] inline std::int32_t policy_line_sum(
    const std::int16_t* phase_weights, const PolicyLineOffsets& offsets,
    std::size_t square) noexcept {
  const SquarePolicyLines& lines = kSquarePolicyLines[square];
  std::int32_t sum = 0;
  for (std::size_t k = 0; k < kPolicyLinesPerSquare; ++k) {
    sum += phase_weights[offsets[lines.line[k]] + lines.place[k]];
  }
  return sum;
}

// With PolicyPatterns, also records each line's pattern in `policy_lines`, in the order of
// make_scan_lines. With V3Embedding, sums each line's 16-dim int16 embedding into `*v3_acc`.
// Callers that pass different Copy values get their own copies of the lambdas below: Clang
// inlines them into a caller only while they have one, and mcts-v3's leaf ran 1% slower when
// mcts-v4's shared its copy.
template <bool ValuePatterns, bool NeedGains, bool PolicyPatterns = false, bool V3Embedding = false,
          int Copy = 0, typename LineWeights, typename V3EmbTable = std::nullptr_t>
[[nodiscard, gnu::always_inline]] inline LineSums scan_all_lines(
    Bitboard own, Bitboard opp, Bitboard own_singletons, Bitboard opp_singletons,
    const LineWeights* line_weights, std::array<std::uint8_t, 64>& own_gains,
    std::array<std::uint8_t, 64>& opp_gains, PolicyLineOffsets* policy_lines = nullptr,
    const V3EmbTable* v3_emb = nullptr,
    std::array<std::int16_t, kV3EmbeddingDim>* v3_acc = nullptr) noexcept {
  LineSums sums;
  const Bitboard occupied = own | opp;
  [[maybe_unused]] std::size_t line_index = 0;
  if constexpr (PolicyPatterns) {
    (*policy_lines)[kPolicyLineSlots - 1] = kZeroPolicyLineOffset;
  }
  // NOLINTBEGIN(portability-simd-intrinsics): scalar fallback covers other architectures.
#if defined(__AVX2__)
  [[maybe_unused]] __m256i acc_v = _mm256_setzero_si256();
#elif defined(__wasm_simd128__)
  [[maybe_unused]] v128_t acc_lo = wasm_i16x8_splat(0);
  [[maybe_unused]] v128_t acc_hi = wasm_i16x8_splat(0);
#elif defined(__SSE2__)
  [[maybe_unused]] __m128i acc_lo = _mm_setzero_si128();
  [[maybe_unused]] __m128i acc_hi = _mm_setzero_si128();
#else
  [[maybe_unused]] std::array<std::int16_t, kV3EmbeddingDim> acc_scalar{};
#endif
  const auto add_v3_emb = [&](std::size_t pattern) noexcept {
    if constexpr (V3Embedding) {
      const std::int16_t* row = (*v3_emb)[pattern].data();
#if defined(__AVX2__)
      acc_v = _mm256_add_epi16(acc_v, _mm256_load_si256(reinterpret_cast<const __m256i*>(row)));
#elif defined(__wasm_simd128__)
      acc_lo = wasm_i16x8_add(acc_lo, wasm_v128_load(row));
      acc_hi = wasm_i16x8_add(acc_hi, wasm_v128_load(row + 8));
#elif defined(__SSE2__)
      acc_lo = _mm_add_epi16(acc_lo, _mm_load_si128(reinterpret_cast<const __m128i*>(row)));
      acc_hi = _mm_add_epi16(acc_hi, _mm_load_si128(reinterpret_cast<const __m128i*>(row + 8)));
#else
      for (std::size_t d = 0; d < kV3EmbeddingDim; ++d) {
        acc_scalar[d] = static_cast<std::int16_t>(acc_scalar[d] + row[d]);
      }
#endif
    }
  };
  // NOLINTEND(portability-simd-intrinsics)

  const auto process = [&]<typename Extract>(int start, int stride, int length,
                                             Bitboard occ_line_nonzero,
                                             Extract&& extract) noexcept {
    if (occ_line_nonzero == 0) {
      const std::size_t empty_pattern = kFirstPatterns[static_cast<std::size_t>(length)];
      if constexpr (ValuePatterns) {
        const auto pair = (*line_weights)[empty_pattern];
        sums.lo += pair.lower;
        sums.hi += pair.upper;
      }
      if constexpr (V3Embedding) {
        add_v3_emb(empty_pattern);
      }
      if constexpr (PolicyPatterns) {
        (*policy_lines)[line_index++] = static_cast<std::uint16_t>(empty_pattern * kBoardSize);
      }
      return;
    }
    const unsigned m_own = extract(own);
    const unsigned m_opp = extract(opp);
    if constexpr (ValuePatterns || PolicyPatterns || V3Embedding) {
      const std::size_t pattern = kFirstPatterns[static_cast<std::size_t>(length)] +
                                  kBitsToTernary[m_own] + (2U * kBitsToTernary[m_opp]);
      if constexpr (ValuePatterns) {
        const auto pair = (*line_weights)[pattern];
        sums.lo += pair.lower;
        sums.hi += pair.upper;
      }
      if constexpr (V3Embedding) {
        add_v3_emb(pattern);
      }
      if constexpr (PolicyPatterns) {
        (*policy_lines)[line_index++] = static_cast<std::uint16_t>(pattern * kBoardSize);
      }
    }
    if constexpr (NeedGains) {
      const unsigned empty_line = ((1U << length) - 1U) & ~(m_own | m_opp);
      if (empty_line != 0) {
        if (const unsigned adj = ((m_own << 1U) | (m_own >> 1U)) & empty_line; adj != 0) {
          accumulate_line_gains(m_own, adj, extract(own_singletons), start, stride, own_gains);
        }
        if (const unsigned adj = ((m_opp << 1U) | (m_opp >> 1U)) & empty_line; adj != 0) {
          accumulate_line_gains(m_opp, adj, extract(opp_singletons), start, stride, opp_gains);
        }
      }
    }
  };

  for (int row = 0; row < kBoardSize; ++row) {
    const Bitboard occ = (occupied >> (row * kBoardSize)) & 0x7FU;
    process(row * kBoardSize, 1, kBoardSize, occ,
            [row](Bitboard b) noexcept { return extract_row(b, row); });
  }
  for (int col = 0; col < kBoardSize; ++col) {
    const Bitboard occ = (occupied >> col) & kFirstColumn;
    process(col, kBoardSize, kBoardSize, occ,
            [col](Bitboard b) noexcept { return extract_col(b, col); });
  }
  for (int start = 0; start < kBoardSize - 1; ++start) {
    const int length = kBoardSize - start;
    const Bitboard occ = (occupied >> start) & kMainDiagMasks[static_cast<std::size_t>(length)];
    process(start, kBoardSize + 1, length, occ,
            [start, length](Bitboard b) noexcept { return extract_main_diag(b, start, length); });
  }
  for (int row = 1; row < kBoardSize - 1; ++row) {
    const int start = row * kBoardSize;
    const int length = kBoardSize - row;
    const Bitboard occ = (occupied >> start) & kMainDiagMasks[static_cast<std::size_t>(length)];
    process(start, kBoardSize + 1, length, occ,
            [start, length](Bitboard b) noexcept { return extract_main_diag(b, start, length); });
  }
  {
    const Bitboard occ =
        ((occupied >> (kBoardSize - 1)) & kAntiDiagMasks[6]) | ((occupied >> 42U) & 1U);
    process(kBoardSize - 1, kBoardSize - 1, kBoardSize, occ,
            [](Bitboard b) noexcept { return extract_anti_diag7(b); });
  }
  for (int start = 1; start < kBoardSize - 1; ++start) {
    const int cell = kBoardSize - 1 - start;
    const int length = kBoardSize - start;
    const Bitboard occ = (occupied >> cell) & kAntiDiagMasks[static_cast<std::size_t>(length)];
    process(cell, kBoardSize - 1, length, occ,
            [cell, length](Bitboard b) noexcept { return extract_anti_diag6(b, cell, length); });
  }
  for (int row = 1; row < kBoardSize - 1; ++row) {
    const int cell = (row * kBoardSize) + (kBoardSize - 1);
    const int length = kBoardSize - row;
    const Bitboard occ = (occupied >> cell) & kAntiDiagMasks[static_cast<std::size_t>(length)];
    process(cell, kBoardSize - 1, length, occ,
            [cell, length](Bitboard b) noexcept { return extract_anti_diag6(b, cell, length); });
  }
  if constexpr (V3Embedding) {
    // NOLINTBEGIN(portability-simd-intrinsics)
#if defined(__AVX2__)
    _mm256_store_si256(reinterpret_cast<__m256i*>(v3_acc->data()), acc_v);
#elif defined(__wasm_simd128__)
    wasm_v128_store(v3_acc->data(), acc_lo);
    wasm_v128_store(v3_acc->data() + 8, acc_hi);
#elif defined(__SSE2__)
    _mm_store_si128(reinterpret_cast<__m128i*>(v3_acc->data()), acc_lo);
    _mm_store_si128(reinterpret_cast<__m128i*>(v3_acc->data() + 8), acc_hi);
#else
    *v3_acc = acc_scalar;
#endif
    // NOLINTEND(portability-simd-intrinsics)
  }
  return sums;
}

template <bool ValuePatterns>
[[nodiscard, gnu::always_inline]] inline std::int32_t compute_value_logit(
    int ply, Score margin, const MctsNetParameters& parameters, const Bracket& line_bracket,
    std::int32_t line_sum_lo, std::int32_t line_sum_hi, const RankedGains& own_ranked,
    const RankedGains& opponent_ranked, Bitboard legal_moves, Score own_gain_at_best_reply,
    const std::array<std::int32_t, kGainSummaryCount>* gain_weights) noexcept {
  const auto value_ply = static_cast<std::size_t>(ply);
  std::int64_t value = parameters.value_intercept[value_ply] +
                       (std::int64_t{parameters.value_slope[value_ply]} * margin);
  if constexpr (ValuePatterns) {
    const std::int64_t line_sum =
        (line_bracket.to_upper * line_sum_lo) + (line_bracket.from_lower * line_sum_hi);
    const auto& gw = *gain_weights;
    std::int64_t gain_sum = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      gain_sum += std::int64_t{own_ranked.top[i]} * gw[i];
      gain_sum += std::int64_t{opponent_ranked.top[i]} * gw[4 + i];
      gain_sum += own_ranked.reaching[i] * gw[8 + i];
      gain_sum += opponent_ranked.reaching[i] * gw[12 + i];
    }
    if ((own_ranked.best_moves & opponent_ranked.best_moves) != 0) {
      gain_sum += gw[16];
    }
    if (std::has_single_bit(opponent_ranked.best_moves)) {
      gain_sum += gw[17];
    }
    gain_sum +=
        denied_reply(own_ranked, opponent_ranked, legal_moves, own_gain_at_best_reply) * gw[18];
    const Bracket gains_bracket = bracket(kGainKnots, ply);
    value +=
        rounded_divide(line_sum, line_bracket.span) + rounded_divide(gain_sum, gains_bracket.span);
  }
  return static_cast<std::int32_t>(value);
}

inline void normalize_priors(const std::array<double, kCellCount>& weights, std::size_t move_count,
                             double total, std::array<float, kCellCount>& priors) noexcept {
  std::size_t i = 0;
  // NOLINTBEGIN(portability-simd-intrinsics): scalar tail covers other architectures.
#if defined(__AVX2__)
  const __m256d v_total = _mm256_set1_pd(total);
  for (; i + 4 <= move_count; i += 4) {
    const __m256d w = _mm256_loadu_pd(&weights[i]);
    const __m128 p = _mm256_cvtpd_ps(_mm256_div_pd(w, v_total));
    _mm_storeu_ps(&priors[i], p);
  }
#elif defined(__wasm_simd128__)
  const v128_t v_total = wasm_f64x2_splat(total);
  for (; i + 2 <= move_count; i += 2) {
    const v128_t w = wasm_v128_load(&weights[i]);
    const v128_t p = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_div(w, v_total));
    wasm_v128_store64_lane(&priors[i], p, 0);
  }
#elif defined(__SSE2__)
  const __m128d v_total = _mm_set1_pd(total);
  for (; i + 2 <= move_count; i += 2) {
    const __m128d w = _mm_loadu_pd(&weights[i]);
    const __m128 p = _mm_cvtpd_ps(_mm_div_pd(w, v_total));
    _mm_storel_pi(reinterpret_cast<__m64*>(&priors[i]), p);
  }
#endif
  // NOLINTEND(portability-simd-intrinsics)
  for (; i < move_count; ++i) {
    priors[i] = static_cast<float>(weights[i] / total);
  }
}

using V3BoardVector = std::array<std::int16_t, 48>;

inline void fill_v3_board_features(const RankedGains& own_ranked,
                                   const RankedGains& opponent_ranked, Bitboard legal_moves,
                                   Score own_at_best, const minimax::RankingFeatures& ranking,
                                   Score margin, V3BoardVector& bx) noexcept {
  for (std::size_t i = 0; i < 4; ++i) {
    bx[i] = static_cast<std::int16_t>(own_ranked.top[i]);
    bx[4 + i] = static_cast<std::int16_t>(opponent_ranked.top[i]);
    bx[8 + i] = static_cast<std::int16_t>(own_ranked.reaching[i]);
    bx[12 + i] = static_cast<std::int16_t>(opponent_ranked.reaching[i]);
  }
  bx[16] = (own_ranked.best_moves & opponent_ranked.best_moves) != 0 ? 1 : 0;
  bx[17] = std::has_single_bit(opponent_ranked.best_moves) ? 1 : 0;
  bx[18] = static_cast<std::int16_t>(
      denied_reply(own_ranked, opponent_ranked, legal_moves, own_at_best));
  for (std::size_t i = 0; i < kV3RankingFeatureCount; ++i) {
    bx[19 + i] = ranking[i];
  }
  bx[31] = static_cast<std::int16_t>(std::clamp<std::int32_t>(margin, -16, 16));
  bx[32] = static_cast<std::int16_t>(std::clamp<std::int32_t>(margin, -48, 48));
  bx[33] = static_cast<std::int16_t>(std::clamp<std::int32_t>(margin, -128, 128));
  for (std::size_t i = kV3BoardFeatureCount; i < bx.size(); ++i) {
    bx[i] = 0;
  }
}

template <typename V3TablesType>
[[nodiscard]] inline std::int32_t v3_mlp_forward_portable(
    const V3TablesType& v3, const std::array<std::int16_t, kV3EmbeddingDim>& acc,
    const V3BoardVector& bx, int ply, Score margin, std::int16_t* a1_out = nullptr) noexcept {
  alignas(32) std::array<std::int16_t, kV3Hidden1> a1{};
  const auto& b1 = v3.b1_ply[static_cast<std::size_t>(ply)];
  for (std::size_t u = 0; u < kV3Hidden1; ++u) {
    std::int32_t hl = 0;
    for (std::size_t d = 0; d < kV3EmbeddingDim; ++d) {
      hl += std::int32_t{acc[d]} * std::int32_t{v3.w1_line[u][d]};
    }
    std::int32_t hb = 0;
    for (std::size_t f = 0; f < kV3BoardFeatureCount; ++f) {
      hb += std::int32_t{bx[f]} * std::int32_t{v3.w1_board[u][f]};
    }
    const std::int32_t pre = ((hl + 64) >> 7) + hb + b1[u];
    const std::int32_t c = std::clamp((pre + 8) >> 4, 0, 256);
    a1[u] = static_cast<std::int16_t>(((c * c) + 128) >> 8);
  }
  if (a1_out != nullptr) {
    std::ranges::copy(a1, a1_out);
  }
  alignas(32) std::array<std::int16_t, kV3Hidden2> a2{};
  for (std::size_t u = 0; u < kV3Hidden2; ++u) {
    std::int32_t pre = v3.b2[u];
    for (std::size_t k = 0; k < kV3Hidden1; ++k) {
      pre += std::int32_t{a1[k]} * std::int32_t{v3.w2[u][k]};
    }
    const std::int32_t c = std::clamp((pre + 512) >> 10, 0, 256);
    a2[u] = static_cast<std::int16_t>(((c * c) + 128) >> 8);
  }
  std::int32_t out = v3.b3;
  for (std::size_t k = 0; k < kV3Hidden2; ++k) {
    out += std::int32_t{a2[k]} * std::int32_t{v3.w3[k]};
  }
  const std::int32_t logit_mlp = (out + 128) >> 8;
  const std::int32_t skip = ((std::int32_t{margin} * std::int32_t{v3.margin_slope}) + 16) >> 5;
  return logit_mlp + skip;
}

// NOLINTBEGIN(portability-simd-intrinsics): v3_mlp_forward_portable is the scalar twin.
#if defined(__AVX2__)
[[nodiscard]] inline __m128i hsum4_epi32(__m256i r0, __m256i r1, __m256i r2, __m256i r3) noexcept {
  const __m256i s01 = _mm256_hadd_epi32(r0, r1);
  const __m256i s23 = _mm256_hadd_epi32(r2, r3);
  const __m256i s0123 = _mm256_hadd_epi32(s01, s23);
  return _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
}

template <int ShiftBits, int RoundConst>
[[nodiscard]] inline __m128i screlu4_epi32(__m128i pre) noexcept {
  const __m128i zero = _mm_setzero_si128();
  const __m128i max_act = _mm_set1_epi32(256);
  const __m128i shifted = _mm_srai_epi32(_mm_add_epi32(pre, _mm_set1_epi32(RoundConst)), ShiftBits);
  const __m128i clamped = _mm_min_epi32(_mm_max_epi32(shifted, zero), max_act);
  return _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(clamped, clamped), _mm_set1_epi32(128)), 8);
}

template <typename V3TablesType>
[[nodiscard]] inline std::int32_t v3_mlp_forward_simd(
    const V3TablesType& v3, const std::array<std::int16_t, kV3EmbeddingDim>& acc,
    const V3BoardVector& bx, int ply, Score margin, std::int16_t* a1_out = nullptr) noexcept {
  const __m256i acc_v = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc.data()));
  const __m256i bx0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bx.data()));
  const __m256i bx1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bx.data() + 16));
  const __m256i bx2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bx.data() + 32));
  const auto& b1 = v3.b1_ply[static_cast<std::size_t>(ply)];
  const __m128i c64 = _mm_set1_epi32(64);

  const auto layer1_four = [&](std::size_t base) noexcept -> __m128i {
    const __m256i l0 = _mm256_madd_epi16(
        acc_v, _mm256_load_si256(reinterpret_cast<const __m256i*>(v3.w1_line[base].data())));
    const __m256i l1 = _mm256_madd_epi16(
        acc_v, _mm256_load_si256(reinterpret_cast<const __m256i*>(v3.w1_line[base + 1].data())));
    const __m256i l2 = _mm256_madd_epi16(
        acc_v, _mm256_load_si256(reinterpret_cast<const __m256i*>(v3.w1_line[base + 2].data())));
    const __m256i l3 = _mm256_madd_epi16(
        acc_v, _mm256_load_si256(reinterpret_cast<const __m256i*>(v3.w1_line[base + 3].data())));
    const __m128i hl = _mm_srai_epi32(_mm_add_epi32(hsum4_epi32(l0, l1, l2, l3), c64), 7);

    const auto dot_board = [&](std::size_t u) noexcept -> __m256i {
      const std::int16_t* row = v3.w1_board[u].data();
      const __m256i p0 =
          _mm256_madd_epi16(bx0, _mm256_load_si256(reinterpret_cast<const __m256i*>(row)));
      const __m256i p1 =
          _mm256_madd_epi16(bx1, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16)));
      const __m256i p2 =
          _mm256_madd_epi16(bx2, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
      return _mm256_add_epi32(_mm256_add_epi32(p0, p1), p2);
    };
    const __m128i hb =
        hsum4_epi32(dot_board(base), dot_board(base + 1), dot_board(base + 2), dot_board(base + 3));
    const __m128i bias = _mm_load_si128(reinterpret_cast<const __m128i*>(b1.data() + base));
    return screlu4_epi32<4, 8>(_mm_add_epi32(_mm_add_epi32(hl, hb), bias));
  };

  alignas(32) std::array<std::int16_t, kV3Hidden1> a1{};
  for (std::size_t u = 0; u < kV3Hidden1; u += 8) {
    const __m128i lo = layer1_four(u);
    const __m128i hi = layer1_four(u + 4);
    _mm_store_si128(reinterpret_cast<__m128i*>(a1.data() + u), _mm_packs_epi32(lo, hi));
  }
  if (a1_out != nullptr) {
    std::ranges::copy(a1, a1_out);
  }

  const __m256i a1_0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.data()));
  const __m256i a1_1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.data() + 16));
  const __m256i a1_2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.data() + 32));
  const __m256i a1_3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1.data() + 48));

  const auto layer2_four = [&](std::size_t base) noexcept -> __m128i {
    const auto dot_h1 = [&](std::size_t u) noexcept -> __m256i {
      const std::int16_t* row = v3.w2[u].data();
      const __m256i p0 =
          _mm256_madd_epi16(a1_0, _mm256_load_si256(reinterpret_cast<const __m256i*>(row)));
      const __m256i p1 =
          _mm256_madd_epi16(a1_1, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16)));
      const __m256i p2 =
          _mm256_madd_epi16(a1_2, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
      const __m256i p3 =
          _mm256_madd_epi16(a1_3, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 48)));
      return _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));
    };
    const __m128i sum =
        hsum4_epi32(dot_h1(base), dot_h1(base + 1), dot_h1(base + 2), dot_h1(base + 3));
    const __m128i bias = _mm_load_si128(reinterpret_cast<const __m128i*>(v3.b2.data() + base));
    return screlu4_epi32<10, 512>(_mm_add_epi32(sum, bias));
  };

  alignas(32) std::array<std::int16_t, kV3Hidden2> a2{};
  for (std::size_t u = 0; u < kV3Hidden2; u += 8) {
    const __m128i lo = layer2_four(u);
    const __m128i hi = layer2_four(u + 4);
    _mm_store_si128(reinterpret_cast<__m128i*>(a2.data() + u), _mm_packs_epi32(lo, hi));
  }

  const __m256i o0 =
      _mm256_madd_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(a2.data())),
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(v3.w3.data())));
  const __m256i o1 =
      _mm256_madd_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(a2.data() + 16)),
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(v3.w3.data() + 16)));
  const __m256i os = _mm256_add_epi32(o0, o1);
  __m128i o128 = _mm_add_epi32(_mm256_castsi256_si128(os), _mm256_extracti128_si256(os, 1));
  o128 = _mm_hadd_epi32(o128, o128);
  o128 = _mm_hadd_epi32(o128, o128);
  const std::int32_t out = v3.b3 + _mm_cvtsi128_si32(o128);
  const std::int32_t logit_mlp = (out + 128) >> 8;
  const std::int32_t skip = ((std::int32_t{margin} * std::int32_t{v3.margin_slope}) + 16) >> 5;
  return logit_mlp + skip;
}
#elif defined(__wasm_simd128__)
[[nodiscard]] inline v128_t hsum4_i32x4(v128_t r0, v128_t r1, v128_t r2, v128_t r3) noexcept {
  const v128_t s01 = wasm_i32x4_add(wasm_i32x4_shuffle(r0, r1, 0, 1, 4, 5),
                                    wasm_i32x4_shuffle(r0, r1, 2, 3, 6, 7));
  const v128_t s23 = wasm_i32x4_add(wasm_i32x4_shuffle(r2, r3, 0, 1, 4, 5),
                                    wasm_i32x4_shuffle(r2, r3, 2, 3, 6, 7));
  return wasm_i32x4_add(wasm_i32x4_shuffle(s01, s23, 0, 2, 4, 6),
                        wasm_i32x4_shuffle(s01, s23, 1, 3, 5, 7));
}

template <int ShiftBits, int RoundConst>
[[nodiscard]] inline v128_t screlu4_i32x4(v128_t pre) noexcept {
  const v128_t zero = wasm_i32x4_splat(0);
  const v128_t max_act = wasm_i32x4_splat(256);
  const v128_t shifted =
      wasm_i32x4_shr(wasm_i32x4_add(pre, wasm_i32x4_splat(RoundConst)), ShiftBits);
  const v128_t clamped = wasm_i32x4_min(wasm_i32x4_max(shifted, zero), max_act);
  return wasm_i32x4_shr(wasm_i32x4_add(wasm_i32x4_mul(clamped, clamped), wasm_i32x4_splat(128)), 8);
}

template <typename V3TablesType>
[[nodiscard]] inline std::int32_t v3_mlp_forward_simd(
    const V3TablesType& v3, const std::array<std::int16_t, kV3EmbeddingDim>& acc,
    const V3BoardVector& bx, int ply, Score margin, std::int16_t* a1_out = nullptr) noexcept {
  const v128_t acc0 = wasm_v128_load(acc.data());
  const v128_t acc1 = wasm_v128_load(acc.data() + 8);
  const v128_t bx0 = wasm_v128_load(bx.data());
  const v128_t bx1 = wasm_v128_load(bx.data() + 8);
  const v128_t bx2 = wasm_v128_load(bx.data() + 16);
  const v128_t bx3 = wasm_v128_load(bx.data() + 24);
  const v128_t bx4 = wasm_v128_load(bx.data() + 32);
  const auto& b1 = v3.b1_ply[static_cast<std::size_t>(ply)];
  const v128_t c64 = wasm_i32x4_splat(64);

  const auto layer1_four = [&](std::size_t base) noexcept -> v128_t {
    const auto dot_line = [&](std::size_t u) noexcept -> v128_t {
      const std::int16_t* row = v3.w1_line[u].data();
      return wasm_i32x4_add(wasm_i32x4_dot_i16x8(acc0, wasm_v128_load(row)),
                            wasm_i32x4_dot_i16x8(acc1, wasm_v128_load(row + 8)));
    };
    const v128_t hl = wasm_i32x4_shr(
        wasm_i32x4_add(
            hsum4_i32x4(dot_line(base), dot_line(base + 1), dot_line(base + 2), dot_line(base + 3)),
            c64),
        7);

    const auto dot_board = [&](std::size_t u) noexcept -> v128_t {
      const std::int16_t* row = v3.w1_board[u].data();
      v128_t s = wasm_i32x4_add(wasm_i32x4_dot_i16x8(bx0, wasm_v128_load(row)),
                                wasm_i32x4_dot_i16x8(bx1, wasm_v128_load(row + 8)));
      s = wasm_i32x4_add(s, wasm_i32x4_add(wasm_i32x4_dot_i16x8(bx2, wasm_v128_load(row + 16)),
                                           wasm_i32x4_dot_i16x8(bx3, wasm_v128_load(row + 24))));
      return wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(bx4, wasm_v128_load(row + 32)));
    };
    const v128_t hb =
        hsum4_i32x4(dot_board(base), dot_board(base + 1), dot_board(base + 2), dot_board(base + 3));
    const v128_t bias = wasm_v128_load(b1.data() + base);
    return screlu4_i32x4<4, 8>(wasm_i32x4_add(wasm_i32x4_add(hl, hb), bias));
  };

  alignas(32) std::array<std::int16_t, kV3Hidden1> a1{};
  for (std::size_t u = 0; u < kV3Hidden1; u += 8) {
    wasm_v128_store(a1.data() + u, wasm_i16x8_narrow_i32x4(layer1_four(u), layer1_four(u + 4)));
  }
  if (a1_out != nullptr) {
    std::ranges::copy(a1, a1_out);
  }

  std::array<v128_t, 8> a1v{};
  for (std::size_t i = 0; i < 8; ++i) {
    a1v[i] = wasm_v128_load(a1.data() + (8 * i));
  }

  const auto layer2_four = [&](std::size_t base) noexcept -> v128_t {
    const auto dot_h1 = [&](std::size_t u) noexcept -> v128_t {
      const std::int16_t* row = v3.w2[u].data();
      v128_t s0 = wasm_i32x4_add(wasm_i32x4_dot_i16x8(a1v[0], wasm_v128_load(row)),
                                 wasm_i32x4_dot_i16x8(a1v[1], wasm_v128_load(row + 8)));
      v128_t s1 = wasm_i32x4_add(wasm_i32x4_dot_i16x8(a1v[2], wasm_v128_load(row + 16)),
                                 wasm_i32x4_dot_i16x8(a1v[3], wasm_v128_load(row + 24)));
      v128_t s2 = wasm_i32x4_add(wasm_i32x4_dot_i16x8(a1v[4], wasm_v128_load(row + 32)),
                                 wasm_i32x4_dot_i16x8(a1v[5], wasm_v128_load(row + 40)));
      v128_t s3 = wasm_i32x4_add(wasm_i32x4_dot_i16x8(a1v[6], wasm_v128_load(row + 48)),
                                 wasm_i32x4_dot_i16x8(a1v[7], wasm_v128_load(row + 56)));
      return wasm_i32x4_add(wasm_i32x4_add(s0, s1), wasm_i32x4_add(s2, s3));
    };
    const v128_t sum =
        hsum4_i32x4(dot_h1(base), dot_h1(base + 1), dot_h1(base + 2), dot_h1(base + 3));
    const v128_t bias = wasm_v128_load(v3.b2.data() + base);
    return screlu4_i32x4<10, 512>(wasm_i32x4_add(sum, bias));
  };

  alignas(32) std::array<std::int16_t, kV3Hidden2> a2{};
  for (std::size_t u = 0; u < kV3Hidden2; u += 8) {
    wasm_v128_store(a2.data() + u, wasm_i16x8_narrow_i32x4(layer2_four(u), layer2_four(u + 4)));
  }

  v128_t os = wasm_i32x4_add(
      wasm_i32x4_dot_i16x8(wasm_v128_load(a2.data()), wasm_v128_load(v3.w3.data())),
      wasm_i32x4_dot_i16x8(wasm_v128_load(a2.data() + 8), wasm_v128_load(v3.w3.data() + 8)));
  os = wasm_i32x4_add(
      os,
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_v128_load(a2.data() + 16), wasm_v128_load(v3.w3.data() + 16)),
          wasm_i32x4_dot_i16x8(wasm_v128_load(a2.data() + 24), wasm_v128_load(v3.w3.data() + 24))));
  const std::int32_t out = v3.b3 + wasm_i32x4_extract_lane(os, 0) + wasm_i32x4_extract_lane(os, 1) +
                           wasm_i32x4_extract_lane(os, 2) + wasm_i32x4_extract_lane(os, 3);
  const std::int32_t logit_mlp = (out + 128) >> 8;
  const std::int32_t skip = ((std::int32_t{margin} * std::int32_t{v3.margin_slope}) + 16) >> 5;
  return logit_mlp + skip;
}
#elif defined(__SSE4_1__)
[[nodiscard]] inline __m128i hsum4_sse(__m128i r0, __m128i r1, __m128i r2, __m128i r3) noexcept {
  const __m128i s01 = _mm_hadd_epi32(r0, r1);
  const __m128i s23 = _mm_hadd_epi32(r2, r3);
  return _mm_hadd_epi32(s01, s23);
}

template <int ShiftBits, int RoundConst>
[[nodiscard]] inline __m128i screlu4_sse(__m128i pre) noexcept {
  const __m128i zero = _mm_setzero_si128();
  const __m128i max_act = _mm_set1_epi32(256);
  const __m128i shifted = _mm_srai_epi32(_mm_add_epi32(pre, _mm_set1_epi32(RoundConst)), ShiftBits);
  const __m128i clamped = _mm_min_epi32(_mm_max_epi32(shifted, zero), max_act);
  return _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(clamped, clamped), _mm_set1_epi32(128)), 8);
}

template <typename V3TablesType>
[[nodiscard]] inline std::int32_t v3_mlp_forward_simd(
    const V3TablesType& v3, const std::array<std::int16_t, kV3EmbeddingDim>& acc,
    const V3BoardVector& bx, int ply, Score margin, std::int16_t* a1_out = nullptr) noexcept {
  const __m128i acc0 = _mm_load_si128(reinterpret_cast<const __m128i*>(acc.data()));
  const __m128i acc1 = _mm_load_si128(reinterpret_cast<const __m128i*>(acc.data() + 8));
  const __m128i bx0 = _mm_load_si128(reinterpret_cast<const __m128i*>(bx.data()));
  const __m128i bx1 = _mm_load_si128(reinterpret_cast<const __m128i*>(bx.data() + 8));
  const __m128i bx2 = _mm_load_si128(reinterpret_cast<const __m128i*>(bx.data() + 16));
  const __m128i bx3 = _mm_load_si128(reinterpret_cast<const __m128i*>(bx.data() + 24));
  const __m128i bx4 = _mm_load_si128(reinterpret_cast<const __m128i*>(bx.data() + 32));
  const auto& b1 = v3.b1_ply[static_cast<std::size_t>(ply)];
  const __m128i c64 = _mm_set1_epi32(64);

  const auto layer1_four = [&](std::size_t base) noexcept -> __m128i {
    const auto dot_line = [&](std::size_t u) noexcept -> __m128i {
      const std::int16_t* row = v3.w1_line[u].data();
      return _mm_add_epi32(
          _mm_madd_epi16(acc0, _mm_load_si128(reinterpret_cast<const __m128i*>(row))),
          _mm_madd_epi16(acc1, _mm_load_si128(reinterpret_cast<const __m128i*>(row + 8))));
    };
    const __m128i hl = _mm_srai_epi32(
        _mm_add_epi32(
            hsum4_sse(dot_line(base), dot_line(base + 1), dot_line(base + 2), dot_line(base + 3)),
            c64),
        7);

    const auto dot_board = [&](std::size_t u) noexcept -> __m128i {
      const std::int16_t* row = v3.w1_board[u].data();
      __m128i s = _mm_add_epi32(
          _mm_madd_epi16(bx0, _mm_load_si128(reinterpret_cast<const __m128i*>(row))),
          _mm_madd_epi16(bx1, _mm_load_si128(reinterpret_cast<const __m128i*>(row + 8))));
      s = _mm_add_epi32(
          s, _mm_add_epi32(
                 _mm_madd_epi16(bx2, _mm_load_si128(reinterpret_cast<const __m128i*>(row + 16))),
                 _mm_madd_epi16(bx3, _mm_load_si128(reinterpret_cast<const __m128i*>(row + 24)))));
      return _mm_add_epi32(
          s, _mm_madd_epi16(bx4, _mm_load_si128(reinterpret_cast<const __m128i*>(row + 32))));
    };
    const __m128i hb =
        hsum4_sse(dot_board(base), dot_board(base + 1), dot_board(base + 2), dot_board(base + 3));
    const __m128i bias = _mm_load_si128(reinterpret_cast<const __m128i*>(b1.data() + base));
    return screlu4_sse<4, 8>(_mm_add_epi32(_mm_add_epi32(hl, hb), bias));
  };

  alignas(32) std::array<std::int16_t, kV3Hidden1> a1{};
  for (std::size_t u = 0; u < kV3Hidden1; u += 8) {
    _mm_store_si128(reinterpret_cast<__m128i*>(a1.data() + u),
                    _mm_packs_epi32(layer1_four(u), layer1_four(u + 4)));
  }
  if (a1_out != nullptr) {
    std::ranges::copy(a1, a1_out);
  }

  std::array<__m128i, 8> a1v{};
  for (std::size_t i = 0; i < 8; ++i) {
    a1v[i] = _mm_load_si128(reinterpret_cast<const __m128i*>(a1.data() + (8 * i)));
  }

  const auto layer2_four = [&](std::size_t base) noexcept -> __m128i {
    const auto dot_h1 = [&](std::size_t u) noexcept -> __m128i {
      const std::int16_t* row = v3.w2[u].data();
      __m128i s0 = _mm_add_epi32(
          _mm_madd_epi16(a1v[0], _mm_load_si128(reinterpret_cast<const __m128i*>(row))),
          _mm_madd_epi16(a1v[1], _mm_load_si128(reinterpret_cast<const __m128i*>(row + 8))));
      __m128i s1 = _mm_add_epi32(
          _mm_madd_epi16(a1v[2], _mm_load_si128(reinterpret_cast<const __m128i*>(row + 16))),
          _mm_madd_epi16(a1v[3], _mm_load_si128(reinterpret_cast<const __m128i*>(row + 24))));
      __m128i s2 = _mm_add_epi32(
          _mm_madd_epi16(a1v[4], _mm_load_si128(reinterpret_cast<const __m128i*>(row + 32))),
          _mm_madd_epi16(a1v[5], _mm_load_si128(reinterpret_cast<const __m128i*>(row + 40))));
      __m128i s3 = _mm_add_epi32(
          _mm_madd_epi16(a1v[6], _mm_load_si128(reinterpret_cast<const __m128i*>(row + 48))),
          _mm_madd_epi16(a1v[7], _mm_load_si128(reinterpret_cast<const __m128i*>(row + 56))));
      return _mm_add_epi32(_mm_add_epi32(s0, s1), _mm_add_epi32(s2, s3));
    };
    const __m128i sum =
        hsum4_sse(dot_h1(base), dot_h1(base + 1), dot_h1(base + 2), dot_h1(base + 3));
    const __m128i bias = _mm_load_si128(reinterpret_cast<const __m128i*>(v3.b2.data() + base));
    return screlu4_sse<10, 512>(_mm_add_epi32(sum, bias));
  };

  alignas(32) std::array<std::int16_t, kV3Hidden2> a2{};
  for (std::size_t u = 0; u < kV3Hidden2; u += 8) {
    _mm_store_si128(reinterpret_cast<__m128i*>(a2.data() + u),
                    _mm_packs_epi32(layer2_four(u), layer2_four(u + 4)));
  }

  __m128i os = _mm_add_epi32(
      _mm_madd_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(a2.data())),
                     _mm_load_si128(reinterpret_cast<const __m128i*>(v3.w3.data()))),
      _mm_madd_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(a2.data() + 8)),
                     _mm_load_si128(reinterpret_cast<const __m128i*>(v3.w3.data() + 8))));
  os = _mm_add_epi32(
      os, _mm_add_epi32(
              _mm_madd_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(a2.data() + 16)),
                             _mm_load_si128(reinterpret_cast<const __m128i*>(v3.w3.data() + 16))),
              _mm_madd_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(a2.data() + 24)),
                             _mm_load_si128(reinterpret_cast<const __m128i*>(v3.w3.data() + 24)))));
  os = _mm_hadd_epi32(os, os);
  os = _mm_hadd_epi32(os, os);
  const std::int32_t out = v3.b3 + _mm_cvtsi128_si32(os);
  const std::int32_t logit_mlp = (out + 128) >> 8;
  const std::int32_t skip = ((std::int32_t{margin} * std::int32_t{v3.margin_slope}) + 16) >> 5;
  return logit_mlp + skip;
}
#else
template <typename V3TablesType>
[[nodiscard]] inline std::int32_t v3_mlp_forward_simd(
    const V3TablesType& v3, const std::array<std::int16_t, kV3EmbeddingDim>& acc,
    const V3BoardVector& bx, int ply, Score margin, std::int16_t* a1_out = nullptr) noexcept {
  return v3_mlp_forward_portable(v3, acc, bx, ply, margin, a1_out);
}
#endif
// NOLINTEND(portability-simd-intrinsics)

// mcts-v4's policy residual, added to the logit of each move: for each unit, a pre-activation at
// 2^8 sums the square's base (by phase and class), the context, the rows of the lines through the
// square times 2^kV4RowShift, and the gains capped at kV4GainCap times their weights; it is
// clamped to 0..255 and squared (SCReLU), and the activations' sum against the output weights
// is rounded to the logit's 2^-10. The context, the value's first layer (a1, 0 to 256) read by
// each unit, rounded to 2^8 and clamped to +/-kV4ContextLimit, is the same for every square.
[[nodiscard]] inline std::int32_t residual_context(std::int32_t dot) noexcept {
  return std::clamp((dot + 128) >> 8, -kV4ContextLimit, kV4ContextLimit);
}

[[nodiscard]] inline std::int16_t capped_gain(std::uint8_t gain) noexcept {
  return static_cast<std::int16_t>(std::min<int>(gain, kV4GainCap));
}

[[nodiscard]] inline std::int32_t residual_logit(std::int32_t activation_sum) noexcept {
  return (activation_sum + 128) >> 8;
}

template <typename V4TablesType>
[[nodiscard, gnu::always_inline]] inline const std::int8_t* residual_row(
    const V4TablesType& v4, const PolicyLineOffsets& policy_lines, const SquarePolicyLines& lines,
    std::size_t k) noexcept {
  const std::size_t place = std::size_t{policy_lines[lines.line[k]]} + lines.place[k];
  return v4.rows[v4.row_of_place[place]].data();
}

using MoveActivations = std::array<std::array<std::uint8_t, kV4PolicyHidden>, kCellCount>;

template <bool Save, typename V4TablesType>
inline void add_policy_residual_portable(const V4TablesType& v4, const std::int16_t* a1,
                                         std::size_t phase, const PolicyLineOffsets& policy_lines,
                                         std::span<const std::uint8_t> moves,
                                         const std::uint8_t* own_gains,
                                         const std::uint8_t* opponent_gains, std::int32_t* logits,
                                         MoveActivations* hidden) noexcept {
  std::array<std::int32_t, kV4PolicyHidden> context{};
  for (std::size_t u = 0; u < kV4PolicyHidden; ++u) {
    std::int32_t dot = 0;
    for (std::size_t k = 0; k < kV3Hidden1; ++k) {
      dot += std::int32_t{a1[k]} * std::int32_t{v4.context[u][k]};
    }
    context[u] = residual_context(dot);
  }
  for (std::size_t i = 0; i < moves.size(); ++i) {
    const std::size_t sq = moves[i];
    const SquarePolicyLines& lines = kSquarePolicyLines[sq];
    const auto& base = v4.base[phase][kSquareClasses[sq]];
    const std::int32_t own = capped_gain(own_gains[sq]);
    const std::int32_t opponent = capped_gain(opponent_gains[sq]);
    std::array<const std::int8_t*, kPolicyLinesPerSquare> rows{};
    for (std::size_t k = 0; k < kPolicyLinesPerSquare; ++k) {
      rows[k] = residual_row(v4, policy_lines, lines, k);
    }
    std::int32_t sum = 0;
    for (std::size_t u = 0; u < kV4PolicyHidden; ++u) {
      const std::int32_t row_sum = rows[0][u] + rows[1][u] + rows[2][u] + rows[3][u];
      const std::int32_t pre = base[u] + context[u] + (row_sum * (1 << kV4RowShift)) +
                               (std::int32_t{v4.own_gain[u]} * own) +
                               (std::int32_t{v4.opponent_gain[u]} * opponent);
      const std::int32_t c = std::clamp(pre, 0, 255);
      if constexpr (Save) {
        (*hidden)[i][u] = static_cast<std::uint8_t>((c * c) >> 8);
      }
      sum += ((c * c) >> 8) * std::int32_t{v4.out[u]};
    }
    logits[i] += residual_logit(sum);
  }
}

// NOLINTBEGIN(portability-simd-intrinsics): add_policy_residual_portable is the scalar twin.
#if defined(__AVX2__)
[[nodiscard]] inline std::int32_t hsum8_epi32(__m256i v) noexcept {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
  return _mm_cvtsi128_si32(s);
}

template <bool Save, typename V4TablesType>
inline void add_policy_residual(const V4TablesType& v4, const std::int16_t* a1, std::size_t phase,
                                const PolicyLineOffsets& policy_lines,
                                std::span<const std::uint8_t> moves, const std::uint8_t* own_gains,
                                const std::uint8_t* opponent_gains, std::int32_t* logits,
                                MoveActivations* hidden) noexcept {
  static_assert(kV4PolicyHidden == 32 && kV3Hidden1 == 64);
  const auto load = [](const std::int16_t* p) noexcept {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
  };
  const auto load_a1 = [&](std::size_t offset) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1 + offset));
  };
  const __m256i a1_0 = load_a1(0);
  const __m256i a1_1 = load_a1(16);
  const __m256i a1_2 = load_a1(32);
  const __m256i a1_3 = load_a1(48);
  const auto dot_a1 = [&](std::size_t u) noexcept -> __m256i {
    const std::int16_t* row = v4.context[u].data();
    return _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(a1_0, load(row)),
                                             _mm256_madd_epi16(a1_1, load(row + 16))),
                            _mm256_add_epi32(_mm256_madd_epi16(a1_2, load(row + 32)),
                                             _mm256_madd_epi16(a1_3, load(row + 48))));
  };
  const __m128i round = _mm_set1_epi32(128);
  const __m128i context_low = _mm_set1_epi16(static_cast<std::int16_t>(-kV4ContextLimit));
  const __m128i context_high = _mm_set1_epi16(static_cast<std::int16_t>(kV4ContextLimit));
  alignas(32) std::array<std::int16_t, kV4PolicyHidden> context{};
  for (std::size_t u = 0; u < kV4PolicyHidden; u += 8) {
    const __m128i lo = _mm_srai_epi32(
        _mm_add_epi32(hsum4_epi32(dot_a1(u), dot_a1(u + 1), dot_a1(u + 2), dot_a1(u + 3)), round),
        8);
    const __m128i hi = _mm_srai_epi32(
        _mm_add_epi32(hsum4_epi32(dot_a1(u + 4), dot_a1(u + 5), dot_a1(u + 6), dot_a1(u + 7)),
                      round),
        8);
    _mm_store_si128(
        reinterpret_cast<__m128i*>(context.data() + u),
        _mm_min_epi16(_mm_max_epi16(_mm_packs_epi32(lo, hi), context_low), context_high));
  }
  const __m256i context_0 = load(context.data());
  const __m256i context_1 = load(context.data() + 16);
  alignas(32) std::array<std::array<std::int16_t, kV4PolicyHidden>, kSquareClassCount>
      base_context{};
  for (std::size_t c = 0; c < kSquareClassCount; ++c) {
    const std::int16_t* base = v4.base[phase][c].data();
    _mm256_store_si256(reinterpret_cast<__m256i*>(base_context[c].data()),
                       _mm256_add_epi16(load(base), context_0));
    _mm256_store_si256(reinterpret_cast<__m256i*>(base_context[c].data() + 16),
                       _mm256_add_epi16(load(base + 16), context_1));
  }

  const __m256i zero = _mm256_setzero_si256();
  const __m256i top = _mm256_set1_epi16(255);
  const std::array<__m256i, 2> own_weights{load(v4.own_gain.data()), load(v4.own_gain.data() + 16)};
  const std::array<__m256i, 2> opponent_weights{load(v4.opponent_gain.data()),
                                                load(v4.opponent_gain.data() + 16)};
  const std::array<__m256i, 2> out{load(v4.out.data()), load(v4.out.data() + 16)};
  for (std::size_t i = 0; i < moves.size(); ++i) {
    const std::size_t sq = moves[i];
    const SquarePolicyLines& lines = kSquarePolicyLines[sq];
    std::array<const std::int8_t*, kPolicyLinesPerSquare> rows{};
    for (std::size_t k = 0; k < kPolicyLinesPerSquare; ++k) {
      rows[k] = residual_row(v4, policy_lines, lines, k);
    }
    const __m256i own = _mm256_set1_epi16(capped_gain(own_gains[sq]));
    const __m256i opponent = _mm256_set1_epi16(capped_gain(opponent_gains[sq]));
    const std::int16_t* base = base_context[kSquareClasses[sq]].data();
    __m256i sum = _mm256_setzero_si256();
    for (std::size_t half = 0; half < 2; ++half) {
      const std::size_t offset = 16 * half;
      const auto widen = [&](std::size_t k) noexcept {
        return _mm256_cvtepi8_epi16(
            _mm_load_si128(reinterpret_cast<const __m128i*>(rows[k] + offset)));
      };
      const __m256i row_sum = _mm256_add_epi16(_mm256_add_epi16(widen(0), widen(1)),
                                               _mm256_add_epi16(widen(2), widen(3)));
      __m256i pre = _mm256_add_epi16(load(base + offset), _mm256_slli_epi16(row_sum, kV4RowShift));
      pre = _mm256_add_epi16(pre, _mm256_mullo_epi16(own_weights[half], own));
      pre = _mm256_add_epi16(pre, _mm256_mullo_epi16(opponent_weights[half], opponent));
      const __m256i c = _mm256_min_epi16(_mm256_max_epi16(pre, zero), top);
      const __m256i activation = _mm256_srli_epi16(_mm256_mullo_epi16(c, c), 8);
      if constexpr (Save) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>((*hidden)[i].data() + offset),
                         _mm_packus_epi16(_mm256_castsi256_si128(activation),
                                          _mm256_extracti128_si256(activation, 1)));
      }
      sum = _mm256_add_epi32(sum, _mm256_madd_epi16(activation, out[half]));
    }
    logits[i] += residual_logit(hsum8_epi32(sum));
  }
}
#elif defined(__wasm_simd128__)
template <bool Save, typename V4TablesType>
inline void add_policy_residual(const V4TablesType& v4, const std::int16_t* a1, std::size_t phase,
                                const PolicyLineOffsets& policy_lines,
                                std::span<const std::uint8_t> moves, const std::uint8_t* own_gains,
                                const std::uint8_t* opponent_gains, std::int32_t* logits,
                                MoveActivations* hidden) noexcept {
  static_assert(kV4PolicyHidden == 32 && kV3Hidden1 == 64);
  std::array<v128_t, 8> a1v{};
  for (std::size_t j = 0; j < a1v.size(); ++j) {
    a1v[j] = wasm_v128_load(a1 + (8 * j));
  }
  const auto dot_a1 = [&](std::size_t u) noexcept -> v128_t {
    const std::int16_t* row = v4.context[u].data();
    v128_t s = wasm_i32x4_dot_i16x8(a1v[0], wasm_v128_load(row));
    for (std::size_t j = 1; j < a1v.size(); ++j) {
      s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(a1v[j], wasm_v128_load(row + (8 * j))));
    }
    return s;
  };
  const v128_t round = wasm_i32x4_splat(128);
  const v128_t context_low = wasm_i16x8_splat(static_cast<std::int16_t>(-kV4ContextLimit));
  const v128_t context_high = wasm_i16x8_splat(static_cast<std::int16_t>(kV4ContextLimit));
  alignas(32) std::array<std::int16_t, kV4PolicyHidden> context{};
  for (std::size_t u = 0; u < kV4PolicyHidden; u += 8) {
    const v128_t lo = wasm_i32x4_shr(
        wasm_i32x4_add(hsum4_i32x4(dot_a1(u), dot_a1(u + 1), dot_a1(u + 2), dot_a1(u + 3)), round),
        8);
    const v128_t hi = wasm_i32x4_shr(
        wasm_i32x4_add(hsum4_i32x4(dot_a1(u + 4), dot_a1(u + 5), dot_a1(u + 6), dot_a1(u + 7)),
                       round),
        8);
    wasm_v128_store(
        context.data() + u,
        wasm_i16x8_min(wasm_i16x8_max(wasm_i16x8_narrow_i32x4(lo, hi), context_low), context_high));
  }
  alignas(32) std::array<std::array<std::int16_t, kV4PolicyHidden>, kSquareClassCount>
      base_context{};
  for (std::size_t c = 0; c < kSquareClassCount; ++c) {
    for (std::size_t q = 0; q < kV4PolicyHidden; q += 8) {
      wasm_v128_store(base_context[c].data() + q,
                      wasm_i16x8_add(wasm_v128_load(v4.base[phase][c].data() + q),
                                     wasm_v128_load(context.data() + q)));
    }
  }

  const v128_t zero = wasm_i16x8_splat(0);
  const v128_t top = wasm_i16x8_splat(255);
  std::array<v128_t, 4> own_weights{};
  std::array<v128_t, 4> opponent_weights{};
  std::array<v128_t, 4> out{};
  for (std::size_t q = 0; q < 4; ++q) {
    const std::size_t offset = 8 * q;
    own_weights[q] = wasm_v128_load(v4.own_gain.data() + offset);
    opponent_weights[q] = wasm_v128_load(v4.opponent_gain.data() + offset);
    out[q] = wasm_v128_load(v4.out.data() + offset);
  }
  for (std::size_t i = 0; i < moves.size(); ++i) {
    const std::size_t sq = moves[i];
    const SquarePolicyLines& lines = kSquarePolicyLines[sq];
    const std::int8_t* row0 = residual_row(v4, policy_lines, lines, 0);
    const v128_t first0 = wasm_v128_load(row0);
    const v128_t second0 = wasm_v128_load(row0 + 16);
    std::array<v128_t, 4> row_sum{
        wasm_i16x8_extend_low_i8x16(first0),
        wasm_i16x8_extend_high_i8x16(first0),
        wasm_i16x8_extend_low_i8x16(second0),
        wasm_i16x8_extend_high_i8x16(second0),
    };
    for (std::size_t k = 1; k < kPolicyLinesPerSquare; ++k) {
      const std::int8_t* row = residual_row(v4, policy_lines, lines, k);
      const v128_t first = wasm_v128_load(row);
      const v128_t second = wasm_v128_load(row + 16);
      row_sum[0] = wasm_i16x8_add(row_sum[0], wasm_i16x8_extend_low_i8x16(first));
      row_sum[1] = wasm_i16x8_add(row_sum[1], wasm_i16x8_extend_high_i8x16(first));
      row_sum[2] = wasm_i16x8_add(row_sum[2], wasm_i16x8_extend_low_i8x16(second));
      row_sum[3] = wasm_i16x8_add(row_sum[3], wasm_i16x8_extend_high_i8x16(second));
    }
    const v128_t own = wasm_i16x8_splat(capped_gain(own_gains[sq]));
    const v128_t opponent = wasm_i16x8_splat(capped_gain(opponent_gains[sq]));
    const std::int16_t* base = base_context[kSquareClasses[sq]].data();
    v128_t sum = wasm_i32x4_splat(0);
    for (std::size_t q = 0; q < 4; ++q) {
      const std::size_t offset = 8 * q;
      v128_t pre =
          wasm_i16x8_add(wasm_v128_load(base + offset), wasm_i16x8_shl(row_sum[q], kV4RowShift));
      pre = wasm_i16x8_add(pre, wasm_i16x8_mul(own_weights[q], own));
      pre = wasm_i16x8_add(pre, wasm_i16x8_mul(opponent_weights[q], opponent));
      const v128_t c = wasm_i16x8_min(wasm_i16x8_max(pre, zero), top);
      const v128_t activation = wasm_u16x8_shr(wasm_i16x8_mul(c, c), 8);
      if constexpr (Save) {
        wasm_v128_store64_lane((*hidden)[i].data() + offset,
                               wasm_u8x16_narrow_i16x8(activation, activation), 0);
      }
      sum = wasm_i32x4_add(sum, wasm_i32x4_dot_i16x8(activation, out[q]));
    }
    logits[i] += residual_logit(wasm_i32x4_extract_lane(sum, 0) + wasm_i32x4_extract_lane(sum, 1) +
                                wasm_i32x4_extract_lane(sum, 2) + wasm_i32x4_extract_lane(sum, 3));
  }
}
#elif defined(__SSE2__)
[[nodiscard]] inline __m128i hsum4_epi32_sse2(__m128i r0, __m128i r1, __m128i r2,
                                              __m128i r3) noexcept {
  const __m128i s01 = _mm_add_epi32(_mm_unpacklo_epi32(r0, r1), _mm_unpackhi_epi32(r0, r1));
  const __m128i s23 = _mm_add_epi32(_mm_unpacklo_epi32(r2, r3), _mm_unpackhi_epi32(r2, r3));
  return _mm_add_epi32(_mm_unpacklo_epi64(s01, s23), _mm_unpackhi_epi64(s01, s23));
}

template <bool Save, typename V4TablesType>
inline void add_policy_residual(const V4TablesType& v4, const std::int16_t* a1, std::size_t phase,
                                const PolicyLineOffsets& policy_lines,
                                std::span<const std::uint8_t> moves, const std::uint8_t* own_gains,
                                const std::uint8_t* opponent_gains, std::int32_t* logits,
                                MoveActivations* hidden) noexcept {
  static_assert(kV4PolicyHidden == 32 && kV3Hidden1 == 64);
  const auto load = [](const auto* p) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(p));
  };
  std::array<__m128i, 8> a1v{};
  for (std::size_t j = 0; j < a1v.size(); ++j) {
    a1v[j] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a1 + (8 * j)));
  }
  const auto dot_a1 = [&](std::size_t u) noexcept -> __m128i {
    const std::int16_t* row = v4.context[u].data();
    __m128i s = _mm_madd_epi16(a1v[0], load(row));
    for (std::size_t j = 1; j < a1v.size(); ++j) {
      s = _mm_add_epi32(s, _mm_madd_epi16(a1v[j], load(row + (8 * j))));
    }
    return s;
  };
  const __m128i round = _mm_set1_epi32(128);
  const __m128i context_low = _mm_set1_epi16(static_cast<std::int16_t>(-kV4ContextLimit));
  const __m128i context_high = _mm_set1_epi16(static_cast<std::int16_t>(kV4ContextLimit));
  alignas(32) std::array<std::int16_t, kV4PolicyHidden> context{};
  for (std::size_t u = 0; u < kV4PolicyHidden; u += 8) {
    const __m128i lo = _mm_srai_epi32(
        _mm_add_epi32(hsum4_epi32_sse2(dot_a1(u), dot_a1(u + 1), dot_a1(u + 2), dot_a1(u + 3)),
                      round),
        8);
    const __m128i hi = _mm_srai_epi32(
        _mm_add_epi32(hsum4_epi32_sse2(dot_a1(u + 4), dot_a1(u + 5), dot_a1(u + 6), dot_a1(u + 7)),
                      round),
        8);
    _mm_store_si128(
        reinterpret_cast<__m128i*>(context.data() + u),
        _mm_min_epi16(_mm_max_epi16(_mm_packs_epi32(lo, hi), context_low), context_high));
  }
  alignas(32) std::array<std::array<std::int16_t, kV4PolicyHidden>, kSquareClassCount>
      base_context{};
  for (std::size_t c = 0; c < kSquareClassCount; ++c) {
    for (std::size_t q = 0; q < kV4PolicyHidden; q += 8) {
      _mm_store_si128(reinterpret_cast<__m128i*>(base_context[c].data() + q),
                      _mm_add_epi16(load(v4.base[phase][c].data() + q), load(context.data() + q)));
    }
  }

  const __m128i zero = _mm_setzero_si128();
  const __m128i top = _mm_set1_epi16(255);
  std::array<__m128i, 4> own_weights{};
  std::array<__m128i, 4> opponent_weights{};
  std::array<__m128i, 4> out{};
  for (std::size_t q = 0; q < 4; ++q) {
    const std::size_t offset = 8 * q;
    own_weights[q] = load(v4.own_gain.data() + offset);
    opponent_weights[q] = load(v4.opponent_gain.data() + offset);
    out[q] = load(v4.out.data() + offset);
  }
#if defined(__SSE4_1__)
  const auto widen_low = [](__m128i bytes) noexcept { return _mm_cvtepi8_epi16(bytes); };
  const auto widen_high = [](__m128i bytes) noexcept {
    return _mm_cvtepi8_epi16(_mm_srli_si128(bytes, 8));
  };
#else
  // Each byte lands in the upper half of a 16-bit lane, and the arithmetic shift extends its sign.
  const auto widen_low = [](__m128i bytes) noexcept {
    return _mm_srai_epi16(_mm_unpacklo_epi8(bytes, bytes), 8);
  };
  const auto widen_high = [](__m128i bytes) noexcept {
    return _mm_srai_epi16(_mm_unpackhi_epi8(bytes, bytes), 8);
  };
#endif
  for (std::size_t i = 0; i < moves.size(); ++i) {
    const std::size_t sq = moves[i];
    const SquarePolicyLines& lines = kSquarePolicyLines[sq];
    const std::int8_t* row0 = residual_row(v4, policy_lines, lines, 0);
    const __m128i first0 = load(row0);
    const __m128i second0 = load(row0 + 16);
    std::array<__m128i, 4> row_sum{
        widen_low(first0),
        widen_high(first0),
        widen_low(second0),
        widen_high(second0),
    };
    for (std::size_t k = 1; k < kPolicyLinesPerSquare; ++k) {
      const std::int8_t* row = residual_row(v4, policy_lines, lines, k);
      const __m128i first = load(row);
      const __m128i second = load(row + 16);
      row_sum[0] = _mm_add_epi16(row_sum[0], widen_low(first));
      row_sum[1] = _mm_add_epi16(row_sum[1], widen_high(first));
      row_sum[2] = _mm_add_epi16(row_sum[2], widen_low(second));
      row_sum[3] = _mm_add_epi16(row_sum[3], widen_high(second));
    }
    const __m128i own = _mm_set1_epi16(capped_gain(own_gains[sq]));
    const __m128i opponent = _mm_set1_epi16(capped_gain(opponent_gains[sq]));
    const std::int16_t* base = base_context[kSquareClasses[sq]].data();
    __m128i sum = zero;
    for (std::size_t q = 0; q < 4; ++q) {
      const std::size_t offset = 8 * q;
      __m128i pre = _mm_add_epi16(load(base + offset), _mm_slli_epi16(row_sum[q], kV4RowShift));
      pre = _mm_add_epi16(pre, _mm_mullo_epi16(own_weights[q], own));
      pre = _mm_add_epi16(pre, _mm_mullo_epi16(opponent_weights[q], opponent));
      const __m128i c = _mm_min_epi16(_mm_max_epi16(pre, zero), top);
      const __m128i activation = _mm_srli_epi16(_mm_mullo_epi16(c, c), 8);
      if constexpr (Save) {
        _mm_storel_epi64(reinterpret_cast<__m128i*>((*hidden)[i].data() + offset),
                         _mm_packus_epi16(activation, activation));
      }
      sum = _mm_add_epi32(sum, _mm_madd_epi16(activation, out[q]));
    }
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x4E));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0xB1));
    logits[i] += residual_logit(_mm_cvtsi128_si32(sum));
  }
}
#else
template <bool Save, typename V4TablesType>
inline void add_policy_residual(const V4TablesType& v4, const std::int16_t* a1, std::size_t phase,
                                const PolicyLineOffsets& policy_lines,
                                std::span<const std::uint8_t> moves, const std::uint8_t* own_gains,
                                const std::uint8_t* opponent_gains, std::int32_t* logits,
                                MoveActivations* hidden) noexcept {
  add_policy_residual_portable<Save>(v4, a1, phase, policy_lines, moves, own_gains, opponent_gains,
                                     logits, hidden);
}
#endif
// A corner has only three scoring lines. Give each corner its own one-square
// line so that summing four lines and subtracting four copies works there too.
constexpr auto kMixLines = [] {
  std::array<std::array<std::uint8_t, 4>, kCellCount> lines{};
  std::uint8_t corner = kScoringLineCount;
  for (std::size_t s = 0; s < kCellCount; ++s) {
    lines[s] = kSquarePolicyLines[s].line;
    if (lines[s][3] == kScoringLineCount) {
      lines[s][3] = corner++;
    }
  }
  return lines;
}();

// Projection and addition commute. Project the 32 channels only once per legal
// move, add the eight neighbor contributions to each line, and round only after
// removing all four copies of the move itself. The local term counts eight times
// to divide the neighbor sum by eight with the same shift (6 + 3).
template <typename Mix>
void add_policy_mix(const Mix& mix, std::span<const std::uint8_t> moves,
                    const MoveActivations& hidden, std::int32_t* logits) noexcept {
#if defined(__AVX512VNNI__)
  static_assert(kV4PolicyHidden == 32 && kV5Hidden == 8);
  std::array<__m256i, kScoringLineCount + 4> sums{};
  std::array<__m256i, kCellCount> base;
  for (std::size_t i = 0; i < moves.size(); ++i) {
    std::array<__m512i, 2> projection{};
    for (std::size_t j = 0; j < mix.blocks.size(); ++j) {
      std::int32_t word = 0;
      std::memcpy(&word, hidden[i].data() + (4 * j), sizeof(word));
      projection[j % 2] = _mm512_dpbusd_epi32(projection[j % 2], _mm512_set1_epi32(word),
                                              _mm512_load_si512(mix.blocks[j].data()));
    }
    const __m512i p = _mm512_add_epi32(projection[0], projection[1]);
    const __m256i local = _mm512_castsi512_si256(p);
    const __m256i other = _mm512_extracti64x4_epi64(p, 1);
    base[i] = _mm256_sub_epi32(_mm256_slli_epi32(local, 3), _mm256_slli_epi32(other, 2));
    for (const auto line : kMixLines[moves[i]]) {
      sums[line] = _mm256_add_epi32(sums[line], other);
    }
  }
  const auto bias = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mix.bias.data()));
  const auto out = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mix.out.data()));
  for (std::size_t i = 0; i < moves.size(); ++i) {
    const auto& l = kMixLines[moves[i]];
    const auto neighbors = _mm256_add_epi32(_mm256_add_epi32(sums[l[0]], sums[l[1]]),
                                            _mm256_add_epi32(sums[l[2]], sums[l[3]]));
    const auto total =
        _mm256_add_epi32(_mm256_add_epi32(base[i], neighbors), _mm256_set1_epi32(256));
    const auto pre = _mm256_add_epi32(_mm256_srai_epi32(total, 9), bias);
    const auto c =
        _mm256_min_epi32(_mm256_max_epi32(pre, _mm256_setzero_si256()), _mm256_set1_epi32(255));
    const auto activation = _mm256_srli_epi32(_mm256_mullo_epi32(c, c), 8);
    logits[i] += residual_logit(hsum8_epi32(_mm256_mullo_epi32(activation, out)));
  }
#elif defined(__wasm_simd128__)
  static_assert(kV4PolicyHidden == 32 && kV5Hidden == 8);
  using Units = std::array<v128_t, 2>;
  std::array<Units, kScoringLineCount + 4> sums{};
  std::array<Units, kCellCount> base;
  for (std::size_t i = 0; i < moves.size(); ++i) {
    // Each dot adds two inputs to four projections. Broadcast the same two
    // unsigned activations to the eight local and eight neighbor units.
    std::array<v128_t, 4> p{};
    for (std::size_t j = 0; j < mix.pairs.size(); ++j) {
      const auto x =
          wasm_u16x8_extend_low_u8x16(wasm_v128_load16_splat(hidden[i].data() + (2 * j)));
      for (std::size_t k = 0; k < p.size(); ++k) {
        const auto w = wasm_v128_load(mix.pairs[j].data() + (8 * k));
        p[k] = wasm_i32x4_add(p[k], wasm_i32x4_dot_i16x8(x, w));
      }
    }
    for (std::size_t k = 0; k < 2; ++k) {
      base[i][k] = wasm_i32x4_sub(wasm_i32x4_shl(p[k], 3), wasm_i32x4_shl(p[2 + k], 2));
    }
    for (const auto line : kMixLines[moves[i]]) {
      for (std::size_t k = 0; k < 2; ++k) {
        sums[line][k] = wasm_i32x4_add(sums[line][k], p[2 + k]);
      }
    }
  }
  const auto out =
      wasm_i16x8_narrow_i32x4(wasm_v128_load(mix.out.data()), wasm_v128_load(mix.out.data() + 4));
  for (std::size_t i = 0; i < moves.size(); ++i) {
    const auto& l = kMixLines[moves[i]];
    const auto clamped = [&](std::size_t k) {
      const auto neighbors = wasm_i32x4_add(wasm_i32x4_add(sums[l[0]][k], sums[l[1]][k]),
                                            wasm_i32x4_add(sums[l[2]][k], sums[l[3]][k]));
      const auto total =
          wasm_i32x4_add(wasm_i32x4_add(base[i][k], neighbors), wasm_i32x4_splat(256));
      const auto pre =
          wasm_i32x4_add(wasm_i32x4_shr(total, 9), wasm_v128_load(mix.bias.data() + (4 * k)));
      return wasm_i32x4_min(wasm_i32x4_max(pre, wasm_i32x4_splat(0)), wasm_i32x4_splat(255));
    };
    const auto c = wasm_i16x8_narrow_i32x4(clamped(0), clamped(1));
    const auto activation = wasm_u16x8_shr(wasm_i16x8_mul(c, c), 8);
    const auto dot = wasm_i32x4_dot_i16x8(activation, out);
    logits[i] += residual_logit(wasm_i32x4_extract_lane(dot, 0) + wasm_i32x4_extract_lane(dot, 1) +
                                wasm_i32x4_extract_lane(dot, 2) + wasm_i32x4_extract_lane(dot, 3));
  }
#else
  using Units = std::array<std::int32_t, kV5Hidden>;
  std::array<Units, kScoringLineCount + 4> sums{};
  std::array<Units, kCellCount> base;
  for (std::size_t i = 0; i < moves.size(); ++i) {
    std::array<std::int32_t, 2 * kV5Hidden> p{};
    for (std::size_t j = 0; j < mix.blocks.size(); ++j) {
      for (std::size_t u = 0; u < p.size(); ++u) {
        for (std::size_t k = 0; k < 4; ++k) {
          p[u] += mix.blocks[j][(u * 4) + k] * hidden[i][(j * 4) + k];
        }
      }
    }
    for (std::size_t u = 0; u < kV5Hidden; ++u) {
      const auto other = p[u + kV5Hidden];
      base[i][u] = (p[u] * 8) - (other * 4);
      for (const auto line : kMixLines[moves[i]]) {
        sums[line][u] += other;
      }
    }
  }
  for (std::size_t i = 0; i < moves.size(); ++i) {
    std::int32_t dot = 0;
    for (std::size_t u = 0; u < kV5Hidden; ++u) {
      std::int32_t total = base[i][u];
      for (const auto line : kMixLines[moves[i]]) {
        total += sums[line][u];
      }
      const auto c = std::clamp(mix.bias[u] + ((total + 256) >> 9), 0, 255);
      dot += ((c * c) >> 8) * mix.out[u];
    }
    logits[i] += residual_logit(dot);
  }
#endif
}

template <typename V4TablesType>
inline void evaluate_residual(const V4TablesType& v4, const std::int16_t* a1, std::size_t phase,
                              const PolicyLineOffsets& policy_lines,
                              std::span<const std::uint8_t> moves, const std::uint8_t* own,
                              const std::uint8_t* opp, std::int32_t* logits) noexcept {
  if (v4.mix == nullptr) {
    add_policy_residual<false>(v4, a1, phase, policy_lines, moves, own, opp, logits, nullptr);
    return;
  }
  MoveActivations hidden;
  add_policy_residual<true>(v4, a1, phase, policy_lines, moves, own, opp, logits, &hidden);
  add_policy_mix(*v4.mix, moves, hidden, logits);
}
// NOLINTEND(portability-simd-intrinsics)

}  // namespace

const std::array<std::uint8_t, kCellCount>& square_classes() noexcept { return kSquareClasses; }

const std::array<std::uint16_t, kLinePatternCount>& line_pattern_orbits() noexcept {
  return kLinePatternOrbits;
}

std::vector<std::uint16_t> policy_line_classes() {
  constexpr auto kUnassigned = static_cast<std::uint16_t>(kPolicyLineClassCount);
  std::vector<std::uint16_t> classes(kPolicyLinePhaseSize, kUnassigned);
  std::uint16_t next = 0;
  int count = 9;
  for (int length = 2; length <= kBoardSize; ++length) {
    const std::size_t first = kFirstPatterns[static_cast<std::size_t>(length)];
    for (int code = 0; code < count; ++code) {
      const auto reversed = static_cast<std::size_t>(reverse_ternary(code, length));
      int digits = code;
      for (int place = 0; place < length; ++place, digits /= 3) {
        const std::size_t marked = ((first + static_cast<std::size_t>(code)) * kBoardSize) +
                                   static_cast<std::size_t>(place);
        if (digits % 3 != 0 || classes[marked] != kUnassigned) {
          continue;
        }
        classes[marked] = next;
        classes[((first + reversed) * kBoardSize) + static_cast<std::size_t>(length - 1 - place)] =
            next;
        ++next;
      }
    }
    count *= 3;
  }
  assert(next == kPolicyLineClassCount);
  return classes;
}

MctsNet::MctsNet(std::string sha256, minimax::NetMetadata metadata,
                 const MctsNetParameters& parameters)
    : sha256_(std::move(sha256)),
      metadata_(std::move(metadata)),
      parameters_(checked_contents(parameters)) {
  for (std::size_t phase = 0; phase < kPhaseCount; ++phase) {
    for (std::size_t sq = 0; sq < kCellCount; ++sq) {
      tables_.square_class[phase][sq] =
          parameters_.square_class[(phase * kSquareClassCount) + kSquareClasses[sq]];
    }
  }
  if (parameters_.value_patterns.has_value()) {
    const ValuePatternParameters& vp = *parameters_.value_patterns;
    for (std::size_t seg = 0; seg < kLineKnots.size() - 1; ++seg) {
      const std::size_t lo_base = seg * kLinePatternOrbitCount;
      const std::size_t hi_base = lo_base + kLinePatternOrbitCount;
      for (std::size_t pattern = 0; pattern < kLinePatternCount; ++pattern) {
        const std::uint16_t orbit = kLinePatternOrbits[pattern];
        tables_.line[seg][pattern] = LineWeightPair{
            .lower = vp.line[lo_base + orbit],
            .upper = vp.line[hi_base + orbit],
        };
      }
    }
    for (int ply = 0; ply < static_cast<int>(kValuePlyCount); ++ply) {
      const Bracket gains = bracket(kGainKnots, ply);
      const std::size_t lo_base = gains.lower * kGainSummaryCount;
      const std::size_t hi_base = lo_base + kGainSummaryCount;
      for (std::size_t s = 0; s < kGainSummaryCount; ++s) {
        tables_.gain[static_cast<std::size_t>(ply)][s] = static_cast<std::int32_t>(
            (gains.to_upper * vp.gain[lo_base + s]) + (gains.from_lower * vp.gain[hi_base + s]));
      }
    }
  }
  if (parameters_.policy_patterns.has_value()) {
    const std::vector<std::int16_t>& weights = parameters_.policy_patterns->line;
    const std::vector<std::uint16_t> classes = policy_line_classes();
    tables_.policy_line.assign(kPhaseCount * kPolicyLinePhaseSize, 0);
    for (std::size_t phase = 0; phase < kPhaseCount; ++phase) {
      for (std::size_t marked = 0; marked < kPolicyLinePhaseSize; ++marked) {
        if (classes[marked] != kPolicyLineClassCount) {
          tables_.policy_line[(phase * kPolicyLinePhaseSize) + marked] =
              weights[(phase * kPolicyLineClassCount) + classes[marked]];
        }
      }
    }
  }
  if (parameters_.value_nnue.has_value()) {
    const ValueNnueParameters& nnue = *parameters_.value_nnue;
    tables_.v3 = std::make_unique<V3Tables>();
    V3Tables& v3 = *tables_.v3;
    for (std::size_t pattern = 0; pattern < kLinePatternCount; ++pattern) {
      const std::size_t orbit_base = std::size_t{kLinePatternOrbits[pattern]} * kV3EmbeddingDim;
      for (std::size_t d = 0; d < kV3EmbeddingDim; ++d) {
        v3.line_emb_by_pattern[pattern][d] = nnue.line_emb[orbit_base + d];
      }
    }
    for (std::size_t u = 0; u < kV3Hidden1; ++u) {
      for (std::size_t d = 0; d < kV3EmbeddingDim; ++d) {
        v3.w1_line[u][d] = nnue.w1_line[(u * kV3EmbeddingDim) + d];
      }
      for (std::size_t f = 0; f < kV3BoardFeatureCount; ++f) {
        v3.w1_board[u][f] = nnue.w1_board[(u * kV3BoardFeatureCount) + f];
      }
    }
    for (std::size_t ply = 0; ply < kValuePlyCount; ++ply) {
      for (std::size_t u = 0; u < kV3Hidden1; ++u) {
        v3.b1_ply[ply][u] = nnue.b1_ply[(ply * kV3Hidden1) + u];
      }
    }
    for (std::size_t u = 0; u < kV3Hidden2; ++u) {
      for (std::size_t k = 0; k < kV3Hidden1; ++k) {
        v3.w2[u][k] = nnue.w2[(u * kV3Hidden1) + k];
      }
    }
    v3.b2 = nnue.b2;
    v3.w3 = nnue.w3;
    v3.b3 = nnue.b3;
    v3.margin_slope = nnue.margin_slope;
  }
  if (parameters_.policy_residual.has_value()) {
    const PolicyResidualParameters& residual = *parameters_.policy_residual;
    tables_.v4 = std::make_unique<V4Tables>();
    V4Tables& v4 = *tables_.v4;
    for (std::size_t row = 0; row < kPolicyLineClassCount; ++row) {
      for (std::size_t u = 0; u < kV4PolicyHidden; ++u) {
        v4.rows[row][u] = residual.rows[(row * kV4PolicyHidden) + u];
      }
    }
    const std::vector<std::uint16_t> classes = policy_line_classes();
    std::ranges::copy(classes, v4.row_of_place.begin());
    for (std::size_t phase = 0; phase < kPhaseCount; ++phase) {
      for (std::size_t c = 0; c < kSquareClassCount; ++c) {
        for (std::size_t u = 0; u < kV4PolicyHidden; ++u) {
          v4.base[phase][c][u] =
              residual.base[(((phase * kSquareClassCount) + c) * kV4PolicyHidden) + u];
        }
      }
    }
    v4.own_gain = residual.own_gain;
    v4.opponent_gain = residual.opponent_gain;
    for (std::size_t u = 0; u < kV4PolicyHidden; ++u) {
      for (std::size_t k = 0; k < kV3Hidden1; ++k) {
        v4.context[u][k] = residual.context[(u * kV3Hidden1) + k];
      }
    }
    v4.out = residual.out;
    if (parameters_.policy_mix.has_value()) {
      const auto& mix = *parameters_.policy_mix;
      v4.mix = std::make_unique<V5Tables>();
      for (std::size_t u = 0; u < kV5Hidden; ++u) {
        v4.mix->bias[u] = mix.bias[u];
        v4.mix->out[u] = mix.out[u];
        for (std::size_t j = 0; j < kV5Inputs; ++j) {
          const std::size_t row = u + ((j / kV4PolicyHidden) * kV5Hidden);
#if defined(__wasm_simd128__)
          v4.mix->pairs[(j % kV4PolicyHidden) / 2][(row * 2) + (j % 2)] =
              mix.matrix[(u * kV5Inputs) + j];
#else
          v4.mix->blocks[(j % kV4PolicyHidden) / 4][(row * 4) + (j % 4)] =
              static_cast<std::int8_t>(mix.matrix[(u * kV5Inputs) + j]);
#endif
        }
      }
    }
  }
}

std::string_view MctsNet::name() const noexcept { return metadata_value("name"); }

std::string_view MctsNet::metadata_value(std::string_view key) const noexcept {
  const auto entry =
      std::ranges::find_if(metadata_, [key](const auto& item) { return item.first == key; });
  return entry == metadata_.end() ? std::string_view{} : std::string_view{entry->second};
}

namespace {

// mcts-v3's and mcts-v4's evaluation, out of line, keeping the other designs' code generation
// unchanged.
template <typename Tables>
[[gnu::noinline]] NetOutput evaluate_nnue(const Position& position, int handicap_half_points,
                                          const MctsNetParameters& parameters,
                                          const Tables& tables) noexcept {
  const Bitboard legal_moves = position.legal_moves();
  const int ply = position.ply();
  const std::size_t phase = phase_of_ply(ply);
  const Player stm = position.side_to_move();
  const Bitboard own = position.board().bits(stm);
  const Bitboard opp = position.board().bits(opponent(stm));
  const Score margin = side_to_move_margin(position, handicap_half_points);
  const auto& sq_class = tables.square_class[phase];
  const Score own_w = parameters.own_gain[phase];
  const Score opp_w = parameters.opponent_gain[phase];
  const bool is_p1 = stm == Player::kOne;
  NetOutput output;
  alignas(32) std::array<std::uint8_t, 64> own_gains{};
  alignas(32) std::array<std::uint8_t, 64> opp_gains{};
  minimax::SquareGains own_sq{};
  minimax::SquareGains opp_sq{};
  PolicyLineOffsets policy_lines;
  alignas(32) std::array<std::int16_t, kV3EmbeddingDim> acc{};
  static_cast<void>(scan_all_lines<false, false, true, true>(
      own, opp, 0, 0, static_cast<const void*>(nullptr), own_gains, opp_gains, &policy_lines,
      &tables.v3->line_emb_by_pattern, &acc));
  for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
    const int square = std::countr_zero(squares);
    const auto sq = static_cast<std::size_t>(square);
    const ScoreByPlayer gains = position.score_gains_unchecked(square);
    const Score own_g = is_p1 ? gains.player_one : gains.player_two;
    const Score opp_g = is_p1 ? gains.player_two : gains.player_one;
    const auto own_u8 = static_cast<std::uint8_t>(own_g);
    const auto opp_u8 = static_cast<std::uint8_t>(opp_g);
    own_gains[sq] = own_u8;
    opp_gains[sq] = opp_u8;
    own_sq[sq] = own_u8;
    opp_sq[sq] = opp_u8;
    output.policy_logits[sq] =
        sq_class[sq] + (own_w * own_g) + (opp_w * opp_g) +
        policy_line_sum(tables.policy_line.data() + (phase * kPolicyLinePhaseSize), policy_lines,
                        sq);
  }
  const int legal_count = kCellCount - ply;
  const RankedGains own_ranked = rank_gains_simd(own_gains, legal_moves, legal_count);
  const RankedGains opponent_ranked = rank_gains_simd(opp_gains, legal_moves, legal_count);
  const auto opp_best_sq = static_cast<std::size_t>(std::countr_zero(opponent_ranked.best_moves));
  const minimax::RankingFeatures ranking = minimax::ranking_features(own_sq, opp_sq);
  alignas(32) V3BoardVector bx{};
  fill_v3_board_features(own_ranked, opponent_ranked, legal_moves, own_gains[opp_best_sq], ranking,
                         margin, bx);
  alignas(32) std::array<std::int16_t, kV3Hidden1> a1{};
  output.value_logit = v3_mlp_forward_simd(*tables.v3, acc, bx, ply, margin,
                                           tables.v4 != nullptr ? a1.data() : nullptr);
  if (tables.v4 != nullptr) {
    std::array<std::uint8_t, kCellCount> moves{};
    std::array<std::int32_t, kCellCount> logits{};
    std::size_t move_count = 0;
    for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
      const auto sq = static_cast<std::size_t>(std::countr_zero(squares));
      moves[move_count] = static_cast<std::uint8_t>(sq);
      logits[move_count] = output.policy_logits[sq];
      ++move_count;
    }
    evaluate_residual(*tables.v4, a1.data(), phase, policy_lines,
                      std::span{moves}.first(move_count), own_sq.data(), opp_sq.data(),
                      logits.data());
    for (std::size_t i = 0; i < move_count; ++i) {
      output.policy_logits[moves[i]] = logits[i];
    }
  }
  return output;
}

// mcts-v1's and mcts-v2's evaluation.
template <bool PolicyPatterns, typename Tables>
[[gnu::noinline]] NetOutput evaluate_value_patterns(const Position& position,
                                                    int handicap_half_points,
                                                    const MctsNetParameters& parameters,
                                                    const Tables& tables) noexcept {
  const Bitboard legal_moves = position.legal_moves();
  const int ply = position.ply();
  const std::size_t phase = phase_of_ply(ply);
  const Player stm = position.side_to_move();
  const Bitboard own = position.board().bits(stm);
  const Bitboard opp = position.board().bits(opponent(stm));
  const Score margin = side_to_move_margin(position, handicap_half_points);
  const auto& sq_class = tables.square_class[phase];
  const Score own_w = parameters.own_gain[phase];
  const Score opp_w = parameters.opponent_gain[phase];
  const bool is_p1 = stm == Player::kOne;
  NetOutput output;
  const Bracket lines = bracket(kLineKnots, ply);
  alignas(32) std::array<std::uint8_t, 64> own_gains{};
  alignas(32) std::array<std::uint8_t, 64> opp_gains{};
  PolicyLineOffsets policy_lines;
  const LineSums sums = scan_all_lines<true, false, PolicyPatterns>(
      own, opp, 0, 0, &tables.line[lines.lower], own_gains, opp_gains,
      PolicyPatterns ? &policy_lines : nullptr);
  for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
    const int square = std::countr_zero(squares);
    const auto sq = static_cast<std::size_t>(square);
    const ScoreByPlayer gains = position.score_gains_unchecked(square);
    const Score own_g = is_p1 ? gains.player_one : gains.player_two;
    const Score opp_g = is_p1 ? gains.player_two : gains.player_one;
    own_gains[sq] = static_cast<std::uint8_t>(own_g);
    opp_gains[sq] = static_cast<std::uint8_t>(opp_g);
    output.policy_logits[sq] = sq_class[sq] + (own_w * own_g) + (opp_w * opp_g);
    if constexpr (PolicyPatterns) {
      output.policy_logits[sq] += policy_line_sum(
          tables.policy_line.data() + (phase * kPolicyLinePhaseSize), policy_lines, sq);
    }
  }
  const int legal_count = kCellCount - ply;
  const RankedGains own_ranked = rank_gains_simd(own_gains, legal_moves, legal_count);
  const RankedGains opponent_ranked = rank_gains_simd(opp_gains, legal_moves, legal_count);
  const auto opp_best_sq = static_cast<std::size_t>(std::countr_zero(opponent_ranked.best_moves));
  output.value_logit = compute_value_logit<true>(
      ply, margin, parameters, lines, sums.lo, sums.hi, own_ranked, opponent_ranked, legal_moves,
      own_gains[opp_best_sq], &tables.gain[static_cast<std::size_t>(ply)]);
  return output;
}

// mcts-v0's evaluation.
template <typename Tables>
[[gnu::noinline]] NetOutput evaluate_linear(const Position& position, int handicap_half_points,
                                            const MctsNetParameters& parameters,
                                            const Tables& tables) noexcept {
  const Bitboard legal_moves = position.legal_moves();
  const int ply = position.ply();
  const std::size_t phase = phase_of_ply(ply);
  const Score margin = side_to_move_margin(position, handicap_half_points);
  const auto& sq_class = tables.square_class[phase];
  const Score own_w = parameters.own_gain[phase];
  const Score opp_w = parameters.opponent_gain[phase];
  const bool is_p1 = position.side_to_move() == Player::kOne;
  NetOutput output;
  for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
    const int square = std::countr_zero(squares);
    const auto sq = static_cast<std::size_t>(square);
    const ScoreByPlayer gains = position.score_gains_unchecked(square);
    const Score own_g = is_p1 ? gains.player_one : gains.player_two;
    const Score opp_g = is_p1 ? gains.player_two : gains.player_one;
    output.policy_logits[sq] = sq_class[sq] + (own_w * own_g) + (opp_w * opp_g);
  }
  output.value_logit =
      compute_value_logit<false>(ply, margin, parameters, Bracket{}, 0, 0, RankedGains{},
                                 RankedGains{}, legal_moves, 0, nullptr);
  return output;
}

}  // namespace

// Each design evaluates out of line, so that adding one does not change another's code.
void MctsNet::evaluate(std::span<const Position> positions, std::span<NetOutput> outputs,
                       int handicap_half_points) const {
  assert(positions.size() == outputs.size());
  assert(std::abs(handicap_half_points) <= kLargestNetHandicapHalfPoints);
  const bool value_nnue = tables_.v3 != nullptr;
  const bool value_patterns = parameters_.value_patterns.has_value();
  const bool policy_patterns = parameters_.policy_patterns.has_value();
  for (std::size_t index = 0; index < positions.size(); ++index) {
    const Position& position = positions[index];
    assert(position.legal_moves() != 0);
    if (value_nnue) {
      outputs[index] = evaluate_nnue(position, handicap_half_points, parameters_, tables_);
    } else if (policy_patterns) {
      outputs[index] =
          evaluate_value_patterns<true>(position, handicap_half_points, parameters_, tables_);
    } else if (value_patterns) {
      outputs[index] =
          evaluate_value_patterns<false>(position, handicap_half_points, parameters_, tables_);
    } else {
      outputs[index] = evaluate_linear(position, handicap_half_points, parameters_, tables_);
    }
  }
}

namespace {

inline void leaf_priors(const std::array<std::int32_t, kCellCount>& logits, std::size_t count,
                        std::int32_t highest, double temperature,
                        std::array<float, kCellCount>& priors) noexcept {
  std::array<double, kCellCount> weights;
  double total = 0.0;
  const auto fill = [&](auto weight) {
    for (std::size_t i = 0; i < count; ++i) {
      weights[i] = weight(std::int64_t{highest} - logits[i]);
      total += weights[i];
    }
  };
  if (temperature == 1.0) {
    fill(exp_neg_logit<false>);
  } else if (temperature == kSoftPolicyTemperature) {
    fill(exp_neg_logit<true>);
  } else {
    fill([temperature](std::int64_t delta) {
      return std::exp((-static_cast<double>(delta) / kLogitScale) / temperature);
    });
  }
  normalize_priors(weights, count, total, priors);
}

template <bool ValuePatterns, bool WithPolicy, bool PolicyPatterns, typename Tables>
inline void evaluate_leaf_impl(Bitboard player_one, Bitboard player_two, Player side_to_move,
                               int ply, int handicap_half_points,
                               const MctsNetParameters& parameters, const Tables& tables,
                               LeafEvaluation& out, double policy_temperature) noexcept {
  const Bitboard legal_moves = kBoardMask & ~(player_one | player_two);
  assert(legal_moves != 0);
  const bool is_p1 = side_to_move == Player::kOne;
  const Bitboard own = is_p1 ? player_one : player_two;
  const Bitboard opp = is_p1 ? player_two : player_one;
  const PiecesScore own_s = score_and_singletons(own);
  const PiecesScore opp_s = score_and_singletons(opp);
  const Score margin =
      (2 * (own_s.total - opp_s.total)) + (is_p1 ? -handicap_half_points : handicap_half_points);

  if constexpr (!ValuePatterns && !WithPolicy) {
    out.value_logit =
        compute_value_logit<false>(ply, margin, parameters, Bracket{}, 0, 0, RankedGains{},
                                   RankedGains{}, legal_moves, 0, nullptr);
    out.move_count = 0;
    return;
  }

  const Bracket lines = ValuePatterns ? bracket(kLineKnots, ply) : Bracket{};
  alignas(32) std::array<std::uint8_t, 64> own_gains{};
  alignas(32) std::array<std::uint8_t, 64> opp_gains{};
  PolicyLineOffsets policy_lines;
  const LineSums sums = scan_all_lines<ValuePatterns, true, PolicyPatterns>(
      own, opp, own_s.singletons, opp_s.singletons,
      ValuePatterns ? &tables.line[lines.lower] : nullptr, own_gains, opp_gains,
      PolicyPatterns ? &policy_lines : nullptr);

  std::size_t move_count = 0;
  if constexpr (WithPolicy) {
    const std::size_t phase = phase_of_ply(ply);
    const auto& sq_class = tables.square_class[phase];
    const Score own_w = parameters.own_gain[phase];
    const Score opp_w = parameters.opponent_gain[phase];
    [[maybe_unused]] const std::int16_t* policy_weights =
        PolicyPatterns ? tables.policy_line.data() + (phase * kPolicyLinePhaseSize) : nullptr;
    std::array<std::int32_t, kCellCount> logits;
    std::int32_t highest = std::numeric_limits<std::int32_t>::min();
    for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
      const int square = std::countr_zero(squares);
      const auto sq = static_cast<std::size_t>(square);
      const Score own_g = own_gains[sq] == 0 ? 1 : own_gains[sq];
      const Score opp_g = opp_gains[sq] == 0 ? 1 : opp_gains[sq];
      std::int32_t logit = sq_class[sq] + (own_w * own_g) + (opp_w * opp_g);
      if constexpr (PolicyPatterns) {
        logit += policy_line_sum(policy_weights, policy_lines, sq);
      }
      out.moves[move_count] = static_cast<std::uint8_t>(square);
      logits[move_count] = logit;
      highest = std::max(highest, logit);
      ++move_count;
    }
    leaf_priors(logits, move_count, highest, policy_temperature, out.priors);
  }
  out.move_count = move_count;

  if constexpr (ValuePatterns) {
    const int legal_count = kCellCount - ply;
    const RankedGains own_ranked = rank_gains_simd(own_gains, legal_moves, legal_count);
    const RankedGains opponent_ranked = rank_gains_simd(opp_gains, legal_moves, legal_count);
    const auto opp_best_sq = static_cast<std::size_t>(std::countr_zero(opponent_ranked.best_moves));
    const Score own_at_best = own_gains[opp_best_sq] == 0 ? 1 : own_gains[opp_best_sq];
    out.value_logit = compute_value_logit<true>(
        ply, margin, parameters, lines, sums.lo, sums.hi, own_ranked, opponent_ranked, legal_moves,
        own_at_best, &tables.gain[static_cast<std::size_t>(ply)]);
  } else {
    out.value_logit =
        compute_value_logit<false>(ply, margin, parameters, Bracket{}, 0, 0, RankedGains{},
                                   RankedGains{}, legal_moves, 0, nullptr);
  }
}

// mcts-v2's leaf, out of line, so that evaluate_leaf's code for mcts-v1 stays as it was.
template <typename Tables>
[[gnu::noinline]] void evaluate_leaf_with_policy_patterns(Bitboard player_one, Bitboard player_two,
                                                          Player side_to_move, int ply,
                                                          int handicap_half_points,
                                                          const MctsNetParameters& parameters,
                                                          const Tables& tables, LeafEvaluation& out,
                                                          double policy_temperature) noexcept {
  evaluate_leaf_impl<true, true, true>(player_one, player_two, side_to_move, ply,
                                       handicap_half_points, parameters, tables, out,
                                       policy_temperature);
}

// mcts-v3's leaf, out of line, keeping mcts-v0/v1/v2's code generation unchanged.
template <bool WithPolicy, typename Tables>
[[gnu::noinline]] void evaluate_leaf_v3(Bitboard player_one, Bitboard player_two,
                                        Player side_to_move, int ply, int handicap_half_points,
                                        const MctsNetParameters& parameters, const Tables& tables,
                                        LeafEvaluation& out, double policy_temperature) noexcept {
  const Bitboard legal_moves = kBoardMask & ~(player_one | player_two);
  assert(legal_moves != 0);
  const bool is_p1 = side_to_move == Player::kOne;
  const Bitboard own = is_p1 ? player_one : player_two;
  const Bitboard opp = is_p1 ? player_two : player_one;
  const PiecesScore own_s = score_and_singletons(own);
  const PiecesScore opp_s = score_and_singletons(opp);
  const Score margin =
      (2 * (own_s.total - opp_s.total)) + (is_p1 ? -handicap_half_points : handicap_half_points);

  alignas(32) std::array<std::uint8_t, 64> own_gains{};
  alignas(32) std::array<std::uint8_t, 64> opp_gains{};
  PolicyLineOffsets policy_lines;
  alignas(32) std::array<std::int16_t, kV3EmbeddingDim> acc{};
  static_cast<void>(scan_all_lines<false, true, WithPolicy, true>(
      own, opp, own_s.singletons, opp_s.singletons, static_cast<const void*>(nullptr), own_gains,
      opp_gains, WithPolicy ? &policy_lines : nullptr, &tables.v3->line_emb_by_pattern, &acc));

  minimax::SquareGains own_sq{};
  minimax::SquareGains opp_sq{};
  std::size_t move_count = 0;
  if constexpr (WithPolicy) {
    const std::size_t phase = phase_of_ply(ply);
    const auto& sq_class = tables.square_class[phase];
    const Score own_w = parameters.own_gain[phase];
    const Score opp_w = parameters.opponent_gain[phase];
    const std::int16_t* policy_weights = tables.policy_line.data() + (phase * kPolicyLinePhaseSize);
    std::array<std::int32_t, kCellCount> logits;
    std::int32_t highest = std::numeric_limits<std::int32_t>::min();
    for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
      const int square = std::countr_zero(squares);
      const auto sq = static_cast<std::size_t>(square);
      const std::uint8_t own_u8 = own_gains[sq] == 0 ? 1 : own_gains[sq];
      const std::uint8_t opp_u8 = opp_gains[sq] == 0 ? 1 : opp_gains[sq];
      own_sq[sq] = own_u8;
      opp_sq[sq] = opp_u8;
      const Score own_g = own_u8;
      const Score opp_g = opp_u8;
      const std::int32_t logit = sq_class[sq] + (own_w * own_g) + (opp_w * opp_g) +
                                 policy_line_sum(policy_weights, policy_lines, sq);
      out.moves[move_count] = static_cast<std::uint8_t>(square);
      logits[move_count] = logit;
      highest = std::max(highest, logit);
      ++move_count;
    }
    leaf_priors(logits, move_count, highest, policy_temperature, out.priors);
  } else {
    for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
      const auto sq = static_cast<std::size_t>(std::countr_zero(squares));
      own_sq[sq] = own_gains[sq] == 0 ? 1 : own_gains[sq];
      opp_sq[sq] = opp_gains[sq] == 0 ? 1 : opp_gains[sq];
    }
  }
  out.move_count = move_count;

  const int legal_count = kCellCount - ply;
  const RankedGains own_ranked = rank_gains_simd(own_gains, legal_moves, legal_count);
  const RankedGains opponent_ranked = rank_gains_simd(opp_gains, legal_moves, legal_count);
  const auto opp_best_sq = static_cast<std::size_t>(std::countr_zero(opponent_ranked.best_moves));
  const Score own_at_best = own_gains[opp_best_sq] == 0 ? 1 : own_gains[opp_best_sq];
  const minimax::RankingFeatures ranking = minimax::ranking_features(own_sq, opp_sq);
  alignas(32) V3BoardVector bx{};
  fill_v3_board_features(own_ranked, opponent_ranked, legal_moves, own_at_best, ranking, margin,
                         bx);
  out.value_logit = v3_mlp_forward_simd(*tables.v3, acc, bx, ply, margin);
}

// mcts-v4's leaf with its policy. Its value is mcts-v3's, whose first layer the policy residual
// reads, so the priors come after the value.
template <typename Tables>
[[gnu::noinline]] void evaluate_leaf_v4(Bitboard player_one, Bitboard player_two,
                                        Player side_to_move, int ply, int handicap_half_points,
                                        const MctsNetParameters& parameters, const Tables& tables,
                                        LeafEvaluation& out, double policy_temperature) noexcept {
  const Bitboard legal_moves = kBoardMask & ~(player_one | player_two);
  assert(legal_moves != 0);
  const bool is_p1 = side_to_move == Player::kOne;
  const Bitboard own = is_p1 ? player_one : player_two;
  const Bitboard opp = is_p1 ? player_two : player_one;
  const PiecesScore own_s = score_and_singletons(own);
  const PiecesScore opp_s = score_and_singletons(opp);
  const Score margin =
      (2 * (own_s.total - opp_s.total)) + (is_p1 ? -handicap_half_points : handicap_half_points);

  alignas(32) std::array<std::uint8_t, 64> own_gains{};
  alignas(32) std::array<std::uint8_t, 64> opp_gains{};
  PolicyLineOffsets policy_lines;
  alignas(32) std::array<std::int16_t, kV3EmbeddingDim> acc{};
  static_cast<void>(scan_all_lines<false, true, true, true, 1>(
      own, opp, own_s.singletons, opp_s.singletons, static_cast<const void*>(nullptr), own_gains,
      opp_gains, &policy_lines, &tables.v3->line_emb_by_pattern, &acc));

  minimax::SquareGains own_sq{};
  minimax::SquareGains opp_sq{};
  const std::size_t phase = phase_of_ply(ply);
  const auto& sq_class = tables.square_class[phase];
  const Score own_w = parameters.own_gain[phase];
  const Score opp_w = parameters.opponent_gain[phase];
  const std::int16_t* policy_weights = tables.policy_line.data() + (phase * kPolicyLinePhaseSize);
  std::array<std::int32_t, kCellCount> logits;
  std::size_t move_count = 0;
  for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
    const int square = std::countr_zero(squares);
    const auto sq = static_cast<std::size_t>(square);
    const std::uint8_t own_u8 = own_gains[sq] == 0 ? 1 : own_gains[sq];
    const std::uint8_t opp_u8 = opp_gains[sq] == 0 ? 1 : opp_gains[sq];
    own_sq[sq] = own_u8;
    opp_sq[sq] = opp_u8;
    const Score own_g = own_u8;
    const Score opp_g = opp_u8;
    logits[move_count] = sq_class[sq] + (own_w * own_g) + (opp_w * opp_g) +
                         policy_line_sum(policy_weights, policy_lines, sq);
    out.moves[move_count] = static_cast<std::uint8_t>(square);
    ++move_count;
  }
  out.move_count = move_count;

  const int legal_count = kCellCount - ply;
  const RankedGains own_ranked = rank_gains_simd(own_gains, legal_moves, legal_count);
  const RankedGains opponent_ranked = rank_gains_simd(opp_gains, legal_moves, legal_count);
  const auto opp_best_sq = static_cast<std::size_t>(std::countr_zero(opponent_ranked.best_moves));
  const Score own_at_best = own_gains[opp_best_sq] == 0 ? 1 : own_gains[opp_best_sq];
  const minimax::RankingFeatures ranking = minimax::ranking_features(own_sq, opp_sq);
  alignas(32) V3BoardVector bx{};
  fill_v3_board_features(own_ranked, opponent_ranked, legal_moves, own_at_best, ranking, margin,
                         bx);
  alignas(32) std::array<std::int16_t, kV3Hidden1> a1{};
  out.value_logit = v3_mlp_forward_simd(*tables.v3, acc, bx, ply, margin, a1.data());

  evaluate_residual(*tables.v4, a1.data(), phase, policy_lines,
                    std::span<const std::uint8_t>{out.moves.data(), move_count}, own_sq.data(),
                    opp_sq.data(), logits.data());
  std::int32_t highest = std::numeric_limits<std::int32_t>::min();
  for (std::size_t i = 0; i < move_count; ++i) {
    highest = std::max(highest, logits[i]);
  }
  leaf_priors(logits, move_count, highest, policy_temperature, out.priors);
}

}  // namespace

void MctsNet::evaluate_leaf(Bitboard player_one, Bitboard player_two, Player side_to_move, int ply,
                            int handicap_half_points, bool with_policy, LeafEvaluation& out,
                            double policy_temperature) const noexcept {
  if (tables_.v3 != nullptr) {
    if (with_policy) [[likely]] {
      if (tables_.v4 != nullptr) {
        evaluate_leaf_v4(player_one, player_two, side_to_move, ply, handicap_half_points,
                         parameters_, tables_, out, policy_temperature);
        return;
      }
      evaluate_leaf_v3<true>(player_one, player_two, side_to_move, ply, handicap_half_points,
                             parameters_, tables_, out, policy_temperature);
    } else {
      evaluate_leaf_v3<false>(player_one, player_two, side_to_move, ply, handicap_half_points,
                              parameters_, tables_, out, policy_temperature);
    }
    return;
  }
  if (parameters_.value_patterns.has_value()) {
    if (with_policy) [[likely]] {
      if (parameters_.policy_patterns.has_value()) {
        evaluate_leaf_with_policy_patterns(player_one, player_two, side_to_move, ply,
                                           handicap_half_points, parameters_, tables_, out,
                                           policy_temperature);
        return;
      }
      evaluate_leaf_impl<true, true, false>(player_one, player_two, side_to_move, ply,
                                            handicap_half_points, parameters_, tables_, out,
                                            policy_temperature);
    } else {
      evaluate_leaf_impl<true, false, false>(player_one, player_two, side_to_move, ply,
                                             handicap_half_points, parameters_, tables_, out,
                                             policy_temperature);
    }
  } else if (with_policy) {
    evaluate_leaf_impl<false, true, false>(player_one, player_two, side_to_move, ply,
                                           handicap_half_points, parameters_, tables_, out,
                                           policy_temperature);
  } else {
    evaluate_leaf_impl<false, false, false>(player_one, player_two, side_to_move, ply,
                                            handicap_half_points, parameters_, tables_, out,
                                            policy_temperature);
  }
}

namespace {

// mcts-v3's value logit straight from its parameters, and its first layer in `a1`.
[[nodiscard]] std::int32_t v3_value_portable(const ValueNnueParameters& nnue,
                                             const Position& position, int handicap_half_points,
                                             std::array<std::int16_t, kV3Hidden1>& a1) noexcept {
  const Bitboard legal_moves = position.legal_moves();
  assert(legal_moves != 0);
  const int ply = position.ply();
  const Player stm = position.side_to_move();
  const bool is_p1 = stm == Player::kOne;
  const Bitboard own = position.board().bits(stm);
  const Bitboard opp = position.board().bits(opponent(stm));
  const Score margin = side_to_move_margin(position, handicap_half_points);

  std::array<std::int16_t, kV3EmbeddingDim> acc{};
  for (const ScoringLine& line : kScoringLines) {
    int code = 0;
    int place_weight = 1;
    for (std::uint8_t i = 0; i < line.length; ++i) {
      const Bitboard bit = Bitboard{1} << line.cells[i];
      const int digit = (own & bit) != 0 ? 1 : ((opp & bit) != 0 ? 2 : 0);
      code += digit * place_weight;
      place_weight *= 3;
    }
    const std::size_t pattern = kFirstPatterns[line.length] + static_cast<std::size_t>(code);
    const std::size_t orbit_base = std::size_t{kLinePatternOrbits[pattern]} * kV3EmbeddingDim;
    for (std::size_t d = 0; d < kV3EmbeddingDim; ++d) {
      acc[d] = static_cast<std::int16_t>(acc[d] + nnue.line_emb[orbit_base + d]);
    }
  }

  alignas(32) std::array<std::uint8_t, 64> own_gains{};
  alignas(32) std::array<std::uint8_t, 64> opp_gains{};
  minimax::SquareGains own_sq{};
  minimax::SquareGains opp_sq{};
  for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
    const int square = std::countr_zero(squares);
    const auto sq = static_cast<std::size_t>(square);
    const ScoreByPlayer gains = position.score_gains_unchecked(square);
    const auto own_u8 = static_cast<std::uint8_t>(is_p1 ? gains.player_one : gains.player_two);
    const auto opp_u8 = static_cast<std::uint8_t>(is_p1 ? gains.player_two : gains.player_one);
    own_gains[sq] = own_u8;
    opp_gains[sq] = opp_u8;
    own_sq[sq] = own_u8;
    opp_sq[sq] = opp_u8;
  }
  const int legal_count = kCellCount - ply;
  const RankedGains own_ranked = rank_gains_simd(own_gains, legal_moves, legal_count);
  const RankedGains opponent_ranked = rank_gains_simd(opp_gains, legal_moves, legal_count);
  const auto opp_best_sq = static_cast<std::size_t>(std::countr_zero(opponent_ranked.best_moves));
  const minimax::RankingFeatures ranking = minimax::ranking_features_portable(own_sq, opp_sq);
  V3BoardVector bx{};
  fill_v3_board_features(own_ranked, opponent_ranked, legal_moves, own_gains[opp_best_sq], ranking,
                         margin, bx);

  // Portable MLP directly from ValueNnueParameters (independent of V3Tables).
  const std::size_t b1_base = static_cast<std::size_t>(ply) * kV3Hidden1;
  for (std::size_t u = 0; u < kV3Hidden1; ++u) {
    std::int32_t hl = 0;
    for (std::size_t d = 0; d < kV3EmbeddingDim; ++d) {
      hl += std::int32_t{acc[d]} * std::int32_t{nnue.w1_line[(u * kV3EmbeddingDim) + d]};
    }
    std::int32_t hb = 0;
    for (std::size_t f = 0; f < kV3BoardFeatureCount; ++f) {
      hb += std::int32_t{bx[f]} * std::int32_t{nnue.w1_board[(u * kV3BoardFeatureCount) + f]};
    }
    const std::int32_t pre = ((hl + 64) >> 7) + hb + nnue.b1_ply[b1_base + u];
    const std::int32_t c = std::clamp((pre + 8) >> 4, 0, 256);
    a1[u] = static_cast<std::int16_t>(((c * c) + 128) >> 8);
  }
  std::array<std::int16_t, kV3Hidden2> a2{};
  for (std::size_t u = 0; u < kV3Hidden2; ++u) {
    std::int32_t pre = nnue.b2[u];
    for (std::size_t k = 0; k < kV3Hidden1; ++k) {
      pre += std::int32_t{a1[k]} * std::int32_t{nnue.w2[(u * kV3Hidden1) + k]};
    }
    const std::int32_t c = std::clamp((pre + 512) >> 10, 0, 256);
    a2[u] = static_cast<std::int16_t>(((c * c) + 128) >> 8);
  }
  std::int32_t out = nnue.b3;
  for (std::size_t k = 0; k < kV3Hidden2; ++k) {
    out += std::int32_t{a2[k]} * std::int32_t{nnue.w3[k]};
  }
  const std::int32_t logit_mlp = (out + 128) >> 8;
  const std::int32_t skip = ((std::int32_t{margin} * std::int32_t{nnue.margin_slope}) + 16) >> 5;
  return logit_mlp + skip;
}

}  // namespace

std::int32_t evaluate_v3_value_portable(const MctsNet& net, const Position& position,
                                        int handicap_half_points) noexcept {
  assert(net.parameters().value_nnue.has_value());
  assert(std::abs(handicap_half_points) <= kLargestNetHandicapHalfPoints);
  if (!net.parameters().value_nnue.has_value()) {
    return 0;
  }
  std::array<std::int16_t, kV3Hidden1> a1{};
  return v3_value_portable(*net.parameters().value_nnue, position, handicap_half_points, a1);
}

std::array<std::int32_t, kCellCount> evaluate_v4_policy_portable(
    const MctsNet& net, const Position& position, int handicap_half_points) noexcept {
  const MctsNetParameters& parameters = net.parameters();
  assert(parameters.policy_residual.has_value() && parameters.value_nnue.has_value() &&
         parameters.policy_patterns.has_value());
  assert(std::abs(handicap_half_points) <= kLargestNetHandicapHalfPoints);
  std::array<std::int32_t, kCellCount> logits{};
  if (!parameters.policy_residual.has_value() || !parameters.value_nnue.has_value() ||
      !parameters.policy_patterns.has_value()) {
    return logits;
  }
  std::array<std::int16_t, kV3Hidden1> a1{};
  static_cast<void>(v3_value_portable(*parameters.value_nnue, position, handicap_half_points, a1));
  const PolicyResidualParameters& residual = *parameters.policy_residual;
  const std::vector<std::int16_t>& policy_line = parameters.policy_patterns->line;

  const std::size_t phase = phase_of_ply(position.ply());
  const Player stm = position.side_to_move();
  const bool is_p1 = stm == Player::kOne;
  const Bitboard own = position.board().bits(stm);
  const Bitboard opp = position.board().bits(opponent(stm));
  const std::vector<std::uint16_t> classes = policy_line_classes();
  std::array<std::vector<std::size_t>, kCellCount> line_classes;
  for (const ScoringLine& line : kScoringLines) {
    int code = 0;
    int place_weight = 1;
    for (std::uint8_t i = 0; i < line.length; ++i) {
      const Bitboard bit = Bitboard{1} << line.cells[i];
      code += ((own & bit) != 0 ? 1 : ((opp & bit) != 0 ? 2 : 0)) * place_weight;
      place_weight *= 3;
    }
    const std::size_t pattern = kFirstPatterns[line.length] + static_cast<std::size_t>(code);
    for (std::uint8_t i = 0; i < line.length; ++i) {
      const std::uint16_t line_class = classes[(pattern * kBoardSize) + i];
      if (line_class != kPolicyLineClassCount) {
        line_classes[line.cells[i]].push_back(line_class);
      }
    }
  }

  std::array<std::int32_t, kV4PolicyHidden> context{};
  for (std::size_t u = 0; u < kV4PolicyHidden; ++u) {
    std::int32_t dot = 0;
    for (std::size_t k = 0; k < kV3Hidden1; ++k) {
      dot += std::int32_t{a1[k]} * std::int32_t{residual.context[(u * kV3Hidden1) + k]};
    }
    context[u] = std::clamp((dot + 128) >> 8, -kV4ContextLimit, kV4ContextLimit);
  }
  MoveActivations hidden{};
  for (Bitboard squares = position.legal_moves(); squares != 0; squares &= squares - 1) {
    const int square = std::countr_zero(squares);
    const auto sq = static_cast<std::size_t>(square);
    const ScoreByPlayer gains = position.score_gains_unchecked(square);
    const std::int32_t own_gain = is_p1 ? gains.player_one : gains.player_two;
    const std::int32_t opponent_gain = is_p1 ? gains.player_two : gains.player_one;
    const std::size_t square_class = (phase * kSquareClassCount) + kSquareClasses[sq];
    std::int32_t logit = parameters.square_class[square_class] +
                         (parameters.own_gain[phase] * own_gain) +
                         (parameters.opponent_gain[phase] * opponent_gain);
    for (const std::size_t line_class : line_classes[sq]) {
      logit += policy_line[(phase * kPolicyLineClassCount) + line_class];
    }
    std::int32_t sum = 0;
    for (std::size_t u = 0; u < kV4PolicyHidden; ++u) {
      std::int32_t pre = residual.base[(square_class * kV4PolicyHidden) + u] + context[u] +
                         (residual.own_gain[u] * std::min(own_gain, kV4GainCap)) +
                         (residual.opponent_gain[u] * std::min(opponent_gain, kV4GainCap));
      for (const std::size_t line_class : line_classes[sq]) {
        pre += residual.rows[(line_class * kV4PolicyHidden) + u] * (1 << kV4RowShift);
      }
      const std::int32_t c = std::clamp(pre, 0, 255);
      hidden[sq][u] = static_cast<std::uint8_t>((c * c) >> 8);
      sum += hidden[sq][u] * residual.out[u];
    }
    logits[sq] = logit + ((sum + 128) >> 8);
  }
  if (parameters.policy_mix.has_value()) {
    const auto& mix = *parameters.policy_mix;
    // Directly sum the neighbors' activations before projection. This checks the
    // packed weights, line indices and self-subtraction of the fast evaluation.
    for (Bitboard squares = position.legal_moves(); squares != 0; squares &= squares - 1) {
      const int square = std::countr_zero(squares);
      const auto sq = static_cast<std::size_t>(square);
      std::array<std::int32_t, kV4PolicyHidden> neighbors{};
      for (Bitboard rest = position.legal_moves(); rest != 0; rest &= rest - 1) {
        const int other = std::countr_zero(rest);
        const int dr = std::abs((square / kBoardSize) - (other / kBoardSize));
        const int dc = std::abs((square % kBoardSize) - (other % kBoardSize));
        if (other != square && (dr == 0 || dc == 0 || dr == dc)) {
          for (std::size_t j = 0; j < neighbors.size(); ++j) {
            neighbors[j] += hidden[static_cast<std::size_t>(other)][j];
          }
        }
      }
      std::int32_t dot = 0;
      for (std::size_t u = 0; u < kV5Hidden; ++u) {
        std::int32_t total = 0;
        for (std::size_t j = 0; j < neighbors.size(); ++j) {
          const std::size_t offset = (u * kV5Inputs) + j;
          total += 8 * hidden[sq][j] * mix.matrix[offset];
          total += neighbors[j] * mix.matrix[offset + kV4PolicyHidden];
        }
        const auto c = std::clamp(mix.bias[u] + ((total + 256) >> 9), 0, 255);
        dot += ((c * c) >> 8) * mix.out[u];
      }
      logits[sq] += (dot + 128) >> 8;
    }
  }
  return logits;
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
        exp_neg_logit(std::int64_t{highest} - std::int64_t{output.policy_logits[square]});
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
  return 1.0 / (1.0 + exp_neg_logit(std::int64_t{value_logit}));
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
  const bool policy_mix = header->design == kMctsV5Design;
  const bool policy_residual = policy_mix || header->design == kMctsV4Design;
  const bool value_nnue = policy_residual || header->design == kMctsV3Design;
  const bool policy_patterns = header->design == kMctsV2Design;
  const bool value_patterns = policy_patterns || header->design == kMctsV1Design;
  const std::span<const std::uint32_t> table_sizes =
      policy_mix        ? std::span<const std::uint32_t>{kV5TableSizes}
      : policy_residual ? std::span<const std::uint32_t>{kV4TableSizes}
      : value_nnue      ? std::span<const std::uint32_t>{kV3TableSizes}
      : policy_patterns ? std::span<const std::uint32_t>{kV2TableSizes}
      : value_patterns  ? std::span<const std::uint32_t>{kV1TableSizes}
                        : std::span<const std::uint32_t>{kV0TableSizes};
  if (!std::ranges::equal(header->table_sizes, table_sizes)) {
    return Failure{"net table sizes do not match design " + header->design};
  }

  const std::span<const std::uint8_t> body = minimax::net_container::body(bytes);
  Reader reader{body};
  static_cast<void>(reader.take(header->header_bytes));
  MctsNetParameters parameters =
      read_parameters(reader, value_patterns, policy_patterns, value_nnue, policy_residual);
  if (policy_mix) {
    PolicyMixParameters& mix = parameters.policy_mix.emplace();
    for (auto& v : mix.matrix) {
      v = reader.i16();
    }
    for (auto& v : mix.bias) {
      v = reader.i16();
    }
    for (auto& v : mix.out) {
      v = reader.i16();
    }
  }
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
  const bool policy_mix = parameters.policy_mix.has_value();
  const bool policy_residual = parameters.policy_residual.has_value();
  const bool value_nnue = parameters.value_nnue.has_value();
  const bool value_patterns = parameters.value_patterns.has_value();
  const bool policy_patterns = parameters.policy_patterns.has_value();
  const std::string_view design = policy_mix        ? kMctsV5Design
                                  : policy_residual ? kMctsV4Design
                                  : value_nnue      ? kMctsV3Design
                                  : policy_patterns ? kMctsV2Design
                                  : value_patterns  ? kMctsV1Design
                                                    : kMctsV0Design;
  const std::span<const std::uint32_t> table_sizes =
      policy_mix        ? std::span<const std::uint32_t>{kV5TableSizes}
      : policy_residual ? std::span<const std::uint32_t>{kV4TableSizes}
      : value_nnue      ? std::span<const std::uint32_t>{kV3TableSizes}
      : policy_patterns ? std::span<const std::uint32_t>{kV2TableSizes}
      : value_patterns  ? std::span<const std::uint32_t>{kV1TableSizes}
                        : std::span<const std::uint32_t>{kV0TableSizes};
  if (policy_mix && !policy_residual) {
    throw minimax::NetError{"an mcts-v5 net needs the policy residual"};
  }
  if (policy_residual && !value_nnue) {
    throw minimax::NetError{"an mcts-v4 net needs mcts-v3's NNUE value weights"};
  }
  minimax::net_container::write_header(
      writer, design, static_cast<std::uint32_t>(kLogitFractionalBits), table_sizes, metadata);
  for (const std::int16_t value : parameters.square_class) {
    writer.i16(value);
  }
  for (const std::int16_t value : parameters.own_gain) {
    writer.i16(value);
  }
  for (const std::int16_t value : parameters.opponent_gain) {
    writer.i16(value);
  }
  if (value_nnue) {
    if (policy_patterns) {
      for (const std::int16_t value : parameters.policy_patterns->line) {
        writer.i16(value);
      }
    } else {
      for (std::size_t i = 0; i < kPolicyLineWeightCount; ++i) {
        writer.i16(0);
      }
    }
    const ValueNnueParameters& nnue = *parameters.value_nnue;
    for (const std::int16_t value : nnue.line_emb) {
      writer.i16(value);
    }
    for (const std::int16_t value : nnue.w1_line) {
      writer.i16(value);
    }
    for (const std::int16_t value : nnue.w1_board) {
      writer.i16(value);
    }
    for (const std::int32_t value : nnue.b1_ply) {
      writer.i32(value);
    }
    for (const std::int16_t value : nnue.w2) {
      writer.i16(value);
    }
    for (const std::int32_t value : nnue.b2) {
      writer.i32(value);
    }
    for (const std::int16_t value : nnue.w3) {
      writer.i16(value);
    }
    writer.i32(nnue.b3);
    writer.i16(nnue.margin_slope);
    if (policy_residual) {
      const PolicyResidualParameters& residual = *parameters.policy_residual;
      for (const std::int8_t value : residual.rows) {
        writer.u8(static_cast<std::uint8_t>(value));
      }
      for (const std::int16_t value : residual.base) {
        writer.i16(value);
      }
      for (const std::int16_t value : residual.own_gain) {
        writer.i16(value);
      }
      for (const std::int16_t value : residual.opponent_gain) {
        writer.i16(value);
      }
      for (const std::int16_t value : residual.context) {
        writer.i16(value);
      }
      for (const std::int16_t value : residual.out) {
        writer.i16(value);
      }
      if (policy_mix) {
        for (const auto v : parameters.policy_mix->matrix) {
          writer.i16(v);
        }
        for (const auto v : parameters.policy_mix->bias) {
          writer.i16(v);
        }
        for (const auto v : parameters.policy_mix->out) {
          writer.i16(v);
        }
      }
    }
    return minimax::net_container::finish(writer, metadata);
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
  if (policy_patterns) {
    for (const std::int16_t value : parameters.policy_patterns->line) {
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
