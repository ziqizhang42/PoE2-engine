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

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#include "poe2/mcts/built_in_net_bytes.hpp"
#include "poe2/minimax/net_container.hpp"
#include "poe2/symmetry.hpp"

namespace poe2::mcts {

namespace {

using Failure = std::unexpected<std::string>;
using minimax::net_container::Reader;
using minimax::net_container::Writer;

constexpr std::array<std::string_view, 3> kSupportedDesigns{
    {kMctsV0Design, kMctsV1Design, kMctsV2Design}};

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
                                                bool policy_patterns) noexcept {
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
  if (policy_patterns) {
    for (std::int16_t& value : parameters.policy_patterns.emplace().line) {
      value = reader.i16();
    }
  }
  return parameters;
}

// Returns why these parameters cannot make a net, or an empty string.
[[nodiscard]] std::string contents_error(const MctsNetParameters& parameters) {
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

// Exact lookup table of std::exp(-delta / kLogitScale) for delta in [0, kExpNegTableSize),
// initialized once with std::exp so every entry matches it bit-for-bit on this platform.
constexpr std::size_t kExpNegTableSize = 4096;

[[nodiscard]] const std::array<double, kExpNegTableSize>& exp_neg_table() noexcept {
  static const std::array<double, kExpNegTableSize> table = [] {
    std::array<double, kExpNegTableSize> values{};
    for (std::size_t delta = 0; delta < kExpNegTableSize; ++delta) {
      values[delta] = std::exp(-static_cast<double>(delta) / kLogitScale);
    }
    return values;
  }();
  return table;
}

[[nodiscard]] inline double exp_neg_logit(std::int64_t delta) noexcept {
  if (delta >= 0 && delta < static_cast<std::int64_t>(kExpNegTableSize)) [[likely]] {
    return exp_neg_table()[static_cast<std::size_t>(delta)];
  }
  return std::exp(-static_cast<double>(delta) / kLogitScale);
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
// make_scan_lines.
template <bool ValuePatterns, bool NeedGains, bool PolicyPatterns = false, typename LineWeights>
[[nodiscard, gnu::always_inline]] inline LineSums scan_all_lines(
    Bitboard own, Bitboard opp, Bitboard own_singletons, Bitboard opp_singletons,
    const LineWeights* line_weights, std::array<std::uint8_t, 64>& own_gains,
    std::array<std::uint8_t, 64>& opp_gains, PolicyLineOffsets* policy_lines = nullptr) noexcept {
  LineSums sums;
  const Bitboard occupied = own | opp;
  [[maybe_unused]] std::size_t line_index = 0;
  if constexpr (PolicyPatterns) {
    (*policy_lines)[kPolicyLineSlots - 1] = kZeroPolicyLineOffset;
  }

  const auto process = [&]<typename Extract>(int start, int stride, int length,
                                             Bitboard occ_line_nonzero,
                                             Extract&& extract) noexcept {
    if (occ_line_nonzero == 0) {
      if constexpr (ValuePatterns) {
        const auto pair = (*line_weights)[kFirstPatterns[static_cast<std::size_t>(length)]];
        sums.lo += pair.lower;
        sums.hi += pair.upper;
      }
      if constexpr (PolicyPatterns) {
        (*policy_lines)[line_index++] = static_cast<std::uint16_t>(
            kFirstPatterns[static_cast<std::size_t>(length)] * kBoardSize);
      }
      return;
    }
    const unsigned m_own = extract(own);
    const unsigned m_opp = extract(opp);
    if constexpr (ValuePatterns || PolicyPatterns) {
      const std::size_t pattern = kFirstPatterns[static_cast<std::size_t>(length)] +
                                  kBitsToTernary[m_own] + (2U * kBitsToTernary[m_opp]);
      if constexpr (ValuePatterns) {
        const auto pair = (*line_weights)[pattern];
        sums.lo += pair.lower;
        sums.hi += pair.upper;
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
}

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
  const bool value_patterns = parameters_.value_patterns.has_value();
  const bool policy_patterns = parameters_.policy_patterns.has_value();
  for (std::size_t index = 0; index < positions.size(); ++index) {
    const Position& position = positions[index];
    const Bitboard legal_moves = position.legal_moves();
    assert(legal_moves != 0);
    const int ply = position.ply();
    const std::size_t phase = phase_of_ply(ply);
    const Player stm = position.side_to_move();
    const Bitboard own = position.board().bits(stm);
    const Bitboard opp = position.board().bits(opponent(stm));
    const Score margin = side_to_move_margin(position, handicap_half_points);

    NetOutput output;
    const auto& sq_class = tables_.square_class[phase];
    const Score own_w = parameters_.own_gain[phase];
    const Score opp_w = parameters_.opponent_gain[phase];
    const bool is_p1 = stm == Player::kOne;
    const auto with_value_patterns = [&]<bool PolicyPatterns>() {
      const Bracket lines = bracket(kLineKnots, ply);
      alignas(32) std::array<std::uint8_t, 64> own_gains{};
      alignas(32) std::array<std::uint8_t, 64> opp_gains{};
      PolicyLineOffsets policy_lines;
      const LineSums sums = scan_all_lines<true, false, PolicyPatterns>(
          own, opp, 0, 0, &tables_.line[lines.lower], own_gains, opp_gains,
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
              tables_.policy_line.data() + (phase * kPolicyLinePhaseSize), policy_lines, sq);
        }
      }
      const int legal_count = kCellCount - ply;
      const RankedGains own_ranked = rank_gains_simd(own_gains, legal_moves, legal_count);
      const RankedGains opponent_ranked = rank_gains_simd(opp_gains, legal_moves, legal_count);
      const auto opp_best_sq =
          static_cast<std::size_t>(std::countr_zero(opponent_ranked.best_moves));
      output.value_logit = compute_value_logit<true>(
          ply, margin, parameters_, lines, sums.lo, sums.hi, own_ranked, opponent_ranked,
          legal_moves, own_gains[opp_best_sq], &tables_.gain[static_cast<std::size_t>(ply)]);
    };
    if (policy_patterns) {
      with_value_patterns.template operator()<true>();
    } else if (value_patterns) {
      with_value_patterns.template operator()<false>();
    } else {
      for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
        const int square = std::countr_zero(squares);
        const auto sq = static_cast<std::size_t>(square);
        const ScoreByPlayer gains = position.score_gains_unchecked(square);
        const Score own_g = is_p1 ? gains.player_one : gains.player_two;
        const Score opp_g = is_p1 ? gains.player_two : gains.player_one;
        output.policy_logits[sq] = sq_class[sq] + (own_w * own_g) + (opp_w * opp_g);
      }
      output.value_logit =
          compute_value_logit<false>(ply, margin, parameters_, Bracket{}, 0, 0, RankedGains{},
                                     RankedGains{}, legal_moves, 0, nullptr);
    }
    outputs[index] = output;
  }
}

namespace {

template <bool ValuePatterns, bool WithPolicy, bool PolicyPatterns, typename Tables>
inline void evaluate_leaf_impl(Bitboard player_one, Bitboard player_two, Player side_to_move,
                               int ply, int handicap_half_points,
                               const MctsNetParameters& parameters, const Tables& tables,
                               LeafEvaluation& out) noexcept {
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
    std::array<double, kCellCount> weights;
    double total = 0.0;
    for (std::size_t i = 0; i < move_count; ++i) {
      const double w = exp_neg_logit(std::int64_t{highest} - std::int64_t{logits[i]});
      weights[i] = w;
      total += w;
    }
    normalize_priors(weights, move_count, total, out.priors);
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
                                                          const Tables& tables,
                                                          LeafEvaluation& out) noexcept {
  evaluate_leaf_impl<true, true, true>(player_one, player_two, side_to_move, ply,
                                       handicap_half_points, parameters, tables, out);
}

}  // namespace

void MctsNet::evaluate_leaf(Bitboard player_one, Bitboard player_two, Player side_to_move, int ply,
                            int handicap_half_points, bool with_policy,
                            LeafEvaluation& out) const noexcept {
  if (parameters_.value_patterns.has_value()) {
    if (with_policy) [[likely]] {
      if (parameters_.policy_patterns.has_value()) {
        evaluate_leaf_with_policy_patterns(player_one, player_two, side_to_move, ply,
                                           handicap_half_points, parameters_, tables_, out);
        return;
      }
      evaluate_leaf_impl<true, true, false>(player_one, player_two, side_to_move, ply,
                                            handicap_half_points, parameters_, tables_, out);
    } else {
      evaluate_leaf_impl<true, false, false>(player_one, player_two, side_to_move, ply,
                                             handicap_half_points, parameters_, tables_, out);
    }
  } else if (with_policy) {
    evaluate_leaf_impl<false, true, false>(player_one, player_two, side_to_move, ply,
                                           handicap_half_points, parameters_, tables_, out);
  } else {
    evaluate_leaf_impl<false, false, false>(player_one, player_two, side_to_move, ply,
                                            handicap_half_points, parameters_, tables_, out);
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
  const bool policy_patterns = header->design == kMctsV2Design;
  const bool value_patterns = policy_patterns || header->design == kMctsV1Design;
  const std::span<const std::uint32_t> table_sizes =
      policy_patterns  ? std::span<const std::uint32_t>{kV2TableSizes}
      : value_patterns ? std::span<const std::uint32_t>{kV1TableSizes}
                       : std::span<const std::uint32_t>{kV0TableSizes};
  if (!std::ranges::equal(header->table_sizes, table_sizes)) {
    return Failure{"net table sizes do not match design " + header->design};
  }

  const std::span<const std::uint8_t> body = minimax::net_container::body(bytes);
  Reader reader{body};
  static_cast<void>(reader.take(header->header_bytes));
  const MctsNetParameters parameters = read_parameters(reader, value_patterns, policy_patterns);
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
  const bool policy_patterns = parameters.policy_patterns.has_value();
  const std::string_view design = policy_patterns  ? kMctsV2Design
                                  : value_patterns ? kMctsV1Design
                                                   : kMctsV0Design;
  const std::span<const std::uint32_t> table_sizes =
      policy_patterns  ? std::span<const std::uint32_t>{kV2TableSizes}
      : value_patterns ? std::span<const std::uint32_t>{kV1TableSizes}
                       : std::span<const std::uint32_t>{kV0TableSizes};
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
