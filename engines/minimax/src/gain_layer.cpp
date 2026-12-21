#include "poe2/minimax/gain_layer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "pattern_gain_layout.hpp"
#include "poe2/minimax/evaluation.hpp"

// Each vector path computes exactly what its portable twin computes. The 512-bit paths need
// 512-bit registers with 16-bit lanes; the 128-bit paths need SSE4.1.
#if defined(POE2_GAIN_LAYER_512_BIT)
#include <immintrin.h>
#endif
#if defined(POE2_GAIN_LAYER_128_BIT)
#include <smmintrin.h>
#endif

namespace poe2::minimax {

namespace {

constexpr std::size_t kRankedSquares = 8;
constexpr std::size_t kSwingFeatures = 6;
constexpr std::array<std::size_t, 3> kRankingDepths{{4, 6, 8}};
static_assert(kSwingFeatures + 2 * kRankingDepths.size() == kRankingFeatureCount);

constexpr std::size_t kGainPairs = GainLayerTables::kGainPairCount;
constexpr std::size_t kRankingPairs = GainLayerTables::kRankingPairCount;
// A unit's sum counts 2^-10 and an output weight 2^-12, so their product counts 2^-22.
constexpr std::int64_t kResidualDivisor =
    std::int64_t{1} << (kGainLayerWeightBits + kGainLayerOutputBits - kPatternGainFractionalBits);

[[nodiscard]] std::int64_t residual_of(std::int64_t weighted_units) noexcept {
  return pattern_gain::rounded_divide(weighted_units, kResidualDivisor);
}

// Put the swing above the player's gain. Occupied squares and missing
// ranks both have key zero and contribute nothing.
template <int kGainBits, typename Gains>
[[nodiscard]] RankingFeatures rank_squares(const Gains& own, const Gains& opponent) noexcept {
  std::array<std::int32_t, kRankedSquares> largest{};
  for (std::size_t square = 0; square < own.size(); ++square) {
    std::int32_t sinking = ((own[square] + opponent[square]) << kGainBits) | own[square];
    for (std::int32_t& key : largest) {
      const std::int32_t larger = std::max(key, sinking);
      sinking = std::min(key, sinking);
      key = larger;
    }
  }
  std::array<int, kRankedSquares> swing{};
  std::array<int, kRankedSquares> taken{};
  for (std::size_t rank = 0; rank < kRankedSquares; ++rank) {
    const int own_gain = largest[rank] & ((1 << kGainBits) - 1);
    swing[rank] = largest[rank] >> kGainBits;
    // On odd ranks the opponent takes the square: minus its gain.
    taken[rank] = rank % 2 == 0 ? own_gain : own_gain - swing[rank];
  }
  RankingFeatures features{};
  std::size_t feature = 0;
  for (std::size_t rank = 0; rank < kSwingFeatures; ++rank) {
    features[feature++] = static_cast<std::int16_t>(swing[rank]);
  }
  for (const std::size_t depth : kRankingDepths) {
    int gains = 0;
    int swings = 0;
    for (std::size_t rank = 0; rank < depth; ++rank) {
      gains += taken[rank];
      swings += rank % 2 == 0 ? swing[rank] : -swing[rank];
    }
    features[feature++] = static_cast<std::int16_t>(gains);
    features[feature++] = static_cast<std::int16_t>(swings);
  }
  return features;
}

using PotentialFeatures = std::array<std::int16_t, kPotentialFeatureCount>;
using BlendedGains = std::array<std::uint16_t, kCellCount>;
using PotentialTable = GainLayerTables::PotentialTable;
static_assert(kMaximumBlendedGain < (1 << 10));

[[nodiscard]] PotentialFeatures potential_features(const PotentialTable& table,
                                                   const LinePatternCodes& patterns,
                                                   const SquareGains& own,
                                                   const SquareGains& opponent) noexcept {
  BlendedGains first{}, second{};
  for (std::size_t square = 0; square < first.size(); ++square) {
    int a = 0;
    int b = 0;
    for (const auto& entry : pattern_gain::kCellLineContributions[square].values) {
      const auto& sides = table.lines[patterns[entry.line]].sides[entry.offset];
      a += sides[0];
      b += sides[1];
    }
    first[square] = static_cast<std::uint16_t>(own[square] + (3 * a + 2) / 4);
    second[square] = static_cast<std::uint16_t>(opponent[square] + (3 * b + 2) / 4);
  }
  PotentialFeatures result{};
  const auto ranking = rank_squares<10>(first, second);
  std::copy(ranking.begin(), ranking.end(), result.begin());
  const auto peaks = [&](const BlendedGains& gains, std::size_t offset) {
    std::uint16_t best = 0, next = 0;
    for (const auto gain : gains) {
      next = std::max(next, std::min(gain, best));
      best = std::max(best, gain);
    }
    result[offset] = static_cast<std::int16_t>(best);
    result[offset + 1] = static_cast<std::int16_t>(next);
  };
  peaks(first, kRankingFeatureCount);
  peaks(second, kRankingFeatureCount + 2);
  return result;
}

#if defined(POE2_GAIN_LAYER_512_BIT)
// NOLINTBEGIN(portability-simd-intrinsics): the portable twins are the portable code.

// The ranking sorts 16-bit keys, eight to a 128-bit lane. A step of the sorting network brings
// every key its partner with a byte shuffle; these are the shuffles' word orders.
constexpr std::array<std::uint8_t, 16> word_shuffle(std::array<int, 8> order) noexcept {
  std::array<std::uint8_t, 16> bytes{};
  for (std::size_t word = 0; word < order.size(); ++word) {
    bytes[2 * word] = static_cast<std::uint8_t>(2 * order[word]);
    bytes[2 * word + 1] = static_cast<std::uint8_t>(2 * order[word] + 1);
  }
  return bytes;
}
constexpr auto kSwapNeighbors = word_shuffle({1, 0, 3, 2, 5, 4, 7, 6});
constexpr auto kSwapPairs = word_shuffle({2, 3, 0, 1, 6, 7, 4, 5});
constexpr auto kSwapHalves = word_shuffle({4, 5, 6, 7, 0, 1, 2, 3});
constexpr auto kReverseFours = word_shuffle({3, 2, 1, 0, 7, 6, 5, 4});
constexpr auto kReverseEight = word_shuffle({7, 6, 5, 4, 3, 2, 1, 0});
// The places of a lane that keep the larger key of each pair when the lane is sorted largest
// first; the other places keep it when the lane is sorted smallest first.
constexpr std::uint32_t kLargerOfNeighbors = 0x55;
constexpr std::uint32_t kLargerOfPairs = 0x33;
constexpr std::uint32_t kLargerOfHalves = 0x0F;

// `falling` has a bit for each of the four lanes that is sorted largest first.
[[nodiscard]] constexpr __mmask32 lanes_mask(std::uint32_t larger, std::uint32_t falling) noexcept {
  std::uint32_t mask = 0;
  for (std::uint32_t lane = 0; lane < 4; ++lane) {
    mask |= ((falling >> lane & 1U) != 0 ? larger : ~larger & 0xFFU) << (8 * lane);
  }
  return mask;
}

[[nodiscard]] inline __m512i exchange(__m512i keys, const std::array<std::uint8_t, 16>& shuffle,
                                      __mmask32 larger) noexcept {
  const __m512i control =
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(shuffle.data())));
  const __m512i partner = _mm512_shuffle_epi8(keys, control);
  return _mm512_mask_max_epu16(_mm512_min_epu16(keys, partner), larger, keys, partner);
}

[[nodiscard]] inline __m128i exchange(__m128i keys, const std::array<std::uint8_t, 16>& shuffle,
                                      std::uint32_t larger) noexcept {
  const __m128i control = _mm_loadu_si128(reinterpret_cast<const __m128i*>(shuffle.data()));
  const __m128i partner = _mm_shuffle_epi8(keys, control);
  return _mm_mask_max_epu16(_mm_min_epu16(keys, partner), static_cast<__mmask8>(larger), keys,
                            partner);
}

// The eight largest of a register's 32 keys in its first lane, largest first when `falling`.
// The four lanes are sorted in alternating directions, so the lane-wise larger of two
// neighbors is a bitonic sequence of their eight largest, which three more steps sort.
[[nodiscard]] inline __m128i largest_eight_of_32(__m512i keys, bool falling) noexcept {
  constexpr std::uint32_t kSortLanes = 0b1001;
  keys = exchange(keys, kSwapNeighbors, lanes_mask(kLargerOfNeighbors, kSortLanes));
  keys = exchange(keys, kReverseFours, lanes_mask(kLargerOfPairs, kSortLanes));
  keys = exchange(keys, kSwapNeighbors, lanes_mask(kLargerOfNeighbors, kSortLanes));
  keys = exchange(keys, kReverseEight, lanes_mask(kLargerOfHalves, kSortLanes));
  keys = exchange(keys, kSwapPairs, lanes_mask(kLargerOfPairs, kSortLanes));
  keys = exchange(keys, kSwapNeighbors, lanes_mask(kLargerOfNeighbors, kSortLanes));
  constexpr std::uint32_t kMergeLanes = 0b0001;
  keys = _mm512_max_epu16(keys, _mm512_shuffle_i64x2(keys, keys, _MM_SHUFFLE(3, 3, 1, 1)));
  keys = exchange(keys, kSwapHalves, lanes_mask(kLargerOfHalves, kMergeLanes));
  keys = exchange(keys, kSwapPairs, lanes_mask(kLargerOfPairs, kMergeLanes));
  keys = exchange(keys, kSwapNeighbors, lanes_mask(kLargerOfNeighbors, kMergeLanes));
  __m128i top = _mm_max_epu16(_mm512_castsi512_si128(keys), _mm512_extracti32x4_epi32(keys, 2));
  const std::uint32_t rising = falling ? 0U : 0xFFU;
  top = exchange(top, kSwapHalves, kLargerOfHalves ^ rising);
  top = exchange(top, kSwapPairs, kLargerOfPairs ^ rising);
  return exchange(top, kSwapNeighbors, kLargerOfNeighbors ^ rising);
}

// The ranking features as 16-bit values, two to a 32-bit lane, from keys of 16 bits: a
// square's swing above its own gain. Returns false if a swing does not fit in eight bits.
[[nodiscard]] inline bool ranking_pairs(const SquareGains& own, const SquareGains& opponent,
                                        __m256i& pairs) noexcept {
  static_assert(kCellCount == 49);
  constexpr __mmask32 kLastSquares = 0x1FFFF;
  const std::uint8_t* mine = own.data();
  const std::uint8_t* theirs = opponent.data();
  const __m512i own_low =
      _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mine)));
  const __m512i own_high = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(kLastSquares, mine + 32));
  const __m512i swing_low = _mm512_add_epi16(
      own_low, _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(theirs))));
  const __m512i swing_high = _mm512_add_epi16(
      own_high, _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(kLastSquares, theirs + 32)));
  const __m512i limit = _mm512_set1_epi16(255);
  if ((_mm512_cmpgt_epu16_mask(swing_low, limit) | _mm512_cmpgt_epu16_mask(swing_high, limit)) !=
      0) {
    return false;
  }
  // Occupied squares and the padding have key zero, which adds nothing to any feature.
  const __m128i low =
      largest_eight_of_32(_mm512_or_si512(_mm512_slli_epi16(swing_low, 8), own_low), true);
  const __m128i high =
      largest_eight_of_32(_mm512_or_si512(_mm512_slli_epi16(swing_high, 8), own_high), false);
  __m128i top = _mm_max_epu16(low, high);
  top = exchange(top, kSwapHalves, kLargerOfHalves);
  top = exchange(top, kSwapPairs, kLargerOfPairs);
  top = exchange(top, kSwapNeighbors, kLargerOfNeighbors);

  const __m128i swing = _mm_srli_epi16(top, 8);
  const __m128i own_gain = _mm_and_si128(top, _mm_set1_epi16(255));
  constexpr __mmask8 kOddRanks = 0xAA;
  const auto running_sums = [](__m128i values) noexcept {
    values = _mm_add_epi16(values, _mm_slli_si128(values, 2));
    values = _mm_add_epi16(values, _mm_slli_si128(values, 4));
    return _mm_add_epi16(values, _mm_slli_si128(values, 8));
  };
  // Odd ranks are the opponent's: minus its gain, and minus the swing.
  const __m128i gains = running_sums(_mm_mask_sub_epi16(own_gain, kOddRanks, own_gain, swing));
  const __m128i swings =
      running_sums(_mm_mask_sub_epi16(swing, kOddRanks, _mm_setzero_si128(), swing));
  // The sums after 4, 6, and 8 ranks, each gain sum before its swing sum.
  const __m128i after = _mm_setr_epi8(6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
  const __m128i sums =
      _mm_unpacklo_epi16(_mm_shuffle_epi8(gains, after), _mm_shuffle_epi8(swings, after));
  // Six swings and the first two sums, then the other four sums.
  const __m128i first = _mm_or_si128(_mm_maskz_mov_epi16(0x3F, swing), _mm_slli_si128(sums, 12));
  pairs = _mm256_inserti128_si256(_mm256_castsi128_si256(first), _mm_srli_si128(sums, 4), 1);
  return true;
}

// One step of the layer: each unit's sum grows by its two weights times a pair of inputs.
[[nodiscard]] inline __m512i multiply_add(__m512i sums, const GainLayerTables::PairWeights& row,
                                          __m512i input_pair) noexcept {
  const __m512i weights = _mm512_load_si512(row.data());
#if defined(__AVX512VNNI__)
  return _mm512_dpwssd_epi32(sums, weights, input_pair);
#else
  return _mm512_add_epi32(sums, _mm512_madd_epi16(weights, input_pair));
#endif
}

// The units' sums over the pairs of gain summaries. Each pair is built in a general register:
// a pair read back from memory just after the summaries are written waits for that store.
[[nodiscard]] inline __m512i gain_pair_sums(const GainLayerTables::PairWeights* rows,
                                            const GainSummaries& summaries) noexcept {
  std::array<__m512i, 4> sums{_mm512_setzero_si512(), _mm512_setzero_si512(),
                              _mm512_setzero_si512(), _mm512_setzero_si512()};
  for (std::size_t pair = 0; pair < kGainPairs; ++pair) {
    const std::uint32_t first = static_cast<std::uint16_t>(summaries[2 * pair]);
    const std::uint32_t second =
        2 * pair + 1 < summaries.size() ? static_cast<std::uint16_t>(summaries[2 * pair + 1]) : 0;
    sums[pair % 4] = multiply_add(sums[pair % 4], rows[pair],
                                  _mm512_set1_epi32(static_cast<int>(first | second << 16)));
  }
  return _mm512_add_epi32(_mm512_add_epi32(sums[0], sums[1]), _mm512_add_epi32(sums[2], sums[3]));
}

// The same sums over the six pairs of ranking features, read from the register they were
// made in.
[[nodiscard]] inline __m512i ranking_pair_sums(const GainLayerTables::PairWeights* rows,
                                               __m256i pairs) noexcept {
  static_assert(kRankingPairs == 6);
  const __m512i wide = _mm512_castsi256_si512(pairs);
  const auto lane = [wide](int index) noexcept {
    return _mm512_permutexvar_epi32(_mm512_set1_epi32(index), wide);
  };
  __m512i sums0 = multiply_add(_mm512_setzero_si512(), rows[0], lane(0));
  __m512i sums1 = multiply_add(_mm512_setzero_si512(), rows[1], lane(1));
  __m512i sums2 = multiply_add(_mm512_setzero_si512(), rows[2], lane(2));
  sums0 = multiply_add(sums0, rows[3], lane(3));
  sums1 = multiply_add(sums1, rows[4], lane(4));
  sums2 = multiply_add(sums2, rows[5], lane(5));
  return _mm512_add_epi32(_mm512_add_epi32(sums0, sums1), sums2);
}

// Every unit's sum, floored at zero, times its output weight, summed in 64 bits.
[[nodiscard]] inline std::int64_t weighted_units(
    __m512i sums, const GainLayerTables::UnitValues& output) noexcept {
  const __m512i active = _mm512_max_epi32(sums, _mm512_setzero_si512());
  const __m512i weights = _mm512_load_si512(output.data());
  const __m512i even = _mm512_mul_epi32(active, weights);
  const __m512i odd =
      _mm512_mul_epi32(_mm512_srli_epi64(active, 32), _mm512_srli_epi64(weights, 32));
  return _mm512_reduce_add_epi64(_mm512_add_epi64(even, odd));
}

// NOLINTEND(portability-simd-intrinsics)
#endif

#if defined(POE2_GAIN_LAYER_128_BIT)
// A build whose flags do not enable SSE4.1 compiles this code only for its tests.
#if !defined(__SSE4_1__)
#pragma clang attribute push(__attribute__((target("sse4.1"))), apply_to = function)
#endif
// NOLINTBEGIN(portability-simd-intrinsics): the portable twins are the portable code.
namespace vectors128 {

// The ranking sorts 16-bit keys, eight to a register. Most of its shuffles move whole 32-bit or
// 64-bit lanes, which V8 turns into one instruction where it may need several for other
// shuffles: WebAssembly has one general byte shuffle, and Emscripten does not combine shuffles.
[[nodiscard]] inline __m128i swap_halves(__m128i values) noexcept {
  return _mm_shuffle_epi32(values, _MM_SHUFFLE(1, 0, 3, 2));
}

[[nodiscard]] inline __m128i swap_pairs(__m128i values) noexcept {
  return _mm_shuffle_epi32(values, _MM_SHUFFLE(2, 3, 0, 1));
}

[[nodiscard]] inline __m128i reverse_pairs(__m128i values) noexcept {
  return _mm_shuffle_epi32(values, _MM_SHUFFLE(0, 1, 2, 3));
}

// Three shuffles: one byte shuffle is slower in WebAssembly.
[[nodiscard]] inline __m128i reverse_keys(__m128i keys) noexcept {
  constexpr int kSwapNeighbors = _MM_SHUFFLE(2, 3, 0, 1);
  return reverse_pairs(
      _mm_shufflehi_epi16(_mm_shufflelo_epi16(keys, kSwapNeighbors), kSwapNeighbors));
}

[[nodiscard]] inline __m128i larger(__m128i first, __m128i second) noexcept {
  return _mm_max_epu16(first, second);
}

[[nodiscard]] inline __m128i smaller(__m128i first, __m128i second) noexcept {
  return _mm_min_epu16(first, second);
}

// The larger key of each lane stays in `high`, the smaller goes to `low`.
inline void order(__m128i& high, __m128i& low) noexcept {
  const __m128i lower = smaller(high, low);
  high = larger(high, low);
  low = lower;
}

// A comparison within one register: each lane meets the same lane of `partner`, a shuffle of
// `keys`, and keeps the smaller key in the lanes set in kLowLanes and the larger in the others.
template <int kLowLanes>
[[nodiscard]] inline __m128i exchange(__m128i keys, __m128i partner) noexcept {
  return _mm_blend_epi16(larger(keys, partner), smaller(keys, partner), kLowLanes);
}

// Keys of sixteen squares: the own gain in the low byte, the swing in the high byte. A swing
// above 255 wraps to less than the own gain, which leaves a nonzero byte in `wrapped`.
struct SixteenKeys {
  __m128i first;
  __m128i second;
};

[[nodiscard]] inline SixteenKeys sixteen_keys(const std::uint8_t* own, const std::uint8_t* opponent,
                                              __m128i& wrapped) noexcept {
  const __m128i mine = _mm_loadu_si128(reinterpret_cast<const __m128i*>(own));
  const __m128i swing =
      _mm_add_epi8(mine, _mm_loadu_si128(reinterpret_cast<const __m128i*>(opponent)));
  wrapped = _mm_or_si128(wrapped, _mm_subs_epu8(mine, swing));
  return {.first = _mm_unpacklo_epi8(mine, swing), .second = _mm_unpackhi_epi8(mine, swing)};
}

// Sorts each of the eight columns of six rows, largest in row 0, with an optimal network of
// 12 comparisons in 5 steps, given as pairs of rows.
inline void sort_columns(std::array<__m128i, 6>& rows) noexcept {
  constexpr std::array<std::size_t, 24> kNetwork{0, 5, 1, 3, 2, 4, 1, 2, 3, 4, 0, 3,
                                                 2, 5, 0, 1, 2, 3, 4, 5, 1, 2, 3, 4};
  for (std::size_t pair = 0; pair < kNetwork.size(); pair += 2) {
    order(rows[kNetwork[pair]], rows[kNetwork[pair + 1]]);
  }
}

// The sorted columns are merged in three rounds, each halving the number of sorted lists. Two
// sorted lists of eight merge like this: the larger key of each rank of one list and the mirrored
// rank of the other (rank i against rank 7 - i) are the eight largest keys of both, in a bitonic
// sequence, which comparing the ranks four, then two, then one apart sorts. Every round keeps each
// key in one lane only, so that each comparison of two registers compares eight pairs of keys.

// Merges column c with column c + 4, for c below 4; rows 6 and 7 are empty. Returns the four
// merged lists, each in one lane of lanes 0-3 and the same lane of lanes 4-7, by rank:
// [0 | 2], [1 | 3], [4 | 6], [5 | 7].
[[nodiscard]] inline std::array<__m128i, 4> merge_columns(
    const std::array<__m128i, 6>& rows) noexcept {
  // Rank i of the bitonic sequence of columns c and c + 4 is in lane c of the i-th register,
  // and its rank 7 - i in lane c + 4.
  const std::array<__m128i, 4> bitonic{rows[0], rows[1], larger(rows[2], swap_halves(rows[5])),
                                       larger(rows[3], swap_halves(rows[4]))};
  // Ranks four apart, which leaves [0 | 3], [4 | 7], [1 | 2], [5 | 6].
  __m128i ranks03 = bitonic[0];
  __m128i ranks47 = swap_halves(bitonic[3]);
  order(ranks03, ranks47);
  __m128i ranks12 = bitonic[1];
  __m128i ranks56 = swap_halves(bitonic[2]);
  order(ranks12, ranks56);
  // Two apart: [0 | 1], [2 | 3], [4 | 5], [6 | 7].
  __m128i ranks01 = ranks03;
  __m128i ranks23 = swap_halves(ranks12);
  order(ranks01, ranks23);
  __m128i ranks45 = ranks47;
  __m128i ranks67 = swap_halves(ranks56);
  order(ranks45, ranks67);
  // One apart.
  __m128i ranks02 = _mm_unpacklo_epi64(ranks01, ranks23);
  __m128i ranks13 = _mm_unpackhi_epi64(ranks01, ranks23);
  order(ranks02, ranks13);
  __m128i ranks46 = _mm_unpacklo_epi64(ranks45, ranks67);
  __m128i ranks57 = _mm_unpackhi_epi64(ranks45, ranks67);
  order(ranks46, ranks57);
  return {ranks02, ranks13, ranks46, ranks57};
}

// Merges list l with list l + 2, for l below 2, from the lists merge_columns returns. Returns
// both merged lists, list 0 in the low and list 1 in the high half of each 32-bit lane, by rank:
// [0, 4, 2, 6] and [1, 5, 3, 7].
[[nodiscard]] inline std::array<__m128i, 2> merge_lists(
    const std::array<__m128i, 4>& lists) noexcept {
  // Reversing the order of the 32-bit lanes moves lane j to lane j ^ 6. Below, the ranks of the
  // bitonic sequence of lists l and l + 2 are listed as held in lanes l, l + 4, l + 2, l + 6: the
  // first register holds ranks 0, 2, 7, 5, and the second 4, 6, 3, 1.
  __m128i first = larger(lists[0], reverse_pairs(lists[3]));
  __m128i second = reverse_pairs(larger(lists[1], reverse_pairs(lists[2])));
  // Ranks four apart: then 0, 2, 3, 1 and 4, 6, 7, 5.
  order(first, second);
  // Two apart: then 0, 4, 1, 5 and 2, 6, 3, 7.
  __m128i even = _mm_unpacklo_epi64(first, second);
  __m128i odd = _mm_unpackhi_epi64(first, second);
  order(even, odd);
  // One apart.
  const __m128 even_pairs = _mm_castsi128_ps(even);
  const __m128 odd_pairs = _mm_castsi128_ps(odd);
  __m128i higher = _mm_castps_si128(_mm_shuffle_ps(even_pairs, odd_pairs, _MM_SHUFFLE(2, 0, 2, 0)));
  __m128i lower = _mm_castps_si128(_mm_shuffle_ps(even_pairs, odd_pairs, _MM_SHUFFLE(3, 1, 3, 1)));
  order(higher, lower);
  return {higher, lower};
}

// Merges the two lists merge_lists returns into one, in lanes 0-7 by rank.
[[nodiscard]] inline __m128i merge_halves(const std::array<__m128i, 2>& lists) noexcept {
  // Lanes 0-7 hold ranks 0, 7, 4, 3, 2, 5, 6, 1 of the bitonic sequence. Ranks four apart are
  // then in lanes j and j ^ 2, two apart in lanes j and j ^ 4, and one apart in lanes j and 7 - j.
  __m128i keys = larger(lists[0], reverse_keys(lists[1]));
  keys = exchange<0x66>(keys, swap_pairs(keys));
  keys = exchange<0x5A>(keys, swap_halves(keys));
  // One apart: lanes 0-3 of the larger keys hold ranks 0, 6, 4, 2, and of the smaller 1, 7, 5, 3.
  const __m128i partner = reverse_keys(keys);
  const __m128i ranks = _mm_unpacklo_epi16(larger(keys, partner), smaller(keys, partner));
  return _mm_shuffle_epi32(ranks, _MM_SHUFFLE(1, 2, 3, 0));
}

// The ranking features as 16-bit values, two to a 32-bit lane: the six largest swings in lanes
// 0-2 of `swings`, and the sums after 4, 6, and 8 ranks, each gain sum before its swing sum, in
// lanes 1-3 of `sums`.
inline void rank_keys(std::array<__m128i, 6> rows, __m128i last, __m128i& swings,
                      __m128i& sums) noexcept {
  sort_columns(rows);
  __m128i top = merge_halves(merge_lists(merge_columns(rows)));
  // The last square goes in where it ranks: each rank keeps the larger of its key and the
  // smaller of the last square's key and the key of the rank above.
  const __m128i above =
      _mm_or_si128(_mm_slli_si128(top, 2), _mm_setr_epi16(-1, 0, 0, 0, 0, 0, 0, 0));
  top = larger(top, smaller(above, last));

  swings = _mm_srli_epi16(top, 8);
  const __m128i own_gains = _mm_and_si128(top, _mm_set1_epi16(255));
  // Sums of ranks 2k and 2k + 1. Odd ranks are the opponent's: minus its gain, which is the own
  // gain minus the swing, and minus the swing.
  const __m128i gains =
      _mm_add_epi32(_mm_madd_epi16(own_gains, _mm_set1_epi16(1)),
                    _mm_madd_epi16(swings, _mm_setr_epi16(0, -1, 0, -1, 0, -1, 0, -1)));
  const __m128i alternating = _mm_madd_epi16(swings, _mm_setr_epi16(1, -1, 1, -1, 1, -1, 1, -1));
  // Running sums: lanes 0-3 the gain sums after 2, 4, 6, 8 ranks, lanes 4-7 the swing sums.
  __m128i totals = _mm_packs_epi32(gains, alternating);
  totals = _mm_add_epi16(totals, _mm_slli_epi64(totals, 16));
  totals = _mm_add_epi16(totals, _mm_slli_epi64(totals, 32));
  sums = _mm_unpacklo_epi16(totals, swap_halves(totals));
}

// A swing that needs more than one byte takes the wide path.
[[nodiscard]] inline bool ranking_pairs(const SquareGains& own, const SquareGains& opponent,
                                        __m128i& swings, __m128i& sums) noexcept {
  static_assert(kCellCount == 49);
  constexpr std::size_t kLastSquare = 48;
  __m128i wrapped = _mm_setzero_si128();
  const SixteenKeys first = sixteen_keys(own.data(), opponent.data(), wrapped);
  const SixteenKeys second = sixteen_keys(own.data() + 16, opponent.data() + 16, wrapped);
  const SixteenKeys third = sixteen_keys(own.data() + 32, opponent.data() + 32, wrapped);
  const int last_swing = own[kLastSquare] + opponent[kLastSquare];
  if (_mm_movemask_epi8(_mm_cmpeq_epi8(wrapped, _mm_setzero_si128())) != 0xFFFF ||
      last_swing > 255) {
    return false;
  }
  // Occupied squares have key zero, which adds nothing to any feature.
  std::array<__m128i, 6> rows{first.first,   first.second, second.first,
                              second.second, third.first,  third.second};
  const auto last_key = static_cast<std::int16_t>(last_swing << 8 | own[kLastSquare]);
  rank_keys(rows, _mm_set1_epi16(last_key), swings, sums);
  return true;
}

using PotentialRows = std::array<__m128i, 8>;

// Transpose eight rows of eight pairs of bytes. One row and column are padding.
[[nodiscard]] inline PotentialRows transpose(const PotentialRows& columns) noexcept {
  PotentialRows pairs{};
  PotentialRows fours{};
  PotentialRows rows{};
  for (std::size_t i = 0; i < 8; i += 2) {
    pairs[i] = _mm_unpacklo_epi16(columns[i], columns[i + 1]);
    pairs[i + 1] = _mm_unpackhi_epi16(columns[i], columns[i + 1]);
  }
  for (const std::size_t i : {0, 4}) {
    for (const std::size_t j : {0, 1}) {
      fours[i + 2 * j] = _mm_unpacklo_epi32(pairs[i + j], pairs[i + j + 2]);
      fours[i + 2 * j + 1] = _mm_unpackhi_epi32(pairs[i + j], pairs[i + j + 2]);
    }
  }
  for (std::size_t i = 0; i < 4; ++i) {
    rows[2 * i] = _mm_unpacklo_epi64(fours[i], fours[i + 4]);
    rows[2 * i + 1] = _mm_unpackhi_epi64(fours[i], fours[i + 4]);
  }
  return rows;
}

// Before transposing, join each diagonal to the one starting where it
// wraps around the board. A length-one diagonal contributes zero.
template <int kColumn, bool kRising>
[[nodiscard]] inline __m128i wrapped_diagonal(const PotentialTable& table,
                                              const LinePatternCodes& patterns) noexcept {
  constexpr int length = kRising ? kColumn + 1 : 7 - kColumn;
  constexpr int top = kRising ? 24 + kColumn : 14 + kColumn;
  constexpr int side = kRising ? 30 + length : 19 + length;
  const auto line = [&](int i) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(&table.lines[patterns[i]]));
  };
  const auto first = length < 2 ? _mm_setzero_si128() : line(top);
  const auto rest = length > 5 ? _mm_setzero_si128() : line(side);
  return _mm_blend_epi16(_mm_slli_si128(rest, 2 * length), first, (1 << length) - 1);
}

template <int kShift>
[[nodiscard]] inline __m128i rotate_seven(__m128i row) noexcept {
  return _mm_blend_epi16(_mm_slli_si128(row, 2 * (7 - kShift)), _mm_srli_si128(row, 2 * kShift),
                         (1 << (7 - kShift)) - 1);
}

struct Peaks {
  __m128i best = _mm_setzero_si128();
  __m128i second = _mm_setzero_si128();

  void add(__m128i gains) noexcept {
    second = larger(second, smaller(best, gains));
    best = larger(best, gains);
  }

  [[nodiscard]] int pair() const noexcept {
    auto high = best;
    auto low = second;
    const auto reduce = [&]<int kBytes>() noexcept {
      const auto partner = _mm_srli_si128(high, kBytes);
      low = larger(larger(low, _mm_srli_si128(low, kBytes)), smaller(high, partner));
      high = larger(high, partner);
    };
    reduce.template operator()<8>();
    reduce.template operator()<4>();
    reduce.template operator()<2>();
    return _mm_cvtsi128_si32(_mm_unpacklo_epi16(high, low));
  }
};

[[nodiscard]] inline PotentialFeatures blended_features(const PotentialTable& table,
                                                        const LinePatternCodes& patterns,
                                                        const SquareGains& own,
                                                        const SquareGains& opponent) noexcept {
  PotentialRows columns{}, down{}, up{};
  const auto gather = [&]<int kColumn>() noexcept {
    const auto& line = table.lines[patterns[7 + kColumn]];
    columns[kColumn] = _mm_load_si128(reinterpret_cast<const __m128i*>(&line));
    down[kColumn] = wrapped_diagonal<kColumn, false>(table, patterns);
    up[kColumn] = wrapped_diagonal<kColumn, true>(table, patterns);
  };
  [&]<std::size_t... I>(std::index_sequence<I...>) noexcept {
    (gather.template operator()<I>(), ...);
  }(std::make_index_sequence<7>{});
  const auto vertical = transpose(columns);
  const auto descending = transpose(down);
  const auto ascending = transpose(up);
  Peaks first{}, second{};
  auto maximum = _mm_setzero_si128();
  alignas(16) std::array<std::uint16_t, kCellCount + 1> keys{};
  const auto rank_row = [&]<std::size_t kRow>() noexcept {
    const auto& line = table.lines[patterns[kRow]];
    const auto horizontal = _mm_load_si128(reinterpret_cast<const __m128i*>(&line));
    // At column c of row r, the diagonals start at c-r and c+r modulo 7.
    const auto diagonal = rotate_seven<7 - kRow>(descending[kRow]);
    const auto other = rotate_seven<kRow>(ascending[kRow]);
    const auto blend = [&]<bool kOther>(const SquareGains& gains) noexcept {
      const auto side = [](__m128i row) noexcept {
        return kOther ? _mm_srli_epi16(row, 8) : _mm_and_si128(row, _mm_set1_epi16(255));
      };
      const auto sum = _mm_add_epi16(_mm_add_epi16(side(horizontal), side(vertical[kRow])),
                                     _mm_add_epi16(side(diagonal), side(other)));
      const auto scaled = _mm_add_epi16(_mm_mullo_epi16(sum, _mm_set1_epi16(3)), _mm_set1_epi16(2));
      // Load the last seven bytes without reading past the gains.
      constexpr std::size_t offset = kRow == 6 ? kCellCount - 8 : kRow * 7;
      const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(gains.data() + offset));
      const auto now = _mm_cvtepu8_epi16(kRow == 6 ? _mm_srli_si128(bytes, 1) : bytes);
      return _mm_blend_epi16(_mm_add_epi16(now, _mm_srli_epi16(scaled, 2)), _mm_setzero_si128(),
                             0x80);
    };
    const auto a = blend.template operator()<false>(own);
    const auto b = blend.template operator()<true>(opponent);
    first.add(a);
    second.add(b);
    const auto swing = _mm_add_epi16(a, b);
    maximum = larger(maximum, swing);
    // The next row overwrites the padding word.
    _mm_storeu_si128(reinterpret_cast<__m128i*>(keys.data() + 7 * kRow),
                     _mm_or_si128(_mm_slli_epi16(swing, 8), a));
  };
  [&]<std::size_t... I>(std::index_sequence<I...>) noexcept {
    (rank_row.template operator()<I>(), ...);
  }(std::make_index_sequence<7>{});
  if (_mm_movemask_epi8(_mm_cmpgt_epi16(maximum, _mm_set1_epi16(255))) != 0) [[unlikely]] {
    return potential_features(table, patterns, own, opponent);
  }
  std::array<__m128i, 6> rows{};
  for (std::size_t i = 0; i < rows.size(); ++i) {
    rows[i] = _mm_load_si128(reinterpret_cast<const __m128i*>(keys.data() + 8 * i));
  }
  __m128i swings = _mm_setzero_si128();
  __m128i sums = _mm_setzero_si128();
  rank_keys(rows, _mm_set1_epi16(static_cast<std::int16_t>(keys[48])), swings, sums);
  PotentialFeatures features{};
  _mm_storeu_si128(reinterpret_cast<__m128i*>(features.data()), swings);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(features.data() + 4),
                   _mm_blend_epi16(sums, swap_halves(swings), 0x03));
  const auto own_pair = first.pair();
  const auto other_pair = second.pair();
  std::memcpy(features.data() + 12, &own_pair, sizeof(own_pair));
  std::memcpy(features.data() + 14, &other_pair, sizeof(other_pair));
  return features;
}

// Adds each unit's two weights times a pair of inputs to its sum, four units to a register.
inline void multiply_add(std::array<__m128i, 4>& sums, const GainLayerTables::PairWeights& row,
                         __m128i input_pair) noexcept {
  for (std::size_t quarter = 0; quarter < sums.size(); ++quarter) {
    const __m128i weights =
        _mm_load_si128(reinterpret_cast<const __m128i*>(row.data() + 8 * quarter));
    sums[quarter] = _mm_add_epi32(sums[quarter], _mm_madd_epi16(weights, input_pair));
  }
}

// Every unit's sum, floored at zero, times its output weight, summed in 64 bits.
[[nodiscard]] inline std::int64_t weighted_units(
    const std::array<__m128i, 4>& sums, const GainLayerTables::UnitValues& output) noexcept {
  __m128i total = _mm_setzero_si128();
  for (std::size_t quarter = 0; quarter < sums.size(); ++quarter) {
    const __m128i active = _mm_max_epi32(sums[quarter], _mm_setzero_si128());
    const __m128i weights =
        _mm_load_si128(reinterpret_cast<const __m128i*>(output.data() + 4 * quarter));
    total = _mm_add_epi64(total, _mm_mul_epi32(_mm_unpacklo_epi32(active, active),
                                               _mm_unpacklo_epi32(weights, weights)));
    total = _mm_add_epi64(total, _mm_mul_epi32(_mm_unpackhi_epi32(active, active),
                                               _mm_unpackhi_epi32(weights, weights)));
  }
  return _mm_cvtsi128_si64(total) + _mm_cvtsi128_si64(_mm_unpackhi_epi64(total, total));
}

[[nodiscard]] inline RankingFeatures ranking_features(const SquareGains& own,
                                                      const SquareGains& opponent) noexcept {
  __m128i swings = _mm_setzero_si128();
  __m128i sums = _mm_setzero_si128();
  if (!ranking_pairs(own, opponent, swings, sums)) {
    return ranking_features_portable(own, opponent);
  }
  std::array<std::int16_t, 8> swing_values{};
  std::array<std::int16_t, 8> sum_values{};
  _mm_storeu_si128(reinterpret_cast<__m128i*>(swing_values.data()), swings);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(sum_values.data()), sums);
  RankingFeatures features{};
  std::copy_n(swing_values.begin(), kSwingFeatures, features.begin());
  std::copy_n(sum_values.begin() + 2, features.size() - kSwingFeatures,
              features.begin() + kSwingFeatures);
  return features;
}

[[nodiscard]] inline std::int64_t gain_layer_residual(const GainLayerTables& layer, int ply,
                                                      const SquareGains& own,
                                                      const SquareGains& opponent,
                                                      const GainSummaries& summaries,
                                                      const LinePatternCodes& patterns) noexcept {
  static_assert(kRankingPairs == 6);
  // The ranking is the longest chain of the evaluation, so it starts first.
  __m128i swings = _mm_setzero_si128();
  __m128i sums = _mm_setzero_si128();
  if (!ranking_pairs(own, opponent, swings, sums)) {
    const RankingFeatures ranking = ranking_features_portable(own, opponent);
    swings = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ranking.data()));
    sums = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ranking.data() + 4));
  }
  const auto& rows = layer.weights[static_cast<std::size_t>(ply)];
  const auto& bias = layer.bias[static_cast<std::size_t>(ply)];
  std::array<__m128i, 4> unit_sums{};
  for (std::size_t quarter = 0; quarter < unit_sums.size(); ++quarter) {
    unit_sums[quarter] =
        _mm_load_si128(reinterpret_cast<const __m128i*>(bias.data() + 4 * quarter));
  }
  // The sixteen input pairs, two 16-bit inputs to a 32-bit value: ten of gain summaries, then
  // six of ranking features.
  alignas(16) std::array<std::int32_t, kGainPairs + kRankingPairs> pairs{};
  for (std::size_t pair = 0; pair < kGainPairs; ++pair) {
    const std::uint32_t first = static_cast<std::uint16_t>(summaries[2 * pair]);
    const std::uint32_t second =
        2 * pair + 1 < summaries.size() ? static_cast<std::uint16_t>(summaries[2 * pair + 1]) : 0;
    pairs[pair] = static_cast<std::int32_t>(first | second << 16);
  }
  _mm_storeu_si128(reinterpret_cast<__m128i*>(pairs.data() + kGainPairs), swings);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(pairs.data() + kGainPairs + 2),
                   _mm_blend_epi16(sums, swap_halves(swings), 0x03));
  // Unrolled, the loop's 64 weight loads come first in WebAssembly, and a browser has to spill
  // most of them from its registers.
#pragma clang loop unroll(disable)
  for (std::size_t pair = 0; pair < rows.size(); ++pair) {
    multiply_add(unit_sums, rows[pair], _mm_set1_epi32(pairs[pair]));
  }
  if (layer.segments) {
    const auto& projected = layer.segments->rows[ply];
#pragma clang loop unroll(disable)
    for (const auto pattern : patterns) {
      const auto& values = projected[layer.segments->index[pattern]];
      for (std::size_t quarter = 0; quarter < unit_sums.size(); ++quarter) {
        const auto part =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(values.data() + 4 * quarter));
        unit_sums[quarter] = _mm_add_epi32(unit_sums[quarter], part);
      }
    }
  }
  if (layer.potentials) {
    const auto inputs = blended_features(*layer.potentials, patterns, own, opponent);
    const auto& weights = layer.potentials->weights[ply];
#pragma clang loop unroll(disable)
    for (std::size_t pair = 0; pair < weights.size(); ++pair) {
      std::int32_t packed = 0;
      std::memcpy(&packed, inputs.data() + 2 * pair, sizeof(packed));
      multiply_add(unit_sums, weights[pair], _mm_set1_epi32(packed));
    }
  }
  return residual_of(weighted_units(unit_sums, layer.output));
}

}  // namespace vectors128
// NOLINTEND(portability-simd-intrinsics)
#if !defined(__SSE4_1__)
#pragma clang attribute pop
#endif
#endif

#if defined(POE2_GAIN_LAYER_512_BIT)
[[nodiscard]] inline __m256i packed_ranking(__m128i swings, __m128i sums) noexcept {
  // Lanes 0-2 of the swings and lane 1 of the sums, then lanes 2-3 of the sums.
  const __m128i first = _mm_blend_epi16(swings, _mm_slli_si128(sums, 8), 0xC0);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(first), _mm_srli_si128(sums, 8), 1);
}

// The six pairs of ranking features, two 16-bit values to a 32-bit lane, for ranking_pair_sums.
// They come from the 128-bit ranking, which is the faster one where this was measured.
[[nodiscard]] inline __m256i ranking_pairs_for_sums(const SquareGains& own,
                                                    const SquareGains& opponent) noexcept {
  __m128i swings = _mm_setzero_si128();
  __m128i sums = _mm_setzero_si128();
  if (!vectors128::ranking_pairs(own, opponent, swings, sums)) {
    const RankingFeatures ranking = ranking_features_portable(own, opponent);
    return _mm256_maskz_loadu_epi16(0x0FFF, ranking.data());
  }
  return packed_ranking(swings, sums);
}

// NOLINTBEGIN(portability-simd-intrinsics)
// Permute the eight pairs per line into square order. Group lines reaching
// the last 17 squares first so that only the first half can need a third
// register. Lane seven of every line is zero, including at missing diagonals.
struct PotentialLayout {
  std::array<int, 12> lines{};
  std::array<std::array<std::uint16_t, 32>, 2> lanes{};
  std::array<__mmask32, 2> extra{};
};

[[nodiscard]] consteval PotentialLayout potential_layout(int start, int end) {
  PotentialLayout result;
  for (auto& half : result.lanes) {
    half.fill(7);
  }
  int next = 0;
  for (const bool last_half : {true, false}) {
    for (int line = start; line < end; ++line) {
      const auto& spec = pattern_gain::kScoringLines[line];
      bool intersects = false;
      for (int i = 0; i < spec.length; ++i) {
        intersects |= spec.cells[i] >= 32;
      }
      if (intersects != last_half) {
        continue;
      }
      result.lines[next] = line;
      for (int i = 0; i < spec.length; ++i) {
        const int square = spec.cells[i];
        result.lanes[square / 32][square % 32] = static_cast<std::uint16_t>(8 * next + i);
        if (next >= 8) {
          result.extra[square / 32] |= 1U << (square % 32);
        }
      }
      ++next;
    }
  }
  return result;
}

struct BoardHalves {
  __m512i first;
  __m512i second;
};

template <int kStart, int kEnd>
[[nodiscard, gnu::always_inline]] inline BoardHalves direction_potentials(
    const PotentialTable& table, const LinePatternCodes& patterns) noexcept {
  static constexpr auto layout = potential_layout(kStart, kEnd);
  const auto row = [&](int n) noexcept {
    if (n >= kEnd - kStart) {
      return _mm_setzero_si128();
    }
    return _mm_load_si128(
        reinterpret_cast<const __m128i*>(&table.lines[patterns[layout.lines[n]]]));
  };
  const auto four = [&](int offset) noexcept {
    auto reg = _mm512_castsi128_si512(row(offset));
    reg = _mm512_inserti32x4(reg, row(offset + 1), 1);
    reg = _mm512_inserti32x4(reg, row(offset + 2), 2);
    return _mm512_inserti32x4(reg, row(offset + 3), 3);
  };
  const auto first = four(0);
  const auto second = four(4);
  const auto scatter = [&]<int kHalf>() noexcept {
    const auto lanes = _mm512_loadu_si512(layout.lanes[kHalf].data());
    auto values = _mm512_permutex2var_epi16(first, lanes, second);
    if constexpr (layout.extra[kHalf] != 0) {
      values = _mm512_mask_permutexvar_epi16(values, layout.extra[kHalf], lanes, four(8));
    }
    return values;
  };
  return {scatter.template operator()<0>(), scatter.template operator()<1>()};
}

constexpr __mmask32 kLastSquares = 0x1FFFF;

// A swing can exceed a byte. Keep the full gains and the same tiebreak.
[[nodiscard, gnu::noinline]] __m256i wide_ranking(BoardHalves own, BoardHalves opponent) noexcept {
  const auto unpack = [](BoardHalves values) noexcept {
    BlendedGains gains{};
    _mm512_storeu_si512(gains.data(), values.first);
    _mm512_mask_storeu_epi16(gains.data() + 32, kLastSquares, values.second);
    return gains;
  };
  const auto values = rank_squares<10>(unpack(own), unpack(opponent));
  return _mm256_maskz_loadu_epi16(0x0FFF, values.data());
}

[[nodiscard]] inline __m256i blended_ranking(BoardHalves own, BoardHalves opponent) noexcept {
  const auto low = _mm512_add_epi16(own.first, opponent.first);
  const auto high = _mm512_add_epi16(own.second, opponent.second);
  if (_mm512_cmpgt_epu16_mask(_mm512_max_epu16(low, high), _mm512_set1_epi16(255))) [[unlikely]] {
    return wide_ranking(own, opponent);
  }
  // The keys already occupy one word per square, in the order the 128-bit
  // sorting network needs. Keep them in registers through the dot products.
  const auto first = _mm512_or_si512(_mm512_slli_epi16(low, 8), own.first);
  const auto second = _mm512_or_si512(_mm512_slli_epi16(high, 8), own.second);
  const std::array<__m128i, 6> rows{
      _mm512_castsi512_si128(first),       _mm512_extracti32x4_epi32(first, 1),
      _mm512_extracti32x4_epi32(first, 2), _mm512_extracti32x4_epi32(first, 3),
      _mm512_castsi512_si128(second),      _mm512_extracti32x4_epi32(second, 1)};
  const auto last = _mm_broadcastw_epi16(_mm512_extracti32x4_epi32(second, 2));
  __m128i swings = _mm_setzero_si128();
  __m128i sums = _mm_setzero_si128();
  vectors128::rank_keys(rows, last, swings, sums);
  return packed_ranking(swings, sums);
}

// Keep the runner-up from the winning lane, including a possible tie.
[[nodiscard, gnu::always_inline]] inline int first_two(BoardHalves gains) noexcept {
  const auto first = _mm512_max_epu16(gains.first, gains.second);
  const auto second = _mm512_min_epu16(gains.first, gains.second);
  const auto peak = [](__m512i v) noexcept {
    return _mm512_reduce_max_epu32(
        _mm512_max_epu32(_mm512_srli_epi32(v, 16), _mm512_and_si512(v, _mm512_set1_epi32(65535))));
  };
  const auto best = peak(first);
  const unsigned winners =
      _mm512_cmpeq_epi16_mask(first, _mm512_set1_epi16(static_cast<std::int16_t>(best)));
  const auto rest = _mm512_mask_mov_epi16(first, winners & (0U - winners), second);
  return static_cast<int>(best | (peak(rest) << 16));
}

[[nodiscard, gnu::always_inline]] inline __m512i potential_sums(
    const PotentialTable& table, int ply, const LinePatternCodes& patterns, const SquareGains& own,
    const SquareGains& opponent) noexcept {
  const auto* rows = table.weights[ply].data();
  const auto horizontal = direction_potentials<0, 7>(table, patterns);
  const auto vertical = direction_potentials<7, 14>(table, patterns);
  const auto down = direction_potentials<14, 25>(table, patterns);
  const auto up = direction_potentials<25, 36>(table, patterns);
  const auto blend = [&]<bool kOther>(const SquareGains& gains) noexcept {
    const auto half = [&]<bool kSecond>() noexcept {
      constexpr __mmask32 valid = kSecond ? kLastSquares : 0xFFFFFFFFU;
      constexpr int offset = kSecond ? 32 : 0;
      const auto side = [](BoardHalves direction) noexcept {
        const auto values = kSecond ? direction.second : direction.first;
        return kOther ? _mm512_srli_epi16(values, 8)
                      : _mm512_and_si512(values, _mm512_set1_epi16(255));
      };
      const auto sum = _mm512_add_epi16(_mm512_add_epi16(side(horizontal), side(vertical)),
                                        _mm512_add_epi16(side(down), side(up)));
      const auto now = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(valid, gains.data() + offset));
      const auto value =
          _mm512_add_epi16(_mm512_mullo_epi16(sum, _mm512_set1_epi16(3)), _mm512_set1_epi16(2));
      return _mm512_add_epi16(now, _mm512_srli_epi16(value, 2));
    };
    return BoardHalves{half.template operator()<false>(), half.template operator()<true>()};
  };
  const auto first = blend.template operator()<false>(own);
  const auto second = blend.template operator()<true>(opponent);
  auto scores = ranking_pair_sums(rows, blended_ranking(first, second));
  scores = multiply_add(scores, rows[6], _mm512_set1_epi32(first_two(first)));
  return multiply_add(scores, rows[7], _mm512_set1_epi32(first_two(second)));
}

// NOLINTEND(portability-simd-intrinsics)
#endif

}  // namespace

RankingFeatures ranking_features_portable(const SquareGains& own,
                                          const SquareGains& opponent) noexcept {
  return rank_squares<8>(own, opponent);
}

RankingFeatures ranking_features(const SquareGains& own, const SquareGains& opponent) noexcept {
#if defined(__SSE4_1__)
  return vectors128::ranking_features(own, opponent);
#else
  return ranking_features_portable(own, opponent);
#endif
}

std::int64_t gain_layer_residual_portable(const GainLayerTables& layer, int ply,
                                          const SquareGains& own, const SquareGains& opponent,
                                          const GainSummaries& summaries,
                                          const LinePatternCodes& patterns) noexcept {
  const RankingFeatures ranking = ranking_features_portable(own, opponent);
  std::array<std::int32_t, 2 * (kGainPairs + kRankingPairs)> inputs{};
  for (std::size_t feature = 0; feature < summaries.size(); ++feature) {
    inputs[feature] = static_cast<std::int32_t>(summaries[feature]);
  }
  std::copy(ranking.begin(), ranking.end(), inputs.begin() + 2 * kGainPairs);

  const auto& rows = layer.weights[static_cast<std::size_t>(ply)];
  GainLayerTables::UnitValues sums = layer.bias[static_cast<std::size_t>(ply)];
  for (std::size_t pair = 0; pair < rows.size(); ++pair) {
    for (std::size_t unit = 0; unit < sums.size(); ++unit) {
      sums[unit] +=
          rows[pair][2 * unit] * inputs[2 * pair] + rows[pair][2 * unit + 1] * inputs[2 * pair + 1];
    }
  }
  if (layer.segments) {
    const auto& projected = layer.segments->rows[ply];
    for (const auto pattern : patterns) {
      const auto& values = projected[layer.segments->index[pattern]];
      for (std::size_t unit = 0; unit < sums.size(); ++unit) {
        sums[unit] += values[unit];
      }
    }
  }
  if (layer.potentials) {
    const auto values = potential_features(*layer.potentials, patterns, own, opponent);
    const auto& weights = layer.potentials->weights[ply];
    for (std::size_t pair = 0; pair < weights.size(); ++pair) {
      for (std::size_t unit = 0; unit < sums.size(); ++unit) {
        sums[unit] += weights[pair][2 * unit] * values[2 * pair] +
                      weights[pair][2 * unit + 1] * values[2 * pair + 1];
      }
    }
  }
  std::int64_t weighted = 0;
  for (std::size_t unit = 0; unit < sums.size(); ++unit) {
    weighted += std::int64_t{std::max(sums[unit], 0)} * layer.output[unit];
  }
  return residual_of(weighted);
}

std::int64_t gain_layer_residual(const GainLayerTables& layer, int ply, const SquareGains& own,
                                 const SquareGains& opponent, const GainSummaries& summaries,
                                 const LinePatternCodes& patterns) noexcept {
#if defined(POE2_GAIN_LAYER_512_BIT)
  // The ranking is the longest chain of the evaluation, so it starts first.
  const __m256i pairs = ranking_pairs_for_sums(own, opponent);
  const auto& rows = layer.weights[static_cast<std::size_t>(ply)];
  // NOLINTBEGIN(portability-simd-intrinsics)
  __m512i sums = _mm512_add_epi32(
      _mm512_add_epi32(_mm512_load_si512(layer.bias[static_cast<std::size_t>(ply)].data()),
                       gain_pair_sums(rows.data(), summaries)),
      ranking_pair_sums(rows.data() + kGainPairs, pairs));
  if (layer.segments) {
    const auto& projected = layer.segments->rows[ply];
#pragma clang loop unroll(full)
    for (const auto pattern : patterns) {
      sums = _mm512_add_epi32(sums,
                              _mm512_loadu_si512(projected[layer.segments->index[pattern]].data()));
    }
  }
  if (layer.potentials) {
    sums = _mm512_add_epi32(sums, potential_sums(*layer.potentials, ply, patterns, own, opponent));
  }
  // NOLINTEND(portability-simd-intrinsics)
  return residual_of(weighted_units(sums, layer.output));
#elif defined(__SSE4_1__)
  return vectors128::gain_layer_residual(layer, ply, own, opponent, summaries, patterns);
#else
  return gain_layer_residual_portable(layer, ply, own, opponent, summaries, patterns);
#endif
}

#if defined(POE2_GAIN_LAYER_512_BIT)
RankingFeatures ranking_features_512_bit(const SquareGains& own,
                                         const SquareGains& opponent) noexcept {
  if (__m256i pairs; ranking_pairs(own, opponent, pairs)) {
    RankingFeatures features{};
    _mm256_mask_storeu_epi16(features.data(), 0x0FFF, pairs);
    return features;
  }
  return ranking_features_portable(own, opponent);
}
#endif

#if defined(POE2_GAIN_LAYER_128_BIT)
bool can_run_128_bit_gain_layer() noexcept {
#if defined(__SSE4_1__)
  return true;
#else
  return __builtin_cpu_supports("sse4.1");
#endif
}

RankingFeatures ranking_features_128_bit(const SquareGains& own,
                                         const SquareGains& opponent) noexcept {
  return vectors128::ranking_features(own, opponent);
}

std::int64_t gain_layer_residual_128_bit(const GainLayerTables& layer, int ply,
                                         const SquareGains& own, const SquareGains& opponent,
                                         const GainSummaries& summaries,
                                         const LinePatternCodes& patterns) noexcept {
  return vectors128::gain_layer_residual(layer, ply, own, opponent, summaries, patterns);
}
#endif

}  // namespace poe2::minimax
