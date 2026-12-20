#include "poe2/minimax/gain_layer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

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
// lanes 1-3 of `sums`. Returns false if a swing does not fit in eight bits.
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
  sort_columns(rows);
  __m128i top = merge_halves(merge_lists(merge_columns(rows)));
  // The last square goes in where it ranks: each rank keeps the larger of its key and the
  // smaller of the last square's key and the key of the rank above.
  const __m128i above =
      _mm_or_si128(_mm_slli_si128(top, 2), _mm_setr_epi16(-1, 0, 0, 0, 0, 0, 0, 0));
  const auto last_key = static_cast<std::int16_t>(last_swing << 8 | own[kLastSquare]);
  top = larger(top, smaller(above, _mm_set1_epi16(last_key)));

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
  return true;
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
  return residual_of(weighted_units(unit_sums, layer.output));
}

}  // namespace vectors128
// NOLINTEND(portability-simd-intrinsics)
#if !defined(__SSE4_1__)
#pragma clang attribute pop
#endif
#endif

#if defined(POE2_GAIN_LAYER_512_BIT)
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
  // Lanes 0-2 of the swings and lane 1 of the sums, then lanes 2-3 of the sums.
  const __m128i first = _mm_blend_epi16(swings, _mm_slli_si128(sums, 8), 0xC0);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(first), _mm_srli_si128(sums, 8), 1);
}
#endif

}  // namespace

RankingFeatures ranking_features_portable(const SquareGains& own,
                                          const SquareGains& opponent) noexcept {
  // A key holds a square's swing above its own gain, which fits eight bits. Occupied squares
  // have key zero, which adds nothing to any feature.
  std::array<std::int32_t, kRankedSquares> largest{};
  for (std::size_t square = 0; square < own.size(); ++square) {
    std::int32_t sinking = ((own[square] + opponent[square]) << 8) | own[square];
    for (std::int32_t& key : largest) {
      const std::int32_t larger = std::max(key, sinking);
      sinking = std::min(key, sinking);
      key = larger;
    }
  }
  std::array<int, kRankedSquares> swing{};
  std::array<int, kRankedSquares> taken{};
  for (std::size_t rank = 0; rank < kRankedSquares; ++rank) {
    const int own_gain = largest[rank] & 255;
    swing[rank] = largest[rank] >> 8;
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
