#include "poe2/minimax/gain_layer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "pattern_gain_layout.hpp"
#include "poe2/minimax/evaluation.hpp"

// The vector paths need 512-bit registers with 16-bit lanes. Each computes exactly what its
// portable twin computes.
#if defined(__AVX512BW__) && defined(__AVX512VL__)
#define POE2_GAIN_LAYER_VECTORS
#include <immintrin.h>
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

#if defined(POE2_GAIN_LAYER_VECTORS)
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
#if defined(POE2_GAIN_LAYER_VECTORS)
  if (__m256i pairs; ranking_pairs(own, opponent, pairs)) {
    RankingFeatures features{};
    _mm256_mask_storeu_epi16(features.data(), 0x0FFF, pairs);
    return features;
  }
#endif
  return ranking_features_portable(own, opponent);
}

std::int64_t gain_layer_residual_portable(const GainLayerTables& layer, int ply,
                                          const SquareGains& own, const SquareGains& opponent,
                                          const GainSummaries& summaries) noexcept {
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
  std::int64_t weighted = 0;
  for (std::size_t unit = 0; unit < sums.size(); ++unit) {
    weighted += std::int64_t{std::max(sums[unit], 0)} * layer.output[unit];
  }
  return residual_of(weighted);
}

std::int64_t gain_layer_residual(const GainLayerTables& layer, int ply, const SquareGains& own,
                                 const SquareGains& opponent,
                                 const GainSummaries& summaries) noexcept {
#if defined(POE2_GAIN_LAYER_VECTORS)
  // The ranking is the longest chain of the evaluation, so it starts first.
  __m256i pairs = _mm256_setzero_si256();
  if (!ranking_pairs(own, opponent, pairs)) {
    const RankingFeatures ranking = ranking_features_portable(own, opponent);
    pairs = _mm256_maskz_loadu_epi16(0x0FFF, ranking.data());
  }
  const auto& rows = layer.weights[static_cast<std::size_t>(ply)];
  // NOLINTBEGIN(portability-simd-intrinsics)
  const __m512i sums = _mm512_add_epi32(
      _mm512_add_epi32(_mm512_load_si512(layer.bias[static_cast<std::size_t>(ply)].data()),
                       gain_pair_sums(rows.data(), summaries)),
      ranking_pair_sums(rows.data() + kGainPairs, pairs));
  // NOLINTEND(portability-simd-intrinsics)
  return residual_of(weighted_units(sums, layer.output));
#else
  return gain_layer_residual_portable(layer, ply, own, opponent, summaries);
#endif
}

}  // namespace poe2::minimax
