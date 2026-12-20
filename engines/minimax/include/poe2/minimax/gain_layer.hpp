#ifndef POE2_MINIMAX_GAIN_LAYER_HPP
#define POE2_MINIMAX_GAIN_LAYER_HPP

#include <array>
#include <cstdint>

#include "poe2/board.hpp"
#include "poe2/minimax/net.hpp"

namespace poe2::minimax {

// A side's gain on every square, zero on occupied squares.
using SquareGains = std::array<std::uint8_t, kCellCount>;
using GainSummaries = std::array<std::int64_t, kPatternGainFeatureCount>;
using RankingFeatures = std::array<std::int16_t, kRankingFeatureCount>;

// The ranking features of design pattern-gain-v2. The squares are ranked by swing, the sum of
// both sides' gains there, then by the side to move's gain, largest first. The features are the
// six largest swings; then, over the first 4, 6, and 8 ranks, the sum of the gains taken in
// turn (the side to move's on even ranks, minus the opponent's on odd ranks) and the sum of the
// swings with alternating sign. Squares that tie are equal in both gains, so the features do
// not depend on how the board is turned.
[[nodiscard]] RankingFeatures ranking_features(const SquareGains& own,
                                               const SquareGains& opponent) noexcept;

// The layer's residual in the evaluation's fixed-point unit, for the side to move at `ply`.
[[nodiscard]] std::int64_t gain_layer_residual(const GainLayerTables& layer, int ply,
                                               const SquareGains& own, const SquareGains& opponent,
                                               const GainSummaries& summaries,
                                               const LinePatternCodes& patterns) noexcept;

// The same values without vector instructions. Every build has these. Where a build's flags enable
// SSE4.1, as the browser package's do, ranking_features and gain_layer_residual run the 128-bit
// code below, and where they enable AVX-512 the units' sums run 512-bit code instead; these are
// then used only for squares whose swing exceeds 255.
[[nodiscard]] RankingFeatures ranking_features_portable(const SquareGains& own,
                                                        const SquareGains& opponent) noexcept;
[[nodiscard]] std::int64_t gain_layer_residual_portable(const GainLayerTables& layer, int ply,
                                                        const SquareGains& own,
                                                        const SquareGains& opponent,
                                                        const GainSummaries& summaries,
                                                        const LinePatternCodes& patterns) noexcept;

// The same values with 128-bit vector instructions, written as x86 SSE4.1, which Emscripten turns
// into WebAssembly's. Every Clang build for x86-64 has them, whatever its flags, so that tests can
// compare them with the portable code where can_run_128_bit_gain_layer() is true.
#if defined(__SSE4_1__) || (defined(__x86_64__) && defined(__clang__))
#define POE2_GAIN_LAYER_128_BIT
[[nodiscard]] bool can_run_128_bit_gain_layer() noexcept;
[[nodiscard]] RankingFeatures ranking_features_128_bit(const SquareGains& own,
                                                       const SquareGains& opponent) noexcept;
[[nodiscard]] std::int64_t gain_layer_residual_128_bit(const GainLayerTables& layer, int ply,
                                                       const SquareGains& own,
                                                       const SquareGains& opponent,
                                                       const GainSummaries& summaries,
                                                       const LinePatternCodes& patterns) noexcept;
#endif

// The ranking with 512-bit vector instructions, for tests. No search runs it: on the processor it
// was measured on, a Ryzen 7 7700, which executes 512-bit instructions at half width, the 128-bit
// ranking is faster (docs/research-log.md, 2026-12-05). It is kept for a processor on which it
// measures faster.
#if defined(__AVX512BW__) && defined(__AVX512VL__)
#define POE2_GAIN_LAYER_512_BIT
[[nodiscard]] RankingFeatures ranking_features_512_bit(const SquareGains& own,
                                                       const SquareGains& opponent) noexcept;
#endif

}  // namespace poe2::minimax

#endif  // POE2_MINIMAX_GAIN_LAYER_HPP
