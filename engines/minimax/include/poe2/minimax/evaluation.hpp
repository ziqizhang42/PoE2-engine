#ifndef POE2_MINIMAX_EVALUATION_HPP
#define POE2_MINIMAX_EVALUATION_HPP

#include <cstdint>

#include "poe2/board.hpp"

namespace poe2::minimax {

struct PatternGainTables;

// Returns the final-piece-count-normalized score difference from the side-to-move perspective.
// Values are measured in half-points, after the reference handicap (kReferenceHandicapHalfPoints),
// which the engine shifts to the game's.
[[nodiscard]] Score evaluate(const Position& position) noexcept;

// Returns the exact minimax value after the next two placements, using evaluate() at the resulting
// leaf. With fewer than two legal moves, the horizon is truncated at the terminal position.
[[nodiscard]] Score evaluate_two_ply_closure(const Position& position) noexcept;
// Hot-path overload for callers that have already computed the position's legal moves and count.
[[nodiscard]] Score evaluate_two_ply_closure(const Position& position, Bitboard legal_moves,
                                             int empty_count) noexcept;

// The frozen pattern/gain evaluator uses a scale-32 integer accumulator. Search keeps this value
// scaled so fractional residuals participate in alpha-beta comparisons and rounds only at API
// boundaries.
using FixedEvaluation = std::int32_t;
inline constexpr int kPatternGainFractionalBits = 5;
inline constexpr int kPatternGainScale = 1 << kPatternGainFractionalBits;

// Returns two-ply closure plus a net's line-pattern/gain-summary residual in scale-32 units.
// Terminal positions and positions with at most two empty squares retain exact two-ply closure.
// The overload without tables evaluates with the built-in net.
[[nodiscard]] FixedEvaluation evaluate_pattern_gain_fixed(const Position& position) noexcept;
[[nodiscard]] FixedEvaluation evaluate_pattern_gain_fixed(const Position& position,
                                                          const PatternGainTables& tables) noexcept;
// Hot-path overload for callers that have already computed legal moves and their count.
[[nodiscard]] FixedEvaluation evaluate_pattern_gain_fixed(const Position& position,
                                                          Bitboard legal_moves, int empty_count,
                                                          const PatternGainTables& tables) noexcept;

// Round a scale-32 pattern/gain value to the public whole-half-point score, with ties away from
// zero.
[[nodiscard]] Score round_pattern_gain_evaluation(FixedEvaluation value) noexcept;

}  // namespace poe2::minimax

#endif  // POE2_MINIMAX_EVALUATION_HPP
