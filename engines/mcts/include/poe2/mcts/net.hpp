#ifndef POE2_MCTS_NET_HPP
#define POE2_MCTS_NET_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/board.hpp"
#include "poe2/minimax/net.hpp"

// MCTS's own nets: a policy over the moves and a value, read by PUCT (docs/mcts.md, Nets). They
// share minimax's file container, names, and IDs, and are refused by minimax.
namespace poe2::mcts {

inline constexpr std::string_view kMctsV0Design = "mcts-v0";

// The largest handicap either way, in half-points, that a net evaluates positions with: up to it
// every logit stays within 32 bits. The browser package's requests go up to the same.
inline constexpr int kLargestNetHandicapHalfPoints = 1000;
// mcts-v0 plus a value that reads the patterns of stones on the scoring lines and summaries of
// the gains.
inline constexpr std::string_view kMctsV1Design = "mcts-v1";
// mcts-v1 plus a policy that reads, for each empty square, the pattern of stones on each scoring
// line through it and the square's place on that line.
inline constexpr std::string_view kMctsV2Design = "mcts-v2";
// mcts-v2's policy plus an exact-integer NNUE value head (16-dim line-pattern embeddings summed
// over the 36 scoring lines, 19 gain summaries, 12 ranking features, 3 clamped margin bands, a
// 50 -> 64 -> 32 -> 1 SCReLU MLP with per-ply first-layer bias, and a non-negative linear margin
// skip).
inline constexpr std::string_view kMctsV3Design = "mcts-v3";
// mcts-v3 plus a policy residual: for each empty square, 32 SCReLU units read a learned row for
// each scoring line through it (by its marked pattern), its class and phase, its gains, and the
// value's first hidden layer, and add a learned sum of them to its policy logit.
inline constexpr std::string_view kMctsV4Design = "mcts-v4";
inline constexpr std::string_view kMctsV5Design = "mcts-v5";

// The squares of the board fall into 10 classes under its turns and mirrors.
inline constexpr std::size_t kSquareClassCount = 10;
// mcts-v0's policy changes with the phase of the game: plies 0-6, 7-13, ..., 42-48.
inline constexpr int kPliesPerPhase = 7;
inline constexpr std::size_t kPhaseCount = 7;
// The value has weights for each ply at which a move is left to make, 0 through 48.
inline constexpr std::size_t kValuePlyCount = kCellCount;
// A logit counts 2^-10: a weight of 1024 adds 1 to a logit.
inline constexpr int kLogitFractionalBits = 10;
inline constexpr double kLogitScale = 1 << kLogitFractionalBits;
inline constexpr double kSoftPolicyTemperature = 1.25;
// Keeps every logit well inside 32 bits (see net.cpp).
inline constexpr std::int32_t kMaximumValueIntercept = std::int32_t{1} << 24;

// mcts-v1's value has one weight for each pattern of stones a scoring line can hold, a pattern and
// its reverse sharing one, and one for each of 19 summaries of the gains. Each weight is given at
// knots of the ply and interpolated between them.
inline constexpr std::size_t kScoringLineCount = 36;
inline constexpr std::size_t kLinePatternCount = 3276;
inline constexpr std::size_t kLinePatternOrbitCount = 1716;
inline constexpr std::size_t kGainSummaryCount = 19;
inline constexpr std::array<std::uint8_t, 3> kLineKnots{{0, 28, 49}};
inline constexpr std::array<std::uint8_t, 5> kGainKnots{{0, 12, 24, 36, 49}};
// mcts-v2's policy has one weight per phase for each pattern of a scoring line with one of its
// empty squares marked, a marked pattern and its reverse sharing one (see policy_line_classes).
inline constexpr std::size_t kPolicyLineClassCount = 3573;
inline constexpr std::size_t kPolicyLineWeightCount = kPhaseCount * kPolicyLineClassCount;

// mcts-v3's NNUE value head dimensions and validation bounds (exact int16/int32 arithmetic with
// guaranteed overflow safety across all legal boards and handicaps).
inline constexpr std::size_t kV3EmbeddingDim = 16;
inline constexpr std::size_t kV3RankingFeatureCount = 12;
inline constexpr std::size_t kV3MarginBandCount = 3;
inline constexpr std::size_t kV3BoardFeatureCount =
    kGainSummaryCount + kV3RankingFeatureCount + kV3MarginBandCount;
inline constexpr std::size_t kV3Hidden1 = 64;
inline constexpr std::size_t kV3Hidden2 = 32;
inline constexpr std::size_t kV3LineEmbeddingWeightCount = kLinePatternOrbitCount * kV3EmbeddingDim;
inline constexpr std::size_t kV3W1LineWeightCount = kV3Hidden1 * kV3EmbeddingDim;
inline constexpr std::size_t kV3W1BoardWeightCount = kV3Hidden1 * kV3BoardFeatureCount;
inline constexpr std::size_t kV3B1PlyWeightCount = kValuePlyCount * kV3Hidden1;
inline constexpr std::size_t kV3W2WeightCount = kV3Hidden2 * kV3Hidden1;
inline constexpr std::int16_t kV3MaxLineEmbedding = 900;
inline constexpr std::int16_t kV3MaxW1Line = 4096;
inline constexpr std::int32_t kV3MaxHiddenBias = std::int32_t{1} << 26;

// mcts-v4's policy residual. Its pre-activations count 2^-8 and are exact 16-bit integers: a
// base weight, the context (clamped), four rows times 2^kV4RowShift, and two gain weights times
// gains capped at kV4GainCap stay within 16 bits by these bounds (see net.cpp).
inline constexpr std::size_t kV4PolicyHidden = 32;
inline constexpr std::size_t kV4RowWeightCount = kPolicyLineClassCount * kV4PolicyHidden;
inline constexpr std::size_t kV4BaseWeightCount = kPhaseCount * kSquareClassCount * kV4PolicyHidden;
inline constexpr std::size_t kV4ContextWeightCount = kV4PolicyHidden * kV3Hidden1;
// The int16 table holds the base, own-gain, opponent-gain, context, and output weights in turn.
inline constexpr std::size_t kV4LayerWeightCount =
    kV4BaseWeightCount + (3 * kV4PolicyHidden) + kV4ContextWeightCount;
inline constexpr int kV4RowShift = 3;
inline constexpr std::int8_t kV4MaxRow = 127;
inline constexpr std::int16_t kV4MaxBase = 4096;
inline constexpr std::int16_t kV4MaxGainWeight = 128;
inline constexpr int kV4GainCap = 64;
inline constexpr std::int32_t kV4ContextLimit = 8192;
inline constexpr std::size_t kV5Hidden = 8;
inline constexpr std::size_t kV5Inputs = 2 * kV4PolicyHidden;
inline constexpr std::size_t kV5MatrixSize = kV5Inputs * kV5Hidden;
inline constexpr std::size_t kV5MixSize = kV5MatrixSize + (2 * kV5Hidden);

// The class of each square, numbered in the order the classes first appear by square index: a1
// is class 0, b1 class 1, and so on.
[[nodiscard]] const std::array<std::uint8_t, kCellCount>& square_classes() noexcept;

[[nodiscard]] constexpr std::size_t phase_of_ply(int ply) noexcept {
  return static_cast<std::size_t>(ply / kPliesPerPhase);
}

// The weights mcts-v1 adds to mcts-v0's value, in file order.
struct ValuePatternParameters {
  // Knot-major: [knot * kLinePatternOrbitCount + orbit].
  std::array<std::int16_t, kLineKnots.size() * kLinePatternOrbitCount> line{};
  // Knot-major: [knot * kGainSummaryCount + summary], each times the summary.
  std::array<std::int16_t, kGainKnots.size() * kGainSummaryCount> gain{};

  friend bool operator==(const ValuePatternParameters&, const ValuePatternParameters&) = default;
};

// The weights mcts-v2 and later designs add to mcts-v1's policy, in file order.
struct PolicyPatternParameters {
  // Phase-major: [phase * kPolicyLineClassCount + class].
  std::vector<std::int16_t> line = std::vector<std::int16_t>(kPolicyLineWeightCount);

  friend bool operator==(const PolicyPatternParameters&, const PolicyPatternParameters&) = default;
};

// The NNUE value weights of design mcts-v3, in file order.
struct ValueNnueParameters {
  // [orbit * kV3EmbeddingDim + dim], scale 2^10, within +/-kV3MaxLineEmbedding.
  std::vector<std::int16_t> line_emb = std::vector<std::int16_t>(kV3LineEmbeddingWeightCount);
  // [unit * kV3EmbeddingDim + dim], scale 2^9, within +/-kV3MaxW1Line.
  std::vector<std::int16_t> w1_line = std::vector<std::int16_t>(kV3W1LineWeightCount);
  // [unit * kV3BoardFeatureCount + feature], scale 2^12.
  std::vector<std::int16_t> w1_board = std::vector<std::int16_t>(kV3W1BoardWeightCount);
  // [ply * kV3Hidden1 + unit], scale 2^12, within +/-kMaximumValueIntercept.
  std::vector<std::int32_t> b1_ply = std::vector<std::int32_t>(kV3B1PlyWeightCount);
  // [unit * kV3Hidden1 + input], scale 2^10.
  std::vector<std::int16_t> w2 = std::vector<std::int16_t>(kV3W2WeightCount);
  // [unit], scale 2^18, within +/-kV3MaxHiddenBias.
  std::array<std::int32_t, kV3Hidden2> b2{};
  // [input], scale 2^10.
  std::array<std::int16_t, kV3Hidden2> w3{};
  // Scale 2^18, within +/-kV3MaxHiddenBias.
  std::int32_t b3 = 0;
  // Non-negative, scale 2^10 per 32 half-points of margin.
  std::int16_t margin_slope = 0;

  friend bool operator==(const ValueNnueParameters&, const ValueNnueParameters&) = default;
};

// The policy residual of design mcts-v4, in file order: the rows (int8), then one int16 table of
// base, own_gain, opponent_gain, context, and out.
struct PolicyResidualParameters {
  // [line class * kV4PolicyHidden + unit], scale 2^5, within +/-kV4MaxRow.
  std::vector<std::int8_t> rows = std::vector<std::int8_t>(kV4RowWeightCount);
  // [(phase * kSquareClassCount + class) * kV4PolicyHidden + unit], scale 2^8, within
  // +/-kV4MaxBase.
  std::vector<std::int16_t> base = std::vector<std::int16_t>(kV4BaseWeightCount);
  // [unit], scale 2^8 per point the side to move would gain, within +/-kV4MaxGainWeight.
  std::array<std::int16_t, kV4PolicyHidden> own_gain{};
  // [unit], scale 2^8 per point the opponent would gain, within +/-kV4MaxGainWeight.
  std::array<std::int16_t, kV4PolicyHidden> opponent_gain{};
  // [unit * kV3Hidden1 + input], scale 2^8, read against the value's first layer at 2^8.
  std::vector<std::int16_t> context = std::vector<std::int16_t>(kV4ContextWeightCount);
  // [unit], scale 2^10.
  std::array<std::int16_t, kV4PolicyHidden> out{};

  friend bool operator==(const PolicyResidualParameters&,
                         const PolicyResidualParameters&) = default;
};

// mcts-v5's last table. Each matrix row reads the local units then the sum of
// neighboring legal units divided by eight. Its weights must fit signed bytes.
struct PolicyMixParameters {
  std::array<std::int16_t, kV5MatrixSize> matrix{};  // Scale 2^6.
  std::array<std::int16_t, kV5Hidden> bias{};        // Scale 2^8.
  std::array<std::int16_t, kV5Hidden> out{};         // Scale 2^10.

  friend bool operator==(const PolicyMixParameters&, const PolicyMixParameters&) = default;
};

// Every learned value of a net, in file order.
struct MctsNetParameters {
  // [phase * kSquareClassCount + class].
  std::array<std::int16_t, kPhaseCount * kSquareClassCount> square_class{};
  // Per phase, times the points the side to move would gain on the square.
  std::array<std::int16_t, kPhaseCount> own_gain{};
  // Per phase, times the points the opponent would gain on the square.
  std::array<std::int16_t, kPhaseCount> opponent_gain{};
  // Per ply (designs mcts-v0, mcts-v1, mcts-v2; zero in later designs).
  std::array<std::int32_t, kValuePlyCount> value_intercept{};
  // Per ply, times the side to move's margin in half-points after the handicap (mcts-v0..v2).
  std::array<std::int16_t, kValuePlyCount> value_slope{};
  // Present in designs mcts-v1 and mcts-v2.
  std::optional<ValuePatternParameters> value_patterns;
  // Present from mcts-v2.
  std::optional<PolicyPatternParameters> policy_patterns;
  // Present from mcts-v3.
  std::optional<ValueNnueParameters> value_nnue;
  // Present from mcts-v4.
  std::optional<PolicyResidualParameters> policy_residual;
  std::optional<PolicyMixParameters> policy_mix;

  friend bool operator==(const MctsNetParameters&, const MctsNetParameters&) = default;
};

// A net's integer outputs for one position that is not over, all in units of 2^-10.
struct NetOutput {
  // The logit of each legal move; other squares hold 0.
  std::array<std::int32_t, kCellCount> policy_logits{};
  // The logit of the side to move's chance of winning.
  std::int32_t value_logit = 0;

  friend bool operator==(const NetOutput&, const NetOutput&) = default;
};

// Compact evaluation output for a PUCT leaf: the value logit and, when requested, the legal moves
// in ascending square order with their priors. Only the first `move_count` entries of `moves`
// and `priors` are populated.
struct LeafEvaluation {
  std::int32_t value_logit = 0;
  std::size_t move_count = 0;
  std::array<std::uint8_t, kCellCount> moves;
  std::array<float, kCellCount> priors;
};

class MctsNet final {
 public:
  MctsNet(std::string sha256, minimax::NetMetadata metadata, const MctsNetParameters& parameters);

  [[nodiscard]] std::string_view design() const noexcept {
    if (parameters_.policy_mix.has_value()) {
      return kMctsV5Design;
    }
    if (parameters_.policy_residual.has_value()) {
      return kMctsV4Design;
    }
    if (parameters_.value_nnue.has_value()) {
      return kMctsV3Design;
    }
    if (parameters_.policy_patterns.has_value()) {
      return kMctsV2Design;
    }
    return parameters_.value_patterns.has_value() ? kMctsV1Design : kMctsV0Design;
  }
  [[nodiscard]] std::string_view sha256() const noexcept { return sha256_; }
  // The first 12 hex digits of the file's SHA-256.
  [[nodiscard]] std::string_view id() const noexcept {
    return std::string_view{sha256_}.substr(0, 12);
  }
  [[nodiscard]] std::string_view name() const noexcept;
  [[nodiscard]] std::string_view metadata_value(std::string_view key) const noexcept;
  [[nodiscard]] const minimax::NetMetadata& metadata() const noexcept { return metadata_; }
  [[nodiscard]] const MctsNetParameters& parameters() const noexcept { return parameters_; }

  // Evaluates positions[i] into outputs[i], with Player 2's handicap, which the value reads in
  // the side to move's margin. Every position must have a legal move, and the handicap must lie
  // within kLargestNetHandicapHalfPoints either way. Nets learn from games at one handicap (the
  // nets so far at kReferenceHandicapHalfPoints), so with another the value extrapolates from
  // margins they did not learn. A search passes one position at a time; a net that runs faster on
  // many at once can take more without the search's interface changing.
  void evaluate(std::span<const Position> positions, std::span<NetOutput> outputs,
                int handicap_half_points = kStandardHandicapHalfPoints) const;

  // Evaluates one position from its bitboards alone. When `with_policy` is true, populates
  // `out.moves` and `out.priors` in ascending square order. The positive, finite
  // temperature applies only to the softmax over the legal moves.
  void evaluate_leaf(Bitboard player_one, Bitboard player_two, Player side_to_move, int ply,
                     int handicap_half_points, bool with_policy, LeafEvaluation& out,
                     double policy_temperature = 1.0) const noexcept;

 private:
  struct LineWeightPair {
    std::int16_t lower = 0;
    std::int16_t upper = 0;
  };

  struct V3Tables {
    static constexpr std::size_t kBoardPadded = 48;
    alignas(32) std::array<std::array<std::int16_t, kV3EmbeddingDim>,
                           kLinePatternCount> line_emb_by_pattern{};
    alignas(32) std::array<std::array<std::int16_t, kV3EmbeddingDim>, kV3Hidden1> w1_line{};
    alignas(32) std::array<std::array<std::int16_t, kBoardPadded>, kV3Hidden1> w1_board{};
    alignas(32) std::array<std::array<std::int32_t, kV3Hidden1>, kValuePlyCount> b1_ply{};
    alignas(32) std::array<std::array<std::int16_t, kV3Hidden1>, kV3Hidden2> w2{};
    alignas(32) std::array<std::int32_t, kV3Hidden2> b2{};
    alignas(32) std::array<std::int16_t, kV3Hidden2> w3{};
    std::int32_t b3 = 0;
    std::int16_t margin_slope = 0;
  };

  struct V5Tables {
#if defined(__wasm_simd128__)
    // Two signed 16-bit weights per dot product, local projections before neighbors.
    alignas(16) std::array<std::array<std::int16_t, 4 * kV5Hidden>, kV4PolicyHidden / 2> pairs{};
#else
    // Four consecutive input bytes per dot product, local outputs before neighbor outputs.
    alignas(64) std::array<std::array<std::int8_t, 8 * kV5Hidden>, kV4PolicyHidden / 4> blocks{};
#endif
    std::array<std::int32_t, kV5Hidden> bias{};
    std::array<std::int32_t, kV5Hidden> out{};
  };

  struct V4Tables {
    // One row per line class, and a last row of zeros for places that are occupied or beyond
    // their line.
    alignas(
        32) std::array<std::array<std::int8_t, kV4PolicyHidden>, kPolicyLineClassCount + 1> rows{};
    // The row of each place [pattern * kBoardSize + place], as for mcts-v2's policy weights.
    std::array<std::uint16_t, kLinePatternCount * kBoardSize> row_of_place{};
    alignas(32) std::array<std::array<std::array<std::int16_t, kV4PolicyHidden>, kSquareClassCount>,
                           kPhaseCount> base{};
    alignas(32) std::array<std::int16_t, kV4PolicyHidden> own_gain{};
    alignas(32) std::array<std::int16_t, kV4PolicyHidden> opponent_gain{};
    alignas(32) std::array<std::array<std::int16_t, kV3Hidden1>, kV4PolicyHidden> context{};
    alignas(32) std::array<std::int16_t, kV4PolicyHidden> out{};
    std::unique_ptr<V5Tables> mix;
  };

  struct PrecomputedTables {
    std::array<std::array<std::int16_t, kCellCount>, kPhaseCount> square_class{};
    std::array<std::array<LineWeightPair, kLinePatternCount>, kLineKnots.size() - 1> line{};
    std::array<std::array<std::int32_t, kGainSummaryCount>, kValuePlyCount> gain{};
    // Policy weights from mcts-v2 by phase, then [pattern * kBoardSize + place],
    // with the pattern numbered as for the value; empty for other designs, whose nets keep their
    // size.
    std::vector<std::int16_t> policy_line;
    // NNUE value tables from mcts-v3 onward.
    std::unique_ptr<V3Tables> v3;
    // Policy residual tables from mcts-v4 onward.
    std::unique_ptr<V4Tables> v4;
  };

  std::string sha256_;
  minimax::NetMetadata metadata_;
  MctsNetParameters parameters_;
  PrecomputedTables tables_;
};

// Portable scalar evaluation of an mcts-v3 net's value logit, for tests comparing against the
// SIMD path.
[[nodiscard]] std::int32_t evaluate_v3_value_portable(
    const MctsNet& net, const Position& position,
    int handicap_half_points = kStandardHandicapHalfPoints) noexcept;

// Scalar policy for mcts-v4 and mcts-v5, computed from the parameters alone for comparison
// with the SIMD path. Squares that are not legal moves hold 0.
[[nodiscard]] std::array<std::int32_t, kCellCount> evaluate_v4_policy_portable(
    const MctsNet& net, const Position& position,
    int handicap_half_points = kStandardHandicapHalfPoints) noexcept;

// The orbit of each pattern a scoring line can hold, numbered as minimax's pattern-gain numbers
// them (docs/nets.md): a line's pattern counts the side to move's stones as 1 and the
// opponent's as 2, a base-3 digit per cell along the line, after the patterns of shorter lines.
[[nodiscard]] const std::array<std::uint16_t, kLinePatternCount>& line_pattern_orbits() noexcept;

// The class of each line pattern with one empty square marked, at [pattern * kBoardSize + place]
// for a pattern numbered as line_pattern_orbits numbers them, and kPolicyLineClassCount where the
// place is occupied or beyond the line. Classes are numbered by line length, then by pattern
// number, then by place, a marked pattern and its reverse sharing the first number either gets.
[[nodiscard]] std::vector<std::uint16_t> policy_line_classes();

// The side to move's margin in half-points after Player 2's handicap: the value's input.
[[nodiscard]] Score side_to_move_margin(
    const Position& position, int handicap_half_points = kStandardHandicapHalfPoints) noexcept;

// The prior of each legal move, the softmax of the policy logits over the legal moves; 0 for
// every other square.
[[nodiscard]] std::array<float, kCellCount> policy_priors(const NetOutput& output,
                                                          Bitboard legal_moves) noexcept;
// The side to move's chance of winning, the logistic function of the value logit.
[[nodiscard]] double value_win_chance(std::int32_t value_logit) noexcept;

[[nodiscard]] std::span<const std::string_view> supported_mcts_net_designs() noexcept;
[[nodiscard]] bool is_mcts_net_design(std::string_view design) noexcept;

// As minimax's try_parse_net, for MCTS designs.
[[nodiscard]] std::expected<std::shared_ptr<const MctsNet>, std::string> try_parse_mcts_net(
    std::span<const std::uint8_t> bytes);
// Throws minimax::NetError with the reason.
[[nodiscard]] std::shared_ptr<const MctsNet> parse_mcts_net(std::span<const std::uint8_t> bytes);
// The net compiled into the engine, engines/mcts/nets/default.poe2net.
[[nodiscard]] const std::shared_ptr<const MctsNet>& built_in_net();
[[nodiscard]] std::vector<std::uint8_t> serialize_mcts_net(const minimax::NetMetadata& metadata,
                                                           const MctsNetParameters& parameters);

// A net file of either engine's designs.
struct LoadedNet {
  std::shared_ptr<const minimax::Net> minimax;
  std::shared_ptr<const MctsNet> mcts;
};

// Loads a net of any design this engine runs, minimax's or its own, or throws minimax::NetError
// naming the file and the reason.
[[nodiscard]] LoadedNet load_any_net_file(const std::filesystem::path& path);

}  // namespace poe2::mcts

#endif  // POE2_MCTS_NET_HPP
