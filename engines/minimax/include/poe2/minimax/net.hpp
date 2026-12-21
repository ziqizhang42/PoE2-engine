#ifndef POE2_MINIMAX_NET_HPP
#define POE2_MINIMAX_NET_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace poe2::minimax {

class NetError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

inline constexpr std::string_view kPatternGainDesign = "pattern-gain-v1";
// pattern-gain-v1 plus a layer of units over the gain summaries and the ranking features.
inline constexpr std::string_view kPatternGainLayerDesign = "pattern-gain-v2";

// v3 also feeds both sides' unblocked segment counts into the same layer.
inline constexpr std::string_view kPatternGainSegmentDesign = "pattern-gain-v3";

// v4 ranks both immediate gains and gains blended with open-line potential.
inline constexpr std::string_view kPatternGainPotentialDesign = "pattern-gain-v4";

inline constexpr std::size_t kPatternGainPlyCount = 50;
inline constexpr std::size_t kPatternGainLineCount = 36;
using LinePatternCodes = std::array<std::uint16_t, kPatternGainLineCount>;
inline constexpr std::size_t kPatternGainLineKnotCount = 3;
inline constexpr std::size_t kPatternGainOrbitCount = 1716;
inline constexpr std::size_t kPatternGainKnotCount = 5;
inline constexpr std::size_t kPatternGainFeatureCount = 19;
inline constexpr std::size_t kPatternGainRawPatternCount = 3276;
// The design fixes its phase knots, so interpolation divides by constants. Files still state
// them, and a net with other knots is a different design.
inline constexpr std::array<std::uint8_t, kPatternGainLineKnotCount> kPatternGainLineKnots{
    {0, 28, 49}};
inline constexpr std::array<std::uint8_t, kPatternGainKnotCount> kPatternGainKnots{
    {0, 12, 24, 36, 49}};

inline constexpr std::size_t kGainLayerUnitCount = 16;
inline constexpr std::size_t kRankingFeatureCount = 12;
// The layer reads the gain summaries, then the ranking features.
inline constexpr std::size_t kGainLayerInputCount = kPatternGainFeatureCount + kRankingFeatureCount;
inline constexpr std::size_t kSegmentFeatureCount = 54;
inline constexpr std::size_t kSegmentLayerInputCount = kGainLayerInputCount + kSegmentFeatureCount;
inline constexpr std::size_t kPotentialFeatureCount = kRankingFeatureCount + 4;
inline constexpr std::size_t kPotentialLayerInputCount =
    kSegmentLayerInputCount + kPotentialFeatureCount;
// No line of length at most seven can contain three disjoint spans of length two
// separated by opposing stones. There are 36 scoring lines.
inline constexpr int kSegmentCountBound = 2 * kPatternGainLineCount;
// A layer weight or bias counts 2^-10, and an output weight 2^-12.
inline constexpr int kGainLayerWeightBits = 10;
inline constexpr int kGainLayerOutputBits = 12;
// The largest magnitude each input can take: four gains a side, four counts of squares a side,
// two flags, and a gain; then six swings, and for the first 4, 6, and 8 ranks a sum of
// alternating gains and a sum of alternating swings.
inline constexpr std::array<std::int32_t, kGainLayerInputCount> kGainLayerInputBounds{
    {255, 255, 255, 255, 255, 255, 255, 255, 49,  49,  49,  49,  49,  49,   49, 49,
     1,   1,   255, 510, 510, 510, 510, 510, 510, 510, 510, 765, 510, 1020, 510}};
// At most 160 quarter points per line, shared by the two players. The blend
// adds the immediate gain (<=255) to three quarters of this potential. Rounding
// both sides separately can add one to a swing. Alternating sorted swings
// sum to at most the first swing.
inline constexpr int kMaximumLinePotential = 2 * 8 + 4 * 8 + 3 * 16 + 2 * 32;
inline constexpr int kMaximumBlendedGain = 3 * kMaximumLinePotential + 255;
inline constexpr int kMaximumBlendedSwing = 3 * kMaximumLinePotential + 2 * 255 + 1;
inline constexpr auto kPotentialInputBounds = [] {
  constexpr int gain = kMaximumBlendedGain;
  constexpr int swing = kMaximumBlendedSwing;
  return std::array<int, kPotentialFeatureCount>{swing,    swing, swing,    swing, swing,    swing,
                                                 2 * gain, swing, 3 * gain, swing, 4 * gain, swing,
                                                 gain,     gain,  gain,     gain};
}();
// Keeps every unit's sum inside 32 bits whatever its 16-bit weights are.
inline constexpr std::int32_t kMaximumGainLayerBias = std::int32_t{1} << 30;
// Bounds the layer's residual by 2^29, like the line and gain residuals together: the sum over
// units of the unit's largest sum times its output weight, in units of 2^-22.
inline constexpr std::int64_t kMaximumGainLayerReach = std::int64_t{1} << 46;

// The layer as the evaluator reads it. At each ply it holds every unit's bias and weights
// interpolated between the knots around the ply and rounded. Inputs are taken two at a time, so
// a row holds each unit's two weights for one pair: the gain summaries fill ten pairs, the last
// with a zero weight, and the ranking features six.
struct GainLayerTables {
  static constexpr std::size_t kGainPairCount = (kPatternGainFeatureCount + 1) / 2;
  static constexpr std::size_t kRankingPairCount = kRankingFeatureCount / 2;
  using PairWeights = std::array<std::int16_t, 2 * kGainLayerUnitCount>;
  using UnitValues = std::array<std::int32_t, kGainLayerUnitCount>;

  alignas(64) std::array<std::array<PairWeights, kGainPairCount + kRankingPairCount>,
                         kPatternGainPlyCount> weights{};
  alignas(64) std::array<UnitValues, kPatternGainPlyCount> bias{};
  alignas(64) UnitValues output{};

  // Patterns with the same segment counts share one row of
  // precomputed contributions per ply, before activation.
  struct SegmentTable {
    std::array<std::uint16_t, kPatternGainRawPatternCount> index{};
    std::array<std::vector<UnitValues>, kPatternGainPlyCount> rows;
  };
  std::unique_ptr<SegmentTable> segments;

  struct alignas(16) LinePotentials {
    // Both players at each offset, including a zero pair for a missing diagonal.
    std::array<std::array<std::uint8_t, 2>, 8> sides{};
  };
  struct PotentialTable {
    std::array<LinePotentials, kPatternGainRawPatternCount> lines{};
    alignas(64) std::array<std::array<PairWeights, kPotentialFeatureCount / 2>,
                           kPatternGainPlyCount> weights{};
  };
  std::unique_ptr<PotentialTable> potentials;
};

// The evaluator's lookup layout. A net fills it once when loaded; search reads it unchanged.
// A weight here is the interpolation numerator at one ply: the weights of the two knots around
// the ply, each scaled by the ply's distance to the other knot. An evaluation therefore sums
// one row per residual and divides the sum by the knot spacing, which gives exactly the value
// of interpolating the two knots' sums.
struct PatternGainTables {
  std::array<std::array<std::int32_t, kPatternGainRawPatternCount>, kPatternGainPlyCount>
      line_weights{};
  std::array<std::int32_t, kPatternGainPlyCount> intercept{};
  std::array<std::array<std::int32_t, kPatternGainFeatureCount>, kPatternGainPlyCount>
      gain_weights{};
  bool has_layer = false;
  GainLayerTables layer;
};

// The layer at the five gain knots, in file order.
struct GainLayerParameters {
  // Knot-major: bias [knot * kGainLayerUnitCount + unit].
  std::array<std::int32_t, kPatternGainKnotCount * kGainLayerUnitCount> bias{};
  // Each knot and unit has a row of 31 (v2), 85 (v3) or 101 (v4) input weights.
  static constexpr std::size_t kRows = kPatternGainKnotCount * kGainLayerUnitCount;
  std::vector<std::int16_t> weights = std::vector<std::int16_t>(kRows * kGainLayerInputCount);
  std::array<std::int16_t, kGainLayerUnitCount> output{};

  [[nodiscard]] bool has_potentials() const noexcept {
    return weights.size() == kRows * kPotentialLayerInputCount;
  }
  [[nodiscard]] bool has_segments() const noexcept {
    return weights.size() == kRows * kSegmentLayerInputCount || has_potentials();
  }
  [[nodiscard]] std::size_t input_count() const noexcept {
    if (has_potentials()) {
      return kPotentialLayerInputCount;
    }
    return has_segments() ? kSegmentLayerInputCount : kGainLayerInputCount;
  }

  friend bool operator==(const GainLayerParameters&, const GainLayerParameters&) = default;
};

struct PatternGainParameters {
  std::array<std::uint8_t, kPatternGainLineKnotCount> line_knots{};
  std::array<std::uint8_t, kPatternGainKnotCount> gain_knots{};
  std::array<std::int32_t, kPatternGainPlyCount> intercept{};
  // Knot-major: weight [knot * kPatternGainOrbitCount + orbit].
  std::array<std::int16_t, kPatternGainLineKnotCount * kPatternGainOrbitCount> line_weights{};
  // Knot-major: weight [knot * kPatternGainFeatureCount + feature].
  std::array<std::int16_t, kPatternGainKnotCount * kPatternGainFeatureCount> gain_weights{};
  // Present from v2 onwards.
  std::optional<GainLayerParameters> layer;

  [[nodiscard]] std::string_view design() const noexcept {
    if (!layer) {
      return kPatternGainDesign;
    }
    if (layer->has_potentials()) {
      return kPatternGainPotentialDesign;
    }
    return layer->has_segments() ? kPatternGainSegmentDesign : kPatternGainLayerDesign;
  }
};

using NetMetadata = std::vector<std::pair<std::string, std::string>>;

class Net final {
 public:
  Net(std::string sha256, NetMetadata metadata, const PatternGainParameters& parameters);

  [[nodiscard]] std::string_view design() const noexcept { return parameters_.design(); }
  [[nodiscard]] std::string_view sha256() const noexcept { return sha256_; }
  // The first 12 hex digits of the identity hash: the file hash, or for a net converted from a
  // C++ header the header's hash recorded as `header_sha256`, which earlier records used.
  [[nodiscard]] std::string_view id() const noexcept { return id_; }
  [[nodiscard]] std::string_view name() const noexcept;
  [[nodiscard]] std::string_view metadata_value(std::string_view key) const noexcept;
  [[nodiscard]] const NetMetadata& metadata() const noexcept { return metadata_; }
  [[nodiscard]] const PatternGainParameters& parameters() const noexcept { return parameters_; }
  [[nodiscard]] const PatternGainTables& pattern_gain() const noexcept { return tables_; }

 private:
  std::string sha256_;
  std::string id_;
  NetMetadata metadata_;
  PatternGainParameters parameters_;
  PatternGainTables tables_;
};

[[nodiscard]] std::span<const std::string_view> supported_net_designs() noexcept;

// Parses and validates a complete net file, or returns a reason the user can act on. It does not
// throw for a bad file, so builds that cannot catch exceptions (the browser package) can use it.
[[nodiscard]] std::expected<std::shared_ptr<const Net>, std::string> try_parse_net(
    std::span<const std::uint8_t> bytes);
// The same, throwing NetError with the reason.
[[nodiscard]] std::shared_ptr<const Net> parse_net(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::shared_ptr<const Net> load_net_file(const std::filesystem::path& path);

// The parameters decide the tables written; a design they do not belong to makes a file that
// parse_net refuses.
[[nodiscard]] std::vector<std::uint8_t> serialize_net(std::string_view design,
                                                      const NetMetadata& metadata,
                                                      const PatternGainParameters& parameters);

// The net built into this engine, used whenever no file is given.
[[nodiscard]] const std::shared_ptr<const Net>& default_net();

}  // namespace poe2::minimax

#endif  // POE2_MINIMAX_NET_HPP
