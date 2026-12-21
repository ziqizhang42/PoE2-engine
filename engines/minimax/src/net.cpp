#include "poe2/minimax/net.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "line_potential.hpp"
#include "pattern_gain_layout.hpp"
#include "poe2/minimax/default_net_bytes.hpp"
#include "poe2/minimax/evaluation.hpp"
#include "poe2/minimax/net_container.hpp"

namespace poe2::minimax {

namespace {

constexpr std::array<std::string_view, 4> kSupportedDesigns{
    {kPatternGainDesign, kPatternGainLayerDesign, kPatternGainSegmentDesign,
     kPatternGainPotentialDesign}};

// pattern-gain-v1 tables, in file order: line knots (u8), gain knots (u8), intercepts (i32),
// line weights (i16), gain weights (i16). pattern-gain-v2 adds the layer's biases (i32),
// weights (i16), and output weights (i16).
constexpr std::size_t kLineWeightCount = kPatternGainLineKnotCount * kPatternGainOrbitCount;
constexpr std::size_t kGainWeightCount = kPatternGainKnotCount * kPatternGainFeatureCount;
constexpr std::size_t kLayerBiasCount = kPatternGainKnotCount * kGainLayerUnitCount;
constexpr std::size_t kLayerWeightCount = kLayerBiasCount * kGainLayerInputCount;
constexpr std::size_t kPatternGainTableCount = 5;
constexpr std::array<std::uint32_t, 8> kTableSizes{{
    kPatternGainLineKnotCount,
    kPatternGainKnotCount,
    kPatternGainPlyCount,
    kLineWeightCount,
    kGainWeightCount,
    kLayerBiasCount,
    kLayerWeightCount,
    kGainLayerUnitCount,
}};

[[nodiscard]] std::span<const std::uint32_t> table_sizes(std::string_view design) noexcept {
  static constexpr auto segment_sizes = [] {
    auto result = kTableSizes;
    result[6] = kLayerBiasCount * kSegmentLayerInputCount;
    return result;
  }();
  static constexpr auto potential_sizes = [] {
    auto result = kTableSizes;
    result[6] = kLayerBiasCount * kPotentialLayerInputCount;
    return result;
  }();
  if (design == kPatternGainPotentialDesign) {
    return potential_sizes;
  }
  if (design == kPatternGainSegmentDesign) {
    return segment_sizes;
  }
  return std::span{kTableSizes}.first(design == kPatternGainLayerDesign ? kTableSizes.size()
                                                                        : kPatternGainTableCount);
}

// With weights of any 16-bit value and a bias within its limit, a unit's sum fits 32 bits.
static_assert([] {
  std::int64_t reach = kMaximumGainLayerBias;
  for (const std::int32_t bound : kGainLayerInputBounds) {
    reach += std::int64_t{32768} * bound;
  }
  reach += std::int64_t{32768} * kSegmentCountBound * kSegmentFeatureCount;
  for (const int bound : kPotentialInputBounds) {
    reach += std::int64_t{32768} * bound;
  }
  return reach <= std::numeric_limits<std::int32_t>::max();
}());

// Bounds every evaluation well inside the search's int32 window: the line and gain residuals of
// int16 weights stay below 2^29 in magnitude, so intercepts get the remaining headroom.
constexpr std::int32_t kMaximumIntercept = std::int32_t{1} << 24;

using Failure = std::unexpected<std::string>;
using net_container::Reader;
using net_container::Writer;

// Returns why the knots do not fit the design, or an empty string.
template <std::size_t Size>
[[nodiscard]] std::string knots_error(const std::array<std::uint8_t, Size>& knots,
                                      const std::array<std::uint8_t, Size>& expected,
                                      std::string_view label, std::string_view design) {
  if (knots == expected) {
    return {};
  }
  std::string text;
  for (const std::uint8_t knot : expected) {
    text += text.empty() ? "" : ", ";
    text += std::to_string(knot);
  }
  return "net " + std::string{label} + " knots must be " + text + " in design " +
         std::string{design};
}

[[nodiscard]] PatternGainParameters read_pattern_gain(Reader& reader, std::string_view design) {
  PatternGainParameters parameters;
  for (std::uint8_t& knot : parameters.line_knots) {
    knot = reader.u8();
  }
  for (std::uint8_t& knot : parameters.gain_knots) {
    knot = reader.u8();
  }
  for (std::int32_t& value : parameters.intercept) {
    value = reader.i32();
  }
  for (std::int16_t& value : parameters.line_weights) {
    value = reader.i16();
  }
  for (std::int16_t& value : parameters.gain_weights) {
    value = reader.i16();
  }
  if (design != kPatternGainDesign) {
    GainLayerParameters& layer = parameters.layer.emplace();
    layer.weights.resize(table_sizes(design)[6]);
    for (std::int32_t& value : layer.bias) {
      value = reader.i32();
    }
    for (std::int16_t& value : layer.weights) {
      value = reader.i16();
    }
    for (std::int16_t& value : layer.output) {
      value = reader.i16();
    }
  }
  return parameters;
}

// The numerator of interpolating one weight between the knots around a ply.
template <std::size_t Size>
[[nodiscard]] std::int32_t interpolation_numerator(const std::array<std::int16_t, Size>& weights,
                                                   std::size_t weights_per_knot,
                                                   pattern_gain::KnotPair knots, int ply,
                                                   std::size_t weight) noexcept {
  const std::int32_t lower = weights[knots.lower * weights_per_knot + weight];
  const std::int32_t upper = weights[(knots.lower + 1) * weights_per_knot + weight];
  return (knots.right - ply) * lower + (ply - knots.left) * upper;
}

// One value between the knots around a ply, rounded.
[[nodiscard]] std::int32_t interpolated(std::int32_t lower, std::int32_t upper,
                                        pattern_gain::KnotPair knots, int ply) noexcept {
  return static_cast<std::int32_t>(pattern_gain::rounded_divide(
      std::int64_t{knots.right - ply} * lower + std::int64_t{ply - knots.left} * upper,
      knots.right - knots.left));
}

using SegmentCounts = std::array<std::uint8_t, kSegmentFeatureCount>;

// Cut the line at each opposing stone. A span of length n has n bins,
// one per nonzero stone count, after 2 + ... + (n - 1) earlier bins.
[[nodiscard]] SegmentCounts segment_counts(int length, int code) noexcept {
  SegmentCounts counts{};
  for (int side = 1; side <= 2; ++side) {
    int cells = code;
    int span = 0;
    int stones = 0;
    for (int i = 0; i <= length; ++i) {
      const int cell = cells % 3;
      cells /= 3;
      if (i == length || cell == 3 - side) {
        if (span >= 2 && stones > 0) {
          const int first = span * (span - 1) / 2 - 1;
          const std::size_t offset = side == 1 ? 0 : kSegmentFeatureCount / 2;
          ++counts[offset + first + stones - 1];
        }
        span = 0;
        stones = 0;
      } else {
        ++span;
        stones += cell == side;
      }
    }
  }
  return counts;
}

void fill_segments(const GainLayerParameters& layer, GainLayerTables::SegmentTable& table) {
  std::map<SegmentCounts, std::uint16_t> groups;
  int codes = 9;
  for (int length = 2; length <= kBoardSize; ++length) {
    for (int code = 0; code < codes; ++code) {
      const auto [entry, inserted] = groups.try_emplace(segment_counts(length, code),
                                                        static_cast<std::uint16_t>(groups.size()));
      table.index[pattern_gain::kPatternOffsets[length] + code] = entry->second;
    }
    codes *= 3;
  }
  for (int ply = 0; ply < kPatternGainPlyCount; ++ply) {
    auto& rows = table.rows[ply];
    rows.resize(groups.size());
    const auto knots = pattern_gain::bracketing_knots(kPatternGainKnots, ply);
    // Round the weights first, just as in the direct dot product. Each scoring
    // line can then contribute its entire vector with sixteen integer adds.
    std::array<GainLayerTables::UnitValues, kSegmentFeatureCount> weights{};
    for (std::size_t feature = 0; feature < weights.size(); ++feature) {
      for (std::size_t unit = 0; unit < kGainLayerUnitCount; ++unit) {
        const std::size_t lower = (knots.lower * kGainLayerUnitCount + unit) * layer.input_count() +
                                  kGainLayerInputCount + feature;
        const std::size_t upper = lower + kGainLayerUnitCount * layer.input_count();
        weights[feature][unit] =
            interpolated(layer.weights[lower], layer.weights[upper], knots, ply);
      }
    }
    for (const auto& [counts, index] : groups) {
      for (std::size_t feature = 0; feature < counts.size(); ++feature) {
        if (counts[feature] != 0) {
          for (std::size_t unit = 0; unit < kGainLayerUnitCount; ++unit) {
            rows[index][unit] += counts[feature] * weights[feature][unit];
          }
        }
      }
    }
  }
}

void fill_layer(const GainLayerParameters& parameters, GainLayerTables& tables) {
  if (parameters.has_segments()) {
    tables.segments = std::make_unique<GainLayerTables::SegmentTable>();
    fill_segments(parameters, *tables.segments);
  }
  if (parameters.has_potentials()) {
    tables.potentials = std::make_unique<GainLayerTables::PotentialTable>();
    int count = 9;
    for (int length = 2; length <= kBoardSize; ++length) {
      for (int code = 0; code < count; ++code) {
        tables.potentials->lines[pattern_gain::kPatternOffsets[length] + code] =
            pattern_gain::line_potentials(code, length);
      }
      count *= 3;
    }
  }
  const std::size_t stride = parameters.input_count();
  for (std::size_t ply = 0; ply < kPatternGainPlyCount; ++ply) {
    const int ply_number = static_cast<int>(ply);
    const pattern_gain::KnotPair knots =
        pattern_gain::bracketing_knots(kPatternGainKnots, ply_number);
    for (std::size_t unit = 0; unit < kGainLayerUnitCount; ++unit) {
      const std::size_t lower = knots.lower * kGainLayerUnitCount + unit;
      const std::size_t upper = lower + kGainLayerUnitCount;
      tables.bias[ply][unit] =
          interpolated(parameters.bias[lower], parameters.bias[upper], knots, ply_number);
      const auto weight = [&](std::size_t input) {
        return static_cast<std::int16_t>(interpolated(parameters.weights[lower * stride + input],
                                                      parameters.weights[upper * stride + input],
                                                      knots, ply_number));
      };
      if (tables.potentials) {
        auto& rows = tables.potentials->weights[ply];
        for (std::size_t i = 0; i < kPotentialFeatureCount; ++i) {
          rows[i / 2][2 * unit + i % 2] = weight(kSegmentLayerInputCount + i);
        }
      }
      for (std::size_t input = 0; input < kGainLayerInputCount; ++input) {
        // The ranking features start a pair of their own after the gain summaries.
        const std::size_t place =
            input < kPatternGainFeatureCount
                ? input
                : 2 * GainLayerTables::kGainPairCount + (input - kPatternGainFeatureCount);
        tables.weights[ply][place / 2][2 * unit + place % 2] = weight(input);
      }
    }
  }
  std::copy(parameters.output.begin(), parameters.output.end(), tables.output.begin());
}

// Fills in place: the tables are too large for the browser build's stack.
void fill_tables(const PatternGainParameters& parameters, PatternGainTables& tables) {
  for (std::size_t ply = 0; ply < kPatternGainPlyCount; ++ply) {
    const int ply_number = static_cast<int>(ply);
    const pattern_gain::KnotPair line_knots =
        pattern_gain::bracketing_knots(kPatternGainLineKnots, ply_number);
    for (std::size_t pattern = 0; pattern < kPatternGainRawPatternCount; ++pattern) {
      tables.line_weights[ply][pattern] =
          interpolation_numerator(parameters.line_weights, kPatternGainOrbitCount, line_knots,
                                  ply_number, pattern_gain::kRawToReversalOrbit[pattern]);
    }
    const pattern_gain::KnotPair gain_knots =
        pattern_gain::bracketing_knots(kPatternGainKnots, ply_number);
    for (std::size_t feature = 0; feature < kPatternGainFeatureCount; ++feature) {
      tables.gain_weights[ply][feature] = interpolation_numerator(
          parameters.gain_weights, kPatternGainFeatureCount, gain_knots, ply_number, feature);
    }
  }
  tables.intercept = parameters.intercept;
  tables.has_layer = parameters.layer.has_value();
  if (tables.has_layer) {
    fill_layer(*parameters.layer, tables.layer);
  }
}

// Returns why these contents cannot make a net of the design, or an empty string.
[[nodiscard]] std::string layer_error(const GainLayerParameters& layer) {
  const std::size_t stride = layer.input_count();
  if (layer.weights.size() != kLayerBiasCount * stride) {
    return "net layer weights have the wrong size";
  }
  std::int64_t reach = 0;
  for (std::size_t unit = 0; unit < kGainLayerUnitCount; ++unit) {
    // The unit's largest sum at any ply: an interpolated value lies between its knots' values.
    std::int64_t largest_bias = 0;
    std::array<std::int64_t, kPotentialLayerInputCount> largest_weight{};
    for (std::size_t knot = 0; knot < kPatternGainKnotCount; ++knot) {
      const std::size_t row = knot * kGainLayerUnitCount + unit;
      const std::int64_t bias = layer.bias[row];
      if (bias < -kMaximumGainLayerBias || bias > kMaximumGainLayerBias) {
        return "net layer biases must lie within +/-2^30";
      }
      largest_bias = std::max(largest_bias, bias < 0 ? -bias : bias);
      for (std::size_t input = 0; input < stride; ++input) {
        const std::int64_t weight = layer.weights[row * stride + input];
        largest_weight[input] = std::max(largest_weight[input], weight < 0 ? -weight : weight);
      }
    }
    std::int64_t unit_reach = largest_bias;
    for (std::size_t input = 0; input < stride; ++input) {
      const int bound = input < kGainLayerInputCount ? kGainLayerInputBounds[input]
                        : input < kSegmentLayerInputCount
                            ? kSegmentCountBound
                            : kPotentialInputBounds[input - kSegmentLayerInputCount];
      unit_reach += largest_weight[input] * bound;
    }
    const std::int64_t output = layer.output[unit];
    reach += unit_reach * (output < 0 ? -output : output);
  }
  if (reach > kMaximumGainLayerReach) {
    return "net layer weights allow a residual beyond 2^29";
  }
  return {};
}

[[nodiscard]] std::string contents_error(const NetMetadata& metadata,
                                         const PatternGainParameters& parameters) {
  const std::string_view design = parameters.design();
  for (std::string error :
       {knots_error(parameters.line_knots, kPatternGainLineKnots, "line", design),
        knots_error(parameters.gain_knots, kPatternGainKnots, "gain", design)}) {
    if (!error.empty()) {
      return error;
    }
  }
  if (parameters.layer.has_value()) {
    if (std::string error = layer_error(*parameters.layer); !error.empty()) {
      return error;
    }
  }
  if (std::any_of(parameters.intercept.begin(), parameters.intercept.end(), [](std::int32_t value) {
        return value < -kMaximumIntercept || value > kMaximumIntercept;
      })) {
    return "net intercepts must lie within +/-2^24";
  }
  const std::string header = net_container::metadata_value(metadata, "header_sha256");
  if (!header.empty() && !net_container::is_sha256_hex(header)) {
    return "net metadata header_sha256 must be a SHA-256 hex digest";
  }
  return {};
}

[[nodiscard]] PatternGainParameters checked_contents(const NetMetadata& metadata,
                                                     const PatternGainParameters& parameters) {
  if (const std::string error = contents_error(metadata, parameters); !error.empty()) {
    throw NetError{error};
  }
  return parameters;
}

}  // namespace

Net::Net(std::string sha256, NetMetadata metadata, const PatternGainParameters& parameters)
    : sha256_(std::move(sha256)),
      metadata_(std::move(metadata)),
      parameters_(checked_contents(metadata_, parameters)) {
  fill_tables(parameters_, tables_);
  const std::string header = net_container::metadata_value(metadata_, "header_sha256");
  id_ = (header.empty() ? sha256_ : header).substr(0, 12);
}

std::string_view Net::name() const noexcept { return metadata_value("name"); }

std::string_view Net::metadata_value(std::string_view key) const noexcept {
  const auto entry = std::find_if(metadata_.begin(), metadata_.end(),
                                  [key](const auto& item) { return item.first == key; });
  return entry == metadata_.end() ? std::string_view{} : std::string_view{entry->second};
}

std::span<const std::string_view> supported_net_designs() noexcept { return kSupportedDesigns; }

std::expected<std::shared_ptr<const Net>, std::string> try_parse_net(
    std::span<const std::uint8_t> bytes) {
  const std::expected<net_container::Header, std::string> header =
      net_container::read_header(bytes, kSupportedDesigns);
  if (!header.has_value()) {
    return Failure{header.error()};
  }
  if (header->fractional_bits != static_cast<std::uint32_t>(kPatternGainFractionalBits)) {
    return Failure{"net design " + header->design + " requires " +
                   std::to_string(kPatternGainFractionalBits) + " fractional bits; the file has " +
                   std::to_string(header->fractional_bits)};
  }
  if (!std::ranges::equal(header->table_sizes, table_sizes(header->design))) {
    return Failure{"net table sizes do not match design " + header->design};
  }

  const std::span<const std::uint8_t> body = net_container::body(bytes);
  Reader body_reader{body};
  static_cast<void>(body_reader.take(header->header_bytes));
  const PatternGainParameters parameters = read_pattern_gain(body_reader, header->design);
  std::expected<NetMetadata, std::string> metadata =
      net_container::read_metadata(body_reader, body.size(), *header);
  if (!metadata.has_value()) {
    return Failure{metadata.error()};
  }
  if (std::string error = contents_error(*metadata, parameters); !error.empty()) {
    return Failure{std::move(error)};
  }
  return std::make_shared<const Net>(net_container::file_sha256(bytes), std::move(*metadata),
                                     parameters);
}

std::shared_ptr<const Net> parse_net(std::span<const std::uint8_t> bytes) {
  std::expected<std::shared_ptr<const Net>, std::string> net = try_parse_net(bytes);
  if (!net.has_value()) {
    throw NetError{net.error()};
  }
  return std::move(*net);
}

std::vector<std::uint8_t> serialize_net(std::string_view design, const NetMetadata& metadata,
                                        const PatternGainParameters& parameters) {
  Writer writer;
  net_container::write_header(writer, design,
                              static_cast<std::uint32_t>(kPatternGainFractionalBits),
                              table_sizes(parameters.design()), metadata);
  for (const std::uint8_t knot : parameters.line_knots) {
    writer.u8(knot);
  }
  for (const std::uint8_t knot : parameters.gain_knots) {
    writer.u8(knot);
  }
  for (const std::int32_t value : parameters.intercept) {
    writer.i32(value);
  }
  for (const std::int16_t value : parameters.line_weights) {
    writer.i16(value);
  }
  for (const std::int16_t value : parameters.gain_weights) {
    writer.i16(value);
  }
  if (parameters.layer.has_value()) {
    for (const std::int32_t value : parameters.layer->bias) {
      writer.i32(value);
    }
    for (const std::int16_t value : parameters.layer->weights) {
      writer.i16(value);
    }
    for (const std::int16_t value : parameters.layer->output) {
      writer.i16(value);
    }
  }
  return net_container::finish(writer, metadata);
}

const std::shared_ptr<const Net>& default_net() {
  static const std::shared_ptr<const Net> net = parse_net(kDefaultNetBytes);
  return net;
}

}  // namespace poe2::minimax
