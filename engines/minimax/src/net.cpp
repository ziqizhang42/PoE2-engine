#include "poe2/minimax/net.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pattern_gain_layout.hpp"
#include "poe2/minimax/default_net_bytes.hpp"
#include "poe2/minimax/evaluation.hpp"
#include "poe2/minimax/net_container.hpp"

namespace poe2::minimax {

namespace {

constexpr std::array<std::string_view, 2> kSupportedDesigns{
    {kPatternGainDesign, kPatternGainLayerDesign}};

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

[[nodiscard]] std::span<const std::uint32_t> table_sizes(bool with_layer) noexcept {
  return std::span{kTableSizes}.first(with_layer ? kTableSizes.size() : kPatternGainTableCount);
}

// With weights of any 16-bit value and a bias within its limit, a unit's sum fits 32 bits.
static_assert([] {
  std::int64_t reach = kMaximumGainLayerBias;
  for (const std::int32_t bound : kGainLayerInputBounds) {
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

[[nodiscard]] PatternGainParameters read_pattern_gain(Reader& reader, bool with_layer) noexcept {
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
  if (with_layer) {
    GainLayerParameters& layer = parameters.layer.emplace();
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

void fill_layer(const GainLayerParameters& parameters, GainLayerTables& tables) noexcept {
  for (std::size_t ply = 0; ply < kPatternGainPlyCount; ++ply) {
    const int ply_number = static_cast<int>(ply);
    const pattern_gain::KnotPair knots =
        pattern_gain::bracketing_knots(kPatternGainKnots, ply_number);
    for (std::size_t unit = 0; unit < kGainLayerUnitCount; ++unit) {
      const std::size_t lower = knots.lower * kGainLayerUnitCount + unit;
      const std::size_t upper = lower + kGainLayerUnitCount;
      tables.bias[ply][unit] =
          interpolated(parameters.bias[lower], parameters.bias[upper], knots, ply_number);
      for (std::size_t input = 0; input < kGainLayerInputCount; ++input) {
        // The ranking features start a pair of their own after the gain summaries.
        const std::size_t place =
            input < kPatternGainFeatureCount
                ? input
                : 2 * GainLayerTables::kGainPairCount + (input - kPatternGainFeatureCount);
        tables.weights[ply][place / 2][2 * unit + place % 2] =
            static_cast<std::int16_t>(interpolated(
                parameters.weights[lower * kGainLayerInputCount + input],
                parameters.weights[upper * kGainLayerInputCount + input], knots, ply_number));
      }
    }
  }
  std::copy(parameters.output.begin(), parameters.output.end(), tables.output.begin());
}

// Fills in place: the tables are too large for the browser build's stack.
void fill_tables(const PatternGainParameters& parameters, PatternGainTables& tables) noexcept {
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
  std::int64_t reach = 0;
  for (std::size_t unit = 0; unit < kGainLayerUnitCount; ++unit) {
    // The unit's largest sum at any ply: an interpolated value lies between its knots' values.
    std::int64_t largest_bias = 0;
    std::array<std::int64_t, kGainLayerInputCount> largest_weight{};
    for (std::size_t knot = 0; knot < kPatternGainKnotCount; ++knot) {
      const std::size_t row = knot * kGainLayerUnitCount + unit;
      const std::int64_t bias = layer.bias[row];
      if (bias < -kMaximumGainLayerBias || bias > kMaximumGainLayerBias) {
        return "net layer biases must lie within +/-2^30";
      }
      largest_bias = std::max(largest_bias, bias < 0 ? -bias : bias);
      for (std::size_t input = 0; input < kGainLayerInputCount; ++input) {
        const std::int64_t weight = layer.weights[row * kGainLayerInputCount + input];
        largest_weight[input] = std::max(largest_weight[input], weight < 0 ? -weight : weight);
      }
    }
    std::int64_t unit_reach = largest_bias;
    for (std::size_t input = 0; input < kGainLayerInputCount; ++input) {
      unit_reach += largest_weight[input] * kGainLayerInputBounds[input];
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
  const std::string_view design =
      parameters.layer.has_value() ? kPatternGainLayerDesign : kPatternGainDesign;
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
  const bool with_layer = header->design == kPatternGainLayerDesign;
  if (!std::ranges::equal(header->table_sizes, table_sizes(with_layer))) {
    return Failure{"net table sizes do not match design " + header->design};
  }

  const std::span<const std::uint8_t> body = net_container::body(bytes);
  Reader body_reader{body};
  static_cast<void>(body_reader.take(header->header_bytes));
  const PatternGainParameters parameters = read_pattern_gain(body_reader, with_layer);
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
                              table_sizes(parameters.layer.has_value()), metadata);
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
