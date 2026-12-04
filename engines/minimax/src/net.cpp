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
#include "poe2/minimax/sha256.hpp"

namespace poe2::minimax {

namespace {

constexpr std::array<std::uint8_t, 8> kMagic{{'P', 'O', 'E', '2', 'N', 'E', 'T', 0}};
constexpr std::uint32_t kContainerVersion = 1;
constexpr std::size_t kDesignBytes = 32;
constexpr std::size_t kTrailerBytes = 32;
constexpr std::size_t kFixedHeaderBytes = 56;
constexpr std::size_t kMaximumTables = 16;
constexpr std::size_t kMaximumMetadataBytes = 16384;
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

// Reads past the end yield zeros and mark the reader truncated, so parsing needs no exceptions;
// the browser build cannot catch them.
class Reader final {
 public:
  explicit Reader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

  [[nodiscard]] std::span<const std::uint8_t> take(std::size_t count) noexcept {
    if (count > bytes_.size() - offset_) {
      truncated_ = true;
      offset_ = bytes_.size();
      return {};
    }
    const std::span<const std::uint8_t> result = bytes_.subspan(offset_, count);
    offset_ += count;
    return result;
  }

  [[nodiscard]] std::uint32_t u32() noexcept {
    const std::span<const std::uint8_t> bytes = take(4);
    if (bytes.empty()) {
      return 0;
    }
    return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
           (static_cast<std::uint32_t>(bytes[2]) << 16) |
           (static_cast<std::uint32_t>(bytes[3]) << 24);
  }

  [[nodiscard]] std::int32_t i32() noexcept { return static_cast<std::int32_t>(u32()); }

  [[nodiscard]] std::int16_t i16() noexcept {
    const std::span<const std::uint8_t> bytes = take(2);
    if (bytes.empty()) {
      return 0;
    }
    return static_cast<std::int16_t>(static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(bytes[0]) | (static_cast<std::uint16_t>(bytes[1]) << 8)));
  }

  [[nodiscard]] std::uint8_t u8() noexcept {
    const std::span<const std::uint8_t> bytes = take(1);
    return bytes.empty() ? 0 : bytes[0];
  }

  [[nodiscard]] std::size_t offset() const noexcept { return offset_; }
  [[nodiscard]] bool truncated() const noexcept { return truncated_; }

 private:
  std::span<const std::uint8_t> bytes_;
  std::size_t offset_ = 0;
  bool truncated_ = false;
};

class Writer final {
 public:
  void bytes(std::span<const std::uint8_t> values) {
    output_.insert(output_.end(), values.begin(), values.end());
  }
  void u32(std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
      output_.push_back(static_cast<std::uint8_t>(value >> shift));
    }
  }
  void i32(std::int32_t value) { u32(static_cast<std::uint32_t>(value)); }
  void i16(std::int16_t value) {
    const auto bits = static_cast<std::uint16_t>(value);
    output_.push_back(static_cast<std::uint8_t>(bits));
    output_.push_back(static_cast<std::uint8_t>(bits >> 8));
  }
  void u8(std::uint8_t value) { output_.push_back(value); }

  [[nodiscard]] std::vector<std::uint8_t> take() { return std::move(output_); }
  [[nodiscard]] const std::vector<std::uint8_t>& view() const noexcept { return output_; }

 private:
  std::vector<std::uint8_t> output_;
};

[[nodiscard]] std::string supported_design_list() {
  std::string text;
  for (const std::string_view design : kSupportedDesigns) {
    if (!text.empty()) {
      text += ", ";
    }
    text += design;
  }
  return text;
}

using Failure = std::unexpected<std::string>;

[[nodiscard]] std::expected<std::string, std::string> design_name(
    std::span<const std::uint8_t> field) {
  const auto end = std::find(field.begin(), field.end(), std::uint8_t{0});
  if (std::any_of(end, field.end(), [](std::uint8_t byte) { return byte != 0; })) {
    return Failure{"net design identifier is malformed"};
  }
  std::string name(end - field.begin(), '\0');
  std::copy(field.begin(), end, name.begin());
  if (name.empty() || std::any_of(name.begin(), name.end(), [](char character) {
        return character < '!' || character > '~';
      })) {
    return Failure{"net design identifier is malformed"};
  }
  return name;
}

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

[[nodiscard]] bool valid_key(std::string_view key) noexcept {
  return !key.empty() && key.front() >= 'a' && key.front() <= 'z' &&
         std::all_of(key.begin(), key.end(), [](char character) {
           return (character >= 'a' && character <= 'z') ||
                  (character >= '0' && character <= '9') || character == '_';
         });
}

[[nodiscard]] bool valid_value(std::string_view value) noexcept {
  return std::none_of(value.begin(), value.end(), [](char character) {
    const auto byte = static_cast<unsigned char>(character);
    return byte < 0x20 || byte == 0x7f;
  });
}

// Metadata is UTF-8 text of "key=value" lines, each ending in a newline, with keys strictly
// ascending so that one set of entries has exactly one encoding.
[[nodiscard]] std::expected<NetMetadata, std::string> parse_metadata(
    std::span<const std::uint8_t> bytes) {
  const std::string_view text{reinterpret_cast<const char*>(bytes.data()), bytes.size()};
  NetMetadata entries;
  std::size_t begin = 0;
  while (begin < text.size()) {
    const std::size_t end = text.find('\n', begin);
    if (end == std::string_view::npos) {
      return Failure{"net metadata must end each line with a newline"};
    }
    const std::string_view line = text.substr(begin, end - begin);
    const std::size_t separator = line.find('=');
    if (separator == std::string_view::npos) {
      return Failure{"net metadata line has no '=': " + std::string{line}};
    }
    const std::string_view key = line.substr(0, separator);
    const std::string_view value = line.substr(separator + 1);
    if (!valid_key(key) || !valid_value(value)) {
      return Failure{"net metadata line is malformed: " + std::string{line}};
    }
    if (!entries.empty() && entries.back().first >= key) {
      return Failure{"net metadata keys must be unique and in ascending order"};
    }
    entries.emplace_back(std::string{key}, std::string{value});
    begin = end + 1;
  }
  const auto name = std::find_if(entries.begin(), entries.end(),
                                 [](const auto& entry) { return entry.first == "name"; });
  if (name == entries.end() || name->second.empty()) {
    return Failure{"net metadata has no name"};
  }
  return entries;
}

[[nodiscard]] std::string serialize_metadata(const NetMetadata& metadata) {
  std::string text;
  for (const auto& [key, value] : metadata) {
    text += key;
    text += '=';
    text += value;
    text += '\n';
  }
  return text;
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

[[nodiscard]] std::string metadata_lookup(const NetMetadata& metadata, std::string_view key) {
  const auto entry = std::find_if(metadata.begin(), metadata.end(),
                                  [key](const auto& item) { return item.first == key; });
  return entry == metadata.end() ? std::string{} : entry->second;
}

[[nodiscard]] bool is_sha256_hex(std::string_view text) noexcept {
  return text.size() == 64 && std::all_of(text.begin(), text.end(), [](char character) {
           return (character >= '0' && character <= '9') || (character >= 'a' && character <= 'f');
         });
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
  const std::string header = metadata_lookup(metadata, "header_sha256");
  if (!header.empty() && !is_sha256_hex(header)) {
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
  const std::string header = metadata_lookup(metadata_, "header_sha256");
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
  if (bytes.size() < kMagic.size() || !std::equal(kMagic.begin(), kMagic.end(), bytes.begin())) {
    return Failure{"not a PoE2 net file"};
  }
  Reader reader{bytes};
  static_cast<void>(reader.take(kMagic.size()));
  const std::uint32_t version = reader.u32();
  if (reader.truncated()) {
    return Failure{"net file is truncated"};
  }
  if (version != kContainerVersion) {
    return Failure{"net file uses container format " + std::to_string(version) +
                   "; this engine reads format " + std::to_string(kContainerVersion)};
  }
  const std::uint32_t header_bytes = reader.u32();
  // Nothing is added to header_bytes: the sum could wrap where size_t is 32 bits, as in the
  // browser build.
  if (reader.truncated() || header_bytes < kFixedHeaderBytes + 4 || bytes.size() < kTrailerBytes ||
      header_bytes > bytes.size() - kTrailerBytes) {
    return Failure{"net file is truncated"};
  }
  const std::span<const std::uint8_t> body = bytes.first(bytes.size() - kTrailerBytes);
  const labeling::Sha256Digest digest = labeling::sha256(body);
  if (!std::equal(digest.begin(), digest.end(), bytes.end() - kTrailerBytes)) {
    return Failure{"net file is damaged: its integrity check does not match its contents"};
  }

  const std::expected<std::string, std::string> design = design_name(reader.take(kDesignBytes));
  if (!design.has_value()) {
    return Failure{design.error()};
  }
  if (std::find(kSupportedDesigns.begin(), kSupportedDesigns.end(), *design) ==
      kSupportedDesigns.end()) {
    return Failure{"net design \"" + *design + "\" is not supported by this engine (supported: " +
                   supported_design_list() + ")"};
  }
  const std::uint32_t fractional_bits = reader.u32();
  const std::uint32_t table_count = reader.u32();
  if (table_count > kMaximumTables ||
      header_bytes != kFixedHeaderBytes + (std::size_t{4} * table_count) + 4) {
    return Failure{"net file header is malformed"};
  }
  std::vector<std::uint32_t> file_table_sizes(table_count);
  for (std::uint32_t& size : file_table_sizes) {
    size = reader.u32();
  }
  const std::uint32_t metadata_bytes = reader.u32();
  if (fractional_bits != static_cast<std::uint32_t>(kPatternGainFractionalBits)) {
    return Failure{"net design " + *design + " requires " +
                   std::to_string(kPatternGainFractionalBits) + " fractional bits; the file has " +
                   std::to_string(fractional_bits)};
  }
  const bool with_layer = *design == kPatternGainLayerDesign;
  if (!std::ranges::equal(file_table_sizes, table_sizes(with_layer))) {
    return Failure{"net table sizes do not match design " + *design};
  }
  if (metadata_bytes > kMaximumMetadataBytes) {
    return Failure{"net metadata is larger than " + std::to_string(kMaximumMetadataBytes) +
                   " bytes"};
  }

  Reader body_reader{body};
  static_cast<void>(body_reader.take(header_bytes));
  const PatternGainParameters parameters = read_pattern_gain(body_reader, with_layer);
  const std::span<const std::uint8_t> metadata_text = body_reader.take(metadata_bytes);
  if (body_reader.truncated()) {
    return Failure{"net file is truncated"};
  }
  if (body_reader.offset() != body.size()) {
    return Failure{"net file has unexpected bytes after its metadata"};
  }
  std::expected<NetMetadata, std::string> metadata = parse_metadata(metadata_text);
  if (!metadata.has_value()) {
    return Failure{metadata.error()};
  }
  if (std::string error = contents_error(*metadata, parameters); !error.empty()) {
    return Failure{std::move(error)};
  }
  return std::make_shared<const Net>(labeling::sha256_text(labeling::sha256(bytes)),
                                     std::move(*metadata), parameters);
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
  if (design.empty() || design.size() > kDesignBytes) {
    throw NetError{"net design identifier must be 1 to 32 bytes"};
  }
  const std::string metadata_text = serialize_metadata(metadata);
  Writer writer;
  writer.bytes(kMagic);
  writer.u32(kContainerVersion);
  const std::span<const std::uint32_t> sizes = table_sizes(parameters.layer.has_value());
  writer.u32(static_cast<std::uint32_t>(kFixedHeaderBytes + 4 * sizes.size() + 4));
  std::array<std::uint8_t, kDesignBytes> design_field{};
  std::copy(design.begin(), design.end(), design_field.begin());
  writer.bytes(design_field);
  writer.u32(static_cast<std::uint32_t>(kPatternGainFractionalBits));
  writer.u32(static_cast<std::uint32_t>(sizes.size()));
  for (const std::uint32_t size : sizes) {
    writer.u32(size);
  }
  writer.u32(static_cast<std::uint32_t>(metadata_text.size()));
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
  writer.bytes(
      std::span{reinterpret_cast<const std::uint8_t*>(metadata_text.data()), metadata_text.size()});
  const labeling::Sha256Digest digest = labeling::sha256(writer.view());
  writer.bytes(digest);
  return writer.take();
}

const std::shared_ptr<const Net>& default_net() {
  static const std::shared_ptr<const Net> net = parse_net(kDefaultNetBytes);
  return net;
}

}  // namespace poe2::minimax
