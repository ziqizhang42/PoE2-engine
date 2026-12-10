#include "poe2/minimax/net_container.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "poe2/minimax/net.hpp"
#include "poe2/minimax/sha256.hpp"

namespace poe2::minimax::net_container {

namespace {

constexpr std::uintmax_t kMaximumNetFileBytes = std::uintmax_t{1} << 20;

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

}  // namespace

std::span<const std::uint8_t> Reader::take(std::size_t count) noexcept {
  if (count > bytes_.size() - offset_) {
    truncated_ = true;
    offset_ = bytes_.size();
    return {};
  }
  const std::span<const std::uint8_t> result = bytes_.subspan(offset_, count);
  offset_ += count;
  return result;
}

std::uint32_t Reader::u32() noexcept {
  const std::span<const std::uint8_t> bytes = take(4);
  if (bytes.empty()) {
    return 0;
  }
  return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
         (static_cast<std::uint32_t>(bytes[2]) << 16) |
         (static_cast<std::uint32_t>(bytes[3]) << 24);
}

std::int16_t Reader::i16() noexcept {
  const std::span<const std::uint8_t> bytes = take(2);
  if (bytes.empty()) {
    return 0;
  }
  return static_cast<std::int16_t>(static_cast<std::uint16_t>(
      static_cast<std::uint16_t>(bytes[0]) | (static_cast<std::uint16_t>(bytes[1]) << 8)));
}

std::uint8_t Reader::u8() noexcept {
  const std::span<const std::uint8_t> bytes = take(1);
  return bytes.empty() ? 0 : bytes[0];
}

void Writer::bytes(std::span<const std::uint8_t> values) {
  output_.insert(output_.end(), values.begin(), values.end());
}

void Writer::u32(std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    output_.push_back(static_cast<std::uint8_t>(value >> shift));
  }
}

void Writer::i16(std::int16_t value) {
  const auto bits = static_cast<std::uint16_t>(value);
  output_.push_back(static_cast<std::uint8_t>(bits));
  output_.push_back(static_cast<std::uint8_t>(bits >> 8));
}

std::string design_list(std::span<const std::string_view> designs) {
  std::string text;
  for (const std::string_view design : designs) {
    if (!text.empty()) {
      text += ", ";
    }
    text += design;
  }
  return text;
}

std::expected<Header, std::string> read_header(std::span<const std::uint8_t> bytes,
                                               std::span<const std::string_view> designs) {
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
  Header header;
  header.header_bytes = reader.u32();
  // Nothing is added to header_bytes: the sum could wrap where size_t is 32 bits, as in the
  // browser build.
  if (reader.truncated() || header.header_bytes < kFixedHeaderBytes + 4 ||
      bytes.size() < kTrailerBytes || header.header_bytes > bytes.size() - kTrailerBytes) {
    return Failure{"net file is truncated"};
  }
  const labeling::Sha256Digest digest = labeling::sha256(body(bytes));
  if (!std::equal(digest.begin(), digest.end(), bytes.end() - kTrailerBytes)) {
    return Failure{"net file is damaged: its integrity check does not match its contents"};
  }

  std::expected<std::string, std::string> design = design_name(reader.take(kDesignBytes));
  if (!design.has_value()) {
    return Failure{design.error()};
  }
  if (std::find(designs.begin(), designs.end(), *design) == designs.end()) {
    return Failure{"net design \"" + *design +
                   "\" is not supported by this engine (supported: " + design_list(designs) + ")"};
  }
  header.design = std::move(*design);
  header.fractional_bits = reader.u32();
  const std::uint32_t table_count = reader.u32();
  if (table_count > kMaximumTables ||
      header.header_bytes != kFixedHeaderBytes + (std::size_t{4} * table_count) + 4) {
    return Failure{"net file header is malformed"};
  }
  header.table_sizes.resize(table_count);
  for (std::uint32_t& size : header.table_sizes) {
    size = reader.u32();
  }
  header.metadata_bytes = reader.u32();
  return header;
}

std::expected<NetMetadata, std::string> read_metadata(Reader& reader, std::size_t body_bytes,
                                                      const Header& header) {
  if (header.metadata_bytes > kMaximumMetadataBytes) {
    return Failure{"net metadata is larger than " + std::to_string(kMaximumMetadataBytes) +
                   " bytes"};
  }
  const std::span<const std::uint8_t> metadata_text = reader.take(header.metadata_bytes);
  if (reader.truncated()) {
    return Failure{"net file is truncated"};
  }
  if (reader.offset() != body_bytes) {
    return Failure{"net file has unexpected bytes after its metadata"};
  }
  return parse_metadata(metadata_text);
}

std::span<const std::uint8_t> body(std::span<const std::uint8_t> bytes) noexcept {
  return bytes.first(bytes.size() - kTrailerBytes);
}

void write_header(Writer& writer, std::string_view design, std::uint32_t fractional_bits,
                  std::span<const std::uint32_t> table_sizes, const NetMetadata& metadata) {
  if (design.empty() || design.size() > kDesignBytes) {
    throw NetError{"net design identifier must be 1 to 32 bytes"};
  }
  writer.bytes(kMagic);
  writer.u32(kContainerVersion);
  writer.u32(static_cast<std::uint32_t>(kFixedHeaderBytes + 4 * table_sizes.size() + 4));
  std::array<std::uint8_t, kDesignBytes> design_field{};
  std::copy(design.begin(), design.end(), design_field.begin());
  writer.bytes(design_field);
  writer.u32(fractional_bits);
  writer.u32(static_cast<std::uint32_t>(table_sizes.size()));
  for (const std::uint32_t size : table_sizes) {
    writer.u32(size);
  }
  writer.u32(static_cast<std::uint32_t>(serialize_metadata(metadata).size()));
}

std::vector<std::uint8_t> finish(Writer& writer, const NetMetadata& metadata) {
  const std::string metadata_text = serialize_metadata(metadata);
  writer.bytes(
      std::span{reinterpret_cast<const std::uint8_t*>(metadata_text.data()), metadata_text.size()});
  const labeling::Sha256Digest digest = labeling::sha256(writer.view());
  writer.bytes(digest);
  return writer.take();
}

std::string metadata_value(const NetMetadata& metadata, std::string_view key) {
  const auto entry = std::find_if(metadata.begin(), metadata.end(),
                                  [key](const auto& item) { return item.first == key; });
  return entry == metadata.end() ? std::string{} : entry->second;
}

bool is_sha256_hex(std::string_view text) noexcept {
  return text.size() == 64 && std::all_of(text.begin(), text.end(), [](char character) {
           return (character >= '0' && character <= '9') || (character >= 'a' && character <= 'f');
         });
}

std::string file_sha256(std::span<const std::uint8_t> bytes) {
  return labeling::sha256_text(labeling::sha256(bytes));
}

std::string file_label(const std::filesystem::path& path) { return "net file " + path.string(); }

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
  const std::string label = file_label(path);
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(path, error);
  if (error) {
    throw NetError{"could not read " + label + ": " + error.message()};
  }
  if (size > kMaximumNetFileBytes) {
    throw NetError{label + " is larger than any supported net"};
  }
  std::ifstream input{path, std::ios::binary};
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (!input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size)) ||
      input.peek() != std::ifstream::traits_type::eof()) {
    throw NetError{"could not read " + label};
  }
  return bytes;
}

}  // namespace poe2::minimax::net_container
