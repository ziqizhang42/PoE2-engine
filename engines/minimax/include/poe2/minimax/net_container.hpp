#ifndef POE2_MINIMAX_NET_CONTAINER_HPP
#define POE2_MINIMAX_NET_CONTAINER_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "poe2/minimax/net.hpp"

// The container every net file shares, whatever its design and whichever engine runs it
// (docs/nets.md, File format). A design's parser reads the header, checks what its design
// requires of it, reads its tables, then reads the metadata; no step throws, so the browser
// build can use them.
namespace poe2::minimax::net_container {

inline constexpr std::array<std::uint8_t, 8> kMagic{{'P', 'O', 'E', '2', 'N', 'E', 'T', 0}};
inline constexpr std::uint32_t kContainerVersion = 1;
inline constexpr std::size_t kDesignBytes = 32;
inline constexpr std::size_t kTrailerBytes = 32;
inline constexpr std::size_t kFixedHeaderBytes = 56;
inline constexpr std::size_t kMaximumTables = 16;
inline constexpr std::size_t kMaximumMetadataBytes = 16384;

// Reads past the end yield zeros and mark the reader truncated, so parsing needs no exceptions.
class Reader final {
 public:
  explicit Reader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

  [[nodiscard]] std::span<const std::uint8_t> take(std::size_t count) noexcept;
  [[nodiscard]] std::uint32_t u32() noexcept;
  [[nodiscard]] std::int32_t i32() noexcept { return static_cast<std::int32_t>(u32()); }
  [[nodiscard]] std::int16_t i16() noexcept;
  [[nodiscard]] std::uint8_t u8() noexcept;

  [[nodiscard]] std::size_t offset() const noexcept { return offset_; }
  [[nodiscard]] bool truncated() const noexcept { return truncated_; }

 private:
  std::span<const std::uint8_t> bytes_;
  std::size_t offset_ = 0;
  bool truncated_ = false;
};

class Writer final {
 public:
  void bytes(std::span<const std::uint8_t> values);
  void u32(std::uint32_t value);
  void i32(std::int32_t value) { u32(static_cast<std::uint32_t>(value)); }
  void i16(std::int16_t value);
  void u8(std::uint8_t value) { output_.push_back(value); }

  [[nodiscard]] std::vector<std::uint8_t> take() { return std::move(output_); }
  [[nodiscard]] const std::vector<std::uint8_t>& view() const noexcept { return output_; }

 private:
  std::vector<std::uint8_t> output_;
};

struct Header {
  std::string design;
  std::uint32_t fractional_bits = 0;
  std::vector<std::uint32_t> table_sizes;
  std::uint32_t metadata_bytes = 0;
  std::uint32_t header_bytes = 0;
};

// "a, b, c", for messages that list designs.
[[nodiscard]] std::string design_list(std::span<const std::string_view> designs);

// Checks the magic, the container version, the header's size, the integrity check, and the
// design identifier, which must be one of `designs`, then reads the table and metadata sizes.
[[nodiscard]] std::expected<Header, std::string> read_header(
    std::span<const std::uint8_t> bytes, std::span<const std::string_view> designs);

// Reads the metadata that follows the tables and checks that nothing follows it. `reader` has
// read the tables; the metadata's size is checked first, before anything is read.
[[nodiscard]] std::expected<NetMetadata, std::string> read_metadata(Reader& reader,
                                                                    std::size_t body_bytes,
                                                                    const Header& header);

// The bytes the integrity check covers: everything but the trailer. The file must have passed
// read_header.
[[nodiscard]] std::span<const std::uint8_t> body(std::span<const std::uint8_t> bytes) noexcept;

// Starts a file: the fixed header with the design, the table sizes, and the metadata's size.
// The caller writes the tables, then finish() adds the metadata and the integrity check.
void write_header(Writer& writer, std::string_view design, std::uint32_t fractional_bits,
                  std::span<const std::uint32_t> table_sizes, const NetMetadata& metadata);
[[nodiscard]] std::vector<std::uint8_t> finish(Writer& writer, const NetMetadata& metadata);

[[nodiscard]] std::string metadata_value(const NetMetadata& metadata, std::string_view key);
[[nodiscard]] bool is_sha256_hex(std::string_view text) noexcept;
// The lowercase hex SHA-256 of a whole file.
[[nodiscard]] std::string file_sha256(std::span<const std::uint8_t> bytes);

// The bytes of a net file, or NetError naming the path.
[[nodiscard]] std::vector<std::uint8_t> read_file(const std::filesystem::path& path);
// "net file <path>", the prefix of every message about a file.
[[nodiscard]] std::string file_label(const std::filesystem::path& path);

}  // namespace poe2::minimax::net_container

#endif  // POE2_MINIMAX_NET_CONTAINER_HPP
