#include "poe2/solved/built_in_table.hpp"

#include <expected>
#include <stdexcept>
#include <string>
#include <utility>

#include "poe2/solved/built_in_table_bytes.hpp"

namespace poe2::solved {

std::span<const std::uint8_t> built_in_3x3_table_file() noexcept { return kBuiltIn3x3TableBytes; }

const std::shared_ptr<const Table<3>>& built_in_3x3_table() {
  static const std::shared_ptr<const Table<3>> table = [] {
    std::expected<Table<3>, std::string> read = Table<3>::from_file(kBuiltIn3x3TableBytes);
    if (!read.has_value()) {
      throw std::logic_error{"the built-in 3x3 table: " + read.error()};
    }
    return std::make_shared<const Table<3>>(std::move(*read));
  }();
  return table;
}

}  // namespace poe2::solved
