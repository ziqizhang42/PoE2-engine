#ifndef POE2_SOLVED_BUILT_IN_TABLE_HPP
#define POE2_SOLVED_BUILT_IN_TABLE_HPP

#include <cstdint>
#include <memory>
#include <span>

#include "poe2/solved/table.hpp"

namespace poe2::solved {

// The table of the whole 3x3 game, every position through the full board: the file
// engines/solved/tables/3x3.poe2table, compiled in byte for byte (docs/solved-boards.md).
[[nodiscard]] std::span<const std::uint8_t> built_in_3x3_table_file() noexcept;
[[nodiscard]] const std::shared_ptr<const Table<3>>& built_in_3x3_table();

}  // namespace poe2::solved

#endif  // POE2_SOLVED_BUILT_IN_TABLE_HPP
