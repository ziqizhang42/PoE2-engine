#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <random>
#include <string>
#include <vector>

#include "poe2/solved/built_in_table.hpp"
#include "poe2/solved/rules.hpp"
#include "poe2/solved/solver.hpp"
#include "poe2/solved/table.hpp"
#include "solved_test_support.hpp"

namespace {

using poe2::solved::Position;
using poe2::solved::Rules;
using poe2::solved::Solver;
using poe2::solved::Table;
using poe2::solved::testing::random_position;
using poe2::solved::testing::searched_table;

constexpr std::size_t kTestTable = std::size_t{1} << 24;
// The header's entry count, checksum and everything after them.
constexpr std::size_t kFirstCheckedByte = 16;

// The table's value for random positions, which come turned and mirrored every way, against a
// search of the same position.
template <int N>
void require_table_matches_search(const Table<N>& table, Solver<N>& solver, unsigned seed) {
  std::mt19937_64 random(seed);  // NOLINT(bugprone-random-generator-seed)
  for (int ply = 0; ply <= table.last_ply(); ++ply) {
    for (int sample = 0; sample < 200; ++sample) {
      const Position position = random_position<N>(ply, random);
      REQUIRE(table.margin(position) == solver.margin(position));
    }
  }
}

}  // namespace

TEST_CASE("a table of the whole 3x3 game survives its file", "[solved]") {
  Solver<3> solver(kTestTable);
  const Table<3> table = searched_table<3>(Rules<3>::kCellCount, solver);
  REQUIRE(table.remaining_margin(Position{}) == 7);
  require_table_matches_search(table, solver, 1);

  const std::vector<std::uint8_t> file = table.to_file();
  const std::expected<Table<3>, std::string> read = Table<3>::from_file(file);
  REQUIRE(read.has_value());
  REQUIRE(*read == table);
  REQUIRE(file.size() < table.entry_count());
}

TEST_CASE("the built-in 3x3 table is the whole game found by search, byte for byte", "[solved]") {
  Solver<3> solver(kTestTable);
  const Table<3> searched = searched_table<3>(Rules<3>::kCellCount, solver);
  REQUIRE(std::ranges::equal(poe2::solved::built_in_3x3_table_file(), searched.to_file()));

  const Table<3>& built_in = *poe2::solved::built_in_3x3_table();
  REQUIRE(built_in == searched);
  REQUIRE(built_in.last_ply() == Rules<3>::kCellCount);
  REQUIRE(built_in.remaining_margin(Position{}) == 7);
  REQUIRE(poe2::solved::built_in_3x3_table() == poe2::solved::built_in_3x3_table());
}

TEST_CASE("a damaged table file is refused", "[solved]") {
  Solver<3> solver(kTestTable);
  const Table<3> table = searched_table<3>(6, solver);
  const std::vector<std::uint8_t> file = table.to_file();
  REQUIRE(Table<3>::from_file(file).has_value());

  REQUIRE(Table<3>::from_file({}).error() == "not a table file");
  REQUIRE(Table<4>::from_file(file).error() == "table is for a 3x3 board");

  std::vector<std::uint8_t> renamed = file;
  renamed[0] ^= 1;
  REQUIRE(Table<3>::from_file(renamed).error() == "not a table file");

  std::vector<std::uint8_t> too_deep = file;
  too_deep[9] = 10;
  REQUIRE(Table<3>::from_file(too_deep).error() ==
          "table covers more stones than this engine supports");

  std::vector<std::uint8_t> other_ply = file;
  other_ply[9] = 5;
  REQUIRE(Table<3>::from_file(other_ply).error() ==
          "table does not hold the positions its header names");

  std::vector<std::uint8_t> shortened(file.begin(), file.end() - 1);
  REQUIRE(Table<3>::from_file(shortened).error() == "table file is damaged");

  std::vector<std::uint8_t> lengthened = file;
  lengthened.push_back(0);
  REQUIRE(Table<3>::from_file(lengthened).error() == "table file is damaged");

  // The last bytes of the coded values hold more bits than the values need, so a changed bit
  // there can leave every value as it was. No change may give a different table.
  std::size_t refused = 0;
  std::size_t tried = 0;
  for (std::size_t byte = kFirstCheckedByte; byte < file.size(); byte += byte < 40 ? 1 : 7) {
    ++tried;
    std::vector<std::uint8_t> flipped = file;
    flipped[byte] ^= 0x10;
    const std::expected<Table<3>, std::string> read = Table<3>::from_file(flipped);
    REQUIRE((!read.has_value() || *read == table));
    refused += read.has_value() ? 0 : 1;
  }
  REQUIRE(refused + 1 >= tried);
}
