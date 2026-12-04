#include <unistd.h>

#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "poe2/solved/bits.hpp"
#include "poe2/solved/combinatorics.hpp"
#include "poe2/solved/database.hpp"
#include "poe2/solved/rules.hpp"
#include "poe2/solved/solver.hpp"
#include "poe2/solved/table.hpp"
#include "solved_test_support.hpp"

namespace {

namespace fs = std::filesystem;
using poe2::solved::binomial;
using poe2::solved::build_database;
using poe2::solved::DatabaseOptions;
using poe2::solved::Position;
using poe2::solved::Rules;
using poe2::solved::Solver;
using poe2::solved::Stones;
using poe2::solved::Table;

class TemporaryDirectory final {
 public:
  explicit TemporaryDirectory(const std::string& name)
      : path_(fs::temp_directory_path() / (name + "-" + std::to_string(::getpid()))) {
    fs::remove_all(path_);
  }
  TemporaryDirectory(const TemporaryDirectory&) = delete;
  TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
  ~TemporaryDirectory() { fs::remove_all(path_); }

  [[nodiscard]] const fs::path& path() const noexcept { return path_; }

 private:
  fs::path path_;
};

[[nodiscard]] std::vector<std::int8_t> read_ply(const fs::path& directory, int ply) {
  std::ifstream input{poe2::solved::ply_path(directory, ply), std::ios::binary};
  const std::vector<char> bytes{std::istreambuf_iterator<char>{input},
                                std::istreambuf_iterator<char>{}};
  return {bytes.begin(), bytes.end()};
}

// Small chunks and several threads, so that a ply spans many writes and claims.
[[nodiscard]] DatabaseOptions options_for(const fs::path& directory) {
  return DatabaseOptions{
      .directory = directory,
      .memory_bytes = std::uint64_t{1} << 30,
      .chunk_bytes = 5000,
      .threads = 3,
  };
}

// Every byte of the database against a search of its position.
template <int N>
void require_database_matches_search(const fs::path& directory, Solver<N>& solver) {
  const Rules<N>& rules = Rules<N>::instance();
  for (int ply = 0; ply <= Rules<N>::kCellCount; ++ply) {
    const std::vector<std::int8_t> values = read_ply(directory, ply);
    const std::uint64_t colourings = Table<N>::colourings(ply);
    REQUIRE(values.size() == binomial(Rules<N>::kCellCount, ply) * colourings);

    std::size_t index = 0;
    std::uint64_t occupied = poe2::solved::first_combination(ply);
    for (std::uint64_t set = 0; set < binomial(Rules<N>::kCellCount, ply); ++set) {
      std::uint64_t colouring = poe2::solved::first_combination((ply + 1) / 2);
      for (std::uint64_t entry = 0; entry < colourings; ++entry, ++index) {
        Position position;
        position.stones[0] = poe2::solved::scatter_bits(static_cast<std::uint32_t>(colouring),
                                                        static_cast<Stones>(occupied));
        position.stones[1] = static_cast<Stones>(occupied) ^ position.stones[0];
        position.scores = {rules.score(position.stones[0]), rules.score(position.stones[1])};
        REQUIRE(values[index] == solver.margin(position) - position.lead());
        if (entry + 1 < colourings) {
          colouring = poe2::solved::next_combination(colouring);
        }
      }
      if (set + 1 < binomial(Rules<N>::kCellCount, ply)) {
        occupied = poe2::solved::next_combination(occupied);
      }
    }
  }
}

}  // namespace

TEST_CASE("the 3x3 database holds the searched value of every position", "[solved]") {
  const TemporaryDirectory directory("poe2-solved-database-3");
  std::ostringstream log;
  REQUIRE(build_database<3>(options_for(directory.path()), log) == 7);

  Solver<3> solver(std::size_t{1} << 22);
  require_database_matches_search<3>(directory.path(), solver);
}

TEST_CASE("an interrupted database build continues from its complete plies", "[solved]") {
  const TemporaryDirectory directory("poe2-solved-database-resume");
  std::ostringstream log;
  REQUIRE(build_database<3>(options_for(directory.path()), log) == 7);
  const std::vector<std::int8_t> second_ply = read_ply(directory.path(), 2);

  for (int ply = 0; ply <= 4; ++ply) {
    fs::remove(poe2::solved::ply_path(directory.path(), ply));
  }
  std::ofstream{poe2::solved::ply_path(directory.path(), 4), std::ios::binary} << "cut short";
  std::ostringstream resumed;
  REQUIRE(build_database<3>(options_for(directory.path()), resumed) == 7);
  REQUIRE(resumed.str().find("plies 5 to 9 are already complete") != std::string::npos);
  REQUIRE(read_ply(directory.path(), 2) == second_ply);
}

TEST_CASE("the 4x4 database gives the table a search gives, and its file gives it back",
          "[solved]") {
  const TemporaryDirectory directory("poe2-solved-database-4");
  std::ostringstream log;
  DatabaseOptions options = options_for(directory.path());
  options.chunk_bytes = std::uint64_t{1} << 20;
  REQUIRE(build_database<4>(options, log) == 0);

  Table<4> table(6);
  poe2::solved::fill_from_database(table, directory.path());
  REQUIRE(table.count_unlike_children() == 0);
  REQUIRE(table == poe2::solved::testing::searched_4x4_table());

  const std::expected<Table<4>, std::string> read = Table<4>::from_file(table.to_file());
  REQUIRE(read.has_value());
  REQUIRE(*read == table);
  Solver<4> solver(std::size_t{1} << 26);
  std::mt19937_64 random(4);  // NOLINT(bugprone-random-generator-seed)
  for (int ply = 0; ply <= table.last_ply(); ++ply) {
    for (int sample = 0; sample < 100; ++sample) {
      const Position position = poe2::solved::testing::random_position<4>(ply, random);
      REQUIRE(read->margin(position) == solver.margin(position));
    }
  }
}

TEST_CASE("a table disagreeing with its own moves is noticed", "[solved]") {
  Solver<3> solver(std::size_t{1} << 22);
  Table<3> table = poe2::solved::testing::searched_table<3>(5, solver);
  REQUIRE(table.count_unlike_children() == 0);
  ++table.values(2)[3];
  REQUIRE(table.count_unlike_children() > 0);
}

TEST_CASE("a database build refuses a ply that does not fit its memory", "[solved]") {
  const TemporaryDirectory directory("poe2-solved-database-memory");
  std::ostringstream log;
  DatabaseOptions options = options_for(directory.path());
  options.memory_bytes = 6000;
  REQUIRE_THROWS_AS(build_database<3>(options, log), std::runtime_error);
}
