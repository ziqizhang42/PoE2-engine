#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "poe2/solved/database.hpp"
#include "poe2/solved/table.hpp"

namespace {

namespace fs = std::filesystem;
using poe2::solved::DatabaseOptions;
using poe2::solved::Table;

constexpr std::string_view kUsage =
    "usage:\n"
    "  poe2_solved_table database <board size> <directory> [--memory-gb <n>] [--threads <n>]\n"
    "  poe2_solved_table cut <board size> <database directory> <last ply> <table file>\n"
    "  poe2_solved_table check <board size> <table file> [--below-ply <n>]\n";

[[nodiscard]] std::optional<std::uint64_t> parse_number(std::string_view text) {
  if (text.empty() || text.size() > 12) {
    return std::nullopt;
  }
  std::uint64_t value = 0;
  for (const char digit : text) {
    if (digit < '0' || digit > '9') {
      return std::nullopt;
    }
    value = value * 10 + static_cast<std::uint64_t>(digit - '0');
  }
  return value;
}

[[nodiscard]] std::vector<std::uint8_t> read_file(const fs::path& path) {
  std::ifstream input{path, std::ios::binary};
  if (!input) {
    throw std::runtime_error{"cannot read " + path.string()};
  }
  return {std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
}

void write_file(const fs::path& path, std::span<const std::uint8_t> bytes) {
  std::ofstream output{path, std::ios::binary | std::ios::trunc};
  output.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  output.close();
  if (!output) {
    throw std::runtime_error{"cannot write " + path.string()};
  }
}

template <int N>
void describe(const Table<N>& table, std::size_t file_bytes) {
  std::cout << N << "x" << N << " table through " << table.last_ply()
            << " stones: " << table.entry_count() << " positions in " << file_bytes
            << " bytes, value of the empty board "
            << table.remaining_margin(poe2::solved::Position{}) << "\n";
}

// Every position below the last ply must be worth what its best move leads to.
template <int N>
[[nodiscard]] bool agrees_with_children(const Table<N>& table, int below_ply) {
  const std::uint64_t unlike = table.count_unlike_children(below_ply);
  std::cout << "positions that differ from their best move: " << unlike << "\n";
  return unlike == 0;
}

template <int N>
int cut(const fs::path& database, int last_ply, const fs::path& table_path) {
  Table<N> table(last_ply);
  poe2::solved::fill_from_database(table, database);
  if (!agrees_with_children(table, last_ply)) {
    return EXIT_FAILURE;
  }
  const std::vector<std::uint8_t> file = table.to_file();
  const std::expected<Table<N>, std::string> read = Table<N>::from_file(file);
  if (!read.has_value() || !(*read == table)) {
    std::cerr << "the packed table does not unpack to the same values\n";
    return EXIT_FAILURE;
  }
  write_file(table_path, file);
  describe(table, file.size());
  return EXIT_SUCCESS;
}

template <int N>
int check(const fs::path& table_path, int below_ply) {
  const std::vector<std::uint8_t> file = read_file(table_path);
  const std::expected<Table<N>, std::string> table = Table<N>::from_file(file);
  if (!table.has_value()) {
    std::cerr << table_path.string() << ": " << table.error() << "\n";
    return EXIT_FAILURE;
  }
  describe(*table, file.size());
  return agrees_with_children(*table, below_ply) ? EXIT_SUCCESS : EXIT_FAILURE;
}

template <int N>
int database(const DatabaseOptions& options) {
  poe2::solved::build_database<N>(options, std::cout);
  return EXIT_SUCCESS;
}

[[nodiscard]] std::optional<DatabaseOptions> database_options(
    std::span<const std::string_view> arguments) {
  DatabaseOptions options{
      .directory = fs::path{arguments[0]},
      .threads = std::max(std::thread::hardware_concurrency(), 1U),
  };
  for (std::size_t index = 1; index < arguments.size(); index += 2) {
    const std::optional<std::uint64_t> value =
        index + 1 < arguments.size() ? parse_number(arguments[index + 1]) : std::nullopt;
    if (!value.has_value() || *value == 0) {
      return std::nullopt;
    }
    if (arguments[index] == "--memory-gb") {
      options.memory_bytes = *value << 30;
    } else if (arguments[index] == "--threads") {
      options.threads = static_cast<unsigned>(*value);
    } else {
      return std::nullopt;
    }
  }
  return options;
}

template <int N>
int run(std::string_view command, std::span<const std::string_view> arguments) {
  if (command == "database" && !arguments.empty()) {
    const std::optional<DatabaseOptions> options = database_options(arguments);
    if (options.has_value()) {
      return database<N>(*options);
    }
  }
  if (command == "cut" && arguments.size() == 3) {
    const std::optional<std::uint64_t> last_ply = parse_number(arguments[1]);
    if (last_ply.has_value() && *last_ply <= poe2::solved::kLargestTablePly &&
        *last_ply <= static_cast<std::uint64_t>(N * N)) {
      return cut<N>(fs::path{arguments[0]}, static_cast<int>(*last_ply), fs::path{arguments[2]});
    }
  }
  if (command == "check" && arguments.size() == 1) {
    return check<N>(fs::path{arguments[0]}, N * N);
  }
  if (command == "check" && arguments.size() == 3 && arguments[1] == "--below-ply") {
    const std::optional<std::uint64_t> below_ply = parse_number(arguments[2]);
    if (below_ply.has_value() && *below_ply <= static_cast<std::uint64_t>(N * N)) {
      return check<N>(fs::path{arguments[0]}, static_cast<int>(*below_ply));
    }
  }
  std::cerr << kUsage;
  return EXIT_FAILURE;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string_view> arguments(argv + 1, argv + argc);
  try {
    if (arguments.size() >= 2) {
      const std::span<const std::string_view> rest = std::span{arguments}.subspan(2);
      if (arguments[1] == "3") {
        return run<3>(arguments[0], rest);
      }
      if (arguments[1] == "4") {
        return run<4>(arguments[0], rest);
      }
      if (arguments[1] == "5") {
        return run<5>(arguments[0], rest);
      }
    }
    std::cerr << kUsage;
    return EXIT_FAILURE;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return EXIT_FAILURE;
  }
}
