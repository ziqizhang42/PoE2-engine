#ifndef POE2_SOLVED_DATABASE_HPP
#define POE2_SOLVED_DATABASE_HPP

#include <cstdint>
#include <filesystem>
#include <iosfwd>

#include "poe2/solved/table.hpp"

namespace poe2::solved {

// The value of every position of an N x N board, one file per ply (docs/solved-boards.md).
//
// File ply_KK.i8 holds one signed byte per position with K stones, player one having the extra
// stone when K is odd. The byte is the value a table holds: the most the side to move can
// still add to its lead under perfect play. The byte of a position is at
//   colex_rank(occupied) * C(K, ceil(K / 2)) + colex_rank(player one's stones among the occupied)
// and positions that are turned or mirrored copies of each other are all stored.
struct DatabaseOptions {
  std::filesystem::path directory;
  // The most memory to hold at once. The largest 5x5 pass holds 17.9 GB of the ply after it.
  std::uint64_t memory_bytes = std::uint64_t{22} << 30;
  // The values computed between two writes.
  std::uint64_t chunk_bytes = std::uint64_t{512} << 20;
  unsigned threads = 1;
};

[[nodiscard]] std::filesystem::path ply_path(const std::filesystem::path& directory, int ply);

// Computes the plies backwards from the full board, each from the one after it, and returns the
// value of the empty board. Plies already complete in the directory are kept, so an interrupted
// build continues where it stopped. Throws std::runtime_error when a file cannot be read or
// written or a ply does not fit the memory given.
template <int N>
int build_database(const DatabaseOptions& options, std::ostream& log);

// Fills every ply of the table from the database's files.
template <int N>
void fill_from_database(Table<N>& table, const std::filesystem::path& directory);

extern template int build_database<3>(const DatabaseOptions&, std::ostream&);
extern template int build_database<4>(const DatabaseOptions&, std::ostream&);
extern template int build_database<5>(const DatabaseOptions&, std::ostream&);
extern template void fill_from_database<3>(Table<3>&, const std::filesystem::path&);
extern template void fill_from_database<4>(Table<4>&, const std::filesystem::path&);
extern template void fill_from_database<5>(Table<5>&, const std::filesystem::path&);

}  // namespace poe2::solved

#endif  // POE2_SOLVED_DATABASE_HPP
