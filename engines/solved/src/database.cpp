#include "poe2/solved/database.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <memory>
#include <ostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "poe2/solved/bits.hpp"
#include "poe2/solved/combinatorics.hpp"
#include "poe2/solved/rules.hpp"
#include "poe2/solved/solver.hpp"

namespace poe2::solved {

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Buffer = std::unique_ptr<std::int8_t[]>;

constexpr std::uint64_t kIoPieceBytes = std::uint64_t{256} << 20;
constexpr std::uint64_t kSetsPerClaim = 16;
constexpr int kLargestByteValue = 127;
constexpr double kBytesPerGigabyte = 1e9;

[[noreturn]] void fail(const std::string& what) {
  throw std::runtime_error{what + ": " + std::generic_category().message(errno)};
}

[[nodiscard]] Buffer allocate(std::uint64_t bytes) {
  return std::make_unique_for_overwrite<std::int8_t[]>(std::max<std::uint64_t>(bytes, 1));
}

[[nodiscard]] double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// The files are far larger than memory, so pages already read or written are dropped from the
// page cache at once and do not count against a memory limit.
void drop_from_cache([[maybe_unused]] int descriptor, [[maybe_unused]] std::uint64_t offset,
                     [[maybe_unused]] std::uint64_t bytes) {
#if defined(__linux__)
  ::posix_fadvise(descriptor, static_cast<off_t>(offset), static_cast<off_t>(bytes),
                  POSIX_FADV_DONTNEED);
#endif
}

class File final {
 public:
  File(const fs::path& path, int flags)
      : path_(path), descriptor_(::open(path.c_str(), flags, 0644)) {
    if (descriptor_ < 0) {
      fail("cannot open " + path_.string());
    }
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  ~File() { ::close(descriptor_); }

  void read(std::int8_t* into, std::uint64_t bytes, std::uint64_t offset) const {
    std::uint64_t done = 0;
    while (done < bytes) {
      const ssize_t got = ::pread(descriptor_, into + done, std::min(kIoPieceBytes, bytes - done),
                                  static_cast<off_t>(offset + done));
      if (got <= 0) {
        fail("cannot read " + path_.string());
      }
      drop_from_cache(descriptor_, offset + done, static_cast<std::uint64_t>(got));
      done += static_cast<std::uint64_t>(got);
    }
  }

  void write(const std::int8_t* from, std::uint64_t bytes, std::uint64_t offset) const {
    std::uint64_t done = 0;
    while (done < bytes) {
      const ssize_t put = ::pwrite(descriptor_, from + done, std::min(kIoPieceBytes, bytes - done),
                                   static_cast<off_t>(offset + done));
      if (put <= 0) {
        fail("cannot write " + path_.string());
      }
      done += static_cast<std::uint64_t>(put);
    }
#if defined(__linux__)
    ::sync_file_range(
        descriptor_, static_cast<off_t>(offset), static_cast<off_t>(bytes),
        SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
#endif
    drop_from_cache(descriptor_, offset, bytes);
  }

  void resize(std::uint64_t bytes) const {
    if (::ftruncate(descriptor_, static_cast<off_t>(bytes)) != 0) {
      fail("cannot size " + path_.string());
    }
  }

  void sync() const {
    if (::fsync(descriptor_) != 0) {
      fail("cannot sync " + path_.string());
    }
  }

 private:
  fs::path path_;
  int descriptor_;
};

struct ValueRange {
  int smallest = kUnbounded;
  int largest = -kUnbounded;

  void include(int value) noexcept {
    smallest = std::min(smallest, value);
    largest = std::max(largest, value);
  }
  void include(const ValueRange& other) noexcept {
    smallest = std::min(smallest, other.smallest);
    largest = std::max(largest, other.largest);
  }
};

template <int N>
[[nodiscard]] std::uint64_t positions(int ply) noexcept {
  return binomial(Rules<N>::kCellCount, ply) * Table<N>::colourings(ply);
}

[[nodiscard]] bool has_size(const fs::path& path, std::uint64_t bytes) {
  std::error_code error;
  const std::uintmax_t size = fs::file_size(path, error);
  return !error && size == bytes;
}

// Ply K is computed from ply K + 1 in two passes, split by whether the parent's set holds the
// board's last square, so that a pass holds at most about two thirds of ply K + 1 in memory.
//
// Parents whose set holds the last square only have children that hold it. Parents whose set
// does not have children without it, and one child that gains it; of that child's block only
// the colourings that give the last square to the mover are needed, which are a contiguous
// part of the block because the last square is the block's highest stone.
template <int N>
class Builder final {
 public:
  Builder(const DatabaseOptions& options, std::ostream& log) : options_(options), log_(log) {}

  int run();

 private:
  static constexpr int kCellCount = Rules<N>::kCellCount;
  static constexpr int kLastSquare = kCellCount - 1;

  struct Pass {
    bool parents_hold_last_square = false;
    // Whole blocks of the child sets on the parents' side of the split, in rank order.
    const std::int8_t* whole_blocks = nullptr;
    // For parents without the last square: the needed part of every block that holds it.
    const std::int8_t* slices = nullptr;
    std::uint64_t slice_size = 0;
    std::uint64_t slice_first = 0;
  };

  struct Move {
    const std::int8_t* values = nullptr;
    // May be negative: a slice starts `slice_first` values into its block.
    std::int64_t block_offset = 0;
    int square = 0;
    int stone_rank = 0;
  };

  void write_full_board() const;
  void build_ply(int ply);
  void read_slices(const File& child_file, std::uint64_t first_block, std::uint64_t end_block,
                   std::uint64_t block_size, std::uint64_t slice_first, std::uint64_t slice_end,
                   std::int8_t* into) const;
  void run_pass(int ply, const Pass& pass, std::uint64_t first_set, std::uint64_t end_set,
                const File& out, ValueRange& range);
  void compute_block(int ply, const Pass& pass, std::uint64_t set_rank, std::int8_t* out,
                     ValueRange& range) const noexcept;
  void require_memory(int ply, std::uint64_t bytes) const;
  void sync_directory() const;

  DatabaseOptions options_;
  std::ostream& log_;
  const Rules<N>& rules_ = Rules<N>::instance();
  const ColexRank& rank_ = ColexRank::instance();
};

template <int N>
int Builder<N>::run() {
  const Clock::time_point start = Clock::now();
  log_ << N << "x" << N << " database in " << options_.directory.string() << ", "
       << options_.threads << " threads, "
       << static_cast<double>(options_.memory_bytes) / kBytesPerGigabyte << " GB of memory\n"
       << std::flush;
  fs::create_directories(options_.directory);

  int ply = kCellCount;
  while (ply >= 0 && has_size(ply_path(options_.directory, ply), positions<N>(ply))) {
    --ply;
  }
  if (ply == kCellCount) {
    write_full_board();
    --ply;
  } else {
    log_ << "plies " << ply + 1 << " to " << kCellCount << " are already complete\n" << std::flush;
  }
  for (; ply >= 0; --ply) {
    build_ply(ply);
  }

  std::int8_t empty_board = 0;
  File{ply_path(options_.directory, 0), O_RDONLY}.read(&empty_board, 1, 0);
  log_ << "value of the empty " << N << "x" << N << " board: " << int{empty_board} << " ("
       << std::fixed << std::setprecision(0) << seconds_since(start) << " s)\n"
       << std::flush;
  return empty_board;
}

// Nothing is left to gain on a full board.
template <int N>
void Builder<N>::write_full_board() const {
  const fs::path path = ply_path(options_.directory, kCellCount);
  const fs::path partial = path.string() + ".partial";
  {
    const File file{partial, O_WRONLY | O_CREAT | O_TRUNC};
    file.resize(positions<N>(kCellCount));
    file.sync();
  }
  fs::rename(partial, path);
  sync_directory();
}

template <int N>
void Builder<N>::build_ply(int ply) {
  const Clock::time_point start = Clock::now();
  const std::uint64_t colourings = Table<N>::colourings(ply);
  const std::uint64_t child_colourings = Table<N>::colourings(ply + 1);
  const std::uint64_t parents_without_last = binomial(kCellCount - 1, ply);
  const std::uint64_t parents = binomial(kCellCount, ply);
  const std::uint64_t children_without_last = binomial(kCellCount - 1, ply + 1);
  const std::uint64_t children = binomial(kCellCount, ply + 1);
  // In a block whose set holds the last square, the colourings that give it to player two come
  // first: player one's stones are then all among the other `ply` stones.
  const std::uint64_t player_two_holds_last = binomial(ply, (ply + 2) / 2);
  const bool player_one_moves = ply % 2 == 0;
  const std::uint64_t slice_first = player_one_moves ? player_two_holds_last : 0;
  const std::uint64_t slice_end = player_one_moves ? child_colourings : player_two_holds_last;

  const fs::path path = ply_path(options_.directory, ply);
  const fs::path partial = path.string() + ".partial";
  ValueRange range;
  {
    const File child_file{ply_path(options_.directory, ply + 1), O_RDONLY};
    const File out{partial, O_WRONLY | O_CREAT | O_TRUNC};
    out.resize(parents * colourings);

    {
      const std::uint64_t whole_bytes = children_without_last * child_colourings;
      const std::uint64_t slice_bytes =
          (children - children_without_last) * (slice_end - slice_first);
      require_memory(ply, whole_bytes + slice_bytes);
      const Buffer whole_blocks = allocate(whole_bytes);
      const Buffer slices = allocate(slice_bytes);
      child_file.read(whole_blocks.get(), whole_bytes, 0);
      read_slices(child_file, children_without_last, children, child_colourings, slice_first,
                  slice_end, slices.get());
      run_pass(ply,
               Pass{
                   .parents_hold_last_square = false,
                   .whole_blocks = whole_blocks.get(),
                   .slices = slices.get(),
                   .slice_size = slice_end - slice_first,
                   .slice_first = slice_first,
               },
               0, parents_without_last, out, range);
    }
    if (parents > parents_without_last) {
      const std::uint64_t whole_bytes = (children - children_without_last) * child_colourings;
      require_memory(ply, whole_bytes);
      const Buffer whole_blocks = allocate(whole_bytes);
      child_file.read(whole_blocks.get(), whole_bytes, children_without_last * child_colourings);
      run_pass(ply, Pass{.parents_hold_last_square = true, .whole_blocks = whole_blocks.get()},
               parents_without_last, parents, out, range);
    }
    out.sync();
  }
  fs::rename(partial, path);
  sync_directory();
  log_ << "ply " << std::setw(2) << ply << ": " << positions<N>(ply) << " positions, values "
       << range.smallest << " to " << range.largest << ", " << std::fixed << std::setprecision(0)
       << seconds_since(start) << " s\n"
       << std::flush;
}

template <int N>
void Builder<N>::read_slices(const File& child_file, std::uint64_t first_block,
                             std::uint64_t end_block, std::uint64_t block_size,
                             std::uint64_t slice_first, std::uint64_t slice_end,
                             std::int8_t* into) const {
  const std::uint64_t slice_size = slice_end - slice_first;
  const std::uint64_t blocks_per_read = std::max<std::uint64_t>(1, kIoPieceBytes / block_size);
  const Buffer blocks = allocate(blocks_per_read * block_size);
  for (std::uint64_t first = first_block; first < end_block; first += blocks_per_read) {
    const std::uint64_t end = std::min(end_block, first + blocks_per_read);
    child_file.read(blocks.get(), (end - first) * block_size, first * block_size);
    for (std::uint64_t block = first; block < end; ++block) {
      std::memcpy(into + (block - first_block) * slice_size,
                  blocks.get() + (block - first) * block_size + slice_first, slice_size);
    }
  }
}

template <int N>
void Builder<N>::run_pass(int ply, const Pass& pass, std::uint64_t first_set, std::uint64_t end_set,
                          const File& out, ValueRange& range) {
  const std::uint64_t colourings = Table<N>::colourings(ply);
  const std::uint64_t sets_per_chunk =
      std::max<std::uint64_t>(1, options_.chunk_bytes / colourings);
  const Buffer values = allocate(std::min(sets_per_chunk, end_set - first_set) * colourings);
  const unsigned threads = std::max(options_.threads, 1U);

  for (std::uint64_t chunk_first = first_set; chunk_first < end_set;
       chunk_first += sets_per_chunk) {
    const std::uint64_t chunk_end = std::min(end_set, chunk_first + sets_per_chunk);
    std::atomic<std::uint64_t> next_set{chunk_first};
    std::vector<ValueRange> ranges(threads);
    const auto work = [&](unsigned worker) {
      for (;;) {
        const std::uint64_t claim_first = next_set.fetch_add(kSetsPerClaim);
        if (claim_first >= chunk_end) {
          return;
        }
        const std::uint64_t claim_end = std::min(chunk_end, claim_first + kSetsPerClaim);
        for (std::uint64_t set = claim_first; set < claim_end; ++set) {
          compute_block(ply, pass, set, values.get() + (set - chunk_first) * colourings,
                        ranges[worker]);
        }
      }
    };
    {
      std::vector<std::jthread> workers;
      workers.reserve(threads - 1);
      for (unsigned worker = 1; worker < threads; ++worker) {
        workers.emplace_back(work, worker);
      }
      work(0);
    }
    for (const ValueRange& worker_range : ranges) {
      range.include(worker_range);
    }
    if (range.smallest < -kLargestByteValue || range.largest > kLargestByteValue) {
      throw std::runtime_error{"a value of ply " + std::to_string(ply) + " does not fit a byte"};
    }
    out.write(values.get(), (chunk_end - chunk_first) * colourings, chunk_first * colourings);
  }
}

template <int N>
void Builder<N>::compute_block(int ply, const Pass& pass, std::uint64_t set_rank, std::int8_t* out,
                               ValueRange& range) const noexcept {
  const std::uint64_t colourings = Table<N>::colourings(ply);
  const std::uint64_t child_colourings = Table<N>::colourings(ply + 1);
  const std::uint64_t children_without_last = binomial(kCellCount - 1, ply + 1);
  const bool player_one_moves = ply % 2 == 0;
  const std::uint32_t mover_bit = player_one_moves ? 1U : 0U;
  const Stones occupied = colex_unrank(set_rank, ply);

  std::array<Move, kCellCount> moves;
  std::size_t move_count = 0;
  for (Stones rest = Rules<N>::kBoardMask & ~occupied; rest != 0; rest &= rest - 1) {
    const int square = std::countr_zero(rest);
    const Stones bit = Stones{1} << square;
    Move move{.square = square, .stone_rank = std::popcount(occupied & (bit - 1))};
    if (!pass.parents_hold_last_square && square == kLastSquare) {
      // The child set's rank is the parent's rank plus the rank of the first set that holds
      // the last square, so its slice is the parent's-rank-th.
      move.values = pass.slices;
      move.block_offset = static_cast<std::int64_t>(set_rank * pass.slice_size) -
                          static_cast<std::int64_t>(pass.slice_first);
    } else {
      const std::uint64_t first_block = pass.parents_hold_last_square ? children_without_last : 0;
      move.values = pass.whole_blocks;
      move.block_offset =
          static_cast<std::int64_t>((rank_(occupied | bit) - first_block) * child_colourings);
    }
    moves[move_count++] = move;
  }

  std::uint64_t colouring = first_combination((ply + 1) / 2);
  for (std::uint64_t entry = 0; entry < colourings; ++entry) {
    const auto player_one = static_cast<std::uint32_t>(colouring);
    const Stones player_one_stones = scatter_bits(player_one, occupied);
    const Stones mover_stones =
        player_one_moves ? player_one_stones : occupied & ~player_one_stones;
    const Stones mover_runs = rules_.in_runs(mover_stones);
    int best = -kUnbounded;
    for (std::size_t index = 0; index < move_count; ++index) {
      const Move& move = moves[index];
      // The child's colouring is this one with the new stone slipped in at its rank.
      const std::uint32_t below = (std::uint32_t{1} << move.stone_rank) - 1;
      const std::uint32_t child_player_one =
          (player_one & below) | (mover_bit << move.stone_rank) | ((player_one & ~below) << 1);
      best = std::max(best, rules_.gain(mover_stones, mover_runs, move.square) -
                                move.values[move.block_offset + rank_(child_player_one)]);
    }
    range.include(best);
    out[entry] = static_cast<std::int8_t>(best);
    if (entry + 1 < colourings) {
      colouring = next_combination(colouring);
    }
  }
}

template <int N>
void Builder<N>::require_memory(int ply, std::uint64_t bytes) const {
  if (bytes + options_.chunk_bytes > options_.memory_bytes) {
    std::ostringstream message;
    message << "ply " << ply << " needs "
            << static_cast<double>(bytes + options_.chunk_bytes) / kBytesPerGigabyte
            << " GB of memory, more than the "
            << static_cast<double>(options_.memory_bytes) / kBytesPerGigabyte << " GB given";
    throw std::runtime_error{message.str()};
  }
}

template <int N>
void Builder<N>::sync_directory() const {
  File{options_.directory, O_RDONLY}.sync();
}

}  // namespace

fs::path ply_path(const fs::path& directory, int ply) {
  std::ostringstream name;
  name << "ply_" << std::setw(2) << std::setfill('0') << ply << ".i8";
  return directory / name.str();
}

template <int N>
int build_database(const DatabaseOptions& options, std::ostream& log) {
  return Builder<N>{options, log}.run();
}

template <int N>
void fill_from_database(Table<N>& table, const fs::path& directory) {
  const ColexRank& rank = ColexRank::instance();
  for (int ply = 0; ply <= table.last_ply(); ++ply) {
    const fs::path path = ply_path(directory, ply);
    if (!has_size(path, positions<N>(ply))) {
      throw std::runtime_error{path.string() + " is missing or not a complete ply"};
    }
    const std::uint64_t colourings = Table<N>::colourings(ply);
    const Buffer every_set = allocate(positions<N>(ply));
    File{path, O_RDONLY}.read(every_set.get(), positions<N>(ply), 0);
    const std::span<std::int8_t> values = table.values(ply);
    std::size_t kept = 0;
    for (const Stones occupied : table.kept_sets(ply)) {
      std::memcpy(values.data() + kept * colourings, every_set.get() + rank(occupied) * colourings,
                  colourings);
      ++kept;
    }
  }
}

template int build_database<3>(const DatabaseOptions&, std::ostream&);
template int build_database<4>(const DatabaseOptions&, std::ostream&);
template int build_database<5>(const DatabaseOptions&, std::ostream&);
template void fill_from_database<3>(Table<3>&, const fs::path&);
template void fill_from_database<4>(Table<4>&, const fs::path&);
template void fill_from_database<5>(Table<5>&, const fs::path&);

}  // namespace poe2::solved
