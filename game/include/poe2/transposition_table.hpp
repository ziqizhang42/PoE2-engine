#ifndef POE2_TRANSPOSITION_TABLE_HPP
#define POE2_TRANSPOSITION_TABLE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "poe2/board.hpp"
#include "poe2/symmetry.hpp"

namespace poe2 {

enum class TranspositionBound : std::uint8_t {
  kExact = 0,
  kLower,
  kUpper,
};

struct TranspositionValue {
  Score score = 0;
  int depth = 0;
  TranspositionBound bound = TranspositionBound::kExact;
  std::optional<Square> best_move;
  // The search that produced the score looked at some moves less deeply than `depth`.
  bool reduced = false;
};

struct TranspositionEntry {
  PositionKey key;
  PositionHash hash = 0;
  TranspositionValue value;
};

enum class SharedStore : std::uint8_t {
  kRejected,
  // Another thread was writing the bucket, so the value was dropped.
  kBusy,
  kReplaced,
  kInserted,
};

class TranspositionTable final {
 public:
  explicit TranspositionTable(std::size_t capacity = 0);

  // Each of these returns the table to the state of a new one, on which no search has begun.
  void resize(std::size_t capacity);
  void resize_bytes(std::size_t byte_budget);
  void clear() noexcept;

  // Starts a search from a root that reaches the keys `reach` reaches. Until the next call, an
  // entry an earlier search stored for a key the root cannot reach counts as an empty slot, and a
  // bucket this search has not yet written chooses its victims as a new bucket does, so a search
  // whose root reaches nothing in the table fills it as it would an empty one. With
  // `replace_earlier_first`, an entry of an earlier search that the root does reach is replaced
  // before any entry of this search, whatever their depths. A table on which no search has begun
  // keeps all its entries as one search's.
  void begin_search(const RootReach& reach, bool replace_earlier_first) noexcept;

  [[nodiscard]] std::size_t capacity() const noexcept;
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] std::size_t storage_bytes() const noexcept;
  // What storage_bytes() is after resize_bytes(byte_budget).
  [[nodiscard]] static std::size_t storage_bytes_for(std::size_t byte_budget) noexcept;
  [[nodiscard]] bool empty() const noexcept;

  [[nodiscard]] bool store(PositionKey key, TranspositionValue value);
  [[nodiscard]] bool store(PositionKey key, PositionHash hash, TranspositionValue value);
  [[nodiscard]] bool store(const Position& position, TranspositionValue value);
  [[nodiscard]] std::optional<TranspositionEntry> probe(PositionKey key) const noexcept;
  [[nodiscard]] std::optional<TranspositionEntry> probe(PositionKey key,
                                                        PositionHash hash) const noexcept;
  [[nodiscard]] std::optional<TranspositionEntry> probe(const Position& position) const noexcept;
  // Starts loading the bucket a later probe or store of `hash` will read.
  void prefetch(PositionHash hash) const noexcept;

  // Threads that search together may call these two at the same time. They keep and replace
  // entries as store() does, except that a store to a bucket another thread is writing is dropped
  // and a probe of it misses. Nothing but prefetch() may run on the table meanwhile, and size()
  // counts their insertions only once they are added with add_shared_insertions().
  [[nodiscard]] SharedStore store_shared(PositionKey key, PositionHash hash,
                                         TranspositionValue value) noexcept;
  [[nodiscard]] std::optional<TranspositionEntry> probe_shared(PositionKey key,
                                                               PositionHash hash) const noexcept;
  void add_shared_insertions(std::size_t count) noexcept;

 private:
  static constexpr std::size_t kWays = 2;
  static constexpr std::uint8_t kNoBestMove = std::numeric_limits<std::uint8_t>::max();
  static constexpr std::uint8_t kOccupiedMask = std::uint8_t{1} << 7;
  static constexpr std::uint8_t kBoundMask = 0x03;
  static constexpr std::uint8_t kReducedMask = std::uint8_t{1} << 2;
  // Searches are numbered from 1 up to this and then from 1 again; 0 is older than every number
  // in use. See begin_search().
  static constexpr std::uint8_t kLastSearch = std::numeric_limits<std::uint8_t>::max();

  struct PackedEntry {
    PositionKey key;
    Score score = 0;
    std::uint8_t depth = 0;
    std::uint8_t best_move_index = kNoBestMove;
    std::uint8_t flags = 0;
    // The search that stored the entry.
    std::uint8_t search = 0;
  };

  using Slots = std::array<PackedEntry, kWays>;

  struct alignas(64) Bucket {
    Slots slots{};
    // The slot that the next tie between two eligible victims replaces, if `search` is the
    // current search.
    std::uint8_t next_victim = 0;
    // The search that last wrote one of the slots.
    std::uint8_t search = 0;
    // Even while no thread writes the bucket's slots; see store_shared().
    std::uint64_t sequence = 0;
  };

  struct Placement {
    std::size_t slot = 0;
    bool stores = false;
    bool fills_empty_slot = false;
    bool takes_next_victim = false;
  };

  // The search numbers live in what was padding, so entries and buckets keep their sizes.
  static_assert(sizeof(PackedEntry) == 24);
  static_assert(offsetof(PackedEntry, search) == 23);
  static_assert(sizeof(Bucket) == 64);
  static_assert(offsetof(Bucket, next_victim) == 48);
  static_assert(offsetof(Bucket, search) == 49);
  static_assert(offsetof(Bucket, sequence) == 56);

  [[nodiscard]] static bool occupied(const PackedEntry& entry) noexcept;
  [[nodiscard]] static TranspositionBound bound(const PackedEntry& entry) noexcept;
  [[nodiscard]] static TranspositionValue value(const PackedEntry& entry) noexcept;
  [[nodiscard]] PackedEntry packed(PositionKey key, TranspositionValue value) const noexcept;
  [[nodiscard]] bool unreachable(const PackedEntry& entry) const noexcept;
  [[nodiscard]] std::uint8_t next_victim(const Bucket& bucket) const noexcept;
  [[nodiscard]] Placement placement(const Slots& slots, std::uint8_t next_victim, PositionKey key,
                                    const TranspositionValue& value) const noexcept;
  [[nodiscard]] Placement placement_among_earlier(const Slots& slots, std::uint8_t next_victim,
                                                  const TranspositionValue& value) const noexcept;
  [[nodiscard]] static Placement placement_by_depth(const Slots& slots, std::size_t ways,
                                                    std::uint8_t next_victim,
                                                    const TranspositionValue& value) noexcept;
  void record_write(Bucket& bucket, std::uint8_t next_victim,
                    const Placement& placement) const noexcept;
  void mark_all_earlier() noexcept;
  void reset_searches() noexcept;
  [[nodiscard]] static PackedEntry load_shared(PackedEntry& entry) noexcept;
  static void write_shared(PackedEntry& entry, const PackedEntry& packed_entry) noexcept;
  [[nodiscard]] Bucket& shared_bucket(PositionHash hash) const noexcept;
  [[nodiscard]] std::size_t active_ways() const noexcept;

  std::vector<Bucket> buckets_;
  std::size_t capacity_ = 0;
  std::size_t size_ = 0;
  // The current search, its root's reach, and how it treats earlier searches' entries. Only
  // begin_search(), clear(), and resizing write them, and those may not run while threads share
  // the table, so the threads only read them: whatever starts and ends the shared use, such as
  // starting and joining the threads, orders the writes before and after the reads.
  std::uint8_t search_ = 0;
  RootReach reach_;
  bool replaces_earlier_first_ = false;
};

}  // namespace poe2

#endif  // POE2_TRANSPOSITION_TABLE_HPP
