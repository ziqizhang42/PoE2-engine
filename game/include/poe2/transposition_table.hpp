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
  static constexpr std::size_t kNoSlot = kWays;
  static constexpr std::uint8_t kNoBestMove = std::numeric_limits<std::uint8_t>::max();
  static constexpr std::uint8_t kOccupiedMask = std::uint8_t{1} << 7;
  static constexpr std::uint8_t kBoundMask = 0x03;
  static constexpr std::uint8_t kReducedMask = std::uint8_t{1} << 2;
  // Searches are numbered from 1 up to this and then from 1 again. An empty slot is numbered 0,
  // as is an entry older than every number in use, so an empty slot is never the current search's.
  // See begin_search().
  static constexpr std::uint8_t kLastSearch = std::numeric_limits<std::uint8_t>::max();

  // An entry's fields besides its key, in one word, so that threads sharing the table read and
  // write an entry as three atomic words. WebAssembly's atomics are all sequentially consistent,
  // and WebKit and Firefox pay for each one (research log, 2026-12-07).
  struct alignas(8) PackedData {
    Score score = 0;
    std::uint8_t depth = 0;
    std::uint8_t best_move_index = kNoBestMove;
    std::uint8_t flags = 0;
    // The search that stored the entry.
    std::uint8_t search = 0;
  };

  struct PackedEntry {
    PositionKey key;
    PackedData data;
  };

  using Slots = std::array<PackedEntry, kWays>;

  struct alignas(64) Bucket {
    Slots slots{};
    // The slot that the next tie between two eligible victims replaces, if a slot holds an entry
    // of the current search. Only the current search replaces such an entry, so a bucket holds one
    // exactly when the current search has written it; one that holds none chooses afresh.
    std::uint8_t next_victim = 0;
    // Even while no thread writes the bucket's slots; see store_shared().
    std::uint64_t sequence = 0;
  };

  // The search number lives in what was padding, so an entry keeps its size.
  static_assert(offsetof(PackedData, search) == 7);
  static_assert(sizeof(PackedData) == 8);
  static_assert(sizeof(PackedEntry) == 24);
  static_assert(sizeof(Bucket) == 64);
  static_assert(offsetof(Bucket, next_victim) == 48);
  static_assert(offsetof(Bucket, sequence) == 56);

  [[nodiscard]] static bool occupied(const PackedData& data) noexcept;
  [[nodiscard]] static TranspositionBound bound(const PackedData& data) noexcept;
  [[nodiscard]] static TranspositionValue value(const PackedData& data) noexcept;
  [[nodiscard]] PackedEntry packed(PositionKey key, TranspositionValue value) const noexcept;
  [[nodiscard]] bool unreachable(const PackedEntry& entry) const noexcept;
  [[nodiscard]] static bool keeps(const PackedEntry& entry,
                                  const TranspositionValue& value) noexcept;
  void restart_victims_unless_current(const Slots& slots, std::uint8_t& next_victim) const noexcept;
  // The slot that a store of `value` for `key` fills or replaces in a bucket of `slots`, or
  // kNoSlot when the bucket keeps its entries. Choosing between two equal victims moves
  // `next_victim`, the bucket's, on.
  [[nodiscard]] std::size_t slot_for(const Slots& slots, std::uint8_t& next_victim, PositionKey key,
                                     const TranspositionValue& value) const noexcept;
  [[nodiscard]] std::size_t slot_among_earlier(const Slots& slots, std::uint8_t& next_victim,
                                               PositionKey key,
                                               const TranspositionValue& value) const noexcept;
  [[nodiscard]] static std::size_t slot_by_depth(const Slots& slots, std::size_t ways,
                                                 std::uint8_t& next_victim,
                                                 const TranspositionValue& value) noexcept;
  void mark_all_earlier() noexcept;
  void reset_searches() noexcept;
  [[nodiscard]] static bool holds_key_shared(PackedEntry& entry, PositionKey key) noexcept;
  [[nodiscard]] static PackedData load_data_shared(PackedEntry& entry) noexcept;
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
  std::uint8_t search_ = 1;
  RootReach reach_;
  bool replaces_earlier_first_ = false;
};

}  // namespace poe2

#endif  // POE2_TRANSPOSITION_TABLE_HPP
