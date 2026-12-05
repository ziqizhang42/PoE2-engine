#ifndef POE2_TRANSPOSITION_TABLE_HPP
#define POE2_TRANSPOSITION_TABLE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "poe2/board.hpp"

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

  void resize(std::size_t capacity);
  void resize_bytes(std::size_t byte_budget);
  void clear() noexcept;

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

  struct PackedEntry {
    PositionKey key;
    Score score = 0;
    std::uint8_t depth = 0;
    std::uint8_t best_move_index = kNoBestMove;
    std::uint8_t flags = 0;
  };

  using Slots = std::array<PackedEntry, kWays>;

  struct alignas(64) Bucket {
    Slots slots{};
    std::uint8_t next_victim = 0;
    // Even while no thread writes the bucket's slots; see store_shared().
    std::uint64_t sequence = 0;
  };

  struct Placement {
    std::size_t slot = 0;
    bool stores = false;
    bool fills_empty_slot = false;
    bool takes_next_victim = false;
  };

  static_assert(sizeof(PackedEntry) == 24);
  static_assert(sizeof(Bucket) == 64);
  static_assert(offsetof(Bucket, next_victim) == 48);
  static_assert(offsetof(Bucket, sequence) == 56);

  [[nodiscard]] static bool occupied(const PackedEntry& entry) noexcept;
  [[nodiscard]] static TranspositionBound bound(const PackedEntry& entry) noexcept;
  [[nodiscard]] static TranspositionValue value(const PackedEntry& entry) noexcept;
  [[nodiscard]] static PackedEntry packed(PositionKey key, TranspositionValue value) noexcept;
  static void write(PackedEntry& entry, PositionKey key, TranspositionValue value) noexcept;
  [[nodiscard]] static Placement placement(const Slots& slots, std::size_t ways,
                                           std::uint8_t next_victim, PositionKey key,
                                           const TranspositionValue& value) noexcept;
  [[nodiscard]] static PackedEntry load_shared(PackedEntry& entry) noexcept;
  static void write_shared(PackedEntry& entry, const PackedEntry& packed_entry) noexcept;
  [[nodiscard]] Bucket& shared_bucket(PositionHash hash) const noexcept;
  [[nodiscard]] std::size_t active_ways() const noexcept;

  std::vector<Bucket> buckets_;
  std::size_t capacity_ = 0;
  std::size_t size_ = 0;
};

}  // namespace poe2

#endif  // POE2_TRANSPOSITION_TABLE_HPP
