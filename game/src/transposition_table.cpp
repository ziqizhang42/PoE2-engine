#include "poe2/transposition_table.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <utility>

namespace poe2 {

namespace {

[[nodiscard]] std::size_t normalized_slot_capacity(std::size_t capacity) {
  if (capacity <= 1) {
    return capacity;
  }

  constexpr std::size_t kMaxPowerOfTwo = std::size_t{1}
                                         << (std::numeric_limits<std::size_t>::digits - 1);
  if (capacity > kMaxPowerOfTwo) {
    throw std::length_error("transposition table capacity is too large");
  }

  return std::bit_ceil(capacity);
}

[[nodiscard]] std::size_t bucket_index(PositionHash hash, std::size_t capacity) noexcept {
  assert(capacity > 0);
  assert(std::has_single_bit(capacity));
  return static_cast<std::size_t>(hash & static_cast<PositionHash>(capacity - 1));
}

static_assert(std::atomic_ref<Score>::is_always_lock_free);
static_assert(std::atomic_ref<std::uint8_t>::is_always_lock_free);
static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free);

}  // namespace

TranspositionTable::TranspositionTable(std::size_t capacity) { resize(capacity); }

void TranspositionTable::resize(std::size_t capacity) {
  const std::size_t slot_capacity = normalized_slot_capacity(capacity);
  const std::size_t bucket_count = (slot_capacity + kWays - 1) / kWays;
  std::vector<Bucket> buckets(bucket_count);
  buckets_ = std::move(buckets);
  capacity_ = slot_capacity;
  size_ = 0;
  reset_searches();
}

void TranspositionTable::resize_bytes(std::size_t byte_budget) {
  const std::size_t bucket_count = storage_bytes_for(byte_budget) / sizeof(Bucket);
  buckets_ = std::vector<Bucket>(bucket_count);
  capacity_ = bucket_count * kWays;
  size_ = 0;
  reset_searches();
}

void TranspositionTable::clear() noexcept {
  for (Bucket& bucket : buckets_) {
    for (PackedEntry& entry : bucket.slots) {
      entry.flags = 0;
      entry.search = 0;
    }
    bucket.next_victim = 0;
    bucket.search = 0;
  }
  size_ = 0;
  reset_searches();
}

// Search numbers come round again after 255 searches, so before one would, every entry and bucket
// is marked 0, older than every number in use, which keeps its search an earlier one.
void TranspositionTable::begin_search(const RootReach& reach, bool replace_earlier_first) noexcept {
  if (search_ == kLastSearch) {
    mark_all_earlier();
    search_ = 0;
  }
  ++search_;
  reach_ = reach;
  replaces_earlier_first_ = replace_earlier_first;
}

void TranspositionTable::mark_all_earlier() noexcept {
  for (Bucket& bucket : buckets_) {
    for (PackedEntry& entry : bucket.slots) {
      entry.search = 0;
    }
    bucket.search = 0;
  }
}

void TranspositionTable::reset_searches() noexcept {
  search_ = 0;
  reach_ = RootReach{};
  replaces_earlier_first_ = false;
}

std::size_t TranspositionTable::capacity() const noexcept { return capacity_; }

std::size_t TranspositionTable::size() const noexcept { return size_; }

std::size_t TranspositionTable::storage_bytes() const noexcept {
  return buckets_.size() * sizeof(Bucket);
}

std::size_t TranspositionTable::storage_bytes_for(std::size_t byte_budget) noexcept {
  const std::size_t maximum_bucket_count = byte_budget / sizeof(Bucket);
  const std::size_t bucket_count =
      maximum_bucket_count == 0 ? 0 : std::bit_floor(maximum_bucket_count);
  return bucket_count * sizeof(Bucket);
}

bool TranspositionTable::empty() const noexcept { return size_ == 0; }

bool TranspositionTable::store(PositionKey key, TranspositionValue value) {
  if (buckets_.empty()) {
    return false;
  }

  const PositionHash hash = position_key_hash(key);
  return store(key, hash, value);
}

bool TranspositionTable::store(const Position& position, TranspositionValue value) {
  return store(position.key(), position.hash(), value);
}

bool TranspositionTable::store(PositionKey key, PositionHash hash, TranspositionValue value) {
  if (buckets_.empty()) {
    return false;
  }

  value.depth =
      std::clamp(value.depth, 0, static_cast<int>(std::numeric_limits<std::uint8_t>::max()));
  Bucket& bucket = buckets_[bucket_index(hash, buckets_.size())];
  const std::uint8_t victim = next_victim(bucket);
  const Placement placement = this->placement(bucket.slots, victim, key, value);
  if (!placement.stores) {
    return false;
  }

  bucket.slots[placement.slot] = packed(key, value);
  if (placement.fills_empty_slot) {
    ++size_;
  }
  record_write(bucket, victim, placement);
  return true;
}

// A writer makes the bucket's sequence odd, writes its fields, and makes the sequence even again,
// two above where it started, so the sequence never repeats. A reader keeps what it read only if
// it read the same even sequence before and after the fields. That excludes every mix of two
// writes. Field stores are releases and field loads acquires, so once a reader loads a field a
// writer stored, the writer's odd store, made before its fields, happens before the reader's
// second sequence load, which then reads that odd value or a later one. A reader whose first load
// saw a writer's final even value synchronizes with it and sees all of its fields. A writer takes
// the bucket with an acquire, so it sees every earlier writer's fields. Every access to the
// buckets during shared use is atomic, so none is a data race.
SharedStore TranspositionTable::store_shared(PositionKey key, PositionHash hash,
                                             TranspositionValue value) noexcept {
  if (buckets_.empty()) {
    return SharedStore::kRejected;
  }

  value.depth =
      std::clamp(value.depth, 0, static_cast<int>(std::numeric_limits<std::uint8_t>::max()));
  Bucket& bucket = shared_bucket(hash);
  const std::atomic_ref<std::uint64_t> sequence{bucket.sequence};
  std::uint64_t unlocked = sequence.load(std::memory_order_relaxed);
  // A thread that finds the bucket taken drops its value rather than wait for a writer that may
  // have been switched out.
  if ((unlocked & 1) != 0 ||
      !sequence.compare_exchange_strong(unlocked, unlocked + 1, std::memory_order_acquire,
                                        std::memory_order_relaxed)) {
    return SharedStore::kBusy;
  }

  Slots slots;
  for (std::size_t index = 0; index < kWays; ++index) {
    slots[index] = load_shared(bucket.slots[index]);
  }
  // Only the thread holding the bucket reads or writes the bucket's next_victim and search, so
  // the sequence orders them as it orders the slots, and no probe reads them. An entry's search
  // is one of its fields, written and read as the others are.
  const std::uint8_t victim = next_victim(bucket);
  const Placement placement = this->placement(slots, victim, key, value);
  if (placement.stores) {
    write_shared(bucket.slots[placement.slot], packed(key, value));
    record_write(bucket, victim, placement);
  }
  sequence.store(unlocked + 2, std::memory_order_release);

  if (!placement.stores) {
    return SharedStore::kRejected;
  }
  return placement.fills_empty_slot ? SharedStore::kInserted : SharedStore::kReplaced;
}

std::optional<TranspositionEntry> TranspositionTable::probe_shared(
    PositionKey key, PositionHash hash) const noexcept {
  if (buckets_.empty()) {
    return std::nullopt;
  }

  Bucket& bucket = shared_bucket(hash);
  const std::atomic_ref<std::uint64_t> sequence{bucket.sequence};
  const std::uint64_t before = sequence.load(std::memory_order_acquire);
  if ((before & 1) != 0) {
    return std::nullopt;
  }

  const std::size_t ways = active_ways();
  for (std::size_t index = 0; index < ways; ++index) {
    const PackedEntry entry = load_shared(bucket.slots[index]);
    if (occupied(entry) && entry.key == key) {
      if (sequence.load(std::memory_order_relaxed) != before) {
        return std::nullopt;
      }
      return TranspositionEntry{
          .key = entry.key,
          .hash = hash,
          .value = value(entry),
      };
    }
  }

  return std::nullopt;
}

void TranspositionTable::add_shared_insertions(std::size_t count) noexcept { size_ += count; }

std::optional<TranspositionEntry> TranspositionTable::probe(PositionKey key) const noexcept {
  if (buckets_.empty()) {
    return std::nullopt;
  }

  const PositionHash hash = position_key_hash(key);
  return probe(key, hash);
}

std::optional<TranspositionEntry> TranspositionTable::probe(
    const Position& position) const noexcept {
  return probe(position.key(), position.hash());
}

std::optional<TranspositionEntry> TranspositionTable::probe(PositionKey key,
                                                            PositionHash hash) const noexcept {
  if (buckets_.empty()) {
    return std::nullopt;
  }

  const Bucket& bucket = buckets_[bucket_index(hash, buckets_.size())];
  const std::size_t ways = active_ways();
  for (std::size_t index = 0; index < ways; ++index) {
    const PackedEntry& entry = bucket.slots[index];
    if (occupied(entry) && entry.key == key) {
      return TranspositionEntry{
          .key = entry.key,
          .hash = hash,
          .value = value(entry),
      };
    }
  }

  return std::nullopt;
}

void TranspositionTable::prefetch(PositionHash hash) const noexcept {
  if (!buckets_.empty()) {
    __builtin_prefetch(&buckets_[bucket_index(hash, buckets_.size())]);
  }
}

bool TranspositionTable::occupied(const PackedEntry& entry) noexcept {
  return (entry.flags & kOccupiedMask) != 0;
}

TranspositionBound TranspositionTable::bound(const PackedEntry& entry) noexcept {
  return static_cast<TranspositionBound>(entry.flags & kBoundMask);
}

TranspositionValue TranspositionTable::value(const PackedEntry& entry) noexcept {
  std::optional<Square> best_move;
  if (entry.best_move_index < kCellCount) {
    best_move = square_from_index(entry.best_move_index);
  }

  return TranspositionValue{
      .score = entry.score,
      .depth = entry.depth,
      .bound = bound(entry),
      .best_move = best_move,
      .reduced = (entry.flags & kReducedMask) != 0,
  };
}

TranspositionTable::PackedEntry TranspositionTable::packed(
    PositionKey key, TranspositionValue value) const noexcept {
  return PackedEntry{
      .key = key,
      .score = value.score,
      .depth = static_cast<std::uint8_t>(value.depth),
      .best_move_index = value.best_move.has_value() && is_valid(*value.best_move)
                             ? static_cast<std::uint8_t>(square_index(*value.best_move))
                             : kNoBestMove,
      .flags = static_cast<std::uint8_t>(kOccupiedMask | static_cast<std::uint8_t>(value.bound) |
                                         (value.reduced ? kReducedMask : std::uint8_t{0})),
      .search = search_,
  };
}

// Whether an earlier search stored the entry for a position the current root cannot reach. The
// current search never probes such an entry, so replacing it changes nothing the search can see.
// Every position the search visits, on any thread and in its principal variations, follows the
// root, so it holds the root's stones in their colours. Without symmetry the search keys a
// position by itself (IdentityPolicy), and with symmetry by its canonical orientation (D4Policy),
// the position turned by one symmetry, which holds the root's stones turned by the same symmetry;
// the search builds the RootReach for the keys it forms, and both are reached. Leaving out the
// side to move only counts more keys as reached. A handicap is not part of a position: the 7x7
// search scores every position with the standard one, and the browser package shifts the score
// after the search.
bool TranspositionTable::unreachable(const PackedEntry& entry) const noexcept {
  return entry.search != search_ && !reach_.reaches(entry.key);
}

std::uint8_t TranspositionTable::next_victim(const Bucket& bucket) const noexcept {
  return bucket.search == search_ ? bucket.next_victim : std::uint8_t{0};
}

void TranspositionTable::record_write(Bucket& bucket, std::uint8_t next_victim,
                                      const Placement& placement) const noexcept {
  bucket.next_victim = placement.takes_next_victim ? next_victim ^ 1 : next_victim;
  bucket.search = search_;
}

TranspositionTable::Placement TranspositionTable::placement(
    const Slots& slots, std::uint8_t next_victim, PositionKey key,
    const TranspositionValue& value) const noexcept {
  const std::size_t ways = active_ways();
  for (std::size_t index = 0; index < ways; ++index) {
    const PackedEntry& entry = slots[index];
    if (!occupied(entry) || entry.key != key) {
      continue;
    }

    const TranspositionValue current = TranspositionTable::value(entry);
    // A score from a full search outranks one from a reduced search whatever their bounds,
    // because a full search may not use a reduced score at all, and whatever their depths, so
    // that a deeper reduced score an earlier search left does not keep a full search from storing
    // its own. Within one search the depths never decide it: a search that reduces searches only
    // its last depth in full, and a key's distance from the root is its stone count less the
    // root's, so the full search's depth at a key is at least that of every reduced score there.
    if (current.reduced != value.reduced) {
      if (value.reduced && current.depth >= value.depth) {
        return {};
      }
      return Placement{.slot = index, .stores = true};
    }
    if (current.depth > value.depth ||
        (current.depth == value.depth && current.bound == TranspositionBound::kExact &&
         value.bound != TranspositionBound::kExact)) {
      return {};
    }
    return Placement{.slot = index, .stores = true};
  }

  for (std::size_t index = 0; index < ways; ++index) {
    if (!occupied(slots[index])) {
      return Placement{.slot = index, .stores = true, .fills_empty_slot = true};
    }
    if (slots[index].search != search_) {
      return placement_among_earlier(slots, next_victim, value);
    }
  }
  return placement_by_depth(slots, ways, next_victim, value);
}

// Out of line, so that a store that meets only the current search's entries, as most do, saves no
// registers for the reach test. Inlined into placement(), it made a new engine's search run 1.3%
// more instructions than before searches were numbered; out of line, 0.8% more.
[[gnu::noinline]] TranspositionTable::Placement TranspositionTable::placement_among_earlier(
    const Slots& slots, std::uint8_t next_victim, const TranspositionValue& value) const noexcept {
  const std::size_t ways = active_ways();
  // An entry the root cannot reach is taken as an empty slot is, in slot order, so that a search
  // whose root reaches nothing in the table fills it as it would an empty one.
  for (std::size_t index = 0; index < ways; ++index) {
    if (!occupied(slots[index])) {
      return Placement{.slot = index, .stores = true, .fills_empty_slot = true};
    }
    if (unreachable(slots[index])) {
      return Placement{.slot = index, .stores = true};
    }
  }

  // A root that does not continue the previous one has moved to another line, where the entries
  // earlier searches left are of little use and their depths would refuse this search's own.
  if (replaces_earlier_first_) {
    const bool first_earlier = slots[0].search != search_;
    const bool second_earlier = ways == kWays && slots[1].search != search_;
    if (first_earlier && second_earlier) {
      return Placement{.slot = slots[0].depth <= slots[1].depth ? std::size_t{0} : std::size_t{1},
                       .stores = true};
    }
    if (first_earlier || second_earlier) {
      return Placement{.slot = first_earlier ? std::size_t{0} : std::size_t{1}, .stores = true};
    }
  }
  return placement_by_depth(slots, ways, next_victim, value);
}

TranspositionTable::Placement TranspositionTable::placement_by_depth(
    const Slots& slots, std::size_t ways, std::uint8_t next_victim,
    const TranspositionValue& value) noexcept {
  const auto eligible = [&value](const PackedEntry& entry) noexcept {
    const int entry_depth = static_cast<int>(entry.depth);
    if (entry_depth > value.depth) {
      return false;
    }
    return entry_depth != value.depth ||
           TranspositionTable::bound(entry) != TranspositionBound::kExact ||
           value.bound == TranspositionBound::kExact;
  };

  const bool first_eligible = eligible(slots[0]);
  const bool second_eligible = ways == kWays && eligible(slots[1]);
  if (!first_eligible && !second_eligible) {
    return {};
  }
  if (!first_eligible || !second_eligible) {
    return Placement{.slot = first_eligible ? std::size_t{0} : std::size_t{1}, .stores = true};
  }

  const PackedEntry& first = slots[0];
  const PackedEntry& second = slots[1];
  if (first.depth != second.depth) {
    return Placement{.slot = first.depth < second.depth ? std::size_t{0} : std::size_t{1},
                     .stores = true};
  }
  if (bound(first) != bound(second) &&
      (bound(first) == TranspositionBound::kExact || bound(second) == TranspositionBound::kExact)) {
    return Placement{
        .slot = bound(first) == TranspositionBound::kExact ? std::size_t{1} : std::size_t{0},
        .stores = true};
  }
  return Placement{.slot = next_victim, .stores = true, .takes_next_victim = true};
}

TranspositionTable::PackedEntry TranspositionTable::load_shared(PackedEntry& entry) noexcept {
  return PackedEntry{
      .key =
          PositionKey{
              .low = std::atomic_ref<Bitboard>{entry.key.low}.load(std::memory_order_acquire),
              .high = std::atomic_ref<Bitboard>{entry.key.high}.load(std::memory_order_acquire),
          },
      .score = std::atomic_ref<Score>{entry.score}.load(std::memory_order_acquire),
      .depth = std::atomic_ref<std::uint8_t>{entry.depth}.load(std::memory_order_acquire),
      .best_move_index =
          std::atomic_ref<std::uint8_t>{entry.best_move_index}.load(std::memory_order_acquire),
      .flags = std::atomic_ref<std::uint8_t>{entry.flags}.load(std::memory_order_acquire),
      .search = std::atomic_ref<std::uint8_t>{entry.search}.load(std::memory_order_acquire),
  };
}

void TranspositionTable::write_shared(PackedEntry& entry,
                                      const PackedEntry& packed_entry) noexcept {
  std::atomic_ref<Bitboard>{entry.key.low}.store(packed_entry.key.low, std::memory_order_release);
  std::atomic_ref<Bitboard>{entry.key.high}.store(packed_entry.key.high, std::memory_order_release);
  std::atomic_ref<Score>{entry.score}.store(packed_entry.score, std::memory_order_release);
  std::atomic_ref<std::uint8_t>{entry.depth}.store(packed_entry.depth, std::memory_order_release);
  std::atomic_ref<std::uint8_t>{entry.best_move_index}.store(packed_entry.best_move_index,
                                                             std::memory_order_release);
  std::atomic_ref<std::uint8_t>{entry.flags}.store(packed_entry.flags, std::memory_order_release);
  std::atomic_ref<std::uint8_t>{entry.search}.store(packed_entry.search, std::memory_order_release);
}

TranspositionTable::Bucket& TranspositionTable::shared_bucket(PositionHash hash) const noexcept {
  // std::atomic_ref takes no const object before C++26. The buckets are never const objects, so
  // dropping the const is defined.
  return const_cast<Bucket&>(buckets_[bucket_index(hash, buckets_.size())]);
}

std::size_t TranspositionTable::active_ways() const noexcept { return capacity_ == 1 ? 1 : kWays; }

}  // namespace poe2
