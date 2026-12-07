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

static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free);

// Stores a word that the threads sharing the table read. Every atomic store of WebAssembly is
// sequentially consistent, which Firefox compiles for x86-64 as a move and an mfence, and an
// exchange as one instruction; Chromium and WebKit are as fast with either. Natively a release
// store is a move, which an exchange is not (research log, 2026-12-07).
template <typename Word>
void store_shared_word(Word& word, Word value) noexcept {
#if defined(__wasm__)
  static_cast<void>(std::atomic_ref<Word>{word}.exchange(value));
#else
  std::atomic_ref<Word>{word}.store(value, std::memory_order_release);
#endif
}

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
      entry.data.flags = 0;
      entry.data.search = 0;
    }
    bucket.next_victim = 0;
  }
  size_ = 0;
  reset_searches();
}

// Search numbers come round again after 255 searches, so before one would, every entry is marked 0,
// older than every number in use, which keeps its search an earlier one.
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
      entry.data.search = 0;
    }
  }
}

// A table on which no search has begun numbers its entries 1, so an empty slot, numbered 0, is
// still never the current search's.
void TranspositionTable::reset_searches() noexcept {
  search_ = 1;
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
  const std::size_t slot = slot_for(bucket.slots, bucket.next_victim, key, value);
  if (slot == kNoSlot) {
    return false;
  }

  PackedEntry& entry = bucket.slots[slot];
  if (!occupied(entry.data)) {
    ++size_;
  }
  entry = packed(key, value);
  return true;
}

// A writer makes the bucket's sequence odd, writes an entry's words, and makes the sequence even
// again, two above where it started, so the sequence never repeats. A reader keeps what it read
// only if it read the same even sequence before and after the words. That excludes every mix of
// two writes. Word stores are releases or stronger and word loads acquires, so once a reader
// loads a word a writer stored, the writer's odd store, made before its words, happens before the
// reader's second sequence load, which then reads that odd value or a later one. A reader whose
// first load saw a writer's final even value synchronizes with it and sees all of its words. A
// writer takes the bucket with an acquire, so it sees every earlier writer's words. Every access
// to the buckets during shared use is atomic, so none is a data race.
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
  // Only the thread holding the bucket reads or writes its next_victim, so the sequence orders it
  // as it orders the slots, and no probe reads it. An entry's search is one of its fields, written
  // and read as the others are.
  const std::size_t slot = slot_for(slots, bucket.next_victim, key, value);
  if (slot != kNoSlot) {
    write_shared(bucket.slots[slot], packed(key, value));
  }
  store_shared_word(bucket.sequence, unlocked + 2);

  if (slot == kNoSlot) {
    return SharedStore::kRejected;
  }
  return occupied(slots[slot].data) ? SharedStore::kReplaced : SharedStore::kInserted;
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

  // A torn read can only make the probe miss, or match a key the sequence then shows was being
  // written.
  const std::size_t ways = active_ways();
  for (std::size_t index = 0; index < ways; ++index) {
    PackedEntry& slot = bucket.slots[index];
    if (!holds_key_shared(slot, key)) {
      continue;
    }
    const PackedData data = load_data_shared(slot);
    if (occupied(data)) {
      if (sequence.load(std::memory_order_relaxed) != before) {
        return std::nullopt;
      }
      return TranspositionEntry{
          .key = key,
          .hash = hash,
          .value = value(data),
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
    if (occupied(entry.data) && entry.key == key) {
      return TranspositionEntry{
          .key = entry.key,
          .hash = hash,
          .value = value(entry.data),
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

bool TranspositionTable::occupied(const PackedData& data) noexcept {
  return (data.flags & kOccupiedMask) != 0;
}

TranspositionBound TranspositionTable::bound(const PackedData& data) noexcept {
  return static_cast<TranspositionBound>(data.flags & kBoundMask);
}

TranspositionValue TranspositionTable::value(const PackedData& data) noexcept {
  std::optional<Square> best_move;
  if (data.best_move_index < kCellCount) {
    best_move = square_from_index(data.best_move_index);
  }

  return TranspositionValue{
      .score = data.score,
      .depth = data.depth,
      .bound = bound(data),
      .best_move = best_move,
      .reduced = (data.flags & kReducedMask) != 0,
  };
}

TranspositionTable::PackedEntry TranspositionTable::packed(
    PositionKey key, TranspositionValue value) const noexcept {
  return PackedEntry{
      .key = key,
      .data =
          PackedData{
              .score = value.score,
              .depth = static_cast<std::uint8_t>(value.depth),
              .best_move_index = value.best_move.has_value() && is_valid(*value.best_move)
                                     ? static_cast<std::uint8_t>(square_index(*value.best_move))
                                     : kNoBestMove,
              .flags =
                  static_cast<std::uint8_t>(kOccupiedMask | static_cast<std::uint8_t>(value.bound) |
                                            (value.reduced ? kReducedMask : std::uint8_t{0})),
              .search = search_,
          },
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
  return entry.data.search != search_ && !reach_.reaches(entry.key);
}

// A score from a full search outranks one from a reduced search whatever their bounds, because a
// full search may not use a reduced score at all, and whatever their depths, so that a deeper
// reduced score an earlier search left does not keep a full search from storing its own. Within one
// search the depths never decide it: a search that reduces searches only its last depth in full,
// and a key's distance from the root is its stone count less the root's, so the full search's
// depth at a key is at least that of every reduced score there.
bool TranspositionTable::keeps(const PackedEntry& entry, const TranspositionValue& value) noexcept {
  const TranspositionValue current = TranspositionTable::value(entry.data);
  if (current.reduced != value.reduced) {
    return value.reduced && current.depth >= value.depth;
  }
  return current.depth > value.depth ||
         (current.depth == value.depth && current.bound == TranspositionBound::kExact &&
          value.bound != TranspositionBound::kExact);
}

// A bucket that holds no entry of the current search chooses its victims afresh; see
// Bucket::next_victim. Until it holds one, its next_victim means nothing, so setting it before the
// store is decided changes nothing if the store is refused. A slot of a one-slot table that is
// never used stays empty, numbered 0.
void TranspositionTable::restart_victims_unless_current(const Slots& slots,
                                                        std::uint8_t& next_victim) const noexcept {
  if (slots[0].data.search != search_ && slots[1].data.search != search_) {
    next_victim = 0;
  }
}

std::size_t TranspositionTable::slot_for(const Slots& slots, std::uint8_t& next_victim,
                                         PositionKey key,
                                         const TranspositionValue& value) const noexcept {
  const std::size_t ways = active_ways();
  for (std::size_t index = 0; index < ways; ++index) {
    const PackedEntry& entry = slots[index];
    if (!occupied(entry.data) || entry.key != key) {
      continue;
    }
    // The bucket may then hold no entry of the current search, whose victims start afresh.
    if (entry.data.search != search_) {
      return slot_among_earlier(slots, next_victim, key, value);
    }
    return keeps(entry, value) ? kNoSlot : index;
  }

  // One compare a slot finds both an empty slot and an entry of an earlier search, since neither
  // carries the current search's number. Up to the first of them, the slots hold entries of the
  // current search, so the bucket's next_victim stands, and a bucket whose first slot is empty is
  // empty and has the next_victim of a new one.
  for (std::size_t index = 0; index < ways; ++index) {
    if (slots[index].data.search != search_) {
      if (!occupied(slots[index].data)) {
        return index;
      }
      return slot_among_earlier(slots, next_victim, key, value);
    }
  }
  return slot_by_depth(slots, ways, next_victim, value);
}

std::size_t TranspositionTable::slot_among_earlier(const Slots& slots, std::uint8_t& next_victim,
                                                   PositionKey key,
                                                   const TranspositionValue& value) const noexcept {
  restart_victims_unless_current(slots, next_victim);
  const std::size_t ways = active_ways();
  for (std::size_t index = 0; index < ways; ++index) {
    const PackedEntry& entry = slots[index];
    if (occupied(entry.data) && entry.key == key) {
      return keeps(entry, value) ? kNoSlot : index;
    }
  }

  // An entry the root cannot reach is taken as an empty slot is, in slot order, so that a search
  // whose root reaches nothing in the table fills it as it would an empty one.
  for (std::size_t index = 0; index < ways; ++index) {
    if (!occupied(slots[index].data) || unreachable(slots[index])) {
      return index;
    }
  }

  // A root that does not continue the previous one has moved to another line, where the entries
  // earlier searches left are of little use and their depths would refuse this search's own.
  if (replaces_earlier_first_) {
    const bool first_earlier = slots[0].data.search != search_;
    const bool second_earlier = ways == kWays && slots[1].data.search != search_;
    if (first_earlier && second_earlier) {
      return slots[0].data.depth <= slots[1].data.depth ? 0 : 1;
    }
    if (first_earlier || second_earlier) {
      return first_earlier ? 0 : 1;
    }
  }
  return slot_by_depth(slots, ways, next_victim, value);
}

std::size_t TranspositionTable::slot_by_depth(const Slots& slots, std::size_t ways,
                                              std::uint8_t& next_victim,
                                              const TranspositionValue& value) noexcept {
  const auto eligible = [&value](const PackedEntry& entry) noexcept {
    const int entry_depth = static_cast<int>(entry.data.depth);
    if (entry_depth > value.depth) {
      return false;
    }
    return entry_depth != value.depth ||
           TranspositionTable::bound(entry.data) != TranspositionBound::kExact ||
           value.bound == TranspositionBound::kExact;
  };

  const bool first_eligible = eligible(slots[0]);
  const bool second_eligible = ways == kWays && eligible(slots[1]);
  if (!first_eligible && !second_eligible) {
    return kNoSlot;
  }
  if (!first_eligible || !second_eligible) {
    return first_eligible ? 0 : 1;
  }

  const PackedData& first = slots[0].data;
  const PackedData& second = slots[1].data;
  if (first.depth != second.depth) {
    return first.depth < second.depth ? 0 : 1;
  }
  if (bound(first) != bound(second) &&
      (bound(first) == TranspositionBound::kExact || bound(second) == TranspositionBound::kExact)) {
    return bound(first) == TranspositionBound::kExact ? 1 : 0;
  }
  const std::size_t victim = next_victim;
  next_victim ^= 1;
  return victim;
}

// The high word is loaded only when the low one matches, so that a slot of another key usually
// costs one load.
bool TranspositionTable::holds_key_shared(PackedEntry& entry, PositionKey key) noexcept {
  return std::atomic_ref<Bitboard>{entry.key.low}.load(std::memory_order_acquire) == key.low &&
         std::atomic_ref<Bitboard>{entry.key.high}.load(std::memory_order_acquire) == key.high;
}

TranspositionTable::PackedData TranspositionTable::load_data_shared(PackedEntry& entry) noexcept {
  static_assert(std::atomic_ref<PackedData>::is_always_lock_free);
  return std::atomic_ref<PackedData>{entry.data}.load(std::memory_order_acquire);
}

TranspositionTable::PackedEntry TranspositionTable::load_shared(PackedEntry& entry) noexcept {
  return PackedEntry{
      .key =
          PositionKey{
              .low = std::atomic_ref<Bitboard>{entry.key.low}.load(std::memory_order_acquire),
              .high = std::atomic_ref<Bitboard>{entry.key.high}.load(std::memory_order_acquire),
          },
      .data = load_data_shared(entry),
  };
}

void TranspositionTable::write_shared(PackedEntry& entry,
                                      const PackedEntry& packed_entry) noexcept {
  store_shared_word(entry.key.low, packed_entry.key.low);
  store_shared_word(entry.key.high, packed_entry.key.high);
  store_shared_word(entry.data, packed_entry.data);
}

TranspositionTable::Bucket& TranspositionTable::shared_bucket(PositionHash hash) const noexcept {
  // std::atomic_ref takes no const object before C++26. The buckets are never const objects, so
  // dropping the const is defined.
  return const_cast<Bucket&>(buckets_[bucket_index(hash, buckets_.size())]);
}

std::size_t TranspositionTable::active_ways() const noexcept { return capacity_ == 1 ? 1 : kWays; }

}  // namespace poe2
