#include "poe2/transposition_table.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <thread>
#include <vector>

namespace {

[[nodiscard]] poe2::PositionKey key_for(int first_index, int second_index,
                                        poe2::Player side_to_move = poe2::Player::kOne) {
  return poe2::make_position_key(poe2::square_bit(poe2::square_from_index(first_index)),
                                 poe2::square_bit(poe2::square_from_index(second_index)),
                                 side_to_move);
}

[[nodiscard]] poe2::TranspositionEntry require_entry(const poe2::TranspositionTable& table,
                                                     poe2::PositionKey key) {
  const std::optional<poe2::TranspositionEntry> entry = table.probe(key);
  if (!entry.has_value()) {
    FAIL("expected transposition-table entry");
    return {};
  }
  return *entry;
}

}  // namespace

TEST_CASE("transposition-table byte budgets choose the largest fitting power of two", "[tt]") {
  poe2::TranspositionTable table;
  const std::size_t budgets[] = {
      0, 31, 63, 64, 65, 127, 128, 191, 255, 256,
  };
  for (const std::size_t budget : budgets) {
    table.resize_bytes(budget);
    const std::size_t fitting_buckets = budget / 64;
    const std::size_t expected_buckets = fitting_buckets == 0 ? 0 : std::bit_floor(fitting_buckets);
    const std::size_t expected_capacity = expected_buckets * 2;

    REQUIRE(table.capacity() == expected_capacity);
    REQUIRE(table.storage_bytes() == expected_buckets * 64);
    REQUIRE(table.storage_bytes() <= budget);
    REQUIRE(poe2::TranspositionTable::storage_bytes_for(budget) == table.storage_bytes());
    REQUIRE(table.empty());
  }
}

TEST_CASE("transposition-table capacity counts packed entry slots", "[tt][storage]") {
  poe2::TranspositionTable one_slot(1);
  REQUIRE(one_slot.capacity() == 1);
  REQUIRE(one_slot.storage_bytes() == 64);

  poe2::TranspositionTable rounded_slots(3);
  REQUIRE(rounded_slots.capacity() == 4);
  REQUIRE(rounded_slots.storage_bytes() == 128);
  REQUIRE(rounded_slots.storage_bytes() / rounded_slots.capacity() == 32);

  rounded_slots.resize_bytes(4096);
  REQUIRE(rounded_slots.capacity() == 128);
  REQUIRE(rounded_slots.storage_bytes() == 4096);
}

TEST_CASE("transposition-table entry-count resize remains compatible", "[tt][storage]") {
  poe2::TranspositionTable empty;
  REQUIRE(empty.capacity() == 0);
  REQUIRE(empty.empty());

  poe2::TranspositionTable table(3);
  REQUIRE(table.capacity() == 4);

  const poe2::PositionKey key = key_for(0, poe2::kCellCount - 1);
  REQUIRE(table.store(key, {.score = 10, .depth = 4}));
  REQUIRE(table.size() == 1);
  REQUIRE(table.probe(key).has_value());

  table.resize(17);
  REQUIRE(table.capacity() == 32);
  REQUIRE(table.empty());
  REQUIRE_FALSE(table.probe(key).has_value());

  table.resize(1);
  REQUIRE(table.capacity() == 1);
}

TEST_CASE("position overloads use exact bitboards side and incremental hash", "[tt][position]") {
  poe2::Position position;
  REQUIRE(position.play({0, 0}));
  REQUIRE(position.play({6, 6}));
  REQUIRE(position.play({0, 1}));

  poe2::TranspositionTable table(16);
  const poe2::TranspositionValue value{
      .score = 42,
      .depth = 6,
      .bound = poe2::TranspositionBound::kExact,
      .best_move = poe2::Square{4, 4},
  };
  REQUIRE(table.store(position, value));

  const std::optional<poe2::TranspositionEntry> hit = table.probe(position);
  if (!hit.has_value() || !hit->value.best_move.has_value()) {
    FAIL("stored position entry and best move should be available");
    return;
  }

  REQUIRE(hit->key == position.key());
  REQUIRE(hit->hash == position.hash());
  REQUIRE(hit->hash == poe2::position_key_hash(position.key()));
  REQUIRE(hit->value.score == value.score);
  REQUIRE(hit->value.depth == value.depth);
  REQUIRE(hit->value.bound == value.bound);
  REQUIRE(hit->value.best_move == value.best_move);

  const poe2::PositionKey key = position.key();
  const poe2::PositionKey other_side = poe2::make_position_key(
      poe2::position_key_bits(key, poe2::Player::kOne),
      poe2::position_key_bits(key, poe2::Player::kTwo), poe2::opponent(position.side_to_move()));
  const poe2::PositionKey swapped_players = poe2::make_position_key(
      poe2::position_key_bits(key, poe2::Player::kTwo),
      poe2::position_key_bits(key, poe2::Player::kOne), position.side_to_move());
  REQUIRE_FALSE(table.probe(other_side).has_value());
  REQUIRE_FALSE(table.probe(swapped_players).has_value());
}

TEST_CASE("a zero-sized transposition table rejects stores", "[tt]") {
  poe2::TranspositionTable table;
  const poe2::PositionKey key = key_for(0, poe2::kCellCount - 1);

  REQUIRE_FALSE(table.store(key, {.score = 10, .depth = 2}));
  REQUIRE_FALSE(table.probe(key).has_value());
  REQUIRE(table.capacity() == 0);
  REQUIRE(table.storage_bytes() == 0);
}

TEST_CASE("transposition-table stores report acceptance and protect same-key depth", "[tt]") {
  poe2::TranspositionTable table(1);
  const poe2::PositionKey key = key_for(0, poe2::kCellCount - 1);

  REQUIRE(table.store(key, {.score = 50, .depth = 5}));
  REQUIRE_FALSE(table.store(key, {.score = 40, .depth = 4}));
  REQUIRE(require_entry(table, key).value.score == 50);
  REQUIRE(require_entry(table, key).value.depth == 5);

  REQUIRE(table.store(key, {.score = 51, .depth = 5}));
  REQUIRE(require_entry(table, key).value.score == 51);
  REQUIRE(table.size() == 1);
}

TEST_CASE("transposition-table bucket collisions retain deeper entries", "[tt]") {
  poe2::TranspositionTable table(1);
  const poe2::PositionKey deeper = key_for(0, poe2::kCellCount - 1);
  const poe2::PositionKey shallower = key_for(1, poe2::kCellCount - 2, poe2::Player::kTwo);

  REQUIRE(table.store(deeper, {.score = 20, .depth = 4}));
  REQUIRE_FALSE(table.store(shallower, {.score = 10, .depth = 3}));
  REQUIRE(table.probe(deeper).has_value());
  REQUIRE_FALSE(table.probe(shallower).has_value());

  REQUIRE(table.store(shallower, {.score = 30, .depth = 5}));
  REQUIRE_FALSE(table.probe(deeper).has_value());
  REQUIRE(require_entry(table, shallower).value.score == 30);
}

TEST_CASE("transposition-table equal-depth replacement prefers exact entries", "[tt]") {
  poe2::TranspositionTable table(1);
  const poe2::PositionKey first = key_for(0, poe2::kCellCount - 1);
  const poe2::PositionKey second = key_for(2, poe2::kCellCount - 3, poe2::Player::kTwo);

  REQUIRE(table.store(first, {.score = 10, .depth = 4, .bound = poe2::TranspositionBound::kLower}));
  REQUIRE(
      table.store(second, {.score = 20, .depth = 4, .bound = poe2::TranspositionBound::kExact}));
  REQUIRE_FALSE(
      table.store(first, {.score = 30, .depth = 4, .bound = poe2::TranspositionBound::kUpper}));
  REQUIRE(require_entry(table, second).value.score == 20);

  REQUIRE(table.store(first, {.score = 40, .depth = 4, .bound = poe2::TranspositionBound::kExact}));
  REQUIRE(require_entry(table, first).value.score == 40);
}

TEST_CASE("a full-search score outranks a reduced one of the same depth", "[tt]") {
  poe2::TranspositionTable table(1);
  const poe2::PositionKey key = key_for(0, poe2::kCellCount - 1);

  REQUIRE(table.store(key, {.score = 10, .depth = 4, .reduced = true}));
  REQUIRE(require_entry(table, key).value.reduced);

  REQUIRE(table.store(key, {.score = 20, .depth = 4, .bound = poe2::TranspositionBound::kLower}));
  REQUIRE(require_entry(table, key).value.score == 20);
  REQUIRE_FALSE(require_entry(table, key).value.reduced);

  REQUIRE_FALSE(table.store(key, {.score = 30, .depth = 4, .reduced = true}));
  REQUIRE(require_entry(table, key).value.score == 20);

  REQUIRE(table.store(key, {.score = 40, .depth = 5, .reduced = true}));
  REQUIRE(require_entry(table, key).value.score == 40);
  REQUIRE(require_entry(table, key).value.reduced);
}

TEST_CASE("transposition-table probes verify the full key and clear removes entries", "[tt]") {
  poe2::TranspositionTable table(1);
  const poe2::PositionKey stored = key_for(0, poe2::kCellCount - 1);
  const poe2::PositionKey collision = key_for(1, poe2::kCellCount - 2, poe2::Player::kTwo);

  REQUIRE(table.store(stored, {.score = 7, .depth = 1}));
  REQUIRE(table.probe(stored).has_value());
  REQUIRE_FALSE(table.probe(collision).has_value());

  table.clear();
  REQUIRE(table.empty());
  REQUIRE(table.capacity() == 1);
  REQUIRE_FALSE(table.probe(stored).has_value());
}

TEST_CASE("two-way buckets retain two exact keys selected by a supplied hash", "[tt][collision]") {
  poe2::TranspositionTable table(2);
  const poe2::PositionHash forced_hash = 0x1234;
  const poe2::PositionKey first = key_for(0, poe2::kCellCount - 1);
  const poe2::PositionKey second = key_for(1, poe2::kCellCount - 2, poe2::Player::kTwo);
  const poe2::PositionKey missing = key_for(2, poe2::kCellCount - 3);

  REQUIRE(table.store(first, forced_hash, {.score = 10, .depth = 2}));
  REQUIRE(table.store(second, forced_hash, {.score = 20, .depth = 3}));
  REQUIRE(table.size() == 2);

  const std::optional<poe2::TranspositionEntry> first_entry = table.probe(first, forced_hash);
  const std::optional<poe2::TranspositionEntry> second_entry = table.probe(second, forced_hash);
  if (!first_entry.has_value() || !second_entry.has_value()) {
    FAIL("both two-way entries should remain available");
    return;
  }
  REQUIRE(first_entry->hash == forced_hash);
  REQUIRE(second_entry->hash == forced_hash);
  REQUIRE_FALSE(table.probe(missing, forced_hash).has_value());
}

TEST_CASE("two-way replacement chooses the shallowest eligible entry", "[tt][replacement]") {
  poe2::TranspositionTable table(2);
  const poe2::PositionHash forced_hash = 7;
  const poe2::PositionKey deep = key_for(0, 48);
  const poe2::PositionKey shallow = key_for(1, 47);
  const poe2::PositionKey middle = key_for(2, 46);
  const poe2::PositionKey too_shallow = key_for(3, 45);

  REQUIRE(table.store(deep, forced_hash, {.score = 50, .depth = 5}));
  REQUIRE(table.store(shallow, forced_hash, {.score = 20, .depth = 2}));
  REQUIRE(table.store(middle, forced_hash, {.score = 30, .depth = 3}));
  REQUIRE(table.probe(deep, forced_hash).has_value());
  REQUIRE_FALSE(table.probe(shallow, forced_hash).has_value());
  REQUIRE(table.probe(middle, forced_hash).has_value());

  REQUIRE_FALSE(table.store(too_shallow, forced_hash, {.score = 10, .depth = 1}));
  REQUIRE_FALSE(table.probe(too_shallow, forced_hash).has_value());
  REQUIRE(table.size() == 2);
}

TEST_CASE("two-way replacement preserves exact ties and alternates equivalent victims",
          "[tt][replacement]") {
  const poe2::PositionHash forced_hash = 11;
  const poe2::PositionKey exact = key_for(0, 48);
  const poe2::PositionKey lower = key_for(1, 47);
  const poe2::PositionKey incoming_exact = key_for(2, 46);
  const poe2::PositionKey incoming_upper = key_for(3, 45);

  poe2::TranspositionTable exact_table(2);
  REQUIRE(exact_table.store(exact, forced_hash,
                            {.score = 1, .depth = 4, .bound = poe2::TranspositionBound::kExact}));
  REQUIRE(exact_table.store(lower, forced_hash,
                            {.score = 2, .depth = 4, .bound = poe2::TranspositionBound::kLower}));
  REQUIRE(exact_table.store(incoming_exact, forced_hash,
                            {.score = 3, .depth = 4, .bound = poe2::TranspositionBound::kExact}));
  REQUIRE(exact_table.probe(exact, forced_hash).has_value());
  REQUIRE_FALSE(exact_table.probe(lower, forced_hash).has_value());
  REQUIRE(exact_table.probe(incoming_exact, forced_hash).has_value());
  REQUIRE_FALSE(
      exact_table.store(incoming_upper, forced_hash,
                        {.score = 4, .depth = 4, .bound = poe2::TranspositionBound::kUpper}));

  const poe2::PositionKey first = key_for(4, 44);
  const poe2::PositionKey second = key_for(5, 43);
  const poe2::PositionKey third = key_for(6, 42);
  const poe2::PositionKey fourth = key_for(7, 41);
  poe2::TranspositionTable alternating_table(2);
  REQUIRE(alternating_table.store(
      first, forced_hash, {.score = 1, .depth = 3, .bound = poe2::TranspositionBound::kLower}));
  REQUIRE(alternating_table.store(
      second, forced_hash, {.score = 2, .depth = 3, .bound = poe2::TranspositionBound::kUpper}));
  REQUIRE(alternating_table.store(
      third, forced_hash, {.score = 3, .depth = 3, .bound = poe2::TranspositionBound::kLower}));
  REQUIRE_FALSE(alternating_table.probe(first, forced_hash).has_value());
  REQUIRE(alternating_table.probe(second, forced_hash).has_value());
  REQUIRE(alternating_table.probe(third, forced_hash).has_value());

  REQUIRE(alternating_table.store(
      fourth, forced_hash, {.score = 4, .depth = 3, .bound = poe2::TranspositionBound::kUpper}));
  REQUIRE_FALSE(alternating_table.probe(second, forced_hash).has_value());
  REQUIRE(alternating_table.probe(third, forced_hash).has_value());
  REQUIRE(alternating_table.probe(fourth, forced_hash).has_value());
}

TEST_CASE("prehashed probes use the supplied hash only for bucket selection", "[tt][hash]") {
  poe2::TranspositionTable table(4);
  const poe2::PositionKey key = key_for(0, 48);
  const poe2::PositionHash stored_hash = 0;

  REQUIRE(table.store(key, stored_hash, {.score = 12, .depth = 2}));
  REQUIRE(table.probe(key, stored_hash).has_value());
  REQUIRE_FALSE(table.probe(key, 1).has_value());
  REQUIRE_FALSE(table.probe(key_for(1, 47), stored_hash).has_value());

  table.clear();
  REQUIRE(table.empty());
  REQUIRE(table.capacity() == 4);
  REQUIRE_FALSE(table.probe(key, stored_hash).has_value());
}

namespace {

[[nodiscard]] poe2::TranspositionValue random_value(std::mt19937_64& random) {
  const int move_index = static_cast<int>(random() % (poe2::kCellCount + 1));
  return poe2::TranspositionValue{
      .score = static_cast<poe2::Score>(random() % 2001) - 1000,
      .depth = static_cast<int>(random() % 6),
      .bound = static_cast<poe2::TranspositionBound>(random() % 3),
      .best_move = move_index < poe2::kCellCount
                       ? std::optional<poe2::Square>{poe2::square_from_index(move_index)}
                       : std::nullopt,
      .reduced = random() % 2 == 0,
  };
}

void require_same_entry(const std::optional<poe2::TranspositionEntry>& shared,
                        const std::optional<poe2::TranspositionEntry>& plain) {
  REQUIRE(shared.has_value() == plain.has_value());
  if (shared.has_value() && plain.has_value()) {
    REQUIRE(shared->key == plain->key);
    REQUIRE(shared->hash == plain->hash);
    REQUIRE(shared->value.score == plain->value.score);
    REQUIRE(shared->value.depth == plain->value.depth);
    REQUIRE(shared->value.bound == plain->value.bound);
    REQUIRE(shared->value.best_move == plain->value.best_move);
    REQUIRE(shared->value.reduced == plain->value.reduced);
  }
}

// Each key of the torture test always stores the same value, so a hit that does not carry its
// key's value mixes two writes.
struct TortureKey {
  poe2::PositionKey key;
  poe2::TranspositionValue value;
};

[[nodiscard]] std::array<TortureKey, 3> torture_keys() {
  std::array<TortureKey, 3> keys{};
  for (std::size_t index = 0; index < keys.size(); ++index) {
    const int number = static_cast<int>(index) + 1;
    keys[index] = TortureKey{
        .key = key_for(number, poe2::kCellCount - number),
        .value =
            poe2::TranspositionValue{
                .score = number % 2 == 0 ? -1000 * number : 1000 * number,
                .depth = 9,
                .bound = poe2::TranspositionBound::kExact,
                .best_move = poe2::square_from_index(7 * number + 3),
                .reduced = number == 2,
            },
    };
  }
  return keys;
}

}  // namespace

TEST_CASE("shared stores and probes keep and replace entries as plain ones do", "[tt][shared]") {
  for (const std::size_t capacity : {std::size_t{1}, std::size_t{8}}) {
    INFO("capacity " << capacity);
    poe2::TranspositionTable plain(capacity);
    poe2::TranspositionTable shared(capacity);
    std::mt19937_64 random{20261205};  // NOLINT(bugprone-random-generator-seed)
    std::vector<poe2::PositionKey> keys;
    keys.reserve(12);
    for (int index = 0; index < 12; ++index) {
      keys.push_back(key_for(index, poe2::kCellCount - 1 - index));
    }

    std::size_t insertions = 0;
    for (int step = 0; step < 4000; ++step) {
      const poe2::PositionKey key = keys[random() % keys.size()];
      const poe2::PositionHash hash = random() % 8;
      const poe2::TranspositionValue value = random_value(random);
      const std::size_t plain_size = plain.size();
      const bool stored = plain.store(key, hash, value);
      const poe2::SharedStore outcome = shared.store_shared(key, hash, value);

      REQUIRE(outcome != poe2::SharedStore::kBusy);
      REQUIRE((outcome != poe2::SharedStore::kRejected) == stored);
      REQUIRE((outcome == poe2::SharedStore::kInserted) == (plain.size() > plain_size));
      if (outcome == poe2::SharedStore::kInserted) {
        ++insertions;
      }
      for (const poe2::PositionKey probed : keys) {
        require_same_entry(shared.probe_shared(probed, hash), plain.probe(probed, hash));
        require_same_entry(shared.probe(probed, hash), plain.probe(probed, hash));
      }
    }

    REQUIRE(shared.empty());
    shared.add_shared_insertions(insertions);
    REQUIRE(shared.size() == plain.size());
  }
}

TEST_CASE("a table with no buckets rejects shared stores", "[tt][shared]") {
  poe2::TranspositionTable table;
  const poe2::PositionKey key = key_for(0, poe2::kCellCount - 1);

  REQUIRE(table.store_shared(key, 0, {.score = 10, .depth = 2}) == poe2::SharedStore::kRejected);
  REQUIRE_FALSE(table.probe_shared(key, 0).has_value());
}

TEST_CASE("threads sharing one bucket never read a mix of two entries", "[tt][shared][threads]") {
  constexpr int kThreads = 4;
  constexpr int kStepsPerThread = 100'000;
  // One bucket of two slots, which three keys fight over.
  poe2::TranspositionTable table;
  table.resize_bytes(64);
  REQUIRE(table.capacity() == 2);
  const std::array<TortureKey, 3> keys = torture_keys();

  std::atomic<std::uint64_t> hits{0};
  std::atomic<std::uint64_t> mixed_reads{0};
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int thread = 0; thread < kThreads; ++thread) {
    threads.emplace_back([&table, &keys, &hits, &mixed_reads, thread] {
      std::uint64_t thread_hits = 0;
      std::uint64_t thread_mixed_reads = 0;
      std::minstd_rand random{static_cast<std::minstd_rand::result_type>(thread + 1)};
      for (int step = 0; step < kStepsPerThread; ++step) {
        const TortureKey& stored = keys[random() % keys.size()];
        static_cast<void>(table.store_shared(stored.key, 0, stored.value));

        const TortureKey& probed = keys[random() % keys.size()];
        const std::optional<poe2::TranspositionEntry> entry = table.probe_shared(probed.key, 0);
        if (!entry.has_value()) {
          continue;
        }
        ++thread_hits;
        const poe2::TranspositionValue& value = entry->value;
        if (entry->key != probed.key || value.score != probed.value.score ||
            value.depth != probed.value.depth || value.bound != probed.value.bound ||
            value.best_move != probed.value.best_move || value.reduced != probed.value.reduced) {
          ++thread_mixed_reads;
        }
      }
      hits += thread_hits;
      mixed_reads += thread_mixed_reads;
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }

  REQUIRE(hits.load() > 0);
  REQUIRE(mixed_reads.load() == 0);
}

namespace {

// d4, which every symmetry keeps in place.
constexpr int kCentre = 24;

// A key whose position has `owner`'s stone in the centre and random stones elsewhere. A root with
// only one player's stone in the centre reaches the keys of that player and none of the other's.
[[nodiscard]] poe2::PositionKey key_with_centre(poe2::Player owner, std::mt19937_64& random) {
  poe2::Bitboard player_one = 0;
  poe2::Bitboard player_two = 0;
  for (int index = 0; index < poe2::kCellCount; ++index) {
    const poe2::Bitboard bit = poe2::Bitboard{1} << index;
    const std::uint64_t colour = random() % 3;
    if (index == kCentre) {
      (owner == poe2::Player::kOne ? player_one : player_two) |= bit;
    } else if (colour == 1) {
      player_one |= bit;
    } else if (colour == 2) {
      player_two |= bit;
    }
  }
  return poe2::make_position_key(player_one, player_two, poe2::Player::kOne);
}

[[nodiscard]] poe2::RootReach centre_root(poe2::Player owner) {
  const poe2::Bitboard centre = poe2::Bitboard{1} << kCentre;
  return poe2::RootReach{owner == poe2::Player::kOne
                             ? poe2::make_position_key(centre, 0, poe2::Player::kTwo)
                             : poe2::make_position_key(0, centre, poe2::Player::kOne),
                         true};
}

[[nodiscard]] bool store_to(poe2::TranspositionTable& table, bool shared, poe2::PositionKey key,
                            poe2::PositionHash hash, poe2::TranspositionValue value) {
  if (shared) {
    return table.store_shared(key, hash, value) != poe2::SharedStore::kRejected;
  }
  return table.store(key, hash, value);
}

// What a run of searches stored and what the table then held, step by step.
[[nodiscard]] std::vector<std::int64_t> trace_searches(poe2::TranspositionTable& table,
                                                       std::uint64_t seed, int searches) {
  std::mt19937_64 random{seed};
  std::vector<poe2::PositionKey> keys;
  keys.reserve(10);
  for (int index = 0; index < 10; ++index) {
    keys.push_back(key_with_centre(poe2::Player::kOne, random));
  }
  std::vector<std::int64_t> trace;
  for (int search = 0; search < searches; ++search) {
    table.begin_search(random() % 2 == 0 ? poe2::RootReach{} : centre_root(poe2::Player::kOne),
                       random() % 2 == 0);
    for (int step = 0; step < 6; ++step) {
      const poe2::PositionHash hash = random() % 8;
      trace.push_back(table.store(keys[random() % keys.size()], hash, random_value(random)));
      for (const poe2::PositionKey key : keys) {
        const std::optional<poe2::TranspositionEntry> entry = table.probe(key, hash);
        if (!entry.has_value()) {
          trace.push_back(-1);
          continue;
        }
        const poe2::TranspositionValue& value = entry->value;
        trace.push_back((((static_cast<std::int64_t>(value.score) * 256) + value.depth) * 8) +
                        (static_cast<std::int64_t>(value.bound) * 2) + (value.reduced ? 1 : 0));
      }
    }
  }
  return trace;
}

}  // namespace

TEST_CASE("a search whose root reaches nothing in the table fills it as it would an empty one",
          "[tt][searches]") {
  for (const bool shared : {false, true}) {
    INFO("shared " << shared);
    std::mt19937_64 random{20261207};  // NOLINT(bugprone-random-generator-seed)
    poe2::TranspositionTable reused(16);
    // More searches than there are search numbers.
    for (int search = 0; search < 300; ++search) {
      reused.begin_search(centre_root(poe2::Player::kTwo), search % 2 == 0);
      for (int store = 0; store < 8; ++store) {
        static_cast<void>(reused.store(key_with_centre(poe2::Player::kTwo, random), random() % 8,
                                       random_value(random)));
      }
    }
    REQUIRE(reused.size() == reused.capacity());

    poe2::TranspositionTable fresh(16);
    std::vector<poe2::PositionKey> keys;
    keys.reserve(12);
    for (int index = 0; index < 12; ++index) {
      keys.push_back(key_with_centre(poe2::Player::kOne, random));
    }
    // Every later root holds Player One's stone in the centre, so none reaches the earlier
    // entries, and the two tables keep agreeing through another round of search numbers.
    for (int search = 0; search < 300; ++search) {
      const bool replace_earlier_first = random() % 2 == 0;
      reused.begin_search(centre_root(poe2::Player::kOne), replace_earlier_first);
      fresh.begin_search(centre_root(poe2::Player::kOne), replace_earlier_first);
      for (int step = 0; step < 10; ++step) {
        const poe2::PositionKey key = keys[random() % keys.size()];
        const poe2::PositionHash hash = random() % 8;
        const poe2::TranspositionValue value = random_value(random);
        REQUIRE(store_to(reused, shared, key, hash, value) ==
                store_to(fresh, shared, key, hash, value));
        for (const poe2::PositionKey probed : keys) {
          for (poe2::PositionHash probed_hash = 0; probed_hash < 8; ++probed_hash) {
            require_same_entry(reused.probe(probed, probed_hash), fresh.probe(probed, probed_hash));
          }
        }
      }
    }
  }
}

TEST_CASE("a full score replaces a reduced one whatever their depths", "[tt][reductions]") {
  for (const bool shared : {false, true}) {
    INFO("shared " << shared);
    poe2::TranspositionTable table(1);
    const poe2::PositionKey key = key_for(0, poe2::kCellCount - 1);
    const poe2::PositionHash hash = 3;

    REQUIRE(store_to(table, shared, key, hash, {.score = 10, .depth = 9, .reduced = true}));
    REQUIRE(store_to(table, shared, key, hash,
                     {.score = 20, .depth = 3, .bound = poe2::TranspositionBound::kLower}));
    REQUIRE(require_entry(table, key).value.score == 20);
    REQUIRE_FALSE(require_entry(table, key).value.reduced);

    REQUIRE_FALSE(store_to(table, shared, key, hash, {.score = 30, .depth = 3, .reduced = true}));
    REQUIRE_FALSE(store_to(table, shared, key, hash, {.score = 30, .depth = 2, .reduced = true}));
    REQUIRE(require_entry(table, key).value.score == 20);
    REQUIRE(store_to(table, shared, key, hash, {.score = 40, .depth = 4, .reduced = true}));
    REQUIRE(require_entry(table, key).value.score == 40);

    table.begin_search(poe2::RootReach{}, false);
    REQUIRE(store_to(table, shared, key, hash, {.score = 50, .depth = 1}));
    REQUIRE(require_entry(table, key).value.score == 50);
    REQUIRE(require_entry(table, key).value.depth == 1);
  }
}

TEST_CASE("a search that does not continue the last root replaces earlier entries first",
          "[tt][searches]") {
  const poe2::PositionHash hash = 5;
  const poe2::PositionKey first = key_for(0, 48);
  const poe2::PositionKey second = key_for(1, 47);
  const poe2::PositionKey third = key_for(2, 46);
  const poe2::PositionKey fourth = key_for(3, 45);
  const poe2::PositionKey fifth = key_for(4, 44);
  const poe2::TranspositionValue shallow{
      .score = 1, .depth = 1, .bound = poe2::TranspositionBound::kLower};

  for (const bool shared : {false, true}) {
    INFO("shared " << shared);
    poe2::TranspositionTable table(2);
    table.begin_search(poe2::RootReach{}, false);
    REQUIRE(store_to(table, shared, first, hash, {.score = 9, .depth = 9}));
    REQUIRE(store_to(table, shared, second, hash, {.score = 8, .depth = 8}));

    table.begin_search(poe2::RootReach{}, false);
    REQUIRE_FALSE(store_to(table, shared, third, hash, shallow));

    table.begin_search(poe2::RootReach{}, true);
    REQUIRE(store_to(table, shared, third, hash, shallow));
    REQUIRE(table.probe(first, hash).has_value());
    REQUIRE_FALSE(table.probe(second, hash).has_value());
    REQUIRE(store_to(table, shared, fourth, hash, shallow));
    REQUIRE_FALSE(table.probe(first, hash).has_value());
    // Now both entries are this search's, and the depth rule picks the first slot.
    REQUIRE(store_to(table, shared, fifth, hash, shallow));
    REQUIRE_FALSE(table.probe(fourth, hash).has_value());
    REQUIRE(table.probe(third, hash).has_value());
  }
}

TEST_CASE("a bucket chooses its victims afresh in each search", "[tt][searches]") {
  const poe2::PositionHash hash = 6;
  const poe2::TranspositionValue value{
      .score = 3, .depth = 3, .bound = poe2::TranspositionBound::kLower};
  for (const bool shared : {false, true}) {
    INFO("shared " << shared);
    poe2::TranspositionTable table(2);
    table.begin_search(poe2::RootReach{}, false);
    REQUIRE(store_to(table, shared, key_for(0, 48), hash, value));
    REQUIRE(store_to(table, shared, key_for(1, 47), hash, value));
    REQUIRE(store_to(table, shared, key_for(2, 46), hash, value));
    REQUIRE_FALSE(table.probe(key_for(0, 48), hash).has_value());

    // The bucket's next tie would replace the second slot, but a new search starts from the first.
    table.begin_search(poe2::RootReach{}, false);
    REQUIRE(store_to(table, shared, key_for(3, 45), hash, value));
    REQUIRE_FALSE(table.probe(key_for(2, 46), hash).has_value());
    REQUIRE(table.probe(key_for(1, 47), hash).has_value());
  }
}

TEST_CASE("entries stay earlier when search numbers come round again", "[tt][searches]") {
  const poe2::PositionHash hash = 2;
  std::mt19937_64 random{7};  // NOLINT(bugprone-random-generator-seed)
  const poe2::PositionKey unreachable_first = key_with_centre(poe2::Player::kTwo, random);
  const poe2::PositionKey unreachable_second = key_with_centre(poe2::Player::kTwo, random);
  const poe2::PositionKey later = key_with_centre(poe2::Player::kOne, random);
  for (const int searches : {2, 255, 256, 257, 300, 510, 511, 512, 513}) {
    INFO("searches " << searches);
    for (const bool reachable : {false, true}) {
      INFO("reachable " << reachable);
      poe2::TranspositionTable table(2);
      table.begin_search(centre_root(poe2::Player::kTwo), false);
      REQUIRE(table.store(unreachable_first, hash, {.score = 9, .depth = 9}));
      REQUIRE(table.store(unreachable_second, hash, {.score = 9, .depth = 9}));
      for (int search = 1; search < searches; ++search) {
        table.begin_search(reachable ? poe2::RootReach{} : centre_root(poe2::Player::kOne), true);
      }
      REQUIRE(table.store(later, hash, {.score = 1, .depth = 1}));
      REQUIRE(table.probe(later, hash).has_value());
    }
  }
}

TEST_CASE("clear and resizing return a table to the state of a new one", "[tt][searches]") {
  constexpr std::uint64_t kSeed = 99;
  poe2::TranspositionTable fresh(16);
  const std::vector<std::int64_t> expected = trace_searches(fresh, kSeed, 300);

  poe2::TranspositionTable cleared(16);
  static_cast<void>(trace_searches(cleared, 5, 400));
  cleared.clear();
  REQUIRE(trace_searches(cleared, kSeed, 300) == expected);

  poe2::TranspositionTable resized(16);
  static_cast<void>(trace_searches(resized, 5, 400));
  resized.resize(16);
  REQUIRE(trace_searches(resized, kSeed, 300) == expected);

  constexpr std::size_t kEightBuckets = std::size_t{8} * 64;
  poe2::TranspositionTable byte_resized;
  byte_resized.resize_bytes(kEightBuckets);
  static_cast<void>(trace_searches(byte_resized, 5, 400));
  byte_resized.resize_bytes(kEightBuckets);
  REQUIRE(byte_resized.capacity() == 16);
  REQUIRE(trace_searches(byte_resized, kSeed, 300) == expected);
}
