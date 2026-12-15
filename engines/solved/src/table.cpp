#include "poe2/solved/table.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <string_view>
#include <utility>

#include "poe2/solved/bits.hpp"

namespace poe2::solved {

namespace {

constexpr std::string_view kMagic = "POE2TBL1";
constexpr std::size_t kHeaderBytes = 32;
constexpr std::size_t kBoardSizeOffset = 8;
constexpr std::size_t kLastPlyOffset = 9;
constexpr std::size_t kEmptyBoardValueOffset = 10;
constexpr std::size_t kEntryCountOffset = 16;
constexpr std::size_t kChecksumOffset = 24;

constexpr int kLargestValue = 127;

// A value is coded as its distance above the bound its parents give, one yes-or-no question per
// step ("is it further?"), each asked under a context of things the reader already knows.
constexpr std::size_t kSteps = 12;
constexpr int kBoundOffset = 24;
constexpr int kBoundContexts = 64;
constexpr int kPreviousContexts = 8;
constexpr int kGapContexts = 8;
constexpr int kTightContexts = 4;
constexpr int kSeenContexts = 6;
constexpr int kSeenPerContext = 3;
constexpr std::size_t kContexts =
    std::size_t{kBoundContexts} * kPreviousContexts * kGapContexts * kTightContexts * kSeenContexts;
constexpr int kNoBound = -100;
constexpr std::uint8_t kCountLimit = 255;

constexpr std::uint32_t kProbabilityBits = 12;
constexpr std::uint32_t kProbabilityOne = 1U << kProbabilityBits;
constexpr std::uint32_t kSmallestRange = 1U << 24;

// How likely the next answer is "no", out of 4096, as the average of a fast and a slow
// estimate: the fast one follows local changes and the slow one settles.
struct Estimate {
  std::uint16_t fast = kProbabilityOne / 2;
  std::uint16_t slow = kProbabilityOne / 2;

  [[nodiscard]] std::uint32_t no() const noexcept {
    return (std::uint32_t{fast} + std::uint32_t{slow}) >> 1;
  }

  void learn(bool yes) noexcept {
    constexpr int kFastShift = 4;
    constexpr int kSlowShift = 7;
    if (yes) {
      fast = static_cast<std::uint16_t>(fast - (fast >> kFastShift));
      slow = static_cast<std::uint16_t>(slow - (slow >> kSlowShift));
    } else {
      fast = static_cast<std::uint16_t>(fast + ((kProbabilityOne - fast) >> kFastShift));
      slow = static_cast<std::uint16_t>(slow + ((kProbabilityOne - slow) >> kSlowShift));
    }
  }
};

// The binary range coder of LZMA: 32-bit range, carries passed back through pending bytes.
class RangeEncoder final {
 public:
  void put(Estimate& estimate, bool yes) {
    const std::uint32_t split = (range_ >> kProbabilityBits) * estimate.no();
    if (yes) {
      low_ += split;
      range_ -= split;
    } else {
      range_ = split;
    }
    estimate.learn(yes);
    while (range_ < kSmallestRange) {
      range_ <<= 8;
      shift();
    }
  }

  [[nodiscard]] std::vector<std::uint8_t> finish() {
    for (int byte = 0; byte < 5; ++byte) {
      shift();
    }
    return std::move(bytes_);
  }

 private:
  void shift() {
    if (static_cast<std::uint32_t>(low_) < 0xff000000U || (low_ >> 32) != 0) {
      const auto carry = static_cast<std::uint8_t>(low_ >> 32);
      std::uint8_t byte = cache_;
      do {
        bytes_.push_back(static_cast<std::uint8_t>(byte + carry));
        byte = 0xff;
      } while (--pending_ != 0);
      cache_ = static_cast<std::uint8_t>(low_ >> 24);
    }
    ++pending_;
    low_ = (low_ & 0x00ffffffU) << 8;
  }

  std::uint64_t low_ = 0;
  std::uint32_t range_ = 0xffffffffU;
  std::uint8_t cache_ = 0;
  std::uint64_t pending_ = 1;
  std::vector<std::uint8_t> bytes_;
};

class RangeDecoder final {
 public:
  // The encoder's first byte is always zero.
  explicit RangeDecoder(std::span<const std::uint8_t> bytes) : bytes_(bytes), next_(1) {
    for (int byte = 0; byte < 4; ++byte) {
      code_ = (code_ << 8) | next_byte();
    }
  }

  [[nodiscard]] bool get(Estimate& estimate) noexcept {
    const std::uint32_t split = (range_ >> kProbabilityBits) * estimate.no();
    const bool yes = code_ >= split;
    if (yes) {
      code_ -= split;
      range_ -= split;
    } else {
      range_ = split;
    }
    estimate.learn(yes);
    while (range_ < kSmallestRange) {
      code_ = (code_ << 8) | next_byte();
      range_ <<= 8;
    }
    return yes;
  }

  // Whether the decoder has read exactly the bytes it was given.
  [[nodiscard]] bool used_all_bytes() const noexcept { return next_ == bytes_.size(); }

 private:
  [[nodiscard]] std::uint32_t next_byte() noexcept {
    const std::uint32_t byte = next_ < bytes_.size() ? bytes_[next_] : 0U;
    ++next_;
    return byte;
  }

  std::span<const std::uint8_t> bytes_;
  std::size_t next_;
  std::uint32_t range_ = 0xffffffffU;
  std::uint32_t code_ = 0;
};

// Where the position reached by taking one stone off an occupied set is kept in the ply below.
struct ParentBlock {
  std::uint64_t first_value = 0;
  // For each stone of the set, by rank among its stones, that stone's rank among the stones of
  // the kept image of the parent's set.
  std::array<std::uint8_t, kLargestSetSize> stone_ranks{};
};

struct Parent {
  std::uint64_t value_index = 0;
  int bound = 0;
};

template <int N>
[[nodiscard]] std::pair<Stones, int> smallest_image(Stones stones) noexcept {
  const Rules<N>& rules = Rules<N>::instance();
  std::pair<Stones, int> smallest{stones, 0};
  for (int symmetry = 1; symmetry < kSymmetryCount; ++symmetry) {
    const Stones image = rules.image(symmetry, stones);
    if (image < smallest.first) {
      smallest = {image, symmetry};
    }
  }
  return smallest;
}

[[nodiscard]] std::uint64_t set_index(std::span<const Stones> sets, Stones set) noexcept {
  return static_cast<std::uint64_t>(std::ranges::lower_bound(sets, set) - sets.begin());
}

template <int N>
[[nodiscard]] ParentBlock parent_block(Stones occupied, int removed_square,
                                       std::span<const Stones> parent_sets,
                                       std::uint64_t parent_colourings) noexcept {
  const Rules<N>& rules = Rules<N>::instance();
  const auto [kept, symmetry] = smallest_image<N>(occupied & ~(Stones{1} << removed_square));
  ParentBlock block{.first_value = set_index(parent_sets, kept) * parent_colourings};
  std::size_t stone = 0;
  for (Stones rest = occupied; rest != 0; rest &= rest - 1, ++stone) {
    const int square = std::countr_zero(rest);
    if (square != removed_square) {
      const Stones below = (Stones{1} << rules.image_square(symmetry, square)) - 1;
      block.stone_ranks[stone] = static_cast<std::uint8_t>(std::popcount(kept & below));
    }
  }
  return block;
}

// Visits the values of a ply in file order. For each, `code` receives its index, its context
// and the bound its parents give, and returns how far the value lies above the bound.
//
// A position's parents are the positions before the last mover's stones: taking stone s away
// leaves a position worth at least gain(s) - value(here) to its mover, so value(here) is at
// least gain(s) - value(parent) for every such stone. The context is that bound, the distance
// coded just before in the same set, the gap to the second-best parent's bound, and how the
// other children of the parent that gives the bound have come out so far.
template <int N, typename Code>
void walk_ply(int ply, std::span<const Stones> sets, std::span<const Stones> parent_sets,
              std::span<const std::int8_t> parent_values, const Code& code) {
  const Rules<N>& rules = Rules<N>::instance();
  const ColexRank& rank = ColexRank::instance();
  const std::uint64_t colourings = Table<N>::colourings(ply);
  const std::uint64_t parent_colourings = Table<N>::colourings(ply - 1);
  const bool player_one_moved_last = ply % 2 == 1;
  const std::uint32_t every_stone = (std::uint32_t{1} << ply) - 1;
  // Per parent: how many of its children have been visited, and how many of those sit exactly
  // on the bound this parent gives them.
  std::vector<std::uint8_t> seen(parent_values.size(), 0);
  std::vector<std::uint8_t> tight(parent_values.size(), 0);
  std::array<int, kLargestSetSize> squares{};
  std::array<ParentBlock, kLargestSetSize> blocks{};
  std::array<Parent, kLargestSetSize> parents{};

  std::size_t index = 0;
  for (const Stones occupied : sets) {
    std::size_t stone = 0;
    for (Stones rest = occupied; rest != 0; rest &= rest - 1, ++stone) {
      squares[stone] = std::countr_zero(rest);
      blocks[stone] = parent_block<N>(occupied, squares[stone], parent_sets, parent_colourings);
    }

    std::uint64_t colouring = first_combination((ply + 1) / 2);
    int previous = 0;
    for (std::uint64_t entry = 0; entry < colourings; ++entry, ++index) {
      const auto player_one = static_cast<std::uint32_t>(colouring);
      const std::uint32_t movers = player_one_moved_last ? player_one : every_stone & ~player_one;
      Stones mover_stones = 0;
      for (std::uint32_t rest = movers; rest != 0; rest &= rest - 1) {
        mover_stones |= Stones{1} << squares[static_cast<std::size_t>(std::countr_zero(rest))];
      }

      std::size_t parent_count = 0;
      int bound = kNoBound;
      int second = kNoBound;
      for (std::uint32_t rest = movers; rest != 0; rest &= rest - 1) {
        const auto removed = static_cast<std::size_t>(std::countr_zero(rest));
        const ParentBlock& block = blocks[removed];
        std::uint32_t parent_player_one = 0;
        for (std::uint32_t ones = player_one & ~(std::uint32_t{1} << removed); ones != 0;
             ones &= ones - 1) {
          parent_player_one |=
              std::uint32_t{1}
              << block.stone_ranks[static_cast<std::size_t>(std::countr_zero(ones))];
        }
        const std::uint64_t value_index = block.first_value + rank(parent_player_one);
        const Stones before = mover_stones & ~(Stones{1} << squares[removed]);
        const int from = rules.gain(before, rules.in_runs(before), squares[removed]) -
                         parent_values[value_index];
        parents[parent_count++] = Parent{.value_index = value_index, .bound = from};
        if (from > bound) {
          second = bound;
          bound = from;
        } else if (from > second) {
          second = from;
        }
      }

      // Of the parents that give the bound, the one whose children have least often sat on it.
      const Parent* chosen = nullptr;
      for (std::size_t parent = 0; parent < parent_count; ++parent) {
        const Parent& candidate = parents[parent];
        if (candidate.bound != bound) {
          continue;
        }
        if (chosen == nullptr || tight[candidate.value_index] < tight[chosen->value_index] ||
            (tight[candidate.value_index] == tight[chosen->value_index] &&
             seen[candidate.value_index] > seen[chosen->value_index])) {
          chosen = &candidate;
        }
      }

      auto context =
          static_cast<std::size_t>(std::clamp(bound + kBoundOffset, 0, kBoundContexts - 1));
      context = context * kPreviousContexts +
                static_cast<std::size_t>(std::min(previous, kPreviousContexts - 1));
      context = context * kGapContexts +
                static_cast<std::size_t>(std::clamp(bound - second, 0, kGapContexts - 1));
      context = context * kTightContexts + static_cast<std::size_t>(std::min<int>(
                                               tight[chosen->value_index], kTightContexts - 1));
      context = context * kSeenContexts +
                static_cast<std::size_t>(
                    std::min<int>(seen[chosen->value_index] / kSeenPerContext, kSeenContexts - 1));

      previous = code(index, context, bound);

      for (std::size_t parent = 0; parent < parent_count; ++parent) {
        const Parent& visited = parents[parent];
        if (seen[visited.value_index] != kCountLimit) {
          ++seen[visited.value_index];
        }
        if (previous == 0 && visited.bound == bound && tight[visited.value_index] != kCountLimit) {
          ++tight[visited.value_index];
        }
      }
      if (entry + 1 < colourings) {
        colouring = next_combination(colouring);
      }
    }
  }
}

[[nodiscard]] std::uint64_t read_u64(std::span<const std::uint8_t> bytes, std::size_t offset) {
  std::uint64_t value = 0;
  for (std::size_t byte = 0; byte < 8; ++byte) {
    value |= std::uint64_t{bytes[offset + byte]} << (8 * byte);
  }
  return value;
}

void write_u64(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint64_t value) {
  for (std::size_t byte = 0; byte < 8; ++byte) {
    bytes[offset + byte] = static_cast<std::uint8_t>(value >> (8 * byte));
  }
}

// FNV-1a over every value, ply by ply.
[[nodiscard]] std::uint64_t checksum(const std::vector<std::vector<std::int8_t>>& values) {
  std::uint64_t hash = 0xcbf29ce484222325ULL;
  for (const std::vector<std::int8_t>& ply : values) {
    for (const std::int8_t value : ply) {
      hash = (hash ^ static_cast<std::uint8_t>(value)) * 0x100000001b3ULL;
    }
  }
  return hash;
}

}  // namespace

template <int N>
Table<N>::Table(int last_ply) {
  const Rules<N>& rules = Rules<N>::instance();
  const auto plies = static_cast<std::size_t>(last_ply) + 1;
  sets_.resize(plies);
  values_.resize(plies);
  for (int ply = 0; ply <= last_ply; ++ply) {
    std::vector<Stones>& kept = sets_[static_cast<std::size_t>(ply)];
    const std::uint64_t set_count = binomial(kCellCount, ply);
    std::uint64_t set = first_combination(ply);
    for (std::uint64_t rank = 0; rank < set_count; ++rank) {
      const auto stones = static_cast<Stones>(set);
      bool smallest = true;
      for (int symmetry = 1; symmetry < kSymmetryCount && smallest; ++symmetry) {
        smallest = rules.image(symmetry, stones) >= stones;
      }
      if (smallest) {
        kept.push_back(stones);
      }
      if (rank + 1 < set_count) {
        set = next_combination(set);
      }
    }
    kept.shrink_to_fit();
    values_[static_cast<std::size_t>(ply)].assign(kept.size() * colourings(ply), 0);
  }
}

template <int N>
std::size_t Table<N>::entry_count() const noexcept {
  std::size_t count = 0;
  for (const std::vector<std::int8_t>& ply : values_) {
    count += ply.size();
  }
  return count;
}

template <int N>
int Table<N>::remaining_margin(const Position& position) const noexcept {
  const Stones occupied = position.occupied();
  const auto ply = static_cast<std::size_t>(std::popcount(occupied));
  const auto [kept, symmetry] = smallest_image<N>(occupied);
  const Stones player_one = Rules<N>::instance().image(symmetry, position.stones[0]);
  const std::uint64_t colouring = ColexRank::instance()(gather_bits(player_one, kept));
  return values_[ply][set_index(sets_[ply], kept) * colourings(static_cast<int>(ply)) + colouring];
}

template <int N>
std::uint64_t Table<N>::count_unlike_children(int below_ply) const noexcept {
  const Rules<N>& rules = Rules<N>::instance();
  std::uint64_t unlike = 0;
  for (int ply = 0; ply < std::min(below_ply, last_ply()); ++ply) {
    const auto mover = static_cast<std::size_t>(ply % 2);
    const std::span<const std::int8_t> ply_values = values(ply);
    std::size_t index = 0;
    for (const Stones occupied : kept_sets(ply)) {
      std::uint64_t colouring = first_combination((ply + 1) / 2);
      for (std::uint64_t entry = 0; entry < colourings(ply); ++entry, ++index) {
        Position position;
        position.stones[0] = scatter_bits(static_cast<std::uint32_t>(colouring), occupied);
        position.stones[1] = occupied ^ position.stones[0];
        const Stones mover_stones = position.stones[mover];
        const Stones mover_runs = rules.in_runs(mover_stones);
        int best = kNoBound;
        for (Stones rest = Rules<N>::kBoardMask & ~occupied; rest != 0; rest &= rest - 1) {
          const int square = std::countr_zero(rest);
          Position child = position;
          child.stones[mover] |= Stones{1} << square;
          best = std::max(best,
                          rules.gain(mover_stones, mover_runs, square) - remaining_margin(child));
        }
        unlike += best == ply_values[index] ? 0 : 1;
        if (entry + 1 < colourings(ply)) {
          colouring = next_combination(colouring);
        }
      }
    }
  }
  return unlike;
}

template <int N>
std::vector<std::uint8_t> Table<N>::to_file() const {
  RangeEncoder encoder;
  for (int ply = 1; ply <= last_ply(); ++ply) {
    std::vector<Estimate> estimates(kContexts * kSteps);
    const std::span<const std::int8_t> ply_values = values(ply);
    walk_ply<N>(ply, kept_sets(ply), kept_sets(ply - 1), values(ply - 1),
                [&](std::size_t index, std::size_t context, int bound) {
                  const int distance = ply_values[index] - bound;
                  for (int step = 0; step <= distance; ++step) {
                    const auto slot = std::min(static_cast<std::size_t>(step), kSteps - 1);
                    encoder.put(estimates[context * kSteps + slot], step < distance);
                  }
                  return distance;
                });
  }
  const std::vector<std::uint8_t> payload = encoder.finish();

  std::vector<std::uint8_t> file(kHeaderBytes, 0);
  std::ranges::copy(kMagic, file.begin());
  file[kBoardSizeOffset] = static_cast<std::uint8_t>(N);
  file[kLastPlyOffset] = static_cast<std::uint8_t>(last_ply());
  file[kEmptyBoardValueOffset] = static_cast<std::uint8_t>(values_[0][0]);
  write_u64(file, kEntryCountOffset, entry_count());
  write_u64(file, kChecksumOffset, checksum(values_));
  file.insert(file.end(), payload.begin(), payload.end());
  return file;
}

template <int N>
std::expected<Table<N>, std::string> Table<N>::from_file(std::span<const std::uint8_t> bytes) {
  if (bytes.size() < kHeaderBytes || std::memcmp(bytes.data(), kMagic.data(), kMagic.size()) != 0) {
    return std::unexpected{"not a table file"};
  }
  if (bytes[kBoardSizeOffset] != N) {
    return std::unexpected{"table is for a " + std::to_string(bytes[kBoardSizeOffset]) + "x" +
                           std::to_string(bytes[kBoardSizeOffset]) + " board"};
  }
  const int last_ply = bytes[kLastPlyOffset];
  if (last_ply > std::min(kCellCount, kLargestTablePly)) {
    return std::unexpected{"table covers more stones than this engine supports"};
  }

  Table table(last_ply);
  if (read_u64(bytes, kEntryCountOffset) != table.entry_count()) {
    return std::unexpected{"table does not hold the positions its header names"};
  }
  table.values_[0][0] = static_cast<std::int8_t>(bytes[kEmptyBoardValueOffset]);
  RangeDecoder decoder(bytes.subspan(kHeaderBytes));
  bool in_range = true;
  for (int ply = 1; ply <= last_ply && in_range; ++ply) {
    std::vector<Estimate> estimates(kContexts * kSteps);
    const std::span<std::int8_t> ply_values = table.values(ply);
    walk_ply<N>(
        ply, table.kept_sets(ply), table.kept_sets(ply - 1), std::as_const(table).values(ply - 1),
        [&](std::size_t index, std::size_t context, int bound) {
          int distance = 0;
          while (in_range &&
                 decoder.get(estimates[context * kSteps +
                                       std::min(static_cast<std::size_t>(distance), kSteps - 1)])) {
            ++distance;
            in_range = bound + distance <= kLargestValue;
          }
          ply_values[index] = static_cast<std::int8_t>(in_range ? bound + distance : 0);
          return distance;
        });
  }
  if (!in_range || !decoder.used_all_bytes() ||
      read_u64(bytes, kChecksumOffset) != checksum(table.values_)) {
    return std::unexpected{"table file is damaged"};
  }
  return table;
}

template class Table<3>;
template class Table<4>;
template class Table<5>;

}  // namespace poe2::solved
