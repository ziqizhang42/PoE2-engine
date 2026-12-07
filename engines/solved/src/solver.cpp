#include "poe2/solved/solver.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <limits>
#include <utility>

namespace poe2::solved {

namespace {

constexpr std::size_t kBucketSize = 4;
// Positions this close to the end are cheaper to search again than to look up.
constexpr int kFewestStoredEmpties = 5;
constexpr std::uint64_t kUsedSlot = std::uint64_t{1} << 63;
constexpr int kNoBound = 32000;

[[nodiscard]] constexpr std::uint64_t mix(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

}  // namespace

template <int N>
Solver<N>::Solver(std::size_t table_bytes) {
  const std::size_t bucket_bytes = kBucketSize * sizeof(Entry);
  const std::size_t buckets = std::bit_floor(std::max(table_bytes / bucket_bytes, std::size_t{1}));
  entries_.assign(buckets * kBucketSize, Entry{});
  bucket_mask_ = buckets - 1;
}

template <int N>
void Solver<N>::clear() noexcept {
  std::ranges::fill(entries_, Entry{});
  nodes_ = 0;
  generation_ = 0;
}

template <int N>
std::size_t Solver<N>::table_bytes() const noexcept {
  return entries_.size() * sizeof(Entry);
}

template <int N>
int Solver<N>::search(const Position& position, int alpha, int beta) {
  return search(position, alpha, beta, kCellCount - position.ply());
}

template <int N>
int Solver<N>::margin(const Position& position) {
  return search(position, -kUnbounded, kUnbounded);
}

template <int N>
int Solver<N>::margin_from(const Position& position, int floor) {
  int lower = floor;
  int upper = kUnbounded;
  int result = floor;
  while (lower < upper) {
    const int beta = result == lower ? result + 1 : result;
    result = search(position, beta - 1, beta);
    if (result < beta) {
      upper = result;
    } else {
      lower = result;
    }
  }
  return result;
}

// The smallest of the position's eight turned and mirrored copies, so that all eight share one
// table entry.
template <int N>
Solver<N>::Canonical Solver<N>::canonical(const Position& position) const noexcept {
  Canonical smallest{.key = std::numeric_limits<std::uint64_t>::max()};
  for (int symmetry = 0; symmetry < kSymmetryCount; ++symmetry) {
    const std::uint64_t key =
        std::uint64_t{rules_.image(symmetry, position.stones[0])} |
        (std::uint64_t{rules_.image(symmetry, position.stones[1])} << kCellCount);
    if (key < smallest.key) {
      smallest = Canonical{.key = key, .symmetry = symmetry};
    }
  }
  return smallest;
}

template <int N>
int Solver<N>::search(const Position& position, int alpha, int beta, int empties) {
  ++nodes_;
  const int mover = (kCellCount - empties) & 1;
  const int other = mover ^ 1;
  const Stones mover_stones = position.stones[static_cast<std::size_t>(mover)];
  const Stones other_stones = position.stones[static_cast<std::size_t>(other)];
  const Stones empty = Rules<N>::kBoardMask & ~(mover_stones | other_stones);
  const Stones mover_runs = rules_.in_runs(mover_stones);
  const Stones other_runs = rules_.in_runs(other_stones);
  const int lead = position.scores[static_cast<std::size_t>(mover)] -
                   position.scores[static_cast<std::size_t>(other)];
  if (empties == 0) {
    return lead;
  }
  if (empties == 1) {
    return lead + rules_.gain(mover_stones, mover_runs, std::countr_zero(empty));
  }
  if (empties == 2) {
    // A gain depends only on the gaining player's stones, so the last two squares have a
    // closed form: the mover takes one and the opponent gets the other.
    const int first = std::countr_zero(empty);
    const int second = std::countr_zero(empty & (empty - 1));
    const int take_first = rules_.gain(mover_stones, mover_runs, first) -
                           rules_.gain(other_stones, other_runs, second);
    const int take_second = rules_.gain(mover_stones, mover_runs, second) -
                            rules_.gain(other_stones, other_runs, first);
    return lead + std::max(take_first, take_second);
  }

  const int entry_alpha = alpha;
  const int entry_beta = beta;
  Entry* bucket = nullptr;
  Canonical view;
  int remembered_square = -1;
  if (empties >= kFewestStoredEmpties) {
    view = canonical(position);
    view.key |= kUsedSlot;
    bucket = &entries_[(mix(view.key) & bucket_mask_) * kBucketSize];
    for (std::size_t slot = 0; slot < kBucketSize; ++slot) {
      Entry& entry = bucket[slot];
      if (entry.key != view.key) {
        continue;
      }
      entry.generation = generation_;
      if (entry.lower >= beta) {
        return entry.lower;
      }
      if (entry.upper <= alpha) {
        return entry.upper;
      }
      if (entry.lower == entry.upper) {
        return entry.lower;
      }
      alpha = std::max<int>(alpha, entry.lower);
      beta = std::min<int>(beta, entry.upper);
      remembered_square = rules_.image_square(Rules<N>::inverse(view.symmetry), entry.best_square);
      break;
    }
  }

  // The remembered move first, then the moves that gain most for the mover and deny most to
  // the opponent.
  std::array<std::pair<int, int>, kCellCount> moves;
  std::size_t move_count = 0;
  for (Stones rest = empty; rest != 0; rest &= rest - 1) {
    const int square = std::countr_zero(rest);
    const int order = square == remembered_square
                          ? 1 << 20
                          : 2 * rules_.gain(mover_stones, mover_runs, square) +
                                rules_.gain(other_stones, other_runs, square);
    moves[move_count++] = {order, square};
  }
  std::sort(moves.begin(), moves.begin() + static_cast<std::ptrdiff_t>(move_count),
            std::greater<>());

  int best = -kUnbounded;
  int best_square = -1;
  for (std::size_t index = 0; index < move_count; ++index) {
    const int square = moves[index].second;
    const int value = -search(rules_.play(position, mover, square), -beta, -alpha, empties - 1);
    if (value > best) {
      best = value;
      best_square = square;
    }
    alpha = std::max(alpha, value);
    if (alpha >= beta) {
      break;
    }
  }

  if (bucket != nullptr) {
    // Every search reaches the end of the game, so each result bounds the true margin and
    // bounds from different windows can be merged.
    const int lower = best > entry_alpha ? best : -kNoBound;
    const int upper = best < entry_beta ? best : kNoBound;
    store(bucket, view.key, lower, upper, rules_.image_square(view.symmetry, best_square), empties);
  }
  return best;
}

// What it costs to give an entry's slot away: nothing when the slot is empty, little when the
// entry is left over from an unrelated search, and otherwise more the further the position is
// from the end of the game, because it takes longer to search again.
template <int N>
int Solver<N>::replacement_cost(const Entry& entry) const noexcept {
  if (entry.key == 0) {
    return -1;
  }
  return entry.generation == generation_ ? kCellCount + 1 + entry.empties : entry.empties;
}

template <int N>
void Solver<N>::store(Entry* bucket, std::uint64_t key, int lower, int upper, int best_square,
                      int empties) {
  Entry* cheapest = &bucket[0];
  for (std::size_t slot = 0; slot < kBucketSize; ++slot) {
    Entry& entry = bucket[slot];
    if (entry.key == key) {
      entry.lower = std::max(entry.lower, static_cast<std::int16_t>(lower));
      entry.upper = std::min(entry.upper, static_cast<std::int16_t>(upper));
      entry.best_square = static_cast<std::uint8_t>(best_square);
      entry.generation = generation_;
      return;
    }
    if (replacement_cost(entry) < replacement_cost(*cheapest)) {
      cheapest = &entry;
    }
  }
  // A bucket full of this search's positions keeps the ones further from the end.
  if (replacement_cost(*cheapest) > kCellCount + 1 + empties) {
    return;
  }
  *cheapest = Entry{
      .key = key,
      .lower = static_cast<std::int16_t>(lower),
      .upper = static_cast<std::int16_t>(upper),
      .best_square = static_cast<std::uint8_t>(best_square),
      .empties = static_cast<std::uint8_t>(empties),
      .generation = generation_,
  };
}

template class Solver<3>;
template class Solver<4>;
template class Solver<5>;

}  // namespace poe2::solved
