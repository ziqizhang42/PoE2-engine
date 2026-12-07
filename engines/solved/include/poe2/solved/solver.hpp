#ifndef POE2_SOLVED_SOLVER_HPP
#define POE2_SOLVED_SOLVER_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "poe2/solved/rules.hpp"

namespace poe2::solved {

// Beyond any final margin on these boards.
inline constexpr int kUnbounded = 1000;

// Exact play by alpha-beta search to the end of the game. A margin is the side to move's final
// score minus the opponent's under perfect play, without any handicap.
template <int N>
class Solver final {
 public:
  static constexpr int kCellCount = Rules<N>::kCellCount;

  // `table_bytes` bounds the memory that remembers searched positions.
  explicit Solver(std::size_t table_bytes);

  // Call before searching a position unrelated to the ones searched so far. What is remembered
  // stays usable, but gives way to what the next searches need to remember. Without this the
  // positions of old searches fill the memory and every search gets slower than the last.
  void start_unrelated_search() noexcept { ++generation_; }

  // Forgets every searched position and the count of positions, as a new solver has them.
  void clear() noexcept;

  // The margin when it lies strictly between alpha and beta. Otherwise a bound on it: the
  // margin is at most a result of alpha or less, and at least a result of beta or more.
  [[nodiscard]] int search(const Position& position, int alpha, int beta);

  [[nodiscard]] int margin(const Position& position);

  // The margin of a position whose margin is known to be at least `floor`. Positions that sit
  // on their floor take one narrow search.
  [[nodiscard]] int margin_from(const Position& position, int floor);

  [[nodiscard]] std::uint64_t nodes() const noexcept { return nodes_; }
  [[nodiscard]] std::size_t table_bytes() const noexcept;

 private:
  struct Entry {
    std::uint64_t key = 0;
    std::int16_t lower = 0;
    std::int16_t upper = 0;
    std::uint8_t best_square = 0;
    std::uint8_t empties = 0;
    // The generation that last stored or used the entry.
    std::uint16_t generation = 0;
  };

  struct Canonical {
    std::uint64_t key = 0;
    int symmetry = 0;
  };

  [[nodiscard]] Canonical canonical(const Position& position) const noexcept;
  [[nodiscard]] int search(const Position& position, int alpha, int beta, int empties);
  void store(Entry* bucket, std::uint64_t key, int lower, int upper, int best_square, int empties);
  [[nodiscard]] int replacement_cost(const Entry& entry) const noexcept;

  const Rules<N>& rules_ = Rules<N>::instance();
  std::vector<Entry> entries_;
  std::uint64_t bucket_mask_ = 0;
  std::uint64_t nodes_ = 0;
  std::uint16_t generation_ = 0;
};

extern template class Solver<3>;
extern template class Solver<4>;
extern template class Solver<5>;

}  // namespace poe2::solved

#endif  // POE2_SOLVED_SOLVER_HPP
