#ifndef POE2_SOLVED_TABLE_HPP
#define POE2_SOLVED_TABLE_HPP

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "poe2/solved/combinatorics.hpp"
#include "poe2/solved/rules.hpp"

namespace poe2::solved {

// The most stones a table may cover: 44.5 million values on 5x5.
inline constexpr int kLargestTablePly = 9;

// The exact value of every position with at most `last_ply` stones (docs/solved-boards.md).
//
// A value is the most the side to move can still add to its lead under perfect play: its gains
// from here to the end of the game minus the opponent's. A ply keeps the occupied sets that are
// the smallest of their eight turned and mirrored images, in increasing order, and for each of
// them one value per way of giving player one its share of the stones, in colex order of
// player one's stones among the occupied squares.
template <int N>
class Table final {
 public:
  static constexpr int kCellCount = Rules<N>::kCellCount;

  // Every value is zero until the plies are filled.
  explicit Table(int last_ply);

  [[nodiscard]] int last_ply() const noexcept { return static_cast<int>(values_.size()) - 1; }
  [[nodiscard]] bool covers(int ply) const noexcept { return ply <= last_ply(); }
  [[nodiscard]] std::size_t entry_count() const noexcept;

  // The position may be turned or mirrored any way; it must have at most last_ply() stones.
  [[nodiscard]] int remaining_margin(const Position& position) const noexcept;

  // The side to move's final score minus the opponent's under perfect play.
  [[nodiscard]] int margin(const Position& position) const noexcept {
    return position.lead() + remaining_margin(position);
  }

  // How many positions below the last ply are not worth the best of gain(move) - value(child)
  // over their moves, which every value must be. The last ply has no children to compare with.
  [[nodiscard]] std::uint64_t count_unlike_children() const noexcept {
    return count_unlike_children(last_ply());
  }
  // The same count over the positions with fewer than below_ply stones only.
  [[nodiscard]] std::uint64_t count_unlike_children(int below_ply) const noexcept;

  [[nodiscard]] static std::uint64_t colourings(int ply) noexcept {
    return binomial(ply, (ply + 1) / 2);
  }
  [[nodiscard]] std::span<const Stones> kept_sets(int ply) const noexcept {
    return sets_[static_cast<std::size_t>(ply)];
  }
  [[nodiscard]] std::span<std::int8_t> values(int ply) noexcept {
    return values_[static_cast<std::size_t>(ply)];
  }
  [[nodiscard]] std::span<const std::int8_t> values(int ply) const noexcept {
    return values_[static_cast<std::size_t>(ply)];
  }

  // The table as a table file, and back. A file that is damaged, cut short or made for another
  // board size is refused with the reason.
  [[nodiscard]] std::vector<std::uint8_t> to_file() const;
  [[nodiscard]] static std::expected<Table, std::string> from_file(
      std::span<const std::uint8_t> bytes);

  friend bool operator==(const Table& left, const Table& right) noexcept {
    return left.values_ == right.values_;
  }

 private:
  std::vector<std::vector<Stones>> sets_;
  std::vector<std::vector<std::int8_t>> values_;
};

extern template class Table<3>;
extern template class Table<4>;
extern template class Table<5>;

}  // namespace poe2::solved

#endif  // POE2_SOLVED_TABLE_HPP
