#ifndef POE2_SOLVED_RULES_HPP
#define POE2_SOLVED_RULES_HPP

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

#include "poe2/solved/bits.hpp"

namespace poe2::solved {

// One bit per square of an N x N board. Square row * N + column is that bit, so a1 is bit 0 and
// the files a, b, c are the columns, as in the engine's move text.
using Stones = std::uint32_t;

inline constexpr int kSmallestBoardSize = 3;
inline constexpr int kLargestBoardSize = 5;
inline constexpr int kSymmetryCount = 8;

// Player one's stones and score at index 0, player two's at index 1.
struct Position {
  std::array<Stones, 2> stones{};
  std::array<int, 2> scores{};

  [[nodiscard]] constexpr Stones occupied() const noexcept { return stones[0] | stones[1]; }
  [[nodiscard]] constexpr int ply() const noexcept { return std::popcount(occupied()); }
  [[nodiscard]] constexpr int side_to_move() const noexcept { return ply() & 1; }
  // The side to move's score minus the opponent's.
  [[nodiscard]] constexpr int lead() const noexcept {
    const int mover = side_to_move();
    return scores[mover] - scores[mover ^ 1];
  }

  friend constexpr bool operator==(const Position&, const Position&) = default;
};

// The rules of Powers of Exponent 2 on an N x N board (docs/rules.md on a smaller grid). A
// player's score depends only on that player's stones: every maximal run of two or more stones
// along a row, column or diagonal scores 2^(length - 1), and a stone in no such run scores 1.
template <int N>
class Rules final {
  static_assert(N >= kSmallestBoardSize && N <= kLargestBoardSize);

 public:
  static constexpr int kCellCount = N * N;
  static constexpr Stones kBoardMask = (Stones{1} << kCellCount) - 1;
  static constexpr int kLineCount = 6 * N - 6;

  struct Line {
    Stones mask = 0;
    int length = 0;
    int first_square = 0;
    std::uint64_t multiplier = 1;
    int shift = 0;
    bool reversed = false;
  };

  [[nodiscard]] static const Rules& instance() {
    static const Rules rules;
    return rules;
  }

  [[nodiscard]] const std::array<Line, kLineCount>& lines() const noexcept { return lines_; }

  // The stones of a line as a pattern, the line's lowest square at bit 0.
  [[nodiscard]] std::uint32_t line_pattern(Stones stones, const Line& line) const noexcept {
#if defined(__BMI2__)
    return gather_bits(stones, line.mask);
#else
    return line_pattern_portable(stones, line);
#endif
  }

  // The same pattern by one multiplication, for processors without the gather instruction. A
  // line's stones sit `stride` bits apart, at bits stride * i. Multiplying by the sum of
  // 2^(e * j) for j < N puts stone i at every bit stride * i + e * j. When stride and e differ
  // by one and the larger is at least N, no two of those bits coincide, so nothing carries.
  // With e = stride - 1, stone i lands on bit e * (N - 1) + i: columns and the diagonals of
  // stride N + 1. With e = stride + 1 it lands on bit e * (N - 1) - i, the pattern reversed:
  // the diagonals of stride N - 1, which is too small for the first form.
  [[nodiscard]] std::uint32_t line_pattern_portable(Stones stones,
                                                    const Line& line) const noexcept {
    const std::uint64_t spread = (stones & line.mask) >> line.first_square;
    const auto gathered =
        static_cast<std::uint32_t>((spread * line.multiplier) >> line.shift) & kPatternMask;
    return line.reversed ? reversed_patterns_[gathered] : gathered;
  }

  // The stones that have a stone of the same player next to them, which are the stones in runs.
  [[nodiscard]] Stones in_runs(Stones stones) const noexcept { return stones & around(stones); }

  [[nodiscard]] int score(Stones stones) const noexcept {
    int total = std::popcount(stones & ~in_runs(stones));
    for (const Line& line : lines_) {
      total += run_scores_[static_cast<std::size_t>(line.length)][line_pattern(stones, line)];
    }
    return total;
  }

  // The score a player gains by adding the empty square to `stones`, given in_runs(stones).
  [[nodiscard]] int gain(Stones stones, Stones stones_in_runs, int square) const noexcept {
    const SquareLines& through = square_lines_[static_cast<std::size_t>(square)];
    int gained = 0;
    for (int index = 0; index < through.count; ++index) {
      const Line& line = lines_[through.lines[static_cast<std::size_t>(index)]];
      const std::uint32_t slot =
          line_pattern(stones, line) * N + through.positions[static_cast<std::size_t>(index)];
      gained += run_gains_[static_cast<std::size_t>(line.length)][slot];
    }
    const Stones neighbors = stones & neighbors_[static_cast<std::size_t>(square)];
    return gained + (neighbors == 0 ? 1 : 0) - std::popcount(neighbors & ~stones_in_runs);
  }

  [[nodiscard]] Position play(const Position& position, int mover, int square) const noexcept {
    const auto player = static_cast<std::size_t>(mover);
    Position next = position;
    next.scores[player] += gain(position.stones[player], in_runs(position.stones[player]), square);
    next.stones[player] |= Stones{1} << square;
    return next;
  }

  [[nodiscard]] Position play(const Position& position, int square) const noexcept {
    return play(position, position.side_to_move(), square);
  }

  // The board turned or mirrored. Symmetries are numbered as poe2::Symmetry is: identity, the
  // three rotations, then the four reflections.
  [[nodiscard]] Stones image(int symmetry, Stones stones) const noexcept {
    const auto& rows = row_images_[static_cast<std::size_t>(symmetry)];
    Stones turned = 0;
    for (int row = 0; row < N; ++row) {
      turned |= rows[static_cast<std::size_t>(row)][(stones >> (row * N)) & kPatternMask];
    }
    return turned;
  }

  [[nodiscard]] int image_square(int symmetry, int square) const noexcept {
    return square_images_[static_cast<std::size_t>(symmetry)][static_cast<std::size_t>(square)];
  }

  [[nodiscard]] static constexpr int inverse(int symmetry) noexcept {
    constexpr std::array<int, kSymmetryCount> kInverse{0, 3, 2, 1, 4, 5, 6, 7};
    return kInverse[static_cast<std::size_t>(symmetry)];
  }

 private:
  static constexpr std::uint32_t kPatternCount = std::uint32_t{1} << N;
  static constexpr std::uint32_t kPatternMask = kPatternCount - 1;
  // One gain per pattern and square of a line.
  static constexpr std::size_t kRunGainCount = std::size_t{kPatternCount} * N;

  struct SquareLines {
    int count = 0;
    std::array<std::uint8_t, 4> lines{};
    std::array<std::uint8_t, 4> positions{};
  };

  Rules() {
    add_lines();
    fill_run_tables();
    fill_neighbors();
    fill_images();
  }

  [[nodiscard]] static constexpr int run_score(std::uint32_t pattern, int length) noexcept {
    int score = 0;
    int start = 0;
    while (start < length) {
      if (((pattern >> start) & 1U) == 0) {
        ++start;
        continue;
      }
      int end = start;
      while (end < length && ((pattern >> end) & 1U) != 0) {
        ++end;
      }
      if (end - start >= 2) {
        score += 1 << (end - start - 1);
      }
      start = end;
    }
    return score;
  }

  [[nodiscard]] static constexpr std::array<int, 2> turned(int symmetry, int row,
                                                           int column) noexcept {
    constexpr int last = N - 1;
    switch (symmetry) {
      case 1:
        return {column, last - row};
      case 2:
        return {last - row, last - column};
      case 3:
        return {last - column, row};
      case 4:
        return {last - row, column};
      case 5:
        return {row, last - column};
      case 6:
        return {column, row};
      case 7:
        return {last - column, last - row};
      default:
        return {row, column};
    }
  }

  void add_line(int line_index, int row, int column, int row_step, int column_step) {
    const int stride = row_step * N + column_step;
    Line line{.first_square = row * N + column};
    while (row >= 0 && row < N && column >= 0 && column < N) {
      const int square = row * N + column;
      SquareLines& through = square_lines_[static_cast<std::size_t>(square)];
      const auto slot = static_cast<std::size_t>(through.count++);
      through.lines[slot] = static_cast<std::uint8_t>(line_index);
      through.positions[slot] = static_cast<std::uint8_t>(line.length);
      line.mask |= Stones{1} << square;
      ++line.length;
      row += row_step;
      column += column_step;
    }
    if (stride != 1) {
      line.reversed = stride == N - 1;
      const int spacing = line.reversed ? stride + 1 : stride - 1;
      line.shift = line.reversed ? (N - 1) * (N - 1) : spacing * (N - 1);
      line.multiplier = 0;
      for (int copy = 0; copy < N; ++copy) {
        line.multiplier |= std::uint64_t{1} << (spacing * copy);
      }
    }
    lines_[static_cast<std::size_t>(line_index)] = line;
  }

  // Lines of one square score nothing and are left out: the corner diagonals.
  void add_lines() {
    int line_index = 0;
    for (int row = 0; row < N; ++row) {
      add_line(line_index++, row, 0, 0, 1);
    }
    for (int column = 0; column < N; ++column) {
      add_line(line_index++, 0, column, 1, 0);
    }
    for (int column = 0; column < N - 1; ++column) {
      add_line(line_index++, 0, column, 1, 1);
    }
    for (int row = 1; row < N - 1; ++row) {
      add_line(line_index++, row, 0, 1, 1);
    }
    for (int column = 1; column < N; ++column) {
      add_line(line_index++, 0, column, 1, -1);
    }
    for (int row = 1; row < N - 1; ++row) {
      add_line(line_index++, row, N - 1, 1, -1);
    }
  }

  void fill_run_tables() {
    for (int length = 2; length <= N; ++length) {
      const auto row = static_cast<std::size_t>(length);
      for (std::uint32_t pattern = 0; pattern < (std::uint32_t{1} << length); ++pattern) {
        const int before = run_score(pattern, length);
        run_scores_[row][pattern] = static_cast<std::int8_t>(before);
        for (int position = 0; position < length; ++position) {
          const int after = run_score(pattern | (std::uint32_t{1} << position), length);
          run_gains_[row][pattern * N + static_cast<std::uint32_t>(position)] =
              static_cast<std::int8_t>(after - before);
        }
      }
    }
    for (std::uint32_t pattern = 0; pattern < kPatternCount; ++pattern) {
      std::uint32_t reversed = 0;
      for (int bit = 0; bit < N; ++bit) {
        reversed |= ((pattern >> bit) & 1U) << (N - 1 - bit);
      }
      reversed_patterns_[pattern] = static_cast<std::uint8_t>(reversed);
    }
  }

  void fill_neighbors() {
    for (int row = 0; row < N; ++row) {
      first_column_ |= Stones{1} << (row * N);
      last_column_ |= Stones{1} << (row * N + N - 1);
    }
    for (int square = 0; square < kCellCount; ++square) {
      neighbors_[static_cast<std::size_t>(square)] = around(Stones{1} << square);
    }
  }

  void fill_images() {
    for (int symmetry = 0; symmetry < kSymmetryCount; ++symmetry) {
      const auto index = static_cast<std::size_t>(symmetry);
      for (int row = 0; row < N; ++row) {
        for (int column = 0; column < N; ++column) {
          const std::array<int, 2> to = turned(symmetry, row, column);
          const int square = row * N + column;
          square_images_[index][static_cast<std::size_t>(square)] =
              static_cast<std::uint8_t>(to[0] * N + to[1]);
        }
        for (std::uint32_t pattern = 0; pattern < kPatternCount; ++pattern) {
          Stones image = 0;
          for (int column = 0; column < N; ++column) {
            const int square = row * N + column;
            if (((pattern >> column) & 1U) != 0) {
              image |= Stones{1} << square_images_[index][static_cast<std::size_t>(square)];
            }
          }
          row_images_[index][static_cast<std::size_t>(row)][pattern] = image;
        }
      }
    }
  }

  // Every square next to one of `stones`, in any of the eight directions.
  [[nodiscard]] Stones around(Stones stones) const noexcept {
    const Stones east = (stones << 1) & ~first_column_;
    const Stones west = (stones >> 1) & ~last_column_;
    const Stones north_east = (stones << (N + 1)) & ~first_column_;
    const Stones north_west = (stones << (N - 1)) & ~last_column_;
    const Stones south_east = (stones >> (N - 1)) & ~first_column_;
    const Stones south_west = (stones >> (N + 1)) & ~last_column_;
    return (east | west | (stones << N) | (stones >> N) | north_east | north_west | south_east |
            south_west) &
           kBoardMask;
  }

  std::array<Line, kLineCount> lines_{};
  std::array<SquareLines, kCellCount> square_lines_{};
  std::array<std::array<std::int8_t, kPatternCount>, N + 1> run_scores_{};
  std::array<std::array<std::int8_t, kRunGainCount>, N + 1> run_gains_{};
  std::array<std::uint8_t, kPatternCount> reversed_patterns_{};
  std::array<Stones, kCellCount> neighbors_{};
  Stones first_column_ = 0;
  Stones last_column_ = 0;
  std::array<std::array<std::array<Stones, kPatternCount>, N>, kSymmetryCount> row_images_{};
  std::array<std::array<std::uint8_t, kCellCount>, kSymmetryCount> square_images_{};
};

}  // namespace poe2::solved

#endif  // POE2_SOLVED_RULES_HPP
