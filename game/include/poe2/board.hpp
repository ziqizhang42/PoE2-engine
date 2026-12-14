#ifndef POE2_BOARD_HPP
#define POE2_BOARD_HPP

#include <array>
#include <cstdint>
#include <optional>

namespace poe2 {

constexpr int kBoardSize = 7;
constexpr int kCellCount = kBoardSize * kBoardSize;
// Player 2's handicap in half-points when a game names none: 7 points, the empty board's value as
// best estimated (docs/research-log.md, 2026-12-14), so that best play draws.
constexpr int kStandardHandicapHalfPoints = 14;
// The handicap that minimax's evaluation, MCTS's playouts, and the nets trained so far measure
// margins against, the standard through 0.17: a search to another handicap shifts its scores by
// the difference, so its moves do not depend on the standard.
constexpr int kReferenceHandicapHalfPoints = 11;

using Bitboard = std::uint64_t;
using Score = int;
using PositionHash = std::uint64_t;

constexpr Bitboard kBoardMask = (Bitboard{1} << kCellCount) - Bitboard{1};
constexpr Bitboard kPositionKeySideToMoveBit = Bitboard{1} << kCellCount;

enum class Player : std::uint8_t {
  kOne = 0,
  kTwo = 1,
};

enum class Cell : std::uint8_t {
  kEmpty = 0,
  kPlayerOne,
  kPlayerTwo,
};

struct Square {
  int row = 0;
  int col = 0;

  friend constexpr bool operator==(const Square&, const Square&) = default;
};

struct ScoreByPlayer {
  Score player_one = 0;
  Score player_two = 0;
};

struct PositionKey {
  Bitboard low = 0;
  Bitboard high = 0;

  friend constexpr bool operator==(const PositionKey&, const PositionKey&) = default;
};

struct MoveUndo {
  Player player = Player::kOne;
  std::uint8_t move_index = 0;
  PositionHash previous_hash = 0;
  Score previous_score = 0;
  Bitboard previous_pieces_in_lines = 0;
  // The mover's runs of two or more pieces that pass through the move, including the move.
  Bitboard lines_through_move = 0;
};

[[nodiscard]] constexpr Player opponent(Player player) noexcept {
  return player == Player::kOne ? Player::kTwo : Player::kOne;
}

[[nodiscard]] constexpr int player_index(Player player) noexcept {
  return player == Player::kOne ? 0 : 1;
}

[[nodiscard]] constexpr bool is_valid(Square square) noexcept {
  return square.row >= 0 && square.row < kBoardSize && square.col >= 0 && square.col < kBoardSize;
}

[[nodiscard]] constexpr int square_index(Square square) noexcept {
  return square.row * kBoardSize + square.col;
}

[[nodiscard]] constexpr Square square_from_index(int index) noexcept {
  return Square{index / kBoardSize, index % kBoardSize};
}

[[nodiscard]] constexpr Bitboard square_bit(Square square) noexcept {
  return is_valid(square) ? Bitboard{1} << square_index(square) : Bitboard{0};
}

[[nodiscard]] constexpr PositionKey make_position_key(Bitboard player_one, Bitboard player_two,
                                                      Player side_to_move) noexcept {
  return PositionKey{
      .low = player_one & kBoardMask,
      .high = (player_two & kBoardMask) |
              (side_to_move == Player::kTwo ? kPositionKeySideToMoveBit : Bitboard{0}),
  };
}

[[nodiscard]] constexpr Bitboard position_key_bits(PositionKey key, Player player) noexcept {
  return player == Player::kOne ? key.low & kBoardMask : key.high & kBoardMask;
}

[[nodiscard]] constexpr Player position_key_side_to_move(PositionKey key) noexcept {
  return (key.high & kPositionKeySideToMoveBit) != 0 ? Player::kTwo : Player::kOne;
}

class Board final {
 public:
  constexpr Board() noexcept = default;

  [[nodiscard]] Bitboard bits(Player player) const noexcept;
  [[nodiscard]] Bitboard occupied() const noexcept;
  [[nodiscard]] Bitboard empty_squares() const noexcept;
  [[nodiscard]] Cell cell_at(Square square) const noexcept;
  [[nodiscard]] bool can_place(Square square) const noexcept;
  [[nodiscard]] bool is_empty(Square square) const noexcept;
  [[nodiscard]] bool is_full() const noexcept;
  [[nodiscard]] int piece_count() const noexcept;
  [[nodiscard]] int empty_count() const noexcept;

  [[nodiscard]] bool place(Player player, Square square) noexcept;
  [[nodiscard]] bool remove(Player player, Square square) noexcept;

 private:
  friend class Position;

  void place_unchecked(Player player, int move_index) noexcept;
  void remove_unchecked(Player player, int move_index) noexcept;

  std::array<Bitboard, 2> pieces_{};
};

class Position final {
 public:
  constexpr Position() noexcept = default;

  [[nodiscard]] const Board& board() const noexcept;
  [[nodiscard]] Player side_to_move() const noexcept;
  [[nodiscard]] int ply() const noexcept;
  [[nodiscard]] Bitboard legal_moves() const noexcept;
  [[nodiscard]] Score score(Player player) const noexcept;
  // Returns the score gained if player occupies square, or nullopt unless square is legal and
  // empty. The query does not change the position and player need not be the side to move.
  [[nodiscard]] std::optional<Score> score_gain(Player player, Square square) const noexcept;
  // Hot-path equivalent of score_gain() for callers that already know square is legal and empty.
  [[nodiscard]] Score score_gain_unchecked(Player player, Square square) const noexcept;
  // Index-based hot path for bitboard callers. move_index must name a legal empty square.
  [[nodiscard]] Score score_gain_unchecked(Player player, int move_index) const noexcept;
  // Calculates both players' gains together, sharing line-coordinate work between them.
  [[nodiscard]] ScoreByPlayer score_gains_unchecked(int move_index) const noexcept;
  [[nodiscard]] ScoreByPlayer scores() const noexcept;
  [[nodiscard]] PositionKey key() const noexcept;
  [[nodiscard]] PositionHash hash() const noexcept;
  [[nodiscard]] bool is_full() const noexcept;

  [[nodiscard]] bool play(Square square) noexcept;
  [[nodiscard]] bool make_move(Square square, MoveUndo& undo) noexcept;
  void make_move_unchecked(int move_index, MoveUndo& undo) noexcept;
  void unmake_move(const MoveUndo& undo) noexcept;

 private:
  Board board_;
  Player side_to_move_ = Player::kOne;
  PositionHash hash_ = 0;
  int ply_ = 0;
  ScoreByPlayer scores_{};
  std::array<Bitboard, 2> pieces_in_lines_{};
  // A base-three digit per cell encodes empty, unscored piece, or globally-scored piece. The
  // compact line state directly indexes score-gain tables that stay in L1 cache.
  std::array<std::array<std::array<std::uint16_t, 2 * kBoardSize - 1>, 4>, 2> line_states_{};
};

struct GameResult {
  ScoreByPlayer scores;
  // Empty for a draw.
  std::optional<Player> winner;
};

[[nodiscard]] Score score(const Board& board, Player player) noexcept;
[[nodiscard]] ScoreByPlayer score(const Board& board) noexcept;
// The score of one player's pieces from their bitboard alone, as score(board, player) gives it for
// a board where that player holds exactly these pieces.
[[nodiscard]] Score score_of_pieces(Bitboard pieces) noexcept;
[[nodiscard]] PositionHash position_key_hash(PositionKey key) noexcept;
[[nodiscard]] PositionHash update_position_hash(PositionHash hash, Player player,
                                                Square square) noexcept;
[[nodiscard]] PositionHash update_position_hash(PositionHash hash, Player player,
                                                int move_index) noexcept;
// The player with more half-points once Player 2's handicap is added, or none, a draw, when they
// are equal.
[[nodiscard]] std::optional<Player> winner_after_handicap(
    ScoreByPlayer scores, int handicap_half_points = kStandardHandicapHalfPoints) noexcept;
// A full board's result at the standard handicap.
[[nodiscard]] std::optional<GameResult> result_if_full(const Board& board) noexcept;
[[nodiscard]] std::optional<GameResult> result_if_full(const Position& position) noexcept;

}  // namespace poe2

#endif  // POE2_BOARD_HPP
