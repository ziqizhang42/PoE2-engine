#ifndef POE2_MCTS_NET_HPP
#define POE2_MCTS_NET_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/board.hpp"
#include "poe2/minimax/net.hpp"

// MCTS's own nets: a policy over the moves and a value, read by PUCT (docs/mcts.md, Nets). They
// share minimax's file container, names, and IDs, and are refused by minimax.
namespace poe2::mcts {

inline constexpr std::string_view kMctsV0Design = "mcts-v0";

// The squares of the board fall into 10 classes under its turns and mirrors.
inline constexpr std::size_t kSquareClassCount = 10;
// mcts-v0's policy changes with the phase of the game: plies 0-6, 7-13, ..., 42-48.
inline constexpr int kPliesPerPhase = 7;
inline constexpr std::size_t kPhaseCount = 7;
// The value has weights for each ply at which a move is left to make, 0 through 48.
inline constexpr std::size_t kValuePlyCount = kCellCount;
// A logit counts 2^-10: a weight of 1024 adds 1 to a logit.
inline constexpr int kLogitFractionalBits = 10;
inline constexpr double kLogitScale = 1 << kLogitFractionalBits;
// Keeps every logit well inside 32 bits (see net.cpp).
inline constexpr std::int32_t kMaximumValueIntercept = std::int32_t{1} << 24;

// The class of each square, numbered in the order the classes first appear by square index: a1
// is class 0, b1 class 1, and so on.
[[nodiscard]] const std::array<std::uint8_t, kCellCount>& square_classes() noexcept;

[[nodiscard]] constexpr std::size_t phase_of_ply(int ply) noexcept {
  return static_cast<std::size_t>(ply / kPliesPerPhase);
}

// Every learned value of design mcts-v0, in file order.
struct MctsV0Parameters {
  // [phase * kSquareClassCount + class].
  std::array<std::int16_t, kPhaseCount * kSquareClassCount> square_class{};
  // Per phase, times the points the side to move would gain on the square.
  std::array<std::int16_t, kPhaseCount> own_gain{};
  // Per phase, times the points the opponent would gain on the square.
  std::array<std::int16_t, kPhaseCount> opponent_gain{};
  // Per ply.
  std::array<std::int32_t, kValuePlyCount> value_intercept{};
  // Per ply, times the side to move's margin in half-points after the handicap.
  std::array<std::int16_t, kValuePlyCount> value_slope{};

  friend bool operator==(const MctsV0Parameters&, const MctsV0Parameters&) = default;
};

// A net's integer outputs for one position that is not over, all in units of 2^-10.
struct NetOutput {
  // The logit of each legal move; other squares hold 0.
  std::array<std::int32_t, kCellCount> policy_logits{};
  // The logit of the side to move's chance of winning.
  std::int32_t value_logit = 0;

  friend bool operator==(const NetOutput&, const NetOutput&) = default;
};

class MctsNet final {
 public:
  MctsNet(std::string sha256, minimax::NetMetadata metadata, const MctsV0Parameters& parameters);

  [[nodiscard]] std::string_view design() const noexcept { return kMctsV0Design; }
  [[nodiscard]] std::string_view sha256() const noexcept { return sha256_; }
  // The first 12 hex digits of the file's SHA-256.
  [[nodiscard]] std::string_view id() const noexcept {
    return std::string_view{sha256_}.substr(0, 12);
  }
  [[nodiscard]] std::string_view name() const noexcept;
  [[nodiscard]] std::string_view metadata_value(std::string_view key) const noexcept;
  [[nodiscard]] const minimax::NetMetadata& metadata() const noexcept { return metadata_; }
  [[nodiscard]] const MctsV0Parameters& parameters() const noexcept { return parameters_; }

  // Evaluates positions[i] into outputs[i]. Every position must have a legal move. A search
  // passes one position at a time; a net that runs faster on many at once can take more without
  // the search's interface changing.
  void evaluate(std::span<const Position> positions, std::span<NetOutput> outputs) const;

 private:
  std::string sha256_;
  minimax::NetMetadata metadata_;
  MctsV0Parameters parameters_;
};

// The side to move's margin in half-points after Player 2's handicap: the value's input.
[[nodiscard]] Score side_to_move_margin(const Position& position) noexcept;

// The prior of each legal move, the softmax of the policy logits over the legal moves; 0 for
// every other square.
[[nodiscard]] std::array<float, kCellCount> policy_priors(const NetOutput& output,
                                                          Bitboard legal_moves) noexcept;
// The side to move's chance of winning, the logistic function of the value logit.
[[nodiscard]] double value_win_chance(std::int32_t value_logit) noexcept;

[[nodiscard]] std::span<const std::string_view> supported_mcts_net_designs() noexcept;
[[nodiscard]] bool is_mcts_net_design(std::string_view design) noexcept;

// As minimax's try_parse_net, for MCTS designs.
[[nodiscard]] std::expected<std::shared_ptr<const MctsNet>, std::string> try_parse_mcts_net(
    std::span<const std::uint8_t> bytes);
// Throws minimax::NetError with the reason.
[[nodiscard]] std::shared_ptr<const MctsNet> parse_mcts_net(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::vector<std::uint8_t> serialize_mcts_net(const minimax::NetMetadata& metadata,
                                                           const MctsV0Parameters& parameters);

// A net file of either engine's designs.
struct LoadedNet {
  std::shared_ptr<const minimax::Net> minimax;
  std::shared_ptr<const MctsNet> mcts;
};

// Loads a net of any design this engine runs, minimax's or its own, or throws minimax::NetError
// naming the file and the reason.
[[nodiscard]] LoadedNet load_any_net_file(const std::filesystem::path& path);

}  // namespace poe2::mcts

#endif  // POE2_MCTS_NET_HPP
