#ifndef POE2_WASM_ADAPTER_HPP
#define POE2_WASM_ADAPTER_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "poe2/board.hpp"
#include "poe2/mcts/net.hpp"
#include "poe2/mcts/search.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/minimax/search.hpp"
#include "poe2/move.hpp"
#include "poe2/solved/analysis.hpp"
#include "poe2/solved/table.hpp"

namespace poe2::wasm {

inline constexpr int kApiVersion = 1;
inline constexpr std::size_t kDefaultHashBytes = minimax::kDefaultHashBytes;
// Positions with 8 stones, the slowest the table leaves to search, gain nothing from more;
// 8 MiB makes the slowest of them half again as slow.
inline constexpr std::size_t kDefaultSolvedSearchBytes = std::size_t{32} * minimax::kMebibyte;
// The board that is analyzed exactly, from a table of its early positions.
inline constexpr int kSolvedBoardSize = 5;
// The board that is analyzed exactly from the table of the whole game built into the engine.
inline constexpr int kSmallestBoardSize = 3;
inline constexpr int kLargestHandicapHalfPoints = 1000;
// JavaScript's largest safe integer, Number.MAX_SAFE_INTEGER.
inline constexpr std::uint64_t kLargestMaxNodes = (std::uint64_t{1} << 53U) - 1;

enum class AnalysisErrorCode : std::uint8_t {
  kInvalidRequest = 0,
  kInvalidHistory,
  kMalformedHistoryMove,
  kIllegalHistoryMove,
  kInvalidSearchTime,
  kInvalidMaxDepth,
  kInvalidMultiPv,
  kTerminalPosition,
  kSearchIncomplete,
  kUnsupportedBoardSize,
  kInvalidHandicap,
  kInvalidMaxNodes,
  kInvalidStopId,
};

enum class AnalysisErrorField : std::uint8_t {
  kRequest = 0,
  kMoves,
  kSearchTimeMs,
  kMaxDepth,
  kMultiPv,
  kBoardSize,
  kHandicapHalfPoints,
  kMaxNodes,
  kStopId,
};

// The search that analyzes the 7x7 board.
enum class SearchKind : std::uint8_t {
  kMinimax = 0,
  // Monte Carlo tree search (docs/mcts.md), as MctsEvaluator chooses.
  kMcts,
};

[[nodiscard]] std::string_view search_kind_name(SearchKind kind) noexcept;

// How MCTS judges a position.
enum class MctsEvaluator : std::uint8_t {
  // PUCT with an MCTS net's priors and values, the native poe2_mcts's defaults.
  kPolicyValue = 0,
  // UCB1 with random playouts, the native defaults through 0.16.0.
  kRandomPlayouts,
};

[[nodiscard]] std::string_view mcts_evaluator_name(MctsEvaluator evaluator) noexcept;

struct AnalysisRequest {
  std::vector<std::string> moves;
  // Required unless max_nodes is given.
  std::optional<int> search_time_ms;
  std::optional<int> max_depth;
  // The 7x7 search stops after this many positions. It then runs on one thread, so a new engine
  // returns the same result for it every time.
  std::optional<std::uint64_t> max_nodes;
  int multi_pv = 1;
  int board_size = kBoardSize;
  // What Player 2 starts with, default_handicap_half_points() of the board when it is not given.
  // It shifts every evaluation and changes no move.
  std::optional<int> handicap_half_points;
  // The 7x7 search runs while the analyzer's stop word holds this value, and once it does not,
  // stops as when its time runs out (Analyzer::stop_word). The solved boards do not read it.
  std::optional<std::int32_t> stop_id;
};

struct AnalysisError {
  AnalysisErrorCode code = AnalysisErrorCode::kInvalidRequest;
  std::string message;
  std::optional<AnalysisErrorField> field;
  std::optional<std::size_t> move_index;
  std::optional<std::string> move;
  std::optional<MoveError> reason;
};

struct AnalysisLine {
  int rank = 0;
  std::string move;
  std::vector<std::string> equivalent_moves;
  // None from MCTS with a net, whose values are chances of winning, not margins.
  std::optional<Score> evaluation_half_points = 0;
  std::vector<std::string> principal_variation;
  // Whether the evaluation is the result of perfect play rather than an estimate.
  bool exact = false;
  // MCTS's simulations through the move, Player 1's mean result of them, a win 1 and a draw
  // half, and the share of them that drew; the other searches have none.
  std::optional<std::uint64_t> visits;
  std::optional<double> win_rate;
  std::optional<double> draw_rate;

  friend bool operator==(const AnalysisLine&, const AnalysisLine&) = default;
};

struct AnalysisSuccess {
  std::string best_move;
  // The first line's.
  std::optional<Score> evaluation_half_points = 0;
  std::vector<std::string> principal_variation;
  std::vector<AnalysisLine> lines;
  // The last depth the search completed, a whole number. With MCTS, the average depth of its
  // simulations in the tree, rounded down to two decimals, as the native engine's info lines give
  // it.
  double completed_depth = 0.0;
  // MCTS's deepest simulation in the tree; the other searches have none.
  std::optional<int> selective_depth;
  std::uint64_t nodes = 0;
  bool exact = false;

  friend bool operator==(const AnalysisSuccess&, const AnalysisSuccess&) = default;
};

using AnalysisResponse = std::variant<AnalysisSuccess, AnalysisError>;
using AnalysisProgressSink = std::function<void(const AnalysisSuccess&)>;

struct AnalyzerOptions {
  std::size_t hash_bytes = kDefaultHashBytes;
  // A null net selects the built-in net.
  std::shared_ptr<const minimax::Net> net;
  // Whether the 7x7 board is analyzed. Its search takes `hash_bytes` only when it is.
  bool full_board = true;
  // Whether the 3x3 board is analyzed.
  bool smallest_board = false;
  // The 5x5 board is analyzed when its table is given.
  std::shared_ptr<const solved::Table<kSolvedBoardSize>> solved_table;
  std::size_t solved_search_bytes = kDefaultSolvedSearchBytes;
  // The threads that search each 7x7 position, from 1 through minimax::kMaximumSearchThreads.
  int threads = 1;
  // With MCTS, `hash_bytes` is the most its tree may take, `mcts_evaluator` and `mcts_net` are
  // read, and `net` and `evaluator` are not.
  SearchKind search = SearchKind::kMinimax;
  // How minimax judges a 7x7 position at the end of a line: kPatternGain with `net`, or
  // kTwoPlyClosure, the evaluator of the engine before nets, which reads no net.
  minimax::Evaluator evaluator = minimax::Evaluator::kPatternGain;
  MctsEvaluator mcts_evaluator = MctsEvaluator::kPolicyValue;
  // The net of kPolicyValue; null selects MCTS's built-in net.
  std::shared_ptr<const mcts::MctsNet> mcts_net;
};

class Analyzer final {
 public:
  // A null net selects the built-in net.
  explicit Analyzer(std::size_t hash_bytes = kDefaultHashBytes,
                    std::shared_ptr<const minimax::Net> net = nullptr);
  explicit Analyzer(AnalyzerOptions options);

  [[nodiscard]] AnalysisResponse analyze(const AnalysisRequest& request,
                                         const AnalysisProgressSink& progress = {});
  // Forgets what earlier analyses searched: the next request returns what it returns on a new
  // analyzer with the same options.
  void new_game() noexcept;
  // The board sizes this analyzer answers for, in increasing order.
  [[nodiscard]] std::vector<int> board_sizes() const;
  // Why a request for this board size is refused, when it is.
  [[nodiscard]] std::optional<AnalysisError> board_size_error(int board_size) const;
  [[nodiscard]] std::size_t hash_storage_bytes() const noexcept;
  // The threads that search each 7x7 position: 1 when the analyzer has no 7x7 board.
  [[nodiscard]] int threads() const noexcept;
  [[nodiscard]] const minimax::Net& net() const noexcept;
  // The search the analyzer was created with, whether or not it analyzes the 7x7 board.
  [[nodiscard]] SearchKind search_kind() const noexcept;
  // The evaluator the analyzer was created with, which only minimax reads.
  [[nodiscard]] minimax::Evaluator evaluator() const noexcept;
  [[nodiscard]] MctsEvaluator mcts_evaluator() const noexcept;
  // The net MCTS analyzes with, or with random playouts the one it would: the given one or the
  // built-in one.
  [[nodiscard]] const mcts::MctsNet& mcts_net() const noexcept;
  // The word a request's stop_id is compared with. The analyzer never writes it: whoever stops
  // its analyses does, from another thread.
  [[nodiscard]] std::atomic<std::int32_t>& stop_word() noexcept;

 private:
  std::atomic<std::int32_t> stop_word_{0};
  SearchKind search_kind_ = SearchKind::kMinimax;
  minimax::Evaluator evaluator_ = minimax::Evaluator::kPatternGain;
  MctsEvaluator mcts_evaluator_ = MctsEvaluator::kPolicyValue;
  std::shared_ptr<const minimax::Net> net_;
  std::shared_ptr<const mcts::MctsNet> mcts_net_;
  std::optional<minimax::Search> search_;
  std::optional<mcts::Search> mcts_;
  std::optional<solved::Analyzer<kSolvedBoardSize>> solved_;
  std::optional<solved::Analyzer<kSmallestBoardSize>> smallest_;
};

// Answers a request for the solved N x N board; `request.board_size` is not read. Every
// evaluation is exact, `completed_depth` is the number of empty squares, and `nodes` counts the
// positions searched to find the evaluations: none when the table holds them. `progress` is
// called once, as soon as the evaluations are known. The result differs from that report only
// in carrying the first line's moves on to the end of the game.
template <int N>
[[nodiscard]] AnalysisResponse analyze_solved(solved::Analyzer<N>& analyzer,
                                              const AnalysisRequest& request,
                                              const AnalysisProgressSink& progress = {});

extern template AnalysisResponse analyze_solved<3>(solved::Analyzer<3>&, const AnalysisRequest&,
                                                   const AnalysisProgressSink&);
extern template AnalysisResponse analyze_solved<4>(solved::Analyzer<4>&, const AnalysisRequest&,
                                                   const AnalysisProgressSink&);
extern template AnalysisResponse analyze_solved<5>(solved::Analyzer<5>&, const AnalysisRequest&,
                                                   const AnalysisProgressSink&);

// The bytes an analyzer with these options allocates for the tables of its searches, which are
// most of the memory it takes.
[[nodiscard]] std::size_t search_table_bytes(const AnalyzerOptions& options) noexcept;

// The most lines a request may ask for: every move, except 5 for minimax on the 7x7 board, where
// each line costs it depth. MCTS searches the same whatever it reports.
[[nodiscard]] int largest_multi_pv(int board_size, SearchKind search) noexcept;
// What Player 2 starts with when a request does not say. On a solved board it is twice the value
// of the empty board (docs/solved-boards.md), so that perfect play draws; on the 7x7 board it is
// the game's 7 points, the best estimate of its value.
[[nodiscard]] int default_handicap_half_points(int board_size) noexcept;
// The squares of a board as the messages name them, for example "a1-g7".
[[nodiscard]] std::string square_range(int board_size);

[[nodiscard]] std::string_view analysis_error_code_name(AnalysisErrorCode code) noexcept;
[[nodiscard]] std::string_view analysis_error_field_name(AnalysisErrorField field) noexcept;
[[nodiscard]] std::string_view engine_version() noexcept;

}  // namespace poe2::wasm

#endif  // POE2_WASM_ADAPTER_HPP
