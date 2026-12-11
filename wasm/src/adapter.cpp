#include "poe2/wasm/adapter.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <utility>

#include "poe2/solved/built_in_table.hpp"
#include "poe2/solved/rules.hpp"
#include "poe2/transposition_table.hpp"
#include "poe2/wasm/version.hpp"

namespace poe2::wasm {

namespace {

constexpr int kLargestFullBoardMultiPv = 5;
// The 3x3 table holds every position, so the search beside it never runs and gets the least
// memory a search can have.
constexpr std::size_t kSmallestBoardSearchBytes = 0;

[[nodiscard]] int handicap_half_points(const AnalysisRequest& request, int board_size) noexcept {
  return request.handicap_half_points.value_or(default_handicap_half_points(board_size));
}

[[nodiscard]] AnalysisError make_error(AnalysisErrorCode code, std::string message,
                                       std::optional<AnalysisErrorField> field = std::nullopt) {
  return AnalysisError{
      .code = code,
      .message = std::move(message),
      .field = field,
  };
}

[[nodiscard]] AnalysisError malformed_move_error(std::size_t index, const std::string& move,
                                                 int board_size) {
  AnalysisError error =
      make_error(AnalysisErrorCode::kMalformedHistoryMove,
                 "history move is not valid " + square_range(board_size) + " notation",
                 AnalysisErrorField::kMoves);
  error.move_index = index;
  error.move = move;
  return error;
}

[[nodiscard]] AnalysisError illegal_move_error(std::size_t index, const std::string& move,
                                               std::optional<MoveError> reason) {
  AnalysisError error = make_error(AnalysisErrorCode::kIllegalHistoryMove,
                                   "history move is illegal in the reconstructed position",
                                   AnalysisErrorField::kMoves);
  error.move_index = index;
  error.move = move;
  error.reason = reason;
  return error;
}

[[nodiscard]] AnalysisError terminal_position_error() {
  return make_error(AnalysisErrorCode::kTerminalPosition,
                    "the reconstructed position has no legal move", AnalysisErrorField::kMoves);
}

// What a request may ask of a board of this size, apart from the moves themselves.
[[nodiscard]] std::optional<AnalysisError> limits_error(const AnalysisRequest& request,
                                                        int board_size) {
  const int handicap = handicap_half_points(request, board_size);
  if (handicap < 0 || handicap > kLargestHandicapHalfPoints) {
    return make_error(AnalysisErrorCode::kInvalidHandicap,
                      "handicapHalfPoints must be an integer from 0 through " +
                          std::to_string(kLargestHandicapHalfPoints),
                      AnalysisErrorField::kHandicapHalfPoints);
  }
  const int cell_count = board_size * board_size;
  if (request.moves.size() > static_cast<std::size_t>(cell_count)) {
    return make_error(AnalysisErrorCode::kInvalidHistory,
                      "moves cannot contain more than " + std::to_string(cell_count) + " entries",
                      AnalysisErrorField::kMoves);
  }
  if (request.search_time_ms <= 0) {
    return make_error(AnalysisErrorCode::kInvalidSearchTime,
                      "searchTimeMs must be a positive integer", AnalysisErrorField::kSearchTimeMs);
  }
  // The depth limit has one range on every board; a solved board accepts it and ignores it.
  if (request.max_depth.has_value() &&
      (*request.max_depth <= 0 || *request.max_depth > kCellCount)) {
    return make_error(AnalysisErrorCode::kInvalidMaxDepth,
                      "maxDepth must be an integer from 1 through 49",
                      AnalysisErrorField::kMaxDepth);
  }
  if (request.max_nodes.has_value() &&
      (*request.max_nodes == 0 || *request.max_nodes > kLargestMaxNodes)) {
    return make_error(
        AnalysisErrorCode::kInvalidMaxNodes,
        "maxNodes must be an integer from 1 through " + std::to_string(kLargestMaxNodes),
        AnalysisErrorField::kMaxNodes);
  }
  if (request.multi_pv < 1 || request.multi_pv > largest_multi_pv(board_size)) {
    return make_error(
        AnalysisErrorCode::kInvalidMultiPv,
        "multiPv must be an integer from 1 through " + std::to_string(largest_multi_pv(board_size)),
        AnalysisErrorField::kMultiPv);
  }
  return std::nullopt;
}

[[nodiscard]] std::vector<std::string> format_moves(const std::vector<Move>& moves) {
  std::vector<std::string> formatted;
  formatted.reserve(moves.size());
  for (const Move move : moves) {
    formatted.push_back(format_move(move));
  }
  return formatted;
}

void set_best_line_aliases(AnalysisSuccess& success) {
  const AnalysisLine& best = success.lines.front();
  success.best_move = best.move;
  success.evaluation_half_points = best.evaluation_half_points;
  success.principal_variation = best.principal_variation;
  success.exact = best.exact;
}

// The search scores a position with the standard handicap taken off Player 1.
[[nodiscard]] AnalysisSuccess make_success(const minimax::AnalysisResult& result,
                                           Player root_player, int handicap_half_points) {
  AnalysisSuccess success{
      .completed_depth = result.completed_depth,
      .nodes = result.nodes,
  };
  const Score handicap_shift = kPlayerTwoHandicapHalfPoints - handicap_half_points;
  success.lines.reserve(result.lines.size());
  for (const minimax::AnalysisLine& source : result.lines) {
    const Score player_one_score = root_player == Player::kOne ? source.score : -source.score;
    success.lines.push_back(AnalysisLine{
        .rank = source.rank,
        .move = format_move(source.move),
        .equivalent_moves = format_moves(source.equivalent_moves),
        .evaluation_half_points = player_one_score + handicap_shift,
        .principal_variation = format_moves(source.principal_variation),
        .exact = result.exact,
    });
  }

  if (!success.lines.empty()) {
    set_best_line_aliases(success);
  }
  return success;
}

template <int N>
[[nodiscard]] std::string format_square(int square) {
  return format_move(Move{.square = Square{square / N, square % N}});
}

template <int N>
[[nodiscard]] std::vector<std::string> format_squares(const std::vector<int>& squares) {
  std::vector<std::string> formatted;
  formatted.reserve(squares.size());
  for (const int square : squares) {
    formatted.push_back(format_square<N>(square));
  }
  return formatted;
}

template <int N>
[[nodiscard]] std::optional<int> parse_square(std::string_view text) {
  const std::optional<Move> move = parse_move(text);
  if (!move.has_value() || move->square.row >= N || move->square.col >= N) {
    return std::nullopt;
  }
  return move->square.row * N + move->square.col;
}

template <int N>
[[nodiscard]] AnalysisSuccess make_solved_success(const solved::Analysis& analysis,
                                                  const solved::Position& position,
                                                  const AnalysisRequest& request) {
  const bool player_one_to_move = position.side_to_move() == 0;
  AnalysisSuccess success{
      .completed_depth = solved::Rules<N>::kCellCount - position.ply(),
      .nodes = analysis.nodes,
  };
  const std::size_t line_count =
      std::min(analysis.lines.size(), static_cast<std::size_t>(request.multi_pv));
  success.lines.reserve(line_count);
  for (std::size_t index = 0; index < line_count; ++index) {
    const solved::Line& source = analysis.lines[index];
    const int player_one_margin = player_one_to_move ? source.margin : -source.margin;
    success.lines.push_back(AnalysisLine{
        .rank = static_cast<int>(index) + 1,
        .move = format_square<N>(source.square),
        .equivalent_moves = format_squares<N>(source.equivalent_squares),
        .evaluation_half_points = 2 * player_one_margin - handicap_half_points(request, N),
        .principal_variation = format_squares<N>(source.best_line),
        .exact = true,
    });
  }
  set_best_line_aliases(success);
  return success;
}

[[nodiscard]] AnalysisError unsupported_board_size_error(int board_size) {
  if (board_size != kBoardSize && board_size != kSolvedBoardSize &&
      board_size != kSmallestBoardSize) {
    return make_error(AnalysisErrorCode::kUnsupportedBoardSize, "boardSize must be 3, 5, or 7",
                      AnalysisErrorField::kBoardSize);
  }
  const std::string board = std::to_string(board_size) + "x" + std::to_string(board_size);
  return make_error(AnalysisErrorCode::kUnsupportedBoardSize,
                    "this engine was created without the " + board + " board",
                    AnalysisErrorField::kBoardSize);
}

[[nodiscard]] AnalysisResponse analyze_full_board(minimax::Search& search,
                                                  const AnalysisRequest& request,
                                                  const AnalysisProgressSink& progress) {
  if (std::optional<AnalysisError> error = limits_error(request, kBoardSize); error.has_value()) {
    return std::move(*error);
  }

  Position position;
  for (std::size_t index = 0; index < request.moves.size(); ++index) {
    const std::string& move_text = request.moves[index];
    const std::optional<Move> move = parse_move(move_text);
    if (!move.has_value()) {
      return malformed_move_error(index, move_text, kBoardSize);
    }

    const MoveResult move_result = apply_move(position, *move);
    if (!move_result.accepted) {
      return illegal_move_error(index, move_text, move_result.error);
    }
  }

  if (position.is_full()) {
    return terminal_position_error();
  }

  const Player root_player = position.side_to_move();
  const int handicap = handicap_half_points(request, kBoardSize);
  const engine::EngineLimits limits{
      .depth = request.max_depth,
      .move_time = std::chrono::milliseconds{request.search_time_ms},
      .nodes = request.max_nodes,
  };
  minimax::AnalysisProgressSink search_progress;
  if (progress) {
    search_progress = [&progress, root_player, handicap](const minimax::AnalysisResult& update) {
      progress(make_success(update, root_player, handicap));
    };
  }
  const minimax::AnalysisResult result =
      search.analyze(position, limits, request.multi_pv, search_progress);
  AnalysisSuccess success = make_success(result, root_player, handicap);
  if (success.lines.empty() || success.completed_depth <= 0) {
    if (request.max_nodes.has_value() && success.nodes >= *request.max_nodes) {
      return make_error(AnalysisErrorCode::kSearchIncomplete,
                        "maxNodes was reached before depth 1 completed");
    }
    return make_error(AnalysisErrorCode::kSearchIncomplete,
                      "search time expired before depth 1 completed");
  }

  if (success.best_move.empty() || success.principal_variation.empty()) {
    return make_error(AnalysisErrorCode::kSearchIncomplete,
                      "the completed search did not return a legal principal variation");
  }
  return success;
}

}  // namespace

Analyzer::Analyzer(std::size_t hash_bytes, std::shared_ptr<const minimax::Net> net)
    : Analyzer(AnalyzerOptions{.hash_bytes = hash_bytes, .net = std::move(net)}) {}

Analyzer::Analyzer(AnalyzerOptions options) : net_(std::move(options.net)) {
  if (options.full_board) {
    search_.emplace(minimax::SearchOptions{
        .hash_bytes = options.hash_bytes,
        .use_symmetry = true,
        .evaluator = minimax::Evaluator::kPatternGain,
        .net = net_,
        .threads = options.threads,
    });
  }
  if (options.solved_table != nullptr) {
    solved_.emplace(std::move(options.solved_table), options.solved_search_bytes);
  }
  if (options.smallest_board) {
    smallest_.emplace(solved::built_in_3x3_table(), kSmallestBoardSearchBytes);
  }
}

AnalysisResponse Analyzer::analyze(const AnalysisRequest& request,
                                   const AnalysisProgressSink& progress) {
  if (request.board_size == kBoardSize && search_.has_value()) {
    return analyze_full_board(*search_, request, progress);
  }
  if (request.board_size == kSolvedBoardSize && solved_.has_value()) {
    return analyze_solved(*solved_, request, progress);
  }
  if (request.board_size == kSmallestBoardSize && smallest_.has_value()) {
    return analyze_solved(*smallest_, request, progress);
  }
  return unsupported_board_size_error(request.board_size);
}

void Analyzer::new_game() noexcept {
  if (search_.has_value()) {
    search_->new_game();
  }
  if (solved_.has_value()) {
    solved_->new_game();
  }
  if (smallest_.has_value()) {
    smallest_->new_game();
  }
}

std::optional<AnalysisError> Analyzer::board_size_error(int board_size) const {
  const std::vector<int> sizes = board_sizes();
  if (std::ranges::find(sizes, board_size) != sizes.end()) {
    return std::nullopt;
  }
  return unsupported_board_size_error(board_size);
}

template <int N>
AnalysisResponse analyze_solved(solved::Analyzer<N>& analyzer, const AnalysisRequest& request,
                                const AnalysisProgressSink& progress) {
  if (std::optional<AnalysisError> error = limits_error(request, N); error.has_value()) {
    return std::move(*error);
  }

  const solved::Rules<N>& rules = solved::Rules<N>::instance();
  solved::Position position;
  for (std::size_t index = 0; index < request.moves.size(); ++index) {
    const std::string& move_text = request.moves[index];
    const std::optional<int> square = parse_square<N>(move_text);
    if (!square.has_value()) {
      return malformed_move_error(index, move_text, N);
    }
    if ((position.occupied() & (solved::Stones{1} << *square)) != 0) {
      return illegal_move_error(index, move_text, MoveError::kOccupied);
    }
    position = rules.play(position, *square);
  }

  if (position.ply() == solved::Rules<N>::kCellCount) {
    return terminal_position_error();
  }

  AnalysisSuccess success;
  const solved::Analysis analysis = analyzer.analyze(position, [&](const solved::Analysis& known) {
    success = make_solved_success<N>(known, position, request);
    if (progress) {
      progress(success);
    }
  });
  success.lines.front().principal_variation = format_squares<N>(analysis.lines.front().best_line);
  success.principal_variation = success.lines.front().principal_variation;
  return success;
}

template AnalysisResponse analyze_solved<3>(solved::Analyzer<3>&, const AnalysisRequest&,
                                            const AnalysisProgressSink&);
template AnalysisResponse analyze_solved<4>(solved::Analyzer<4>&, const AnalysisRequest&,
                                            const AnalysisProgressSink&);
template AnalysisResponse analyze_solved<5>(solved::Analyzer<5>&, const AnalysisRequest&,
                                            const AnalysisProgressSink&);

std::vector<int> Analyzer::board_sizes() const {
  std::vector<int> sizes;
  if (smallest_.has_value()) {
    sizes.push_back(kSmallestBoardSize);
  }
  if (solved_.has_value()) {
    sizes.push_back(kSolvedBoardSize);
  }
  if (search_.has_value()) {
    sizes.push_back(kBoardSize);
  }
  return sizes;
}

std::size_t search_table_bytes(const AnalyzerOptions& options) noexcept {
  const std::size_t full_board_bytes =
      options.full_board ? TranspositionTable::storage_bytes_for(options.hash_bytes) : 0;
  const std::size_t solved_board_bytes =
      options.solved_table != nullptr ? options.solved_search_bytes : 0;
  return full_board_bytes + solved_board_bytes;
}

std::size_t Analyzer::hash_storage_bytes() const noexcept {
  return search_.has_value() ? search_->transposition_table().storage_bytes() : 0;
}

int Analyzer::threads() const noexcept { return search_.has_value() ? search_->threads() : 1; }

const minimax::Net& Analyzer::net() const noexcept {
  return net_ != nullptr ? *net_ : *minimax::default_net();
}

int largest_multi_pv(int board_size) noexcept {
  return board_size == kBoardSize ? kLargestFullBoardMultiPv : board_size * board_size;
}

int default_handicap_half_points(int board_size) noexcept {
  switch (board_size) {
    case 3:
      return 14;
    case 4:
      return 0;
    case 5:
      return 16;
    default:
      return kPlayerTwoHandicapHalfPoints;
  }
}

std::string square_range(int board_size) {
  const Square last{board_size - 1, board_size - 1};
  return "a1-" + format_move(Move{.square = last});
}

std::string_view analysis_error_code_name(AnalysisErrorCode code) noexcept {
  switch (code) {
    case AnalysisErrorCode::kInvalidRequest:
      return "invalid_request";
    case AnalysisErrorCode::kInvalidHistory:
      return "invalid_history";
    case AnalysisErrorCode::kMalformedHistoryMove:
      return "malformed_history_move";
    case AnalysisErrorCode::kIllegalHistoryMove:
      return "illegal_history_move";
    case AnalysisErrorCode::kInvalidSearchTime:
      return "invalid_search_time";
    case AnalysisErrorCode::kInvalidMaxDepth:
      return "invalid_max_depth";
    case AnalysisErrorCode::kInvalidMultiPv:
      return "invalid_multi_pv";
    case AnalysisErrorCode::kTerminalPosition:
      return "terminal_position";
    case AnalysisErrorCode::kSearchIncomplete:
      return "search_incomplete";
    case AnalysisErrorCode::kUnsupportedBoardSize:
      return "unsupported_board_size";
    case AnalysisErrorCode::kInvalidHandicap:
      return "invalid_handicap";
    case AnalysisErrorCode::kInvalidMaxNodes:
      return "invalid_max_nodes";
  }
  return "invalid_request";
}

std::string_view analysis_error_field_name(AnalysisErrorField field) noexcept {
  switch (field) {
    case AnalysisErrorField::kRequest:
      return "request";
    case AnalysisErrorField::kMoves:
      return "moves";
    case AnalysisErrorField::kSearchTimeMs:
      return "searchTimeMs";
    case AnalysisErrorField::kMaxDepth:
      return "maxDepth";
    case AnalysisErrorField::kMultiPv:
      return "multiPv";
    case AnalysisErrorField::kBoardSize:
      return "boardSize";
    case AnalysisErrorField::kHandicapHalfPoints:
      return "handicapHalfPoints";
    case AnalysisErrorField::kMaxNodes:
      return "maxNodes";
  }
  return "request";
}

std::string_view engine_version() noexcept { return kEngineVersion; }

}  // namespace poe2::wasm
