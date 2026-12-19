#include "poe2/wasm/adapter.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include "poe2/solved/built_in_table.hpp"
#include "poe2/solved/rules.hpp"
#include "poe2/symmetry.hpp"
#include "poe2/transposition_table.hpp"
#include "poe2/wasm/version.hpp"

namespace poe2::wasm {

namespace {

constexpr int kLargestMinimaxMultiPv = 5;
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
                                                        int board_size, int largest_lines) {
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
  if (request.search_time_ms.has_value() ? *request.search_time_ms <= 0
                                         : !request.max_nodes.has_value()) {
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
  if (request.multi_pv < 1 || request.multi_pv > largest_lines) {
    return make_error(AnalysisErrorCode::kInvalidMultiPv,
                      "multiPv must be an integer from 1 through " + std::to_string(largest_lines),
                      AnalysisErrorField::kMultiPv);
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<std::chrono::milliseconds> move_time(const AnalysisRequest& request) {
  if (!request.search_time_ms.has_value()) {
    return std::nullopt;
  }
  return std::chrono::milliseconds{*request.search_time_ms};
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
      .completed_depth = static_cast<double>(result.completed_depth),
      .nodes = result.nodes,
  };
  const Score handicap_shift = kReferenceHandicapHalfPoints - handicap_half_points;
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
      .completed_depth = static_cast<double>(solved::Rules<N>::kCellCount - position.ply()),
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

// The 7x7 position a request names, or what is wrong with the request.
[[nodiscard]] std::variant<Position, AnalysisError> full_board_position(
    const AnalysisRequest& request, SearchKind search) {
  if (std::optional<AnalysisError> error =
          limits_error(request, kBoardSize, largest_multi_pv(kBoardSize, search));
      error.has_value()) {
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
  return position;
}

[[nodiscard]] engine::EngineLimits full_board_limits(const AnalysisRequest& request,
                                                     const std::atomic<std::int32_t>& stop_word) {
  engine::EngineLimits limits{
      .depth = request.max_depth,
      .move_time = move_time(request),
      .nodes = request.max_nodes,
  };
  if (request.stop_id.has_value()) {
    limits.stop = engine::StopSignal{.word = &stop_word, .runs_while = *request.stop_id};
  }
  return limits;
}

[[nodiscard]] AnalysisResponse analyze_full_board(minimax::Search& search,
                                                  const AnalysisRequest& request,
                                                  const std::atomic<std::int32_t>& stop_word,
                                                  const AnalysisProgressSink& progress) {
  std::variant<Position, AnalysisError> parsed = full_board_position(request, SearchKind::kMinimax);
  if (auto* error = std::get_if<AnalysisError>(&parsed); error != nullptr) {
    return std::move(*error);
  }
  const Position& position = std::get<Position>(parsed);

  const Player root_player = position.side_to_move();
  const int handicap = handicap_half_points(request, kBoardSize);
  const engine::EngineLimits limits = full_board_limits(request, stop_word);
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
    if (limits.stop.requested()) {
      return make_error(AnalysisErrorCode::kSearchIncomplete,
                        "the analysis was stopped before depth 1 completed");
    }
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

[[nodiscard]] PositionKey child_key(const Position& position, Move move) {
  Position child = position;
  if (!child.play(move.square)) {
    throw std::logic_error{"MCTS named a move that is not legal"};
  }
  return canonicalize_position_key(child.key()).key;
}

// MCTS's root moves as lines, chosen move first, each with every legal move that turns or
// mirrors into it. Evaluations and win rates are Player 1's, as minimax's evaluations are. A search
// with an MCTS net keeps no margins, so its lines have no evaluation.
[[nodiscard]] AnalysisSuccess make_mcts_success(const mcts::SearchResult& result,
                                                const Position& position, int multi_pv,
                                                bool margins) {
  AnalysisSuccess success{
      .completed_depth = static_cast<double>(result.average_depth_hundredths) /
                         static_cast<double>(engine::kHundredthsPerDepth),
      .selective_depth = result.selective_depth,
      .nodes = result.reused_visits + result.simulations,
  };
  std::vector<std::pair<PositionKey, Move>> legal;
  for (Bitboard moves = position.legal_moves(); moves != 0; moves &= moves - Bitboard{1}) {
    const Move move{.square = square_from_index(std::countr_zero(moves))};
    legal.emplace_back(child_key(position, move), move);
  }
  const bool player_one = position.side_to_move() == Player::kOne;
  std::vector<PositionKey> line_keys;
  for (const mcts::RootMove& root_move : result.root_moves) {
    if (std::cmp_greater_equal(success.lines.size(), multi_pv)) {
      break;
    }
    const PositionKey key = child_key(position, root_move.move);
    if (std::ranges::find(line_keys, key) != line_keys.end()) {
      continue;
    }
    line_keys.push_back(key);
    std::vector<Move> equivalent;
    for (const auto& [legal_key, move] : legal) {
      if (legal_key == key) {
        equivalent.push_back(move);
      }
    }
    const double margin = player_one ? root_move.mean_margin : -root_move.mean_margin;
    success.lines.push_back(AnalysisLine{
        .rank = static_cast<int>(success.lines.size()) + 1,
        .move = format_move(root_move.move),
        .equivalent_moves = format_moves(equivalent),
        .evaluation_half_points =
            margins ? std::optional<Score>{static_cast<Score>(std::lround(margin))} : std::nullopt,
        .principal_variation = format_moves(root_move.principal_variation),
        .exact = false,
        .visits = root_move.visits,
        .win_rate = player_one ? root_move.win_rate : 1.0 - root_move.win_rate,
        .draw_rate = root_move.draw_rate,
    });
  }
  if (!success.lines.empty()) {
    set_best_line_aliases(success);
  }
  return success;
}

[[nodiscard]] AnalysisResponse analyze_full_board_mcts(mcts::Search& search,
                                                       const AnalysisRequest& request,
                                                       const std::atomic<std::int32_t>& stop_word,
                                                       const AnalysisProgressSink& progress) {
  std::variant<Position, AnalysisError> parsed = full_board_position(request, SearchKind::kMcts);
  if (auto* error = std::get_if<AnalysisError>(&parsed); error != nullptr) {
    return std::move(*error);
  }
  const Position& position = std::get<Position>(parsed);
  const engine::EngineLimits limits = full_board_limits(request, stop_word);
  const bool margins = search.mcts_net() == nullptr;
  std::optional<std::uint64_t> reported_simulations;
  mcts::ProgressSink search_progress;
  if (progress) {
    search_progress = [&](const mcts::SearchResult& update) {
      const AnalysisSuccess report = make_mcts_success(update, position, request.multi_pv, margins);
      if (!report.lines.empty()) {
        progress(report);
        reported_simulations = update.simulations;
      }
    };
  }
  const mcts::SearchResult result =
      search.search(position, limits, handicap_half_points(request, kBoardSize), search_progress);
  AnalysisSuccess success = make_mcts_success(result, position, request.multi_pv, margins);
  if (success.lines.empty()) {
    return make_error(AnalysisErrorCode::kSearchIncomplete,
                      "the search ended before it visited a move");
  }
  // The last report is the result: a report at the last simulation already is.
  if (progress && reported_simulations != result.simulations) {
    progress(success);
  }
  return success;
}

// The native poe2_mcts's defaults, PUCT with the net, or with random playouts UCB1 with c 0.5, its
// defaults through 0.16.0.
[[nodiscard]] mcts::SearchOptions mcts_search_options(MctsEvaluator evaluator,
                                                      std::shared_ptr<const mcts::MctsNet> net,
                                                      std::size_t tree_bytes, int threads) {
  if (evaluator == MctsEvaluator::kRandomPlayouts) {
    return mcts::SearchOptions{.tree_bytes = tree_bytes, .threads = threads};
  }
  const mcts::PuctPlaySettings play = mcts::puct_play_settings(*net);
  return mcts::SearchOptions{
      .value = mcts::Value::kNet,
      .selection = mcts::Selection::kPuct,
      .mcts_net = std::move(net),
      .first_play_reduction = play.first_play_reduction,
      .policy_temperature = play.policy_temperature,
      .tree_bytes = tree_bytes,
      .threads = threads,
  };
}

}  // namespace

Analyzer::Analyzer(std::size_t hash_bytes, std::shared_ptr<const minimax::Net> net)
    : Analyzer(AnalyzerOptions{.hash_bytes = hash_bytes, .net = std::move(net)}) {}

Analyzer::Analyzer(AnalyzerOptions options)
    : search_kind_{options.search},
      evaluator_{options.evaluator},
      mcts_evaluator_{options.mcts_evaluator},
      net_(std::move(options.net)),
      mcts_net_{options.mcts_net != nullptr
                    ? std::move(options.mcts_net)
                    : std::shared_ptr<const mcts::MctsNet>{mcts::built_in_net()}} {
  if (options.full_board && options.search == SearchKind::kMcts) {
    mcts_.emplace(
        mcts_search_options(mcts_evaluator_, mcts_net_, options.hash_bytes, options.threads));
  } else if (options.full_board) {
    search_.emplace(minimax::SearchOptions{
        .hash_bytes = options.hash_bytes,
        .use_symmetry = true,
        .evaluator = evaluator_,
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
    return analyze_full_board(*search_, request, stop_word_, progress);
  }
  if (request.board_size == kBoardSize && mcts_.has_value()) {
    return analyze_full_board_mcts(*mcts_, request, stop_word_, progress);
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
  if (mcts_.has_value()) {
    mcts_->new_game();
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
  if (std::optional<AnalysisError> error = limits_error(request, N, N * N); error.has_value()) {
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
  if (search_.has_value() || mcts_.has_value()) {
    sizes.push_back(kBoardSize);
  }
  return sizes;
}

std::size_t search_table_bytes(const AnalyzerOptions& options) noexcept {
  std::size_t full_board_bytes = 0;
  if (options.full_board) {
    full_board_bytes = options.search == SearchKind::kMcts
                           ? options.hash_bytes
                           : TranspositionTable::storage_bytes_for(options.hash_bytes);
  }
  const std::size_t solved_board_bytes =
      options.solved_table != nullptr ? options.solved_search_bytes : 0;
  return full_board_bytes + solved_board_bytes;
}

std::size_t Analyzer::hash_storage_bytes() const noexcept {
  if (mcts_.has_value()) {
    return mcts_->tree_storage_bytes();
  }
  return search_.has_value() ? search_->transposition_table().storage_bytes() : 0;
}

SearchKind Analyzer::search_kind() const noexcept { return search_kind_; }

minimax::Evaluator Analyzer::evaluator() const noexcept { return evaluator_; }

std::atomic<std::int32_t>& Analyzer::stop_word() noexcept { return stop_word_; }

int Analyzer::threads() const noexcept {
  if (search_.has_value()) {
    return search_->threads();
  }
  return mcts_.has_value() ? mcts_->options().threads : 1;
}

const minimax::Net& Analyzer::net() const noexcept {
  return net_ != nullptr ? *net_ : *minimax::default_net();
}

MctsEvaluator Analyzer::mcts_evaluator() const noexcept { return mcts_evaluator_; }

const mcts::MctsNet& Analyzer::mcts_net() const noexcept { return *mcts_net_; }

int largest_multi_pv(int board_size, SearchKind search) noexcept {
  return board_size == kBoardSize && search == SearchKind::kMinimax ? kLargestMinimaxMultiPv
                                                                    : board_size * board_size;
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
      return kStandardHandicapHalfPoints;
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
    case AnalysisErrorCode::kInvalidStopId:
      return "invalid_stop_id";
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
    case AnalysisErrorField::kStopId:
      return "stopId";
  }
  return "request";
}

std::string_view search_kind_name(SearchKind kind) noexcept {
  return kind == SearchKind::kMcts ? "mcts" : "minimax";
}

std::string_view mcts_evaluator_name(MctsEvaluator evaluator) noexcept {
  return evaluator == MctsEvaluator::kRandomPlayouts ? "random-playouts" : "policy-value";
}

std::string_view engine_version() noexcept { return kEngineVersion; }

}  // namespace poe2::wasm
