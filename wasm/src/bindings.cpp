#include <emscripten/bind.h>
#include <emscripten/heap.h>
#include <emscripten/val.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/wasm/adapter.hpp"

namespace poe2::wasm {

namespace {

using emscripten::val;

// Net files are about 11 KB and the table of the solved board is under 3 MB; these bound what
// a caller can make the engine copy.
constexpr double kMaximumNetBytes = 1 << 20;
constexpr double kMaximumTableBytes = 1 << 24;
// Room beside the tables for the alignment of their memory and the engine's other allocations.
constexpr std::size_t kAllocationMarginBytes = minimax::kMebibyte;

using SolvedTable = solved::Table<kSolvedBoardSize>;

class BrowserAnalyzer final {
 public:
  // `options` holds `boardSizes`, an array of the board sizes to analyze, and optionally `net`
  // and `table` (the 5x5 board's), each a Uint8Array holding a file, `hashMb`, the size in MiB of
  // the 7x7 table or tree, `threads`, the threads that search each 7x7 position, `search`,
  // "minimax" or "mcts", and `evaluator`: minimax's "pattern-gain" or "two-ply-closure", or MCTS's
  // "policy-value" or "random-playouts". `net` is a net of the search's designs. A file the engine
  // cannot use, or tables the memory cannot hold, leave the analyzer unable to analyze and the
  // reason in net_error(), table_error(), or memory_error().
  explicit BrowserAnalyzer(const val& options);

  [[nodiscard]] std::string net_error() const { return net_error_; }
  [[nodiscard]] std::string table_error() const { return table_error_; }
  [[nodiscard]] std::string memory_error() const { return memory_error_; }
  [[nodiscard]] val info() const;
  [[nodiscard]] val analyze(val request_value, val progress_callback);
  // Forgets what earlier analyses searched, as Analyzer::new_game() does. index.mjs calls it only
  // between analyses.
  void reset();
  // Where the analyzer's stop word is in the engine's memory, which index.mjs shows as an
  // Int32Array; 0 for an analyzer that could not load.
  [[nodiscard]] std::uintptr_t stop_word_address();

 private:
  // The bytes of a net file, or nothing with the reason in net_error_.
  [[nodiscard]] std::optional<std::vector<std::uint8_t>> read_net_bytes(const val& net_bytes);
  template <typename Net>
  [[nodiscard]] std::shared_ptr<const Net> parsed_net(
      std::expected<std::shared_ptr<const Net>, std::string> net);
  [[nodiscard]] std::shared_ptr<const SolvedTable> read_table(const val& table_bytes);

  std::optional<Analyzer> analyzer_;
  std::string net_error_;
  std::string table_error_;
  std::string memory_error_;
  bool analyzing_ = false;
};

// Marks an analysis as running for as long as it lives.
class RunningAnalysis final {
 public:
  explicit RunningAnalysis(bool& analyzing) : analyzing_(analyzing), outer_(analyzing) {
    analyzing_ = true;
  }
  RunningAnalysis(const RunningAnalysis&) = delete;
  RunningAnalysis& operator=(const RunningAnalysis&) = delete;
  RunningAnalysis(RunningAnalysis&&) = delete;
  RunningAnalysis& operator=(RunningAnalysis&&) = delete;
  ~RunningAnalysis() { analyzing_ = outer_; }

 private:
  bool& analyzing_;
  bool outer_;
};

[[nodiscard]] bool includes(const val& array, int number) {
  return array.call<bool>("includes", number);
}

// A browser can refuse to grow the memory, and an allocation that fails aborts the module, so the
// memory grows to hold the tables before they are allocated, past the end of what is in use.
[[nodiscard]] bool can_grow_by(std::size_t bytes) {
  const auto end = reinterpret_cast<std::uintptr_t>(sbrk(0));
  if (bytes > emscripten_get_heap_max() - end) {
    return false;
  }
  const std::uintptr_t needed = end + bytes;
  return needed <= emscripten_get_heap_size() || emscripten_resize_heap(needed) != 0;
}

BrowserAnalyzer::BrowserAnalyzer(const val& options) {
  const val board_sizes = options["boardSizes"];
  AnalyzerOptions analyzer_options{
      .full_board = includes(board_sizes, kBoardSize),
      .smallest_board = includes(board_sizes, kSmallestBoardSize),
  };
  if (!options["hashMb"].isUndefined()) {
    analyzer_options.hash_bytes = options["hashMb"].as<std::size_t>() * minimax::kMebibyte;
  }
  if (!options["threads"].isUndefined()) {
    analyzer_options.threads =
        std::clamp(options["threads"].as<int>(), 1, minimax::kMaximumSearchThreads);
  }
  if (!options["search"].isUndefined() &&
      options["search"].as<std::string>() == search_kind_name(SearchKind::kMcts)) {
    analyzer_options.search = SearchKind::kMcts;
  }
  if (!options["evaluator"].isUndefined()) {
    const std::string evaluator = options["evaluator"].as<std::string>();
    if (evaluator == minimax::evaluator_name(minimax::Evaluator::kTwoPlyClosure)) {
      analyzer_options.evaluator = minimax::Evaluator::kTwoPlyClosure;
    } else if (evaluator == mcts_evaluator_name(MctsEvaluator::kRandomPlayouts)) {
      analyzer_options.mcts_evaluator = MctsEvaluator::kRandomPlayouts;
    }
  }
  if (!options["net"].isUndefined()) {
    if (const std::optional<std::vector<std::uint8_t>> bytes = read_net_bytes(options["net"]);
        bytes.has_value()) {
      if (analyzer_options.search == SearchKind::kMcts) {
        analyzer_options.mcts_net = parsed_net(mcts::try_parse_mcts_net(*bytes));
      } else {
        analyzer_options.net = parsed_net(minimax::try_parse_net(*bytes));
      }
    }
  }
  if (includes(board_sizes, kSolvedBoardSize)) {
    analyzer_options.solved_table = read_table(options["table"]);
  }
  if (!net_error_.empty() || !table_error_.empty()) {
    return;
  }
  if (!can_grow_by(search_table_bytes(analyzer_options) + kAllocationMarginBytes)) {
    memory_error_ = "the engine's tables need " +
                    std::to_string(search_table_bytes(analyzer_options) / minimax::kMebibyte) +
                    " MiB, more memory than it could get";
    return;
  }
  analyzer_.emplace(std::move(analyzer_options));
}

std::optional<std::vector<std::uint8_t>> BrowserAnalyzer::read_net_bytes(const val& net_bytes) {
  if (!net_bytes.instanceof(val::global("Uint8Array"))) {
    net_error_ = "net must be the bytes of a net file";
    return std::nullopt;
  }
  if (net_bytes["length"].as<double>() > kMaximumNetBytes) {
    net_error_ = "net file is larger than any supported net";
    return std::nullopt;
  }
  return emscripten::convertJSArrayToNumberVector<std::uint8_t>(net_bytes);
}

template <typename Net>
std::shared_ptr<const Net> BrowserAnalyzer::parsed_net(
    std::expected<std::shared_ptr<const Net>, std::string> net) {
  if (!net.has_value()) {
    net_error_ = std::move(net.error());
    return nullptr;
  }
  return std::move(*net);
}

std::shared_ptr<const SolvedTable> BrowserAnalyzer::read_table(const val& table_bytes) {
  if (!table_bytes.instanceof(val::global("Uint8Array"))) {
    table_error_ = "table must be the bytes of a table file";
    return nullptr;
  }
  if (table_bytes["length"].as<double>() > kMaximumTableBytes) {
    table_error_ = "table file is larger than any supported table";
    return nullptr;
  }
  const std::vector<std::uint8_t> bytes =
      emscripten::convertJSArrayToNumberVector<std::uint8_t>(table_bytes);
  std::expected<SolvedTable, std::string> table = SolvedTable::from_file(bytes);
  if (!table.has_value()) {
    table_error_ = std::move(table.error());
    return nullptr;
  }
  return std::make_shared<const SolvedTable>(std::move(*table));
}

void BrowserAnalyzer::reset() {
  if (analyzer_.has_value()) {
    analyzer_->new_game();
  }
}

std::uintptr_t BrowserAnalyzer::stop_word_address() {
  static_assert(sizeof(std::atomic<std::int32_t>) == sizeof(std::int32_t) &&
                std::atomic<std::int32_t>::is_always_lock_free);
  if (!analyzer_.has_value()) {
    return 0;
  }
  return reinterpret_cast<std::uintptr_t>(&analyzer_->stop_word());
}

void set_versions(val& object) {
  object.set("engineVersion", std::string{engine_version()});
  object.set("apiVersion", kApiVersion);
}

template <typename Net>
[[nodiscard]] val net_value(const Net& net) {
  val value = val::object();
  value.set("name", std::string{net.name()});
  value.set("id", std::string{net.id()});
  value.set("sha256", std::string{net.sha256()});
  value.set("design", std::string{net.design()});
  return value;
}

val BrowserAnalyzer::info() const {
  const bool mcts = analyzer_.has_value() && analyzer_->search_kind() == SearchKind::kMcts;
  val designs = val::array();
  for (const std::string_view design :
       mcts ? mcts::supported_mcts_net_designs() : minimax::supported_net_designs()) {
    designs.call<void>("push", std::string{design});
  }
  val response = val::object();
  set_versions(response);
  response.set("designs", designs);
  if (analyzer_.has_value()) {
    response.set("net", mcts ? net_value(analyzer_->mcts_net()) : net_value(analyzer_->net()));
    val board_sizes = val::array();
    for (const int board_size : analyzer_->board_sizes()) {
      board_sizes.call<void>("push", board_size);
    }
    response.set("boardSizes", board_sizes);
    // A table's size is a power of two; MCTS's tree is whole nodes within its MiB.
    response.set("hashMb",
                 static_cast<double>((analyzer_->hash_storage_bytes() + minimax::kMebibyte - 1) /
                                     minimax::kMebibyte));
    response.set("threads", analyzer_->threads());
    response.set("search", std::string{search_kind_name(analyzer_->search_kind())});
    response.set("evaluator", std::string{mcts ? mcts_evaluator_name(analyzer_->mcts_evaluator())
                                               : minimax::evaluator_name(analyzer_->evaluator())});
  }
  return response;
}

[[nodiscard]] val error_value(const AnalysisError& error) {
  val detail = val::object();
  detail.set("code", std::string{analysis_error_code_name(error.code)});
  detail.set("message", error.message);
  if (error.field.has_value()) {
    detail.set("field", std::string{analysis_error_field_name(*error.field)});
  }
  if (error.move_index.has_value()) {
    detail.set("moveIndex", static_cast<double>(*error.move_index));
  }
  if (error.move.has_value()) {
    detail.set("move", *error.move);
  }
  if (error.reason.has_value()) {
    detail.set("reason", std::string{move_error_name(*error.reason)});
  }

  val response = val::object();
  response.set("ok", false);
  response.set("error", detail);
  set_versions(response);
  return response;
}

[[nodiscard]] val error_value(AnalysisErrorCode code, std::string message,
                              AnalysisErrorField field) {
  return error_value(AnalysisError{
      .code = code,
      .message = std::move(message),
      .field = field,
  });
}

[[nodiscard]] val move_array_value(const std::vector<std::string>& moves) {
  val value = val::array();
  for (std::size_t index = 0; index < moves.size(); ++index) {
    value.set(index, moves[index]);
  }
  return value;
}

[[nodiscard]] val optional_value(const std::optional<Score>& value) {
  return value.has_value() ? val{*value} : val::null();
}

[[nodiscard]] val analysis_line_value(const AnalysisLine& line) {
  val value = val::object();
  value.set("rank", line.rank);
  value.set("move", line.move);
  value.set("equivalentMoves", move_array_value(line.equivalent_moves));
  value.set("evaluationHalfPoints", optional_value(line.evaluation_half_points));
  value.set("principalVariation", move_array_value(line.principal_variation));
  value.set("exact", line.exact);
  if (line.visits.has_value()) {
    value.set("visits", static_cast<double>(*line.visits));
  }
  if (line.win_rate.has_value()) {
    value.set("winRate", *line.win_rate);
  }
  if (line.draw_rate.has_value()) {
    value.set("drawRate", *line.draw_rate);
  }
  return value;
}

[[nodiscard]] val success_value(const AnalysisSuccess& success) {
  val lines = val::array();
  for (std::size_t index = 0; index < success.lines.size(); ++index) {
    lines.set(index, analysis_line_value(success.lines[index]));
  }

  val response = val::object();
  response.set("ok", true);
  response.set("bestMove", success.best_move);
  response.set("evaluationHalfPoints", optional_value(success.evaluation_half_points));
  response.set("principalVariation", move_array_value(success.principal_variation));
  response.set("lines", lines);
  response.set("completedDepth", success.completed_depth);
  if (success.selective_depth.has_value()) {
    response.set("selectiveDepth", *success.selective_depth);
  }
  response.set("nodes", static_cast<double>(success.nodes));
  response.set("exact", success.exact);
  set_versions(response);
  return response;
}

[[nodiscard]] bool is_type(const val& value, const std::string& expected) {
  return value.typeOf().as<std::string>() == expected;
}

[[nodiscard]] bool is_safe_integer(const val& value) {
  return val::global("Number").call<bool>("isSafeInteger", value);
}

// A request field that may be left out or undefined.
[[nodiscard]] std::optional<val> given(const val& request, const char* name) {
  if (!request.hasOwnProperty(name) || request[name].isUndefined()) {
    return std::nullopt;
  }
  return request[name];
}

[[nodiscard]] bool is_integer_within(const val& value, int smallest, int largest) {
  if (!is_safe_integer(value)) {
    return false;
  }
  const double number = value.as<double>();
  return number >= smallest && number <= largest;
}

val BrowserAnalyzer::analyze(val request_value, val progress_callback) {
  if (!analyzer_.has_value()) {
    return error_value(AnalysisErrorCode::kInvalidRequest,
                       "the engine could not load: " + net_error_ + table_error_ + memory_error_,
                       AnalysisErrorField::kRequest);
  }
  // The engine file's pool holds one Worker for each helper thread, and a thread that cannot get
  // one stops the module, so a second analysis cannot start while the first holds them.
  if (analyzing_ && analyzer_->threads() > 1) {
    return error_value(AnalysisErrorCode::kInvalidRequest,
                       "an engine with threads analyzes one position at a time, so analyze cannot "
                       "be called from onProgress",
                       AnalysisErrorField::kRequest);
  }
  if (request_value.isNull() || request_value.isUndefined() || !is_type(request_value, "object") ||
      val::global("Array").call<bool>("isArray", request_value)) {
    return error_value(AnalysisErrorCode::kInvalidRequest,
                       "request must be an analysis request object", AnalysisErrorField::kRequest);
  }

  int board_size = kBoardSize;
  if (const std::optional<val> board_size_value = given(request_value, "boardSize");
      board_size_value.has_value()) {
    // Any other number is an unsupported size, which the analyzer reports with the rest.
    board_size =
        is_integer_within(*board_size_value, 0, kBoardSize) ? board_size_value->as<int>() : 0;
  }
  if (const std::optional<AnalysisError> error = analyzer_->board_size_error(board_size);
      error.has_value()) {
    return error_value(*error);
  }

  std::optional<int> handicap_half_points;
  if (const std::optional<val> handicap_value = given(request_value, "handicapHalfPoints");
      handicap_value.has_value()) {
    if (!is_integer_within(*handicap_value, 0, kLargestHandicapHalfPoints)) {
      return error_value(AnalysisErrorCode::kInvalidHandicap,
                         "handicapHalfPoints must be an integer from 0 through " +
                             std::to_string(kLargestHandicapHalfPoints),
                         AnalysisErrorField::kHandicapHalfPoints);
    }
    handicap_half_points = handicap_value->as<int>();
  }

  const val moves_value = request_value["moves"];
  if (!val::global("Array").call<bool>("isArray", moves_value)) {
    return error_value(AnalysisErrorCode::kInvalidHistory, "moves must be an array",
                       AnalysisErrorField::kMoves);
  }

  const unsigned int move_count = moves_value["length"].as<unsigned int>();
  const int cell_count = board_size * board_size;
  if (move_count > static_cast<unsigned int>(cell_count)) {
    return error_value(AnalysisErrorCode::kInvalidHistory,
                       "moves cannot contain more than " + std::to_string(cell_count) + " entries",
                       AnalysisErrorField::kMoves);
  }

  std::vector<std::string> moves;
  moves.reserve(move_count);
  for (unsigned int index = 0; index < move_count; ++index) {
    const val move_value = moves_value[index];
    if (!is_type(move_value, "string")) {
      AnalysisError error{
          .code = AnalysisErrorCode::kMalformedHistoryMove,
          .message = "each history move must be an " + square_range(board_size) + " string",
          .field = AnalysisErrorField::kMoves,
          .move_index = index,
      };
      return error_value(error);
    }
    moves.push_back(move_value.as<std::string>());
  }

  // Without a node limit the time is required, and a missing time is refused as before.
  const val search_time_value = request_value["searchTimeMs"];
  std::optional<int> search_time;
  if (!search_time_value.isUndefined() || !given(request_value, "maxNodes").has_value()) {
    if (!is_safe_integer(search_time_value)) {
      return error_value(AnalysisErrorCode::kInvalidSearchTime,
                         "searchTimeMs must be a positive integer",
                         AnalysisErrorField::kSearchTimeMs);
    }
    const double milliseconds = search_time_value.as<double>();
    if (milliseconds <= 0 || milliseconds > INT_MAX) {
      return error_value(AnalysisErrorCode::kInvalidSearchTime,
                         "searchTimeMs must be between 1 and 2147483647",
                         AnalysisErrorField::kSearchTimeMs);
    }
    search_time = static_cast<int>(milliseconds);
  }

  std::optional<int> max_depth;
  if (const std::optional<val> max_depth_value = given(request_value, "maxDepth");
      max_depth_value.has_value()) {
    if (!is_integer_within(*max_depth_value, 1, kCellCount)) {
      return error_value(AnalysisErrorCode::kInvalidMaxDepth,
                         "maxDepth must be an integer from 1 through 49",
                         AnalysisErrorField::kMaxDepth);
    }
    max_depth = max_depth_value->as<int>();
  }

  std::optional<std::uint64_t> max_nodes;
  if (const std::optional<val> max_nodes_value = given(request_value, "maxNodes");
      max_nodes_value.has_value()) {
    if (!is_safe_integer(*max_nodes_value) || max_nodes_value->as<double>() < 1) {
      return error_value(
          AnalysisErrorCode::kInvalidMaxNodes,
          "maxNodes must be an integer from 1 through " + std::to_string(kLargestMaxNodes),
          AnalysisErrorField::kMaxNodes);
    }
    max_nodes = static_cast<std::uint64_t>(max_nodes_value->as<double>());
  }

  int multi_pv = 1;
  if (const std::optional<val> multi_pv_value = given(request_value, "multiPv");
      multi_pv_value.has_value()) {
    const int largest_lines = largest_multi_pv(board_size, analyzer_->search_kind());
    if (!is_integer_within(*multi_pv_value, 1, largest_lines)) {
      return error_value(
          AnalysisErrorCode::kInvalidMultiPv,
          "multiPv must be an integer from 1 through " + std::to_string(largest_lines),
          AnalysisErrorField::kMultiPv);
    }
    multi_pv = multi_pv_value->as<int>();
  }

  std::optional<std::int32_t> stop_id;
  if (const std::optional<val> stop_id_value = given(request_value, "stopId");
      stop_id_value.has_value()) {
    if (!is_integer_within(*stop_id_value, INT32_MIN, INT32_MAX)) {
      return error_value(AnalysisErrorCode::kInvalidStopId,
                         "stopId must be an integer from -2147483648 through 2147483647",
                         AnalysisErrorField::kStopId);
    }
    stop_id = stop_id_value->as<std::int32_t>();
  }

  AnalysisProgressSink progress;
  if (is_type(progress_callback, "function")) {
    progress = [callback = std::move(progress_callback)](const AnalysisSuccess& update) {
      callback(success_value(update));
    };
  }

  const RunningAnalysis running(analyzing_);
  const AnalysisResponse response = analyzer_->analyze(
      AnalysisRequest{
          .moves = std::move(moves),
          .search_time_ms = search_time,
          .max_depth = max_depth,
          .max_nodes = max_nodes,
          .multi_pv = multi_pv,
          .board_size = board_size,
          .handicap_half_points = handicap_half_points,
          .stop_id = stop_id,
      },
      progress);
  if (const auto* success = std::get_if<AnalysisSuccess>(&response); success != nullptr) {
    return success_value(*success);
  }
  return error_value(std::get<AnalysisError>(response));
}

}  // namespace

}  // namespace poe2::wasm

EMSCRIPTEN_BINDINGS(poe2_engine_wasm) {
  emscripten::class_<poe2::wasm::BrowserAnalyzer>("BrowserAnalyzer")
      .constructor<const emscripten::val&>()
      .function("netError", &poe2::wasm::BrowserAnalyzer::net_error)
      .function("tableError", &poe2::wasm::BrowserAnalyzer::table_error)
      .function("memoryError", &poe2::wasm::BrowserAnalyzer::memory_error)
      .function("info", &poe2::wasm::BrowserAnalyzer::info)
      .function("analyze", &poe2::wasm::BrowserAnalyzer::analyze)
      .function("reset", &poe2::wasm::BrowserAnalyzer::reset)
      .function("stopWordAddress", &poe2::wasm::BrowserAnalyzer::stop_word_address);
}
