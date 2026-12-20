#ifndef POE2_MINIMAX_SEARCH_HPP
#define POE2_MINIMAX_SEARCH_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "poe2/engine.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/transposition_table.hpp"

namespace poe2::minimax {

inline constexpr std::size_t kMebibyte = std::size_t{1024} * 1024;
inline constexpr std::size_t kDefaultHashBytes = std::size_t{64} * kMebibyte;
// Names how a search with a node limit behaves. Raise it whenever such a search can return a
// different move, score, or depth for the same position and net: opening books and corrections
// made from node-limited searches are tied to this number. 1 searched every move at full depth
// (through 0.4.0, which reports no number). 2 added late move reductions. 3 orders by open
// lines and both players' gains and limits replies near the leaves.
inline constexpr int kNodeSearchVersion = 3;
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
// A WebAssembly build without threads cannot start one.
inline constexpr int kMaximumSearchThreads = 1;
#else
inline constexpr int kMaximumSearchThreads = 256;
#endif

enum class Evaluator : std::uint8_t {
  kStatic,
  kTwoPlyClosure,
  kPatternGain,
};

[[nodiscard]] std::string_view evaluator_name(Evaluator evaluator) noexcept;

struct SearchOptions {
  std::size_t hash_bytes = kDefaultHashBytes;
  bool use_symmetry = true;
  Evaluator evaluator = Evaluator::kPatternGain;
  // The pattern-gain net; null selects the built-in net.
  std::shared_ptr<const Net> net;
  // Threads that search each position together, from 1 through kMaximumSearchThreads. A search
  // with a node limit, or with no table for the threads to share, runs on one thread, so that its
  // result does not depend on how the threads were timed.
  int threads = 1;

  friend bool operator==(const SearchOptions&, const SearchOptions&) = default;
};

struct LeafEvaluator {
  Evaluator kind = Evaluator::kPatternGain;
  const PatternGainTables* tables = nullptr;
};

struct AnalysisLine {
  int rank = 0;
  Move move;
  std::vector<Move> equivalent_moves;
  Score score = 0;
  std::vector<Move> principal_variation;

  friend bool operator==(const AnalysisLine&, const AnalysisLine&) = default;
};

struct AnalysisResult {
  std::vector<AnalysisLine> lines;
  int completed_depth = 0;
  // Every line's score is the result of perfect play.
  bool exact = false;
  std::uint64_t nodes = 0;

  friend bool operator==(const AnalysisResult&, const AnalysisResult&) = default;
};

using AnalysisProgressSink = std::function<void(const AnalysisResult&)>;

class Search final {
 public:
  explicit Search(const SearchOptions& options = {});

  void new_game() noexcept;
  [[nodiscard]] engine::EngineResult run(const Position& position,
                                         const engine::EngineLimits& limits,
                                         const engine::InfoSink& info);
  [[nodiscard]] AnalysisResult analyze(const Position& position, const engine::EngineLimits& limits,
                                       int multi_pv = 1, const AnalysisProgressSink& progress = {});
  [[nodiscard]] int terminal_depth(const Position& position) const noexcept;
  [[nodiscard]] const TranspositionTable& transposition_table() const noexcept;
  [[nodiscard]] const Net& net() const noexcept;
  [[nodiscard]] int threads() const noexcept;

 private:
  void begin_search(const Position& root) noexcept;
  [[nodiscard]] LeafEvaluator leaf_evaluator() const noexcept;

  bool use_symmetry_ = true;
  Evaluator evaluator_ = Evaluator::kPatternGain;
  int threads_ = 1;
  std::shared_ptr<const Net> net_;
  TranspositionTable table_;
  std::array<std::array<std::int16_t, kCellCount>, 2> history_scores_{};
  // The root of the last search since the engine was made or new_game() was called.
  std::optional<PositionKey> previous_root_;
};

}  // namespace poe2::minimax

#endif  // POE2_MINIMAX_SEARCH_HPP
