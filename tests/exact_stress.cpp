// Plays games on one engine, as a site does, with a different limit for every position, and
// checks every result the search calls exact. Fixed tests cannot reach two of the faults this is
// for: a search stopped by its clock inside the full search of its last depth, and a table entry
// left by one search answering a later one. Both need many searches with many limits. With more
// than one thread the engine searches each position on that many, which adds the entries one
// thread leaves for another while both search.
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/minimax/evaluation.hpp"
#include "poe2/minimax/search.hpp"
#include "poe2/move.hpp"

namespace {

using poe2::Position;
using poe2::minimax::AnalysisLine;
using poe2::minimax::AnalysisResult;

constexpr std::uint64_t kSeed = 20261204;
constexpr std::array<std::chrono::milliseconds, 5> kMoveTimes{
    std::chrono::milliseconds{1}, std::chrono::milliseconds{2}, std::chrono::milliseconds{5},
    std::chrono::milliseconds{20}, std::chrono::milliseconds{200}};
constexpr int kMostLines = 5;
constexpr int kDeepestLimit = 12;
// A play-out with the static evaluator takes too long with more empty squares than this.
constexpr int kMostEmptiesPlayedOut = 11;
constexpr std::uint64_t kMostFailuresPrinted = 20;

struct Arguments {
  int games = 0;
  int first_empties = 0;
  int threads = 1;
};

struct Counts {
  std::uint64_t exact_results = 0;
  std::uint64_t estimates = 0;
  std::uint64_t lines_played_out = 0;
  std::uint64_t reports = 0;
  std::uint64_t failures = 0;
};

[[nodiscard]] std::optional<int> parse_count(std::string_view text, int most) {
  int value = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto parsed = std::from_chars(begin, end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end || value < 1 || value > most) {
    return std::nullopt;
  }
  return value;
}

[[nodiscard]] std::optional<Arguments> parse_arguments(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    return std::nullopt;
  }
  const std::optional<int> games = parse_count(argv[1], 1'000'000);
  const std::optional<int> first_empties = parse_count(argv[2], poe2::kCellCount);
  const std::optional<int> threads =
      argc == 4 ? parse_count(argv[3], poe2::minimax::kMaximumSearchThreads) : 1;
  if (!games.has_value() || !first_empties.has_value() || !threads.has_value()) {
    return std::nullopt;
  }
  return Arguments{.games = *games, .first_empties = *first_empties, .threads = *threads};
}

[[nodiscard]] int below(std::mt19937_64& random, int bound) {
  return static_cast<int>(random() % static_cast<std::uint64_t>(bound));
}

[[nodiscard]] poe2::Square random_legal_square(const Position& position, std::mt19937_64& random) {
  poe2::Bitboard legal = position.legal_moves();
  for (int skipped = below(random, std::popcount(legal)); skipped > 0; --skipped) {
    legal &= legal - 1;
  }
  return poe2::square_from_index(std::countr_zero(legal));
}

// Short and long times, so that searches stop at every stage, and sometimes a depth limit, which
// turns reductions off and leaves entries a later search may take scores from.
[[nodiscard]] poe2::engine::EngineLimits random_limits(std::mt19937_64& random) {
  poe2::engine::EngineLimits limits;
  limits.move_time = kMoveTimes[random() % kMoveTimes.size()];
  if (below(random, 4) == 0) {
    limits.depth = 1 + below(random, kDeepestLimit);
  }
  return limits;
}

// The result of perfect play for the player to move, from a search that shares nothing with the
// engine under test but the rules: no net, no reductions, and a table of its own.
[[nodiscard]] std::optional<poe2::Score> played_out_score(const Position& position) {
  if (position.board().empty_count() == 0) {
    return poe2::minimax::evaluate(position);
  }
  poe2::minimax::Search search{poe2::minimax::SearchOptions{
      .hash_bytes = 4 * poe2::minimax::kMebibyte,
      .evaluator = poe2::minimax::Evaluator::kStatic,
  }};
  const poe2::engine::EngineResult result =
      search.run(position, poe2::engine::EngineLimits{.depth = poe2::kCellCount}, {});
  return result.exact ? result.score : std::nullopt;
}

// A search that stops early returns what it last reported; only its node count goes on.
[[nodiscard]] bool is_last_report(const AnalysisResult& result,
                                  const std::vector<AnalysisResult>& reports) {
  if (reports.empty()) {
    return result.lines.empty() && result.completed_depth == 0 && !result.exact;
  }
  const AnalysisResult& last = reports.back();
  return result.lines == last.lines && result.completed_depth == last.completed_depth &&
         result.exact == last.exact;
}

class Stress final {
 public:
  explicit Stress(int threads) : engine_{poe2::minimax::SearchOptions{.threads = threads}} {}

  void play_game(int first_empties) {
    ++game_;
    moves_.clear();
    Position position;
    while (position.board().empty_count() > first_empties) {
      play(position, random_legal_square(position, random_));
    }
    while (position.board().empty_count() > 0) {
      const AnalysisResult result = analyze(position);
      // The engine's move two times in three, so that games are plausible and still differ.
      const bool plays_first_line = !result.lines.empty() && below(random_, 3) != 0;
      play(position, plays_first_line ? result.lines.front().move.square
                                      : random_legal_square(position, random_));
    }
  }

  [[nodiscard]] const Counts& counts() const noexcept { return counts_; }

 private:
  void play(Position& position, poe2::Square square) {
    if (!position.play(square)) {
      std::cerr << "game " << game_ << " after" << moves_ << ": "
                << poe2::format_move(poe2::Move{.square = square}) << " is not a legal move\n";
      std::exit(2);
    }
    moves_ += ' ' + poe2::format_move(poe2::Move{.square = square});
  }

  [[nodiscard]] AnalysisResult analyze(const Position& position) {
    const poe2::engine::EngineLimits limits = random_limits(random_);
    const int line_count = 1 + below(random_, kMostLines);
    std::vector<AnalysisResult> reports;
    const AnalysisResult result =
        engine_.analyze(position, limits, line_count,
                        [&reports](const AnalysisResult& report) { reports.push_back(report); });
    check(position, result, reports);
    return result;
  }

  void check(const Position& position, const AnalysisResult& result,
             const std::vector<AnalysisResult>& reports) {
    counts_.reports += reports.size();
    for (std::size_t index = 0; index + 1 < reports.size(); ++index) {
      if (reports[index].exact) {
        fail("a report before the last is called exact");
      }
    }
    if (!is_last_report(result, reports)) {
      fail("the result is not the last report");
    }
    if (!result.exact) {
      ++counts_.estimates;
      return;
    }

    ++counts_.exact_results;
    if (result.completed_depth != engine_.terminal_depth(position)) {
      fail("an exact result is not from the last depth");
    }
    if (position.board().empty_count() <= kMostEmptiesPlayedOut) {
      check_against_play_outs(position, result);
    }
  }

  void check_against_play_outs(const Position& position, const AnalysisResult& result) {
    for (const AnalysisLine& line : result.lines) {
      Position after_move = position;
      if (!after_move.play(line.move.square)) {
        fail("the move of line " + std::to_string(line.rank) + " is not legal");
        continue;
      }
      const std::optional<poe2::Score> reply = played_out_score(after_move);
      ++counts_.lines_played_out;
      if (!reply.has_value()) {
        fail("the play-out of line " + std::to_string(line.rank) + " did not finish");
      } else if (line.score != -*reply) {
        fail("line " + std::to_string(line.rank) + " (" + poe2::format_move(line.move) +
             ") is called exact at " + std::to_string(line.score) + " and plays out to " +
             std::to_string(-*reply));
      }
    }
  }

  void fail(std::string_view what) {
    ++counts_.failures;
    if (counts_.failures <= kMostFailuresPrinted) {
      std::cout << "FAILED in game " << game_ << " after" << moves_ << ": " << what << '\n';
    }
  }

  // One engine for every game, so that its table carries over as a site's does.
  poe2::minimax::Search engine_;
  std::mt19937_64 random_{kSeed};  // NOLINT(bugprone-random-generator-seed)
  Counts counts_;
  int game_ = 0;
  std::string moves_;
};

}  // namespace

int main(int argc, char** argv) {
  const std::optional<Arguments> arguments = parse_arguments(argc, argv);
  if (!arguments.has_value()) {
    std::cerr << "usage: poe2_exact_stress <games> <empty squares at the first analysis> "
                 "[threads]\n";
    return 2;
  }

  Stress stress{arguments->threads};
  for (int game = 0; game < arguments->games; ++game) {
    stress.play_game(arguments->first_empties);
  }

  const Counts& counts = stress.counts();
  std::cout << arguments->games << " games from " << arguments->first_empties
            << " empty squares on " << arguments->threads
            << (arguments->threads == 1 ? " thread: " : " threads: ") << counts.exact_results
            << " exact results, " << counts.estimates << " estimates, " << counts.lines_played_out
            << " lines played out, " << counts.reports << " reports, " << counts.failures
            << " failures\n";
  return counts.failures == 0 ? 0 : 1;
}
