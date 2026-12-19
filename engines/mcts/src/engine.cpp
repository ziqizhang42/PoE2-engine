#include "poe2/mcts/engine.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/engine_stdio.hpp"
#include "poe2/mcts/engine_version.hpp"

namespace poe2::mcts {

namespace {

[[nodiscard]] std::string format_shortest(double value) {
  std::array<char, 32> text{};
  const auto result = std::to_chars(text.data(), text.data() + text.size(), value);
  return {text.data(), result.ptr};
}

[[nodiscard]] std::string format_fixed(double value, int decimals) {
  std::array<char, 32> text{};
  const auto result = std::to_chars(text.data(), text.data() + text.size(), value,
                                    std::chars_format::fixed, decimals);
  return {text.data(), result.ptr};
}

[[nodiscard]] std::array<int, 3> win_draw_loss_permille(const RootMove& move) {
  constexpr double kPermille = 1000.0;
  const auto win =
      static_cast<int>(std::lround(kPermille * (move.win_rate - (move.draw_rate / 2.0))));
  const int draw = std::min(static_cast<int>(std::lround(kPermille * move.draw_rate)), 1000 - win);
  return {win, draw, 1000 - win - draw};
}

}  // namespace

engine::EngineResult engine_result(const SearchResult& result, const Search& search) {
  engine::EngineResult engine_result{
      .best_move = result.best_move,
      .depth = static_cast<int>(result.average_depth),
      .nodes = result.reused_visits + result.simulations,
      .principal_variation = result.principal_variation,
  };
  if (result.simulations > 0) {
    engine_result.depth_hundredths = result.average_depth_hundredths;
    engine_result.selective_depth = result.selective_depth;
  }
  if (!result.root_moves.empty()) {
    const RootMove& best = result.root_moves.front();
    engine_result.win_draw_loss = win_draw_loss_permille(best);
    // An MCTS net's value has no margin.
    if (search.mcts_net() == nullptr) {
      engine_result.score = static_cast<Score>(std::lround(best.mean_margin));
    }
  }
  return engine_result;
}

std::string_view engine_version() noexcept { return kEngineVersion; }

std::vector<std::string> engine_identity(const Search& search) {
  const SearchOptions& options = search.options();
  std::vector<std::string> lines{
      "version " + std::string{kEngineVersion},
      "objective " + std::string{objective_name(options.objective)},
      "value " + std::string{value_name(options.value)},
  };
  if (const MctsNet* net = search.mcts_net(); net != nullptr) {
    lines.push_back("net " + std::string{net->name()} + ' ' + std::string{net->id()} + ' ' +
                    std::string{net->sha256()});
  } else if (options.value == Value::kNet) {
    const minimax::Net& net = search.net();
    lines.push_back("net " + std::string{net.name()} + ' ' + std::string{net.id()} + ' ' +
                    std::string{net.sha256()});
  }
  lines.push_back("selection " + std::string{selection_name(options.selection)});
  if (options.selection == Selection::kPuct) {
    lines.push_back("puct " + format_shortest(options.puct));
    lines.push_back("first-play-reduction " + format_shortest(options.first_play_reduction));
    lines.push_back("policy-temperature " + format_shortest(options.policy_temperature));
  } else {
    lines.push_back("exploration " + format_shortest(options.exploration));
  }
  lines.push_back("seed " + std::to_string(options.seed));
  lines.push_back("tree-bytes " + std::to_string(search.tree_storage_bytes()));
  lines.push_back(std::string{"tree-reuse "} + (options.tree_reuse ? "on" : "off"));
  lines.push_back("threads " + std::to_string(options.threads));
  return lines;
}

std::string search_diagnostics(const SearchResult& result, const Search& search) {
  std::string line = "objective ";
  line += objective_name(search.options().objective);
  line += " value ";
  line += value_name(search.options().value);
  // An MCTS net's value has no margin to report.
  if (search.mcts_net() != nullptr) {
    line += " selection ";
    line += selection_name(search.options().selection);
    if (!result.root_moves.empty()) {
      line += " winrate " + format_fixed(result.root_moves.front().win_rate, 4);
    }
    line += " simulations " + std::to_string(result.simulations);
    line += " treenodes " + std::to_string(result.tree_nodes);
    line += " treecapacity " + std::to_string(search.node_capacity());
    line += " prunings " + std::to_string(result.prunings);
    line += " reused " + std::to_string(result.reused_visits);
    return line;
  }
  if (!result.root_moves.empty()) {
    const RootMove& best = result.root_moves.front();
    line += " winrate " + format_fixed(best.win_rate, 4);
    line += " meanmargin " + format_fixed(best.mean_margin, 2);
  }
  line += " simulations " + std::to_string(result.simulations);
  line += " treenodes " + std::to_string(result.tree_nodes);
  line += " treecapacity " + std::to_string(search.node_capacity());
  line += " prunings " + std::to_string(result.prunings);
  line += " reused " + std::to_string(result.reused_visits);
  line += " lowestmargin " + format_shortest(result.lowest_margin);
  line += " highestmargin " + format_shortest(result.highest_margin);
  return line;
}

MctsEngine::MctsEngine(const SearchOptions& options) : search_{options} {}

void MctsEngine::new_game() { search_.new_game(); }

bool MctsEngine::set_handicap(int half_points) {
  static_assert(engine_stdio::kLargestHandicapHalfPoints <= kLargestNetHandicapHalfPoints);
  if (half_points < 0 || half_points > engine_stdio::kLargestHandicapHalfPoints) {
    return false;
  }
  handicap_half_points_ = half_points;
  return true;
}

std::vector<std::string> MctsEngine::identity() const { return engine_identity(search_); }

engine::EngineResult MctsEngine::choose_move(const Position& position,
                                             const engine::EngineLimits& limits,
                                             const engine::InfoSink& info) {
  if (info && position.legal_moves() != 0 && !limits.nodes.has_value() &&
      !limits.move_time.has_value()) {
    info("error mcts_requires_nodes_or_movetime");
  }

  ProgressSink progress;
  if (info) {
    progress = [this, &info](const SearchResult& update) {
      if (const std::optional<std::string> fields =
              engine_stdio::format_result_fields(engine_result(update, search_));
          fields.has_value()) {
        info(*fields);
      }
    };
  }
  const SearchResult result = search_.search(position, limits, handicap_half_points_, progress);
  if (info && result.simulations > 0) {
    info(search_diagnostics(result, search_));
  }
  return engine_result(result, search_);
}

}  // namespace poe2::mcts
