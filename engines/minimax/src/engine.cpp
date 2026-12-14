#include "poe2/minimax/engine.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "poe2/minimax/engine_version.hpp"

namespace poe2::minimax {

std::string_view engine_version() noexcept { return kEngineVersion; }

std::vector<std::string> engine_identity(const Net& net, int threads, std::size_t hash_bytes) {
  std::string designs = "designs";
  for (const std::string_view design : supported_net_designs()) {
    designs += ' ';
    designs += design;
  }
  return {
      "version " + std::string{kEngineVersion},
      std::move(designs),
      "net " + std::string{net.name()} + ' ' + std::string{net.id()} + ' ' +
          std::string{net.sha256()},
      "node-search " + std::to_string(kNodeSearchVersion),
      "threads " + std::to_string(threads),
      "hash-bytes " + std::to_string(hash_bytes),
  };
}

MinimaxEngine::MinimaxEngine(const SearchOptions& options) : search_(options) {}

void MinimaxEngine::new_game() { search_.new_game(); }

std::vector<std::string> MinimaxEngine::identity() const {
  return engine_identity(search_.net(), search_.threads(),
                         search_.transposition_table().storage_bytes());
}

bool MinimaxEngine::set_handicap(int half_points) {
  handicap_half_points_ = half_points;
  return true;
}

engine::EngineResult MinimaxEngine::choose_move(const Position& position,
                                                const engine::EngineLimits& limits,
                                                const engine::InfoSink& info) {
  engine::EngineResult result = search_.run(position, limits, info);
  const Score for_player_one = kReferenceHandicapHalfPoints - handicap_half_points_;
  const Score shift = position.side_to_move() == Player::kOne ? for_player_one : -for_player_one;
  if (result.score.has_value()) {
    *result.score += shift;
  }
  if (result.previous_iteration.has_value()) {
    result.previous_iteration->score += shift;
  }
  return result;
}

}  // namespace poe2::minimax
