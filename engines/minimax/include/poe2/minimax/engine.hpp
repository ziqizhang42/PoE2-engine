#ifndef POE2_MINIMAX_ENGINE_HPP
#define POE2_MINIMAX_ENGINE_HPP

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/engine.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/minimax/search.hpp"

namespace poe2::minimax {

[[nodiscard]] std::string_view engine_version() noexcept;

// "version <v>", "designs <d>...", "net <name> <id> <sha256>" for the given net,
// "node-search <kNodeSearchVersion>", "threads <threads>", and "hash-bytes <hash_bytes>", the
// table's storage.
[[nodiscard]] std::vector<std::string> engine_identity(const Net& net, int threads,
                                                       std::size_t hash_bytes);

class MinimaxEngine final : public engine::Engine {
 public:
  explicit MinimaxEngine(const SearchOptions& options = {});

  void new_game() override;
  [[nodiscard]] std::vector<std::string> identity() const override;
  // The search maximizes the margin, which a handicap shifts by the same amount for every move, so
  // it searches as at the standard handicap and only its scores are moved to the handicap.
  [[nodiscard]] bool set_handicap(int half_points) override;
  [[nodiscard]] engine::EngineResult choose_move(const Position& position,
                                                 const engine::EngineLimits& limits,
                                                 const engine::InfoSink& info) override;

 private:
  Search search_;
  int handicap_half_points_ = kPlayerTwoHandicapHalfPoints;
};

}  // namespace poe2::minimax

#endif  // POE2_MINIMAX_ENGINE_HPP
