#ifndef POE2_MCTS_OPTIONS_HPP
#define POE2_MCTS_OPTIONS_HPP

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "poe2/mcts/search.hpp"

namespace poe2::mcts {

inline constexpr std::size_t kMaximumTreeMegabytes = 65536;

// Parses --objective, --value, --net, --selection, --exploration, --puct,
// --first-play-reduction, --seed, and --tree-mb. Returns nullopt and sets error for anything
// else, a malformed value, a net file that does not load, or settings that do not go together:
// PUCT takes an MCTS net, the net value, and the win objective, and each selection only its own
// constants.
[[nodiscard]] std::optional<SearchOptions> parse_search_options(
    std::span<const std::string_view> arguments, std::string& error);

}  // namespace poe2::mcts

#endif  // POE2_MCTS_OPTIONS_HPP
