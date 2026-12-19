#ifndef POE2_MCTS_OPTIONS_HPP
#define POE2_MCTS_OPTIONS_HPP

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "poe2/mcts/search.hpp"

namespace poe2::mcts {

inline constexpr std::size_t kMaximumTreeMegabytes = 65536;

enum class SearchDefaults : std::uint8_t {
  kEngine,    // PUCT with the net value and puct_play_settings for the selected net.
  kSelfplay,  // SearchOptions{} even when --net selects a different teacher.
};

// Parses --objective, --value, --net, --selection, --exploration, --puct,
// --first-play-reduction, --policy-temperature, --seed, --tree-mb, --tree-reuse, and --threads
// over `defaults`. The net value reads the built-in MCTS net unless --net names another.
// Returns nullopt and sets error for unknown options, a malformed value, a net file that does
// not load, or settings that do not go together. PUCT takes an MCTS net, the net value, and
// the win objective, and each selection only its own constants.
[[nodiscard]] std::optional<SearchOptions> parse_search_options(
    std::span<const std::string_view> arguments, SearchDefaults defaults, std::string& error);

}  // namespace poe2::mcts

#endif  // POE2_MCTS_OPTIONS_HPP
