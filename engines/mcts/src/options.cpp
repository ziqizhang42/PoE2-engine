#include "poe2/mcts/options.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/minimax/net.hpp"

namespace poe2::mcts {

namespace {

static_assert(kMaximumTreeMegabytes <= std::numeric_limits<std::size_t>::max() / kMebibyte);

template <typename Number>
[[nodiscard]] std::optional<Number> parse_number(std::string_view text) noexcept {
  Number value{};
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto result = std::from_chars(begin, end, value);
  if (text.empty() || result.ec != std::errc{} || result.ptr != end) {
    return std::nullopt;
  }
  return value;
}

[[nodiscard]] std::optional<Objective> parse_objective(std::string_view text, std::string& error) {
  if (text == "win") {
    return Objective::kWin;
  }
  if (text == "margin") {
    return Objective::kMargin;
  }
  error = "--objective must be win or margin: ";
  error += text;
  return std::nullopt;
}

[[nodiscard]] std::optional<Value> parse_value(std::string_view text, std::string& error) {
  if (text == "playout") {
    return Value::kPlayout;
  }
  if (text == "net") {
    return Value::kNet;
  }
  error = "--value must be playout or net: ";
  error += text;
  return std::nullopt;
}

[[nodiscard]] std::optional<Selection> parse_selection(std::string_view text, std::string& error) {
  if (text == "ucb1") {
    return Selection::kUcb1;
  }
  if (text == "puct") {
    return Selection::kPuct;
  }
  error = "--selection must be ucb1 or puct: ";
  error += text;
  return std::nullopt;
}

[[nodiscard]] std::optional<LoadedNet> load_net(std::string_view path, std::string& error) {
  try {
    return load_any_net_file(std::filesystem::path{path});
  } catch (const minimax::NetError& failure) {
    error = failure.what();
    return std::nullopt;
  }
}

// A finite number from `lowest` through `highest`.
[[nodiscard]] std::optional<double> parse_constant(std::string_view text, std::string_view option,
                                                   double lowest, double highest,
                                                   std::string_view range, std::string& error) {
  const std::optional<double> value = parse_number<double>(text);
  if (!value.has_value() || !std::isfinite(*value) || *value < lowest || *value > highest) {
    error = std::string{option} + " must be " + std::string{range} + ": ";
    error += text;
    return std::nullopt;
  }
  return value;
}

[[nodiscard]] std::optional<double> parse_exploration(std::string_view text, std::string& error) {
  return parse_constant(text, "--exploration", 0.0, std::numeric_limits<double>::infinity(),
                        "a number from 0", error);
}

// Returns why the settings cannot be searched together, or an empty string.
[[nodiscard]] std::string combination_error(const SearchOptions& options,
                                            const std::vector<std::string_view>& given) {
  const auto was_given = [&given](std::string_view option) {
    return std::ranges::find(given, option) != given.end();
  };
  if (options.mcts_net != nullptr) {
    const std::string design{options.mcts_net->design()};
    const std::string net = was_given("--net") ? "a net of design " + design
                                               : "the built-in net, of design " + design + ",";
    if (options.value != Value::kNet) {
      return net + " needs --value net";
    }
    if (options.objective != Objective::kWin) {
      return net + " needs --objective win";
    }
  }
  if (options.selection == Selection::kPuct) {
    if (options.value != Value::kNet) {
      return "--selection puct searches with --value net; random playouts search with "
             "--selection ucb1";
    }
    if (options.mcts_net == nullptr) {
      return "--selection puct needs a net of an MCTS design (--net)";
    }
    if (was_given("--exploration")) {
      return "--exploration is a setting of --selection ucb1";
    }
    return {};
  }
  for (const std::string_view option :
       {"--puct", "--first-play-reduction", "--policy-temperature"}) {
    if (was_given(option)) {
      return std::string{option} + " is a setting of --selection puct";
    }
  }
  return {};
}

[[nodiscard]] std::optional<int> parse_threads(std::string_view text, std::string& error) {
  const std::optional<int> threads = parse_number<int>(text);
  if (!threads.has_value() || *threads < 1 || *threads > kMaximumThreads) {
    error = "--threads must be from 1 through " + std::to_string(kMaximumThreads) + ": ";
    error += text;
    return std::nullopt;
  }
  return threads;
}

[[nodiscard]] std::optional<bool> parse_tree_reuse(std::string_view text, std::string& error) {
  if (text == "on") {
    return true;
  }
  if (text == "off") {
    return false;
  }
  error = "--tree-reuse must be on or off: ";
  error += text;
  return std::nullopt;
}

[[nodiscard]] std::optional<std::uint64_t> parse_seed(std::string_view text, std::string& error) {
  const std::optional<std::uint64_t> value = parse_number<std::uint64_t>(text);
  if (!value.has_value()) {
    error = "malformed --seed value: ";
    error += text;
  }
  return value;
}

[[nodiscard]] std::optional<std::size_t> parse_tree_bytes(std::string_view text,
                                                          std::string& error) {
  const std::optional<std::size_t> megabytes = parse_number<std::size_t>(text);
  if (!megabytes.has_value() || *megabytes < 1 || *megabytes > kMaximumTreeMegabytes) {
    error = "--tree-mb must be from 1 through " + std::to_string(kMaximumTreeMegabytes) + ": ";
    error += text;
    return std::nullopt;
  }
  return *megabytes * kMebibyte;
}

}  // namespace

std::optional<SearchOptions> parse_search_options(std::span<const std::string_view> arguments,
                                                  SearchDefaults defaults, std::string& error) {
  constexpr std::array<std::string_view, 12> kOptions{
      {"--objective", "--value", "--net", "--selection", "--exploration", "--puct",
       "--first-play-reduction", "--policy-temperature", "--seed", "--tree-mb", "--tree-reuse",
       "--threads"}};
  SearchOptions options;
  if (defaults == SearchDefaults::kEngine) {
    options.value = Value::kNet;
    options.selection = Selection::kPuct;
  }
  std::vector<std::string_view> given;
  error.clear();

  for (std::size_t index = 0; index < arguments.size(); ++index) {
    const std::string_view argument = arguments[index];
    if (std::ranges::find(kOptions, argument) == kOptions.end()) {
      error = "unknown argument: ";
      error += argument;
      return std::nullopt;
    }
    given.push_back(argument);

    ++index;
    if (index == arguments.size()) {
      error = "missing value for ";
      error += argument;
      return std::nullopt;
    }
    const std::string_view value = arguments[index];

    if (argument == "--objective") {
      const std::optional<Objective> objective = parse_objective(value, error);
      if (!objective.has_value()) {
        return std::nullopt;
      }
      options.objective = *objective;
    } else if (argument == "--value") {
      const std::optional<Value> search_value = parse_value(value, error);
      if (!search_value.has_value()) {
        return std::nullopt;
      }
      options.value = *search_value;
    } else if (argument == "--net") {
      std::optional<LoadedNet> net = load_net(value, error);
      if (!net.has_value()) {
        return std::nullopt;
      }
      options.net = std::move(net->minimax);
      options.mcts_net = std::move(net->mcts);
    } else if (argument == "--selection") {
      const std::optional<Selection> selection = parse_selection(value, error);
      if (!selection.has_value()) {
        return std::nullopt;
      }
      options.selection = *selection;
    } else if (argument == "--puct") {
      const std::optional<double> puct = parse_constant(
          value, argument, 0.0, std::numeric_limits<double>::infinity(), "a number from 0", error);
      if (!puct.has_value()) {
        return std::nullopt;
      }
      options.puct = *puct;
    } else if (argument == "--first-play-reduction") {
      const std::optional<double> reduction =
          parse_constant(value, argument, 0.0, 1.0, "a number from 0 through 1", error);
      if (!reduction.has_value()) {
        return std::nullopt;
      }
      options.first_play_reduction = *reduction;
    } else if (argument == "--policy-temperature") {
      const auto temperature =
          parse_constant(value, argument, std::numeric_limits<double>::denorm_min(),
                         std::numeric_limits<double>::max(), "a positive finite number", error);
      if (!temperature.has_value()) {
        return std::nullopt;
      }
      options.policy_temperature = *temperature;
    } else if (argument == "--exploration") {
      const std::optional<double> exploration = parse_exploration(value, error);
      if (!exploration.has_value()) {
        return std::nullopt;
      }
      options.exploration = *exploration;
    } else if (argument == "--seed") {
      const std::optional<std::uint64_t> seed = parse_seed(value, error);
      if (!seed.has_value()) {
        return std::nullopt;
      }
      options.seed = *seed;
    } else if (argument == "--threads") {
      const std::optional<int> threads = parse_threads(value, error);
      if (!threads.has_value()) {
        return std::nullopt;
      }
      options.threads = *threads;
    } else if (argument == "--tree-reuse") {
      const std::optional<bool> tree_reuse = parse_tree_reuse(value, error);
      if (!tree_reuse.has_value()) {
        return std::nullopt;
      }
      options.tree_reuse = *tree_reuse;
    } else {
      const std::optional<std::size_t> tree_bytes = parse_tree_bytes(value, error);
      if (!tree_bytes.has_value()) {
        return std::nullopt;
      }
      options.tree_bytes = *tree_bytes;
    }
  }

  if (options.value == Value::kNet && options.net == nullptr && options.mcts_net == nullptr) {
    options.mcts_net = built_in_net();
  }
  error = combination_error(options, given);
  if (!error.empty()) {
    return std::nullopt;
  }
  if (defaults == SearchDefaults::kEngine && options.selection == Selection::kPuct) {
    const PuctPlaySettings play = puct_play_settings(*options.mcts_net);
    if (std::ranges::find(given, "--first-play-reduction") == given.end()) {
      options.first_play_reduction = play.first_play_reduction;
    }
    if (std::ranges::find(given, "--policy-temperature") == given.end()) {
      options.policy_temperature = play.policy_temperature;
    }
  }
  return options;
}

}  // namespace poe2::mcts
