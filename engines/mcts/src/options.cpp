#include "poe2/mcts/options.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <system_error>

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

[[nodiscard]] std::shared_ptr<const minimax::Net> load_net(std::string_view path,
                                                           std::string& error) {
  try {
    return minimax::load_net_file(std::filesystem::path{path});
  } catch (const minimax::NetError& failure) {
    error = failure.what();
    return nullptr;
  }
}

[[nodiscard]] std::optional<double> parse_exploration(std::string_view text, std::string& error) {
  const std::optional<double> value = parse_number<double>(text);
  if (!value.has_value() || !std::isfinite(*value) || *value < 0.0) {
    error = "--exploration must be a number from 0: ";
    error += text;
    return std::nullopt;
  }
  return value;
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
                                                  std::string& error) {
  SearchOptions options;
  error.clear();

  for (std::size_t index = 0; index < arguments.size(); ++index) {
    const std::string_view argument = arguments[index];
    if (argument != "--objective" && argument != "--value" && argument != "--net" &&
        argument != "--exploration" && argument != "--seed" && argument != "--tree-mb") {
      error = "unknown argument: ";
      error += argument;
      return std::nullopt;
    }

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
      options.net = load_net(value, error);
      if (options.net == nullptr) {
        return std::nullopt;
      }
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
    } else {
      const std::optional<std::size_t> tree_bytes = parse_tree_bytes(value, error);
      if (!tree_bytes.has_value()) {
        return std::nullopt;
      }
      options.tree_bytes = *tree_bytes;
    }
  }

  return options;
}

}  // namespace poe2::mcts
