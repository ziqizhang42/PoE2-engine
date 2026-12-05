#include "poe2/minimax/options.hpp"

#include <charconv>
#include <filesystem>
#include <limits>
#include <string>

#include "poe2/minimax/net.hpp"
#include "poe2/transposition_table.hpp"

namespace poe2::minimax {

namespace {

[[nodiscard]] std::optional<std::size_t> parse_hash_bytes(std::string_view text,
                                                          std::string& error) {
  std::size_t hash_megabytes = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto result = std::from_chars(begin, end, hash_megabytes);

  if (text.empty() || result.ec != std::errc{} || result.ptr != end) {
    error = "malformed --hash-mb value: ";
    error += text;
    return std::nullopt;
  }
  if (hash_megabytes > std::numeric_limits<std::size_t>::max() / kMebibyte) {
    error = "--hash-mb value is too large: ";
    error += text;
    return std::nullopt;
  }

  return hash_megabytes * kMebibyte;
}

[[nodiscard]] std::optional<int> parse_threads(std::string_view text, std::string& error) {
  int threads = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto result = std::from_chars(begin, end, threads);

  if (text.empty() || result.ec == std::errc::invalid_argument || result.ptr != end) {
    error = "malformed --threads value: ";
    error += text;
    return std::nullopt;
  }
  if (result.ec != std::errc{} || threads < 1 || threads > kMaximumSearchThreads) {
    error = "--threads must be from 1 through " + std::to_string(kMaximumSearchThreads) + ": ";
    error += text;
    return std::nullopt;
  }

  return threads;
}

}  // namespace

std::optional<SearchOptions> parse_search_options(std::span<const std::string_view> arguments,
                                                  std::string& error) {
  SearchOptions options;
  error.clear();

  for (std::size_t index = 0; index < arguments.size(); ++index) {
    const std::string_view argument = arguments[index];
    if (argument == "--no-symmetry") {
      options.use_symmetry = false;
      continue;
    }
    if (argument == "--evaluator") {
      ++index;
      if (index == arguments.size()) {
        error = "missing value for --evaluator";
        return std::nullopt;
      }
      if (arguments[index] == "static") {
        options.evaluator = Evaluator::kStatic;
      } else if (arguments[index] == "two-ply-closure") {
        options.evaluator = Evaluator::kTwoPlyClosure;
      } else if (arguments[index] == "pattern-gain") {
        options.evaluator = Evaluator::kPatternGain;
      } else {
        error = "--evaluator must be static, two-ply-closure, or pattern-gain: ";
        error += arguments[index];
        return std::nullopt;
      }
      continue;
    }
    if (argument == "--net") {
      ++index;
      if (index == arguments.size()) {
        error = "missing value for --net";
        return std::nullopt;
      }
      try {
        options.net = load_net_file(std::filesystem::path{arguments[index]});
      } catch (const NetError& failure) {
        error = failure.what();
        return std::nullopt;
      }
      continue;
    }
    if (argument == "--hash-mb") {
      ++index;
      if (index == arguments.size()) {
        error = "missing value for --hash-mb";
        return std::nullopt;
      }

      const std::optional<std::size_t> hash_bytes = parse_hash_bytes(arguments[index], error);
      if (!hash_bytes.has_value()) {
        return std::nullopt;
      }
      options.hash_bytes = *hash_bytes;
      continue;
    }
    if (argument == "--threads") {
      ++index;
      if (index == arguments.size()) {
        error = "missing value for --threads";
        return std::nullopt;
      }

      const std::optional<int> threads = parse_threads(arguments[index], error);
      if (!threads.has_value()) {
        return std::nullopt;
      }
      options.threads = *threads;
      continue;
    }

    error = "unknown argument: ";
    error += argument;
    return std::nullopt;
  }

  if (options.threads > 1 && TranspositionTable::storage_bytes_for(options.hash_bytes) == 0) {
    error = "--threads needs a table: with --hash-mb 0 the engine searches on one thread";
    return std::nullopt;
  }

  return options;
}

}  // namespace poe2::minimax
