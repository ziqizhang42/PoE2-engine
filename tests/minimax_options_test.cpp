#include <catch2/catch_test_macros.hpp>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/minimax/options.hpp"

namespace {

[[nodiscard]] std::optional<poe2::minimax::SearchOptions> parse(
    std::initializer_list<std::string_view> arguments, std::string& error) {
  const std::vector<std::string_view> values{arguments};
  return poe2::minimax::parse_search_options(values, error);
}

}  // namespace

TEST_CASE("minimax command-line options have stable defaults", "[minimax][cli]") {
  std::string error;
  const std::optional<poe2::minimax::SearchOptions> options = parse({}, error);

  if (!options.has_value()) {
    FAIL("default minimax options should parse");
    return;
  }
  const poe2::minimax::SearchOptions& value = *options;
  REQUIRE(value == poe2::minimax::SearchOptions{});
  REQUIRE(value.hash_bytes == 64 * poe2::minimax::kMebibyte);
  REQUIRE(value.use_symmetry);
  REQUIRE(value.evaluator == poe2::minimax::Evaluator::kPatternGain);
  REQUIRE(error.empty());
}

TEST_CASE("minimax command-line options select explicit evaluator modes", "[minimax][cli]") {
  std::string error;
  const std::optional<poe2::minimax::SearchOptions> options =
      parse({"--hash-mb", "0", "--no-symmetry", "--evaluator", "pattern-gain"}, error);

  if (!options.has_value()) {
    FAIL("explicit minimax options should parse");
    return;
  }
  const poe2::minimax::SearchOptions& value = *options;
  REQUIRE(value.hash_bytes == 0);
  REQUIRE_FALSE(value.use_symmetry);
  REQUIRE(value.evaluator == poe2::minimax::Evaluator::kPatternGain);
  REQUIRE(error.empty());

  const poe2::minimax::SearchOptions static_options{
      .evaluator = poe2::minimax::Evaluator::kStatic,
  };
  REQUIRE(parse({"--evaluator", "static"}, error) == static_options);
  const poe2::minimax::SearchOptions closure_options{
      .evaluator = poe2::minimax::Evaluator::kTwoPlyClosure,
  };
  REQUIRE(parse({"--evaluator", "two-ply-closure"}, error) == closure_options);
}

TEST_CASE("minimax command-line options reject malformed and missing hash sizes",
          "[minimax][cli]") {
  std::string error;

  REQUIRE_FALSE(parse({"--hash-mb"}, error).has_value());
  REQUIRE(error == "missing value for --hash-mb");

  REQUIRE_FALSE(parse({"--hash-mb", "twelve"}, error).has_value());
  REQUIRE(error == "malformed --hash-mb value: twelve");

  REQUIRE_FALSE(parse({"--hash-mb", "-1"}, error).has_value());
  REQUIRE(error == "malformed --hash-mb value: -1");
}

TEST_CASE("minimax command-line options reject overflow and unknown arguments", "[minimax][cli]") {
  std::string error;
  const std::string overflow = std::to_string(std::numeric_limits<std::size_t>::max());

  REQUIRE_FALSE(parse({"--hash-mb", overflow}, error).has_value());
  REQUIRE(error == "--hash-mb value is too large: " + overflow);

  REQUIRE_FALSE(parse({"--mystery"}, error).has_value());
  REQUIRE(error == "unknown argument: --mystery");
}

TEST_CASE("minimax command-line options reject missing and unknown evaluators", "[minimax][cli]") {
  std::string error;

  REQUIRE_FALSE(parse({"--evaluator"}, error).has_value());
  REQUIRE(error == "missing value for --evaluator");

  REQUIRE_FALSE(parse({"--evaluator", "future"}, error).has_value());
  REQUIRE(error == "--evaluator must be static, two-ply-closure, or pattern-gain: future");
}

TEST_CASE("minimax command-line options take a thread count", "[minimax][cli]") {
  std::string error;
  const std::string most = std::to_string(poe2::minimax::kMaximumSearchThreads);

  REQUIRE(parse({"--threads", "1"}, error) == poe2::minimax::SearchOptions{});
  const poe2::minimax::SearchOptions four{.threads = 4};
  REQUIRE(parse({"--threads", "4"}, error) == four);
  const poe2::minimax::SearchOptions most_threads{
      .threads = poe2::minimax::kMaximumSearchThreads,
  };
  REQUIRE(parse({"--threads", most}, error) == most_threads);
  const poe2::minimax::SearchOptions one_without_table{.hash_bytes = 0};
  REQUIRE(parse({"--hash-mb", "0", "--threads", "1"}, error) == one_without_table);
  REQUIRE(error.empty());
}

TEST_CASE("minimax command-line options reject thread counts they cannot use", "[minimax][cli]") {
  std::string error;
  const std::string range =
      "--threads must be from 1 through " + std::to_string(poe2::minimax::kMaximumSearchThreads);
  const std::string too_many = std::to_string(poe2::minimax::kMaximumSearchThreads + 1);
  const std::string overflow = std::to_string(std::numeric_limits<std::size_t>::max());

  REQUIRE_FALSE(parse({"--threads"}, error).has_value());
  REQUIRE(error == "missing value for --threads");

  REQUIRE_FALSE(parse({"--threads", "four"}, error).has_value());
  REQUIRE(error == "malformed --threads value: four");

  REQUIRE_FALSE(parse({"--threads", "2x"}, error).has_value());
  REQUIRE(error == "malformed --threads value: 2x");

  REQUIRE_FALSE(parse({"--threads", ""}, error).has_value());
  REQUIRE(error == "malformed --threads value: ");

  REQUIRE_FALSE(parse({"--threads", "0"}, error).has_value());
  REQUIRE(error == range + ": 0");

  REQUIRE_FALSE(parse({"--threads", "-2"}, error).has_value());
  REQUIRE(error == range + ": -2");

  REQUIRE_FALSE(parse({"--threads", too_many}, error).has_value());
  REQUIRE(error == range + ": " + too_many);

  REQUIRE_FALSE(parse({"--threads", overflow}, error).has_value());
  REQUIRE(error == range + ": " + overflow);
}

TEST_CASE("minimax command-line options refuse several threads without a table", "[minimax][cli]") {
  std::string error;
  const std::string_view expected =
      "--threads needs a table: with --hash-mb 0 the engine searches on one thread";

  REQUIRE_FALSE(parse({"--threads", "2", "--hash-mb", "0"}, error).has_value());
  REQUIRE(error == expected);

  REQUIRE_FALSE(parse({"--hash-mb", "0", "--threads", "2"}, error).has_value());
  REQUIRE(error == expected);
}
