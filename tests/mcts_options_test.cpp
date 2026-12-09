#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <initializer_list>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/mcts/options.hpp"
#include "poe2/minimax/net.hpp"

namespace {

[[nodiscard]] std::string reference_net(std::string_view design) {
  return (std::filesystem::path{POE2_SOURCE_DIR} / "tests" / "fixtures" / "nets" /
          std::string{design} / "reference.poe2net")
      .string();
}

[[nodiscard]] std::optional<poe2::mcts::SearchOptions> parse(
    std::initializer_list<std::string_view> arguments, std::string& error) {
  const std::vector<std::string_view> values{arguments};
  return poe2::mcts::parse_search_options(values, error);
}

void require_rejected(std::initializer_list<std::string_view> arguments,
                      std::string_view expected_error) {
  std::string error;
  REQUIRE_FALSE(parse(arguments, error).has_value());
  REQUIRE(error == expected_error);
}

}  // namespace

TEST_CASE("mcts options have stable defaults", "[mcts][cli]") {
  std::string error;
  const std::optional<poe2::mcts::SearchOptions> options = parse({}, error);

  if (!options.has_value()) {
    FAIL("default mcts options should parse");
    return;
  }
  const poe2::mcts::SearchOptions& value = *options;
  REQUIRE(value == poe2::mcts::SearchOptions{});
  REQUIRE(value.objective == poe2::mcts::Objective::kWin);
  REQUIRE(value.value == poe2::mcts::Value::kPlayout);
  REQUIRE(value.net == nullptr);
  REQUIRE(value.exploration == std::numbers::sqrt2);
  REQUIRE(value.seed == 1);
  REQUIRE(value.tree_bytes == 256 * poe2::mcts::kMebibyte);
  REQUIRE(error.empty());
}

TEST_CASE("mcts options read explicit values", "[mcts][cli]") {
  std::string error;
  const std::string net = reference_net(poe2::minimax::kPatternGainDesign);
  const std::optional<poe2::mcts::SearchOptions> options =
      parse({"--objective", "margin", "--value", "net", "--net", net, "--exploration", "0.5",
             "--seed", "18446744073709551615", "--tree-mb", "16"},
            error);

  if (!options.has_value()) {
    FAIL("explicit mcts options should parse");
    return;
  }
  const poe2::mcts::SearchOptions& value = *options;
  REQUIRE(value.objective == poe2::mcts::Objective::kMargin);
  REQUIRE(value.value == poe2::mcts::Value::kNet);
  REQUIRE(value.net != nullptr);
  REQUIRE(value.net->sha256() == poe2::minimax::load_net_file(net)->sha256());
  REQUIRE(value.exploration == 0.5);
  REQUIRE(value.seed == 18446744073709551615ULL);
  REQUIRE(value.tree_bytes == 16 * poe2::mcts::kMebibyte);
  REQUIRE(error.empty());
}

TEST_CASE("mcts options accept no exploration and the largest tree", "[mcts][cli]") {
  std::string error;
  const std::optional<poe2::mcts::SearchOptions> options =
      parse({"--objective", "win", "--exploration", "0", "--tree-mb", "65536"}, error);

  if (!options.has_value()) {
    FAIL("boundary mcts options should parse");
    return;
  }
  REQUIRE(options->exploration == 0.0);
  REQUIRE(options->tree_bytes == poe2::mcts::kMaximumTreeMegabytes * poe2::mcts::kMebibyte);
}

TEST_CASE("mcts options reject unknown arguments and missing values", "[mcts][cli]") {
  require_rejected({"--threads", "2"}, "unknown argument: --threads");
  require_rejected({"--objective"}, "missing value for --objective");
  require_rejected({"--value"}, "missing value for --value");
  require_rejected({"--net"}, "missing value for --net");
  require_rejected({"--exploration"}, "missing value for --exploration");
  require_rejected({"--seed"}, "missing value for --seed");
  require_rejected({"--tree-mb"}, "missing value for --tree-mb");
}

TEST_CASE("mcts options reject malformed values", "[mcts][cli]") {
  require_rejected({"--objective", "draw"}, "--objective must be win or margin: draw");
  require_rejected({"--value", "search"}, "--value must be playout or net: search");
  require_rejected({"--exploration", "-1"}, "--exploration must be a number from 0: -1");
  require_rejected({"--exploration", "nan"}, "--exploration must be a number from 0: nan");
  require_rejected({"--exploration", "inf"}, "--exploration must be a number from 0: inf");
  require_rejected({"--exploration", "1.5x"}, "--exploration must be a number from 0: 1.5x");
  require_rejected({"--seed", "-1"}, "malformed --seed value: -1");
  require_rejected({"--seed", "18446744073709551616"},
                   "malformed --seed value: 18446744073709551616");
  require_rejected({"--tree-mb", "0"}, "--tree-mb must be from 1 through 65536: 0");
  require_rejected({"--tree-mb", "65537"}, "--tree-mb must be from 1 through 65536: 65537");
  require_rejected({"--tree-mb", "16MB"}, "--tree-mb must be from 1 through 65536: 16MB");
}

TEST_CASE("mcts options report a net file that does not load", "[mcts][cli]") {
  const std::string missing = reference_net("no-such-design");
  std::string error;
  REQUIRE_FALSE(parse({"--net", missing}, error).has_value());
  REQUIRE(error.starts_with("could not read net file " + missing));
}
