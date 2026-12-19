#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/mcts/options.hpp"
#include "poe2/minimax/net.hpp"

namespace {

[[nodiscard]] std::string reference_net(std::string_view design) {
  return (std::filesystem::path{POE2_SOURCE_DIR} / "tests" / "fixtures" / "nets" /
          std::string{design} / "reference.poe2net")
      .string();
}

[[nodiscard]] std::string reference_mcts_net(std::string_view design = poe2::mcts::kMctsV0Design) {
  return (std::filesystem::path{POE2_SOURCE_DIR} / "tests" / "fixtures" / "mcts-nets" /
          std::string{design} / "reference.poe2net")
      .string();
}

[[nodiscard]] std::string built_in_net_file() {
  return (std::filesystem::path{POE2_SOURCE_DIR} / "engines" / "mcts" / "nets" / "default.poe2net")
      .string();
}

// Self-play's parse: what the arguments do not name stays as SearchOptions{}.
[[nodiscard]] std::optional<poe2::mcts::SearchOptions> parse(
    std::initializer_list<std::string_view> arguments, std::string& error) {
  const std::vector<std::string_view> values{arguments};
  return poe2::mcts::parse_search_options(values, poe2::mcts::SearchDefaults::kSelfplay, error);
}

[[nodiscard]] std::optional<poe2::mcts::SearchOptions> parse_engine(
    std::initializer_list<std::string_view> arguments, std::string& error) {
  const std::vector<std::string_view> values{arguments};
  return poe2::mcts::parse_search_options(values, poe2::mcts::SearchDefaults::kEngine, error);
}

void require_rejected(std::initializer_list<std::string_view> arguments,
                      std::string_view expected_error) {
  std::string error;
  REQUIRE_FALSE(parse(arguments, error).has_value());
  REQUIRE(error == expected_error);
}

void require_engine_rejected(std::initializer_list<std::string_view> arguments,
                             std::string_view expected_error) {
  std::string error;
  REQUIRE_FALSE(parse_engine(arguments, error).has_value());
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
  REQUIRE(value.exploration == 0.5);
  REQUIRE(value.seed == 1);
  REQUIRE(value.tree_bytes == 256 * poe2::mcts::kMebibyte);
  REQUIRE(value.selection == poe2::mcts::Selection::kUcb1);
  REQUIRE(value.mcts_net == nullptr);
  REQUIRE(value.puct == 1.0);
  REQUIRE(value.first_play_reduction == 0.0);
  REQUIRE(value.policy_temperature == 1.0);
  REQUIRE(value.tree_reuse);
  REQUIRE(value.threads == 1);
  REQUIRE(error.empty());
}

TEST_CASE("the mcts engine searches with puct and its built-in net by default", "[mcts][cli]") {
  std::string error;
  const std::optional<poe2::mcts::SearchOptions> options = parse_engine({}, error);

  if (!options.has_value()) {
    FAIL("the engine's default options should parse: " + error);
    return;
  }
  REQUIRE(options->selection == poe2::mcts::Selection::kPuct);
  REQUIRE(options->value == poe2::mcts::Value::kNet);
  REQUIRE(options->objective == poe2::mcts::Objective::kWin);
  REQUIRE(options->mcts_net == poe2::mcts::built_in_net());
  REQUIRE(options->net == nullptr);
  REQUIRE(options->puct == 1.0);
  const auto play = poe2::mcts::puct_play_settings(*options->mcts_net);
  REQUIRE(options->first_play_reduction == play.first_play_reduction);
  REQUIRE(options->policy_temperature == play.policy_temperature);
  REQUIRE(options->threads == 1);
  REQUIRE(error.empty());
}

TEST_CASE("puct play defaults follow the loaded policy and leave self-play alone", "[mcts][cli]") {
  for (const auto design :
       {poe2::mcts::kMctsV0Design, poe2::mcts::kMctsV1Design, poe2::mcts::kMctsV2Design,
        poe2::mcts::kMctsV3Design, poe2::mcts::kMctsV4Design, poe2::mcts::kMctsV5Design}) {
    CAPTURE(design);
    std::string error;
    const std::string net = reference_mcts_net(design);
    const bool residual =
        design == poe2::mcts::kMctsV4Design || design == poe2::mcts::kMctsV5Design;
    const auto play = parse_engine({"--net", net}, error);
    const auto raw = parse_engine({"--policy-temperature", "1", "--net", net}, error);
    const auto zero = parse_engine({"--net", net, "--first-play-reduction", "0"}, error);
    const auto teacher = parse({"--value", "net", "--net", net, "--selection", "puct"}, error);
    if (!play || !raw || !zero || !teacher) {
      FAIL("the engine and self-play settings should parse");
      return;
    }
    REQUIRE(play->first_play_reduction == (residual ? 0.3 : 0.2));
    REQUIRE(play->policy_temperature == (residual ? 1.25 : 1.0));
    REQUIRE(raw->policy_temperature == 1.0);
    REQUIRE(raw->first_play_reduction == play->first_play_reduction);
    REQUIRE(zero->policy_temperature == play->policy_temperature);
    REQUIRE(zero->first_play_reduction == 0.0);
    REQUIRE(teacher->first_play_reduction == 0.0);
    REQUIRE(teacher->policy_temperature == 1.0);
  }
}

TEST_CASE("the built-in mcts net is the net file in the repository", "[mcts][cli]") {
  const poe2::mcts::LoadedNet file = poe2::mcts::load_any_net_file(built_in_net_file());
  REQUIRE(file.mcts != nullptr);
  REQUIRE(poe2::mcts::built_in_net()->sha256() == file.mcts->sha256());
  REQUIRE(poe2::mcts::built_in_net()->name() == file.mcts->name());
}

TEST_CASE("the mcts engine searches with random playouts only when asked", "[mcts][cli]") {
  std::string error;
  const std::optional<poe2::mcts::SearchOptions> playouts =
      parse_engine({"--selection", "ucb1", "--value", "playout"}, error);
  if (!playouts.has_value()) {
    FAIL("random playouts should parse: " + error);
    return;
  }
  REQUIRE(*playouts == poe2::mcts::SearchOptions{});

  const std::optional<poe2::mcts::SearchOptions> ucb1 =
      parse_engine({"--selection", "ucb1"}, error);
  if (!ucb1.has_value()) {
    FAIL("ucb1 with the built-in net should parse: " + error);
    return;
  }
  REQUIRE(ucb1->selection == poe2::mcts::Selection::kUcb1);
  REQUIRE(ucb1->value == poe2::mcts::Value::kNet);
  REQUIRE(ucb1->mcts_net == poe2::mcts::built_in_net());
  REQUIRE(ucb1->first_play_reduction == 0.0);

  const std::string minimax_net = reference_net(poe2::minimax::kPatternGainDesign);
  const std::optional<poe2::mcts::SearchOptions> minimax =
      parse_engine({"--selection", "ucb1", "--net", minimax_net}, error);
  if (!minimax.has_value()) {
    FAIL("ucb1 with a minimax net should parse: " + error);
    return;
  }
  REQUIRE(minimax->mcts_net == nullptr);
  REQUIRE(minimax->net != nullptr);

  const std::optional<poe2::mcts::SearchOptions> other =
      parse_engine({"--net", reference_mcts_net(poe2::mcts::kMctsV1Design)}, error);
  if (!other.has_value()) {
    FAIL("another mcts net should parse: " + error);
    return;
  }
  REQUIRE(other->mcts_net != nullptr);
  REQUIRE(other->mcts_net != poe2::mcts::built_in_net());
  REQUIRE(other->selection == poe2::mcts::Selection::kPuct);

  require_engine_rejected(
      {"--value", "playout"},
      "--selection puct searches with --value net; random playouts search with --selection ucb1");
  require_engine_rejected({"--objective", "margin"},
                          "the built-in net, of design " +
                              std::string{poe2::mcts::built_in_net()->design()} +
                              ", needs --objective win");
  require_engine_rejected({"--net", minimax_net},
                          "--selection puct needs a net of an MCTS design (--net)");
  require_engine_rejected({"--exploration", "0.5"},
                          "--exploration is a setting of --selection ucb1");
}

TEST_CASE("mcts options read explicit values", "[mcts][cli]") {
  std::string error;
  const std::string net = reference_net(poe2::minimax::kPatternGainDesign);
  const std::optional<poe2::mcts::SearchOptions> options = parse(
      {"--objective", "margin", "--value", "net", "--net", net, "--exploration", "0.25", "--seed",
       "18446744073709551615", "--tree-mb", "16", "--tree-reuse", "off", "--threads", "256"},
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
  REQUIRE(value.exploration == 0.25);
  REQUIRE(value.seed == 18446744073709551615ULL);
  REQUIRE(value.tree_bytes == 16 * poe2::mcts::kMebibyte);
  REQUIRE_FALSE(value.tree_reuse);
  REQUIRE(value.threads == 256);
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
  require_rejected({"--hash-mb", "2"}, "unknown argument: --hash-mb");
  require_rejected({"--threads"}, "missing value for --threads");
  require_rejected({"--tree-reuse"}, "missing value for --tree-reuse");
  require_rejected({"--objective"}, "missing value for --objective");
  require_rejected({"--value"}, "missing value for --value");
  require_rejected({"--net"}, "missing value for --net");
  require_rejected({"--exploration"}, "missing value for --exploration");
  require_rejected({"--seed"}, "missing value for --seed");
  require_rejected({"--tree-mb"}, "missing value for --tree-mb");
  require_rejected({"--selection"}, "missing value for --selection");
  require_rejected({"--puct"}, "missing value for --puct");
  require_rejected({"--first-play-reduction"}, "missing value for --first-play-reduction");
  require_rejected({"--policy-temperature"}, "missing value for --policy-temperature");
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
  require_rejected({"--selection", "uct"}, "--selection must be ucb1 or puct: uct");
  require_rejected({"--tree-reuse", "yes"}, "--tree-reuse must be on or off: yes");
  require_rejected({"--threads", "0"}, "--threads must be from 1 through 256: 0");
  require_rejected({"--threads", "257"}, "--threads must be from 1 through 256: 257");
  require_rejected({"--threads", "2x"}, "--threads must be from 1 through 256: 2x");
  const std::string net = reference_mcts_net();
  require_rejected({"--selection", "puct", "--value", "net", "--net", net, "--puct", "-1"},
                   "--puct must be a number from 0: -1");
  require_rejected({"--selection", "puct", "--value", "net", "--net", net, "--puct", "inf"},
                   "--puct must be a number from 0: inf");
  require_rejected(
      {"--selection", "puct", "--value", "net", "--net", net, "--first-play-reduction", "1.5"},
      "--first-play-reduction must be a number from 0 through 1: 1.5");
  require_rejected(
      {"--selection", "puct", "--value", "net", "--net", net, "--first-play-reduction", "-0.1"},
      "--first-play-reduction must be a number from 0 through 1: -0.1");
  for (const std::string_view value : {"0", "-1", "nan", "inf"}) {
    require_engine_rejected(
        {"--policy-temperature", value},
        "--policy-temperature must be a positive finite number: " + std::string{value});
  }
}

TEST_CASE("mcts options read puct and its net", "[mcts][cli][puct]") {
  std::string error;
  const std::string net = reference_mcts_net();
  const std::optional<poe2::mcts::SearchOptions> options =
      parse({"--value", "net", "--net", net, "--selection", "puct", "--puct", "2.5",
             "--first-play-reduction", "0.25", "--policy-temperature", "1.5"},
            error);

  if (!options.has_value()) {
    FAIL("puct options should parse: " + error);
    return;
  }
  REQUIRE(options->selection == poe2::mcts::Selection::kPuct);
  REQUIRE(options->mcts_net != nullptr);
  REQUIRE(options->mcts_net->name() == "reference/mcts-v0");
  REQUIRE(options->net == nullptr);
  REQUIRE(options->puct == 2.5);
  REQUIRE(options->first_play_reduction == 0.25);
  REQUIRE(options->policy_temperature == 1.5);
  REQUIRE(error.empty());

  const std::optional<poe2::mcts::SearchOptions> bounds =
      parse({"--selection", "puct", "--value", "net", "--net", net, "--puct", "0",
             "--first-play-reduction", "1"},
            error);
  REQUIRE(bounds.has_value());
}

TEST_CASE("mcts options read ucb1 with an mcts net's value", "[mcts][cli]") {
  std::string error;
  const std::optional<poe2::mcts::SearchOptions> options =
      parse({"--value", "net", "--net", reference_mcts_net(poe2::mcts::kMctsV1Design),
             "--exploration", "0.25"},
            error);
  if (!options.has_value()) {
    FAIL("ucb1 with an mcts net should parse: " + error);
    return;
  }
  REQUIRE(options->selection == poe2::mcts::Selection::kUcb1);
  REQUIRE(options->mcts_net != nullptr);
  REQUIRE(options->mcts_net->design() == poe2::mcts::kMctsV1Design);
  REQUIRE(options->net == nullptr);
  REQUIRE(options->exploration == 0.25);
  REQUIRE(error.empty());
}

TEST_CASE("mcts options refuse settings that do not go together", "[mcts][cli][puct]") {
  const std::string mcts_net = reference_mcts_net();
  const std::string minimax_net = reference_net(poe2::minimax::kPatternGainDesign);
  require_rejected(
      {"--selection", "puct"},
      "--selection puct searches with --value net; random playouts search with --selection ucb1");
  require_rejected({"--selection", "puct", "--value", "net", "--net", minimax_net},
                   "--selection puct needs a net of an MCTS design (--net)");
  require_rejected({"--selection", "puct", "--net", mcts_net},
                   "a net of design mcts-v0 needs --value net");
  require_rejected(
      {"--selection", "puct", "--value", "net", "--net", mcts_net, "--objective", "margin"},
      "a net of design mcts-v0 needs --objective win");
  require_rejected(
      {"--selection", "puct", "--value", "net", "--net", mcts_net, "--exploration", "0.5"},
      "--exploration is a setting of --selection ucb1");
  require_rejected({"--net", mcts_net}, "a net of design mcts-v0 needs --value net");
  require_rejected({"--value", "net", "--net", mcts_net, "--objective", "margin"},
                   "a net of design mcts-v0 needs --objective win");
  require_rejected({"--puct", "1"}, "--puct is a setting of --selection puct");
  require_rejected({"--selection", "ucb1", "--first-play-reduction", "0"},
                   "--first-play-reduction is a setting of --selection puct");
  require_rejected({"--selection", "ucb1", "--policy-temperature", "1"},
                   "--policy-temperature is a setting of --selection puct");

  // The last --net counts.
  std::string error;
  const std::optional<poe2::mcts::SearchOptions> replaced =
      parse({"--net", mcts_net, "--net", minimax_net, "--value", "net"}, error);
  if (!replaced.has_value()) {
    FAIL("a second --net should replace the first: " + error);
    return;
  }
  REQUIRE(replaced->mcts_net == nullptr);
  REQUIRE(replaced->net != nullptr);
}

TEST_CASE("mcts options report a net file that does not load", "[mcts][cli]") {
  const std::string missing = reference_net("no-such-design");
  std::string error;
  REQUIRE_FALSE(parse({"--net", missing}, error).has_value());
  REQUIRE(error.starts_with("could not read net file " + missing));
}
