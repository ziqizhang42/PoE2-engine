#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/minimax/sha256.hpp"
#include "poe2/move.hpp"
#include "poe2/symmetry.hpp"

namespace fs = std::filesystem;
using Catch::Matchers::ContainsSubstring;
using poe2::Bitboard;
using poe2::Position;
using poe2::mcts::MctsNet;
using poe2::mcts::NetOutput;

namespace {

[[nodiscard]] fs::path mcts_net_fixtures() {
  return fs::path{POE2_SOURCE_DIR} / "tests" / "fixtures" / "mcts-nets";
}

[[nodiscard]] fs::path reference_net_path(std::string_view design = poe2::mcts::kMctsV0Design) {
  return mcts_net_fixtures() / std::string{design} / "reference.poe2net";
}

[[nodiscard]] std::vector<std::uint8_t> read_bytes(const fs::path& path) {
  std::ifstream input{path, std::ios::binary};
  REQUIRE(input.good());
  return {std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
}

[[nodiscard]] std::shared_ptr<const MctsNet> reference_net(
    std::string_view design = poe2::mcts::kMctsV0Design) {
  return poe2::mcts::parse_mcts_net(read_bytes(reference_net_path(design)));
}

[[nodiscard]] Position position_from_bitboards(Bitboard player_one, Bitboard player_two) {
  Position position;
  const int ply = std::popcount(player_one | player_two);
  for (int move = 0; move < ply; ++move) {
    Bitboard& remaining = move % 2 == 0 ? player_one : player_two;
    REQUIRE(remaining != 0);
    const int index = std::countr_zero(remaining);
    remaining &= remaining - 1;
    REQUIRE(position.play(poe2::square_from_index(index)));
  }
  return position;
}

[[nodiscard]] Position random_position(std::mt19937_64& random, int stones) {
  Position position;
  while (position.ply() < stones) {
    Bitboard legal_moves = position.legal_moves();
    for (auto skip = random() % static_cast<std::uint64_t>(std::popcount(legal_moves)); skip > 0;
         --skip) {
      legal_moves &= legal_moves - 1;
    }
    REQUIRE(position.play(poe2::square_from_index(std::countr_zero(legal_moves))));
  }
  return position;
}

// Positions with 0 to 48 stones, each a move to make.
[[nodiscard]] std::vector<Position> random_positions(std::uint64_t seed, int count) {
  std::mt19937_64 random{seed};
  std::vector<Position> positions;
  positions.reserve(static_cast<std::size_t>(count));
  for (int sample = 0; sample < count; ++sample) {
    positions.push_back(random_position(random, static_cast<int>(random() % poe2::kCellCount)));
  }
  return positions;
}

[[nodiscard]] NetOutput evaluate(const MctsNet& net, const Position& position,
                                 int handicap_half_points = poe2::kStandardHandicapHalfPoints) {
  NetOutput output;
  net.evaluate(std::span{&position, 1}, std::span{&output, 1}, handicap_half_points);
  return output;
}

// Replaces the integrity check so that a deliberately changed file is otherwise intact.
[[nodiscard]] std::vector<std::uint8_t> resealed(std::vector<std::uint8_t> bytes) {
  bytes.resize(bytes.size() - 32);
  const poe2::minimax::labeling::Sha256Digest digest = poe2::minimax::labeling::sha256(bytes);
  bytes.insert(bytes.end(), digest.begin(), digest.end());
  return bytes;
}

void require_rejected(const std::vector<std::uint8_t>& bytes, std::string_view reason) {
  const auto result = poe2::mcts::try_parse_mcts_net(bytes);
  REQUIRE_FALSE(result.has_value());
  REQUIRE_THAT(result.error(), ContainsSubstring(std::string{reason}));
  try {
    static_cast<void>(poe2::mcts::parse_mcts_net(bytes));
    FAIL("net was accepted");
  } catch (const poe2::minimax::NetError& error) {
    REQUIRE(std::string{error.what()} == result.error());
  }
}

}  // namespace

TEST_CASE("mcts nets put the squares in ten classes, one for each orbit of the board's symmetries",
          "[mcts][net]") {
  const auto& classes = poe2::mcts::square_classes();
  std::set<std::uint8_t> seen;
  for (int index = 0; index < poe2::kCellCount; ++index) {
    seen.insert(classes[static_cast<std::size_t>(index)]);
    for (const poe2::Symmetry symmetry : poe2::kAllSymmetries) {
      const int image =
          poe2::square_index(poe2::transform_square(symmetry, poe2::square_from_index(index)));
      REQUIRE(classes[static_cast<std::size_t>(image)] == classes[static_cast<std::size_t>(index)]);
    }
  }
  REQUIRE(seen.size() == poe2::mcts::kSquareClassCount);
  REQUIRE(classes[0] == 0);
  REQUIRE(classes[1] == 1);
  REQUIRE(classes[24] == poe2::mcts::kSquareClassCount - 1);
  // a2 and b1 are mirror images; b2 is not either's.
  REQUIRE(classes[7] == classes[1]);
  REQUIRE(classes[8] != classes[1]);
}

TEST_CASE("every mcts net design evaluates its reference positions exactly", "[mcts][net]") {
  std::vector<std::string> fixture_designs;
  for (const fs::directory_entry& entry : fs::directory_iterator(mcts_net_fixtures())) {
    fixture_designs.push_back(entry.path().filename().string());
  }
  std::ranges::sort(fixture_designs);
  std::vector<std::string> supported;
  for (const std::string_view design : poe2::mcts::supported_mcts_net_designs()) {
    supported.emplace_back(design);
  }
  std::ranges::sort(supported);
  REQUIRE(fixture_designs == supported);

  for (const std::string& design : fixture_designs) {
    const poe2::mcts::LoadedNet loaded =
        poe2::mcts::load_any_net_file(mcts_net_fixtures() / design / "reference.poe2net");
    REQUIRE(loaded.minimax == nullptr);
    REQUIRE(loaded.mcts != nullptr);
    REQUIRE(loaded.mcts->design() == design);

    std::ifstream positions{mcts_net_fixtures() / design / "positions.txt"};
    std::string line;
    std::size_t checked = 0;
    while (std::getline(positions, line)) {
      if (line.empty() || line.front() == '#') {
        continue;
      }
      std::istringstream fields{line};
      std::string player_one;
      std::string player_two;
      NetOutput expected;
      REQUIRE(static_cast<bool>(fields >> player_one >> player_two >> expected.value_logit));
      const Position position = position_from_bitboards(std::stoull(player_one, nullptr, 16),
                                                        std::stoull(player_two, nullptr, 16));
      for (Bitboard squares = position.legal_moves(); squares != 0; squares &= squares - 1) {
        REQUIRE(static_cast<bool>(
            fields >> expected.policy_logits[static_cast<std::size_t>(std::countr_zero(squares))]));
      }
      std::string trailing;
      REQUIRE_FALSE(static_cast<bool>(fields >> trailing));
      // The trainer wrote these values with margins at self-play's handicap.
      REQUIRE(evaluate(*loaded.mcts, position, poe2::kReferenceHandicapHalfPoints) == expected);
      ++checked;
    }
    REQUIRE(checked >= 1000);
  }
}

TEST_CASE("mcts net files carry their name and identity and have one encoding", "[mcts][net]") {
  const std::vector<std::uint8_t> bytes = read_bytes(reference_net_path());
  const std::shared_ptr<const MctsNet> net = poe2::mcts::parse_mcts_net(bytes);
  REQUIRE(net->design() == poe2::mcts::kMctsV0Design);
  REQUIRE(net->name() == "reference/mcts-v0");
  REQUIRE(net->sha256().size() == 64);
  REQUIRE(net->id() == net->sha256().substr(0, 12));
  REQUIRE(poe2::mcts::serialize_mcts_net(net->metadata(), net->parameters()) == bytes);

  poe2::mcts::MctsNetParameters changed = net->parameters();
  changed.value_slope.back() = static_cast<std::int16_t>(changed.value_slope.back() + 1);
  const std::shared_ptr<const MctsNet> other =
      poe2::mcts::parse_mcts_net(poe2::mcts::serialize_mcts_net({{"name", "test/net"}}, changed));
  REQUIRE(other->parameters() == changed);
  REQUIRE(other->name() == "test/net");
  REQUIRE(other->sha256() != net->sha256());
}

TEST_CASE("an mcts-v1 net carries its line and gain weights and has one encoding", "[mcts][net]") {
  const std::vector<std::uint8_t> bytes = read_bytes(reference_net_path(poe2::mcts::kMctsV1Design));
  const std::shared_ptr<const MctsNet> net = poe2::mcts::parse_mcts_net(bytes);
  REQUIRE(net->design() == poe2::mcts::kMctsV1Design);
  REQUIRE(net->name() == "reference/mcts-v1");
  REQUIRE(net->parameters().value_patterns.has_value());
  REQUIRE(poe2::mcts::serialize_mcts_net(net->metadata(), net->parameters()) == bytes);

  poe2::mcts::MctsNetParameters changed = net->parameters();
  if (changed.value_patterns.has_value()) {
    std::int16_t& last_gain_weight = changed.value_patterns->gain.back();
    last_gain_weight = static_cast<std::int16_t>(last_gain_weight + 1);
  }
  const std::shared_ptr<const MctsNet> other =
      poe2::mcts::parse_mcts_net(poe2::mcts::serialize_mcts_net({{"name", "test/net"}}, changed));
  REQUIRE(other->parameters() == changed);

  // Without its line and gain weights, the same net is one of design mcts-v0.
  poe2::mcts::MctsNetParameters without = net->parameters();
  without.value_patterns.reset();
  REQUIRE(poe2::mcts::parse_mcts_net(poe2::mcts::serialize_mcts_net({{"name", "x"}}, without))
              ->design() == poe2::mcts::kMctsV0Design);

  constexpr std::size_t kFirstTableSizeOffset = 56;
  constexpr std::size_t kLineTableSizeOffset =
      kFirstTableSizeOffset + (std::size_t{5} * sizeof(std::uint32_t));
  std::vector<std::uint8_t> sizes = bytes;
  ++sizes[kLineTableSizeOffset];
  require_rejected(resealed(sizes), "net table sizes do not match design mcts-v1");
}

TEST_CASE("an mcts-v2 net carries its policy line weights and has one encoding", "[mcts][net]") {
  const std::vector<std::uint8_t> bytes = read_bytes(reference_net_path(poe2::mcts::kMctsV2Design));
  const std::shared_ptr<const MctsNet> net = poe2::mcts::parse_mcts_net(bytes);
  REQUIRE(net->design() == poe2::mcts::kMctsV2Design);
  REQUIRE(net->name() == "reference/mcts-v2");
  REQUIRE(net->parameters().value_patterns.has_value());
  REQUIRE(net->parameters().policy_patterns.has_value());
  REQUIRE(poe2::mcts::serialize_mcts_net(net->metadata(), net->parameters()) == bytes);

  poe2::mcts::MctsNetParameters changed = net->parameters();
  if (changed.policy_patterns.has_value()) {
    std::int16_t& last_weight = changed.policy_patterns->line.back();
    last_weight = static_cast<std::int16_t>(last_weight + 1);
  }
  const std::shared_ptr<const MctsNet> other =
      poe2::mcts::parse_mcts_net(poe2::mcts::serialize_mcts_net({{"name", "test/net"}}, changed));
  REQUIRE(other->parameters() == changed);

  // Without its policy line weights, the same net is one of design mcts-v1, which evaluates the
  // same value.
  poe2::mcts::MctsNetParameters without = net->parameters();
  without.policy_patterns.reset();
  const std::shared_ptr<const MctsNet> v1 =
      poe2::mcts::parse_mcts_net(poe2::mcts::serialize_mcts_net({{"name", "x"}}, without));
  REQUIRE(v1->design() == poe2::mcts::kMctsV1Design);
  for (const Position& position : random_positions(8, 40)) {
    REQUIRE(evaluate(*v1, position).value_logit == evaluate(*net, position).value_logit);
  }

  poe2::mcts::MctsNetParameters headless = net->parameters();
  headless.value_patterns.reset();
  REQUIRE_THROWS_WITH((MctsNet{"0", {{"name", "x"}}, headless}),
                      "an mcts-v2 net needs mcts-v1's line and gain weights");
  poe2::mcts::MctsNetParameters short_policy = net->parameters();
  if (short_policy.policy_patterns.has_value()) {
    short_policy.policy_patterns->line.pop_back();
  }
  REQUIRE_THROWS_WITH((MctsNet{"0", {{"name", "x"}}, short_policy}),
                      "an mcts-v2 net needs 25011 policy line weights");

  constexpr std::size_t kFirstTableSizeOffset = 56;
  constexpr std::size_t kPolicyTableSizeOffset =
      kFirstTableSizeOffset + (std::size_t{7} * sizeof(std::uint32_t));
  std::vector<std::uint8_t> sizes = bytes;
  ++sizes[kPolicyTableSizeOffset];
  require_rejected(resealed(sizes), "net table sizes do not match design mcts-v2");
}

TEST_CASE("an mcts-v3 net carries its NNUE value weights and has one encoding", "[mcts][net]") {
  const std::vector<std::uint8_t> bytes = read_bytes(reference_net_path(poe2::mcts::kMctsV3Design));
  const std::shared_ptr<const MctsNet> net = poe2::mcts::parse_mcts_net(bytes);
  REQUIRE(net->design() == poe2::mcts::kMctsV3Design);
  REQUIRE(net->name() == "reference/mcts-v3");
  REQUIRE_FALSE(net->parameters().value_patterns.has_value());
  REQUIRE(net->parameters().policy_patterns.has_value());
  REQUIRE(net->parameters().value_nnue.has_value());
  REQUIRE(poe2::mcts::serialize_mcts_net(net->metadata(), net->parameters()) == bytes);

  poe2::mcts::MctsNetParameters changed = net->parameters();
  if (changed.value_nnue.has_value()) {
    changed.value_nnue->b3 += 1;
    changed.value_nnue->margin_slope =
        static_cast<std::int16_t>(changed.value_nnue->margin_slope + 1);
  }
  const std::shared_ptr<const MctsNet> other =
      poe2::mcts::parse_mcts_net(poe2::mcts::serialize_mcts_net({{"name", "test/v3"}}, changed));
  REQUIRE(other->parameters() == changed);

  // Reject malformed combinations and out-of-range NNUE bounds.
  poe2::mcts::MctsNetParameters bad = net->parameters();
  bad.policy_patterns.reset();
  REQUIRE_THROWS_WITH((MctsNet{"0", {{"name", "x"}}, bad}),
                      "an mcts-v3 net needs mcts-v2's policy line weights");

  bad = net->parameters();
  bad.value_patterns.emplace();
  REQUIRE_THROWS_WITH((MctsNet{"0", {{"name", "x"}}, bad}),
                      "an mcts-v3 net cannot also carry mcts-v1's line and gain weights");

  bad = net->parameters();
  bad.value_intercept.front() = 1;
  REQUIRE_THROWS_WITH((MctsNet{"0", {{"name", "x"}}, bad}),
                      "an mcts-v3 net must leave value_intercept and value_slope at zero");

  const auto require_bad_nnue = [&](auto mutate, std::string_view reason) {
    poe2::mcts::MctsNetParameters mutated = net->parameters();
    REQUIRE(mutated.value_nnue.has_value());
    if (mutated.value_nnue.has_value()) {
      mutate(*mutated.value_nnue);
    }
    require_rejected(poe2::mcts::serialize_mcts_net({{"name", "x"}}, mutated), reason);
  };
  require_bad_nnue([](auto& nnue) { nnue.line_emb.front() = poe2::mcts::kV3MaxLineEmbedding + 1; },
                   "mcts-v3 line embeddings must lie within +/-900");
  require_bad_nnue([](auto& nnue) { nnue.w1_line.front() = -(poe2::mcts::kV3MaxW1Line + 1); },
                   "mcts-v3 w1_line weights must lie within +/-4096");
  require_bad_nnue([](auto& nnue) { nnue.b1_ply.front() = poe2::mcts::kMaximumValueIntercept + 1; },
                   "mcts-v3 b1_ply biases must lie within +/-2^24");
  require_bad_nnue([](auto& nnue) { nnue.b2.front() = poe2::mcts::kV3MaxHiddenBias + 1; },
                   "mcts-v3 hidden biases must lie within +/-2^26");
  require_bad_nnue([](auto& nnue) { nnue.b3 = -(poe2::mcts::kV3MaxHiddenBias + 1); },
                   "mcts-v3 hidden biases must lie within +/-2^26");
  require_bad_nnue([](auto& nnue) { nnue.margin_slope = -1; },
                   "mcts-v3 margin_slope must be non-negative");

  constexpr std::size_t kFirstTableSizeOffset = 56;
  constexpr std::size_t kV3EmbTableSizeOffset =
      kFirstTableSizeOffset + (std::size_t{4} * sizeof(std::uint32_t));
  std::vector<std::uint8_t> sizes = bytes;
  ++sizes[kV3EmbTableSizeOffset];
  require_rejected(resealed(sizes), "net table sizes do not match design mcts-v3");
}

TEST_CASE("mcts-v3 SIMD value evaluation matches the portable reference", "[mcts][net]") {
  const std::shared_ptr<const MctsNet> net = reference_net(poe2::mcts::kMctsV3Design);
  for (const Position& position : random_positions(31, 300)) {
    for (const int handicap :
         {0, poe2::kReferenceHandicapHalfPoints, poe2::kStandardHandicapHalfPoints,
          poe2::mcts::kLargestNetHandicapHalfPoints, -poe2::mcts::kLargestNetHandicapHalfPoints}) {
      const NetOutput output = evaluate(*net, position, handicap);
      REQUIRE(output.value_logit ==
              poe2::mcts::evaluate_v3_value_portable(*net, position, handicap));
    }
  }

  // Adversarial boundary weights at the exact maximum allowed magnitudes stay overflow-free and
  // match between SIMD and portable paths.
  poe2::mcts::MctsNetParameters extreme = net->parameters();
  REQUIRE(extreme.value_nnue.has_value());
  if (extreme.value_nnue.has_value()) {
    poe2::mcts::ValueNnueParameters& nnue = *extreme.value_nnue;
    std::ranges::fill(nnue.line_emb, poe2::mcts::kV3MaxLineEmbedding);
    std::ranges::fill(nnue.w1_line, poe2::mcts::kV3MaxW1Line);
    std::ranges::fill(nnue.w1_board, std::int16_t{32767});
    std::ranges::fill(nnue.b1_ply, poe2::mcts::kMaximumValueIntercept);
    std::ranges::fill(nnue.w2, std::int16_t{32767});
    std::ranges::fill(nnue.b2, poe2::mcts::kV3MaxHiddenBias);
    std::ranges::fill(nnue.w3, std::int16_t{32767});
    nnue.b3 = poe2::mcts::kV3MaxHiddenBias;
    nnue.margin_slope = std::int16_t{32767};
  }
  const std::shared_ptr<const MctsNet> extreme_net =
      poe2::mcts::parse_mcts_net(poe2::mcts::serialize_mcts_net({{"name", "extreme"}}, extreme));
  for (const Position& position : random_positions(32, 20)) {
    for (const int handicap :
         {poe2::mcts::kLargestNetHandicapHalfPoints, -poe2::mcts::kLargestNetHandicapHalfPoints}) {
      REQUIRE(evaluate(*extreme_net, position, handicap).value_logit ==
              poe2::mcts::evaluate_v3_value_portable(*extreme_net, position, handicap));
    }
  }
}

TEST_CASE("an mcts-v4 net carries its policy residual and has one encoding", "[mcts][net]") {
  const std::vector<std::uint8_t> bytes = read_bytes(reference_net_path(poe2::mcts::kMctsV4Design));
  const std::shared_ptr<const MctsNet> net = poe2::mcts::parse_mcts_net(bytes);
  REQUIRE(net->design() == poe2::mcts::kMctsV4Design);
  REQUIRE(net->name() == "reference/mcts-v4");
  REQUIRE(net->parameters().policy_patterns.has_value());
  REQUIRE(net->parameters().value_nnue.has_value());
  REQUIRE(net->parameters().policy_residual.has_value());
  REQUIRE(poe2::mcts::serialize_mcts_net(net->metadata(), net->parameters()) == bytes);

  // Without its residual it is the mcts-v3 net it was built on.
  poe2::mcts::MctsNetParameters without = net->parameters();
  without.policy_residual.reset();
  REQUIRE(poe2::mcts::serialize_mcts_net({{"name", "reference/mcts-v3"}}, without) ==
          read_bytes(reference_net_path(poe2::mcts::kMctsV3Design)));

  poe2::mcts::MctsNetParameters changed = net->parameters();
  if (changed.policy_residual.has_value()) {
    changed.policy_residual->rows.back() = -poe2::mcts::kV4MaxRow;
    changed.policy_residual->out.front() = std::int16_t{-32768};
  }
  const std::shared_ptr<const MctsNet> other =
      poe2::mcts::parse_mcts_net(poe2::mcts::serialize_mcts_net({{"name", "test/v4"}}, changed));
  REQUIRE(other->parameters() == changed);

  poe2::mcts::MctsNetParameters bad = net->parameters();
  bad.value_nnue.reset();
  REQUIRE_THROWS_WITH((MctsNet{"0", {{"name", "x"}}, bad}),
                      "an mcts-v4 net needs mcts-v3's NNUE value weights");
  REQUIRE_THROWS_WITH(poe2::mcts::serialize_mcts_net({{"name", "x"}}, bad),
                      "an mcts-v4 net needs mcts-v3's NNUE value weights");

  const auto require_bad_residual = [&](auto mutate, std::string_view reason) {
    poe2::mcts::MctsNetParameters mutated = net->parameters();
    REQUIRE(mutated.policy_residual.has_value());
    if (mutated.policy_residual.has_value()) {
      mutate(*mutated.policy_residual);
    }
    require_rejected(poe2::mcts::serialize_mcts_net({{"name", "x"}}, mutated), reason);
  };
  require_bad_residual([](auto& residual) { residual.rows.front() = std::int8_t{-128}; },
                       "mcts-v4 policy rows must lie within +/-127");
  require_bad_residual([](auto& residual) { residual.base.back() = poe2::mcts::kV4MaxBase + 1; },
                       "mcts-v4 policy base weights must lie within +/-4096");
  require_bad_residual(
      [](auto& residual) { residual.own_gain.front() = poe2::mcts::kV4MaxGainWeight + 1; },
      "mcts-v4 policy gain weights must lie within +/-128");
  require_bad_residual(
      [](auto& residual) { residual.opponent_gain.back() = -(poe2::mcts::kV4MaxGainWeight + 1); },
      "mcts-v4 policy gain weights must lie within +/-128");
  bad = net->parameters();
  if (bad.policy_residual.has_value()) {
    bad.policy_residual->context.pop_back();
  }
  REQUIRE_THROWS_WITH((MctsNet{"0", {{"name", "x"}}, bad}),
                      "mcts-v4 policy residual sizes do not match design mcts-v4");

  constexpr std::size_t kFirstTableSizeOffset = 56;
  constexpr std::size_t kRowsTableSizeOffset =
      kFirstTableSizeOffset + (std::size_t{13} * sizeof(std::uint32_t));
  std::vector<std::uint8_t> sizes = bytes;
  ++sizes[kRowsTableSizeOffset];
  require_rejected(resealed(sizes), "net table sizes do not match design mcts-v4");
}

TEST_CASE("mcts-v5 extends only the residual policy of mcts-v4", "[mcts][net]") {
  const auto v4 = reference_net(poe2::mcts::kMctsV4Design);
  const auto v5 = reference_net(poe2::mcts::kMctsV5Design);
  const auto bytes = read_bytes(reference_net_path(poe2::mcts::kMctsV5Design));
  REQUIRE(v5->name() == "reference/mcts-v5");
  REQUIRE(poe2::mcts::serialize_mcts_net(v5->metadata(), v5->parameters()) == bytes);
  auto parameters = v5->parameters();
  parameters.policy_mix.reset();
  REQUIRE(parameters == v4->parameters());
  parameters = v5->parameters();
  if (!parameters.policy_mix.has_value()) {
    FAIL("the reference net must contain a policy mix");
    return;
  }
  auto& mix = *parameters.policy_mix;
  mix.out.fill(0);
  const MctsNet zero{"0", {{"name", "zero"}}, parameters};
  bool changed = false;
  for (const Position& position : random_positions(33, 100)) {
    const NetOutput base = evaluate(*v4, position);
    const NetOutput mixed = evaluate(*v5, position);
    REQUIRE(evaluate(zero, position) == base);
    REQUIRE(mixed.value_logit == base.value_logit);
    changed |= mixed.policy_logits != base.policy_logits;
  }
  REQUIRE(changed);

  mix.matrix.back() = 128;
  require_rejected(poe2::mcts::serialize_mcts_net(v5->metadata(), parameters),
                   "mcts-v5 policy mix matrix must fit int8");
  parameters.policy_residual.reset();
  REQUIRE_THROWS_WITH(poe2::mcts::serialize_mcts_net(v5->metadata(), parameters),
                      "an mcts-v5 net needs the policy residual");
}

TEST_CASE("the residual policy matches the scalar reference", "[mcts][net]") {
  // The last two hold a gain above the residual's cap, the side to move's and the opponent's.
  std::vector<Position> positions = random_positions(33, 300);
  positions.push_back(position_from_bitboards(0x00000000092a8e77, 0x000007fff0000000));
  positions.push_back(position_from_bitboards(0x00000000092a8e77, 0x000003fff0000000));
  const auto require_portable = [&](const MctsNet& net, std::span<const int> handicaps) {
    for (const Position& position : positions) {
      for (const int handicap : handicaps) {
        const NetOutput output = evaluate(net, position, handicap);
        REQUIRE(output.policy_logits ==
                poe2::mcts::evaluate_v4_policy_portable(net, position, handicap));
        REQUIRE(output.value_logit ==
                poe2::mcts::evaluate_v3_value_portable(net, position, handicap));
      }
    }
  };
  const std::shared_ptr<const MctsNet> net = reference_net(poe2::mcts::kMctsV4Design);
  constexpr std::array kHandicaps{
      0, poe2::kReferenceHandicapHalfPoints, poe2::kStandardHandicapHalfPoints,
      poe2::mcts::kLargestNetHandicapHalfPoints, -poe2::mcts::kLargestNetHandicapHalfPoints};
  require_portable(*net, kHandicaps);

  const auto v5 = reference_net(poe2::mcts::kMctsV5Design);
  require_portable(*v5, kHandicaps);

  // Every weight at its bound, all one sign, reaches the largest pre-activations the design
  // allows, one way and then the other, and the 16-bit lanes still agree with 32-bit arithmetic.
  for (const int sign : {1, -1}) {
    poe2::mcts::MctsNetParameters extreme = net->parameters();
    REQUIRE(extreme.policy_residual.has_value());
    if (extreme.policy_residual.has_value()) {
      poe2::mcts::PolicyResidualParameters& residual = *extreme.policy_residual;
      std::ranges::fill(residual.rows, static_cast<std::int8_t>(sign * poe2::mcts::kV4MaxRow));
      std::ranges::fill(residual.base, static_cast<std::int16_t>(sign * poe2::mcts::kV4MaxBase));
      std::ranges::fill(residual.own_gain,
                        static_cast<std::int16_t>(sign * poe2::mcts::kV4MaxGainWeight));
      std::ranges::fill(residual.opponent_gain,
                        static_cast<std::int16_t>(sign * poe2::mcts::kV4MaxGainWeight));
      std::ranges::fill(residual.context, static_cast<std::int16_t>(sign * 32767));
      std::ranges::fill(residual.out, std::int16_t{32767});
    }
    const std::shared_ptr<const MctsNet> extreme_net =
        poe2::mcts::parse_mcts_net(poe2::mcts::serialize_mcts_net({{"name", "extreme"}}, extreme));
    constexpr std::array kExtremeHandicaps{poe2::mcts::kLargestNetHandicapHalfPoints,
                                           -poe2::mcts::kLargestNetHandicapHalfPoints};
    require_portable(*extreme_net, kExtremeHandicaps);
    auto& mix = extreme.policy_mix.emplace();
    mix.matrix.fill(sign == 1 ? 127 : -128);
    mix.bias.fill(sign == 1 ? 32767 : -32768);
    mix.out.fill(sign == 1 ? -32768 : 32767);
    require_portable(MctsNet{"0", {{"name", "extreme/v5"}}, extreme}, kExtremeHandicaps);
  }
}

TEST_CASE("an mcts-v4 net's policy reads the handicap only through its context", "[mcts][net]") {
  const std::shared_ptr<const MctsNet> net = reference_net(poe2::mcts::kMctsV4Design);
  poe2::mcts::MctsNetParameters parameters = net->parameters();
  REQUIRE(parameters.policy_residual.has_value());
  if (parameters.policy_residual.has_value()) {
    std::ranges::fill(parameters.policy_residual->context, std::int16_t{0});
  }
  const std::shared_ptr<const MctsNet> without_context = poe2::mcts::parse_mcts_net(
      poe2::mcts::serialize_mcts_net({{"name", "no context"}}, parameters));
  bool moved = false;
  for (const Position& position : random_positions(34, 100)) {
    const NetOutput standard = evaluate(*net, position);
    const NetOutput standard_without = evaluate(*without_context, position);
    for (const int handicap : {0, 12, poe2::mcts::kLargestNetHandicapHalfPoints,
                               -poe2::mcts::kLargestNetHandicapHalfPoints}) {
      REQUIRE(evaluate(*without_context, position, handicap).policy_logits ==
              standard_without.policy_logits);
      moved = moved || evaluate(*net, position, handicap).policy_logits != standard.policy_logits;
    }
  }
  REQUIRE(moved);
}

TEST_CASE("mcts-v2 numbers each line pattern's empty places, a pattern and its reverse as one",
          "[mcts][net]") {
  const std::vector<std::uint16_t> classes = poe2::mcts::policy_line_classes();
  REQUIRE(classes.size() == poe2::mcts::kLinePatternCount * poe2::kBoardSize);
  std::vector<int> seen(poe2::mcts::kPolicyLineClassCount);
  int first_pattern = 0;
  int pattern_count = 9;
  for (int length = 2; length <= poe2::kBoardSize; ++length) {
    for (int code = 0; code < pattern_count; ++code) {
      int reversed = 0;
      for (int digits = code, place = 0; place < length; ++place, digits /= 3) {
        reversed = (reversed * 3) + (digits % 3);
      }
      int digits = code;
      for (int place = 0; place < poe2::kBoardSize; ++place, digits /= 3) {
        const int marked_index = ((first_pattern + code) * poe2::kBoardSize) + place;
        const auto marked = static_cast<std::size_t>(marked_index);
        if (place >= length || digits % 3 != 0) {
          REQUIRE(classes[marked] == poe2::mcts::kPolicyLineClassCount);
          continue;
        }
        REQUIRE(classes[marked] < poe2::mcts::kPolicyLineClassCount);
        ++seen[classes[marked]];
        const int mirrored_index =
            ((first_pattern + reversed) * poe2::kBoardSize) + (length - 1 - place);
        const auto mirrored = static_cast<std::size_t>(mirrored_index);
        REQUIRE(classes[mirrored] == classes[marked]);
      }
    }
    first_pattern += pattern_count;
    pattern_count *= 3;
  }
  // Every class holds one marked pattern, or two that reverse into each other.
  REQUIRE(std::ranges::all_of(seen, [](int count) { return count == 1 || count == 2; }));
  // The first classes are those of two-square lines: both empty, marked at either place, then one
  // stone of the side to move beside the mark.
  REQUIRE(classes[0] == 0);
  REQUIRE(classes[1] == 0);
  REQUIRE(classes[poe2::kBoardSize] == poe2::mcts::kPolicyLineClassCount);
  REQUIRE(classes[poe2::kBoardSize + 1] == 1);
}

TEST_CASE("an mcts net judges a leaf from its bitboards as it evaluates the position",
          "[mcts][net]") {
  const std::string_view design = GENERATE(from_range(poe2::mcts::supported_mcts_net_designs()));
  const std::shared_ptr<const MctsNet> net = reference_net(design);
  for (const Position& position : random_positions(9, 200)) {
    const NetOutput output = evaluate(*net, position);
    const Bitboard one = position.board().bits(poe2::Player::kOne);
    const Bitboard two = position.board().bits(poe2::Player::kTwo);
    poe2::mcts::LeafEvaluation leaf;
    net->evaluate_leaf(one, two, position.side_to_move(), position.ply(),
                       poe2::kStandardHandicapHalfPoints, true, leaf);
    REQUIRE(leaf.value_logit == output.value_logit);
    const std::array<float, poe2::kCellCount> priors =
        poe2::mcts::policy_priors(output, position.legal_moves());
    REQUIRE(leaf.move_count == static_cast<std::size_t>(std::popcount(position.legal_moves())));
    for (std::size_t index = 0; index < leaf.move_count; ++index) {
      REQUIRE(leaf.priors[index] == priors[leaf.moves[index]]);
    }
    poe2::mcts::LeafEvaluation value_only;
    net->evaluate_leaf(one, two, position.side_to_move(), position.ply(),
                       poe2::kStandardHandicapHalfPoints, false, value_only);
    REQUIRE(value_only.value_logit == output.value_logit);
    REQUIRE(value_only.move_count == 0);
  }
}

TEST_CASE("policy temperature scales only the legal logits in the leaf softmax", "[mcts][net]") {
  const std::string_view design = GENERATE(from_range(poe2::mcts::supported_mcts_net_designs()));
  const auto net = reference_net(design);
  for (const Position& position : random_positions(15, 30)) {
    const NetOutput output = evaluate(*net, position);
    for (const double temperature : {0.5, 1.0, 1.25, 2.0}) {
      poe2::mcts::LeafEvaluation leaf;
      net->evaluate_leaf(position.board().bits(poe2::Player::kOne),
                         position.board().bits(poe2::Player::kTwo), position.side_to_move(),
                         position.ply(), poe2::kStandardHandicapHalfPoints, true, leaf,
                         temperature);
      REQUIRE(leaf.value_logit == output.value_logit);
      REQUIRE(leaf.move_count == static_cast<std::size_t>(std::popcount(position.legal_moves())));
      const auto logit = [&](std::size_t i) { return output.policy_logits[leaf.moves[i]]; };
      auto largest = logit(0);
      for (std::size_t i = 1; i < leaf.move_count; ++i) {
        largest = std::max(largest, logit(i));
      }
      const auto weight = [&](std::size_t i) {
        return std::exp((static_cast<double>(logit(i)) - largest) /
                        (poe2::mcts::kLogitScale * temperature));
      };
      double total = 0.0;
      for (std::size_t i = 0; i < leaf.move_count; ++i) {
        total += weight(i);
      }
      for (std::size_t i = 0; i < leaf.move_count; ++i) {
        REQUIRE(leaf.priors[i] == static_cast<float>(weight(i) / total));
      }
    }
  }
}

TEST_CASE("an mcts-v1 net numbers line patterns as minimax's pattern-gain does", "[mcts][net]") {
  // A pattern-gain net whose first knot's weight for each orbit is the orbit's number shows its
  // numbering in its lookup table at ply 0, which holds 28 times that knot's weight.
  poe2::minimax::PatternGainParameters parameters;
  parameters.line_knots = poe2::minimax::kPatternGainLineKnots;
  parameters.gain_knots = poe2::minimax::kPatternGainKnots;
  for (std::size_t orbit = 0; orbit < poe2::minimax::kPatternGainOrbitCount; ++orbit) {
    parameters.line_weights[orbit] = static_cast<std::int16_t>(orbit);
  }
  const poe2::minimax::Net minimax_net{"0", {{"name", "orbits"}}, parameters};
  const auto& numerators = minimax_net.pattern_gain().line_weights.front();
  const auto& orbits = poe2::mcts::line_pattern_orbits();
  static_assert(poe2::mcts::kLinePatternCount == poe2::minimax::kPatternGainRawPatternCount);
  static_assert(poe2::mcts::kLinePatternOrbitCount == poe2::minimax::kPatternGainOrbitCount);
  for (std::size_t pattern = 0; pattern < orbits.size(); ++pattern) {
    REQUIRE(numerators[pattern] == 28 * std::int32_t{orbits[pattern]});
  }
  REQUIRE(std::ranges::max(orbits) + 1 == poe2::mcts::kLinePatternOrbitCount);
}

TEST_CASE("mcts nets the engine cannot run are refused", "[mcts][net]") {
  const std::vector<std::uint8_t> valid = read_bytes(reference_net_path());
  constexpr std::size_t kFractionalBitsOffset = 48;
  constexpr std::size_t kFirstTableSizeOffset = 56;

  std::vector<std::uint8_t> bits = valid;
  bits[kFractionalBitsOffset] = 5;
  require_rejected(resealed(bits),
                   "net design mcts-v0 requires 10 fractional bits; the file has 5");

  std::vector<std::uint8_t> sizes = valid;
  ++sizes[kFirstTableSizeOffset];
  require_rejected(resealed(sizes), "net table sizes do not match design mcts-v0");

  std::vector<std::uint8_t> damaged = valid;
  ++damaged[kFirstTableSizeOffset + 40];
  require_rejected(damaged, "net file is damaged");

  poe2::mcts::MctsNetParameters parameters = reference_net()->parameters();
  parameters.value_intercept.front() = poe2::mcts::kMaximumValueIntercept + 1;
  require_rejected(poe2::mcts::serialize_mcts_net({{"name", "x"}}, parameters),
                   "net value intercepts must lie within +/-2^24");
  REQUIRE_THROWS_AS((MctsNet{"0", {{"name", "x"}}, parameters}), poe2::minimax::NetError);
  parameters.value_intercept.front() = -poe2::mcts::kMaximumValueIntercept;
  REQUIRE(
      poe2::mcts::try_parse_mcts_net(poe2::mcts::serialize_mcts_net({{"name", "x"}}, parameters))
          .has_value());

  const fs::path minimax_net = fs::path{POE2_SOURCE_DIR} / "tests" / "fixtures" / "nets" /
                               std::string{poe2::minimax::kPatternGainDesign} / "reference.poe2net";
  require_rejected(read_bytes(minimax_net),
                   "net design \"pattern-gain-v1\" is not supported by this engine (supported: "
                   "mcts-v0, mcts-v1, mcts-v2, mcts-v3, mcts-v4, mcts-v5)");
  const auto refused = poe2::minimax::try_parse_net(valid);
  REQUIRE_FALSE(refused.has_value());
  REQUIRE(refused.error() ==
          "net design \"mcts-v0\" is not supported by this engine (supported: pattern-gain-v1, "
          "pattern-gain-v2, pattern-gain-v3, pattern-gain-v4)");
}

TEST_CASE("mcts loads a net of either engine's designs and names every design it runs",
          "[mcts][net]") {
  const fs::path fixtures = fs::path{POE2_SOURCE_DIR} / "tests" / "fixtures" / "nets";
  for (const std::string_view design : poe2::minimax::supported_net_designs()) {
    const poe2::mcts::LoadedNet loaded =
        poe2::mcts::load_any_net_file(fixtures / std::string{design} / "reference.poe2net");
    REQUIRE(loaded.mcts == nullptr);
    REQUIRE(loaded.minimax != nullptr);
    REQUIRE(loaded.minimax->design() == design);
  }

  std::vector<std::uint8_t> other = read_bytes(reference_net_path());
  constexpr std::size_t kDesignOffset = 16;
  other[kDesignOffset] = 'n';
  const fs::path path = fs::temp_directory_path() / "poe2-mcts-net-test-other.poe2net";
  {
    std::ofstream output{path, std::ios::binary};
    const std::vector<std::uint8_t> bytes = resealed(other);
    output.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
  }
  try {
    static_cast<void>(poe2::mcts::load_any_net_file(path));
    FAIL("net was accepted");
  } catch (const poe2::minimax::NetError& error) {
    REQUIRE(std::string{error.what()} ==
            "net file " + path.string() +
                ": net design \"ncts-v0\" is not supported by this engine (supported: "
                "pattern-gain-v1, pattern-gain-v2, pattern-gain-v3, pattern-gain-v4, mcts-v0, "
                "mcts-v1, mcts-v2, "
                "mcts-v3, mcts-v4, "
                "mcts-v5)");
  }
  fs::remove(path);

  REQUIRE_THROWS_WITH(poe2::mcts::load_any_net_file(fixtures / "missing.poe2net"),
                      ContainsSubstring("could not read net file "));
}

TEST_CASE("an mcts net turns its policy with the board and keeps its value", "[mcts][net]") {
  const std::string_view design = GENERATE(from_range(poe2::mcts::supported_mcts_net_designs()));
  const std::shared_ptr<const MctsNet> net = reference_net(design);
  for (const Position& position : random_positions(5, 60)) {
    const NetOutput output = evaluate(*net, position);
    for (const poe2::Symmetry symmetry : poe2::kAllSymmetries) {
      const Position turned = position_from_bitboards(
          poe2::transform_bitboard(symmetry, position.board().bits(poe2::Player::kOne)),
          poe2::transform_bitboard(symmetry, position.board().bits(poe2::Player::kTwo)));
      const NetOutput turned_output = evaluate(*net, turned);
      REQUIRE(turned_output.value_logit == output.value_logit);
      for (int index = 0; index < poe2::kCellCount; ++index) {
        const int image =
            poe2::square_index(poe2::transform_square(symmetry, poe2::square_from_index(index)));
        REQUIRE(turned_output.policy_logits[static_cast<std::size_t>(image)] ==
                output.policy_logits[static_cast<std::size_t>(index)]);
      }
    }
  }
}

TEST_CASE("an mcts net evaluates many positions as it does each alone", "[mcts][net]") {
  const std::string_view design = GENERATE(from_range(poe2::mcts::supported_mcts_net_designs()));
  const std::shared_ptr<const MctsNet> net = reference_net(design);
  const std::vector<Position> positions = random_positions(6, 40);
  std::vector<NetOutput> outputs(positions.size());
  net->evaluate(positions, outputs);
  for (std::size_t index = 0; index < positions.size(); ++index) {
    REQUIRE(outputs[index] == evaluate(*net, positions[index]));
  }
}

TEST_CASE("an mcts net's priors share one over the legal moves and its value is a chance",
          "[mcts][net]") {
  const std::shared_ptr<const MctsNet> net = reference_net();
  for (const Position& position : random_positions(7, 40)) {
    const Bitboard legal_moves = position.legal_moves();
    const NetOutput output = evaluate(*net, position);
    const std::array<float, poe2::kCellCount> priors =
        poe2::mcts::policy_priors(output, legal_moves);
    double total = 0.0;
    for (int first = 0; first < poe2::kCellCount; ++first) {
      const auto index = static_cast<std::size_t>(first);
      if ((legal_moves & (Bitboard{1} << first)) == 0) {
        REQUIRE(output.policy_logits[index] == 0);
        REQUIRE(priors[index] == 0.0F);
        continue;
      }
      REQUIRE(priors[index] > 0.0F);
      total += priors[index];
      for (int second = 0; second < poe2::kCellCount; ++second) {
        const auto other = static_cast<std::size_t>(second);
        if ((legal_moves & (Bitboard{1} << second)) != 0 &&
            output.policy_logits[index] > output.policy_logits[other]) {
          REQUIRE(priors[index] >= priors[other]);
        }
      }
    }
    REQUIRE(std::abs(total - 1.0) < 1e-5);
  }

  REQUIRE(poe2::mcts::value_win_chance(0) == 0.5);
  REQUIRE(poe2::mcts::value_win_chance(1024) > 0.73);
  REQUIRE(poe2::mcts::value_win_chance(1024) < 0.74);
  REQUIRE(std::abs(poe2::mcts::value_win_chance(3000) + poe2::mcts::value_win_chance(-3000) - 1.0) <
          1e-12);
}

TEST_CASE("an mcts net's value reads the side to move's margin after the handicap", "[mcts][net]") {
  Position position;
  REQUIRE(poe2::mcts::side_to_move_margin(position) == -poe2::kStandardHandicapHalfPoints);
  REQUIRE(position.play(poe2::Square{3, 3}));
  // Player 1 has one piece in no line, a point.
  REQUIRE(poe2::mcts::side_to_move_margin(position) == poe2::kStandardHandicapHalfPoints - 2);
  REQUIRE(poe2::mcts::side_to_move_margin(position, 10) == 10 - 2);
}

TEST_CASE("an mcts net reads another handicap only in the value's margin", "[mcts][net]") {
  constexpr int kLargest = poe2::mcts::kLargestNetHandicapHalfPoints;
  for (const std::string_view design : poe2::mcts::supported_mcts_net_designs()) {
    const std::shared_ptr<const MctsNet> net = reference_net(design);
    for (const Position& position : random_positions(20, 200)) {
      const NetOutput standard = evaluate(*net, position);
      NetOutput same;
      net->evaluate(std::span{&position, 1}, std::span{&same, 1},
                    poe2::kStandardHandicapHalfPoints);
      REQUIRE(same == standard);

      if (net->parameters().value_nnue.has_value()) {
        const auto& nnue = net->parameters().value_nnue;
        REQUIRE(nnue.has_value());
        const int slope = nnue.has_value() ? nnue->margin_slope : 0;
        // mcts-v4's policy reads the value's first layer, and with it the margin (above).
        for (const int handicap : {0, 12, kLargest, -kLargest}) {
          NetOutput shifted;
          net->evaluate(std::span{&position, 1}, std::span{&shifted, 1}, handicap);
          if (design == poe2::mcts::kMctsV3Design) {
            REQUIRE(shifted.policy_logits == standard.policy_logits);
          }
        }
        // Beyond +/-128 half-points all three clamped margin bands saturate, so only the
        // non-negative linear skip moves the value logit.
        const NetOutput high_h = evaluate(*net, position, kLargest);
        const NetOutput low_h = evaluate(*net, position, -kLargest);
        const NetOutput near_high = evaluate(*net, position, kLargest - 32);
        const int toward_mover = position.side_to_move() == poe2::Player::kOne ? -1 : 1;
        REQUIRE(high_h.value_logit - near_high.value_logit == toward_mover * slope);
        if (toward_mover > 0) {
          REQUIRE(high_h.value_logit > low_h.value_logit);
        } else {
          REQUIRE(low_h.value_logit > high_h.value_logit);
        }
        continue;
      }

      // Player 2's handicap is Player 1's loss: the value moves by the ply's slope for each
      // half-point of the side to move's margin, and the policy stays.
      const int slope = net->parameters().value_slope[static_cast<std::size_t>(position.ply())];
      const int toward_mover = position.side_to_move() == poe2::Player::kOne ? -1 : 1;
      for (const int handicap : {0, 12, kLargest, -kLargest}) {
        NetOutput shifted;
        net->evaluate(std::span{&position, 1}, std::span{&shifted, 1}, handicap);
        REQUIRE(shifted.policy_logits == standard.policy_logits);
        const int margin_change = toward_mover * (handicap - poe2::kStandardHandicapHalfPoints);
        REQUIRE(shifted.value_logit == standard.value_logit + (slope * margin_change));
      }
    }
  }
}
