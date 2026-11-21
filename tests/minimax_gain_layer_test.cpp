#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "poe2/minimax/gain_layer.hpp"
#include "poe2/minimax/net.hpp"

namespace {

using poe2::minimax::GainLayerParameters;
using poe2::minimax::GainSummaries;
using poe2::minimax::kGainLayerInputBounds;
using poe2::minimax::kGainLayerInputCount;
using poe2::minimax::kGainLayerUnitCount;
using poe2::minimax::kPatternGainFeatureCount;
using poe2::minimax::RankingFeatures;
using poe2::minimax::SquareGains;

constexpr std::array<int, 5> kKnots{0, 12, 24, 36, 49};
constexpr std::array<std::size_t, 3> kDepths{4, 6, 8};

[[nodiscard]] std::int64_t rounded(std::int64_t numerator, std::int64_t denominator) {
  const std::int64_t magnitude = (std::abs(numerator) + denominator / 2) / denominator;
  return numerator < 0 ? -magnitude : magnitude;
}

// The ranking features as docs/nets.md states them, by sorting every square.
[[nodiscard]] RankingFeatures specified_ranking(const SquareGains& own,
                                                const SquareGains& opponent) {
  std::vector<std::pair<int, int>> ranked;
  ranked.reserve(own.size());
  for (std::size_t square = 0; square < own.size(); ++square) {
    ranked.emplace_back(own[square] + opponent[square], own[square]);
  }
  std::ranges::sort(ranked, std::greater{});
  RankingFeatures features{};
  std::size_t feature = 0;
  for (std::size_t rank = 0; rank < 6; ++rank) {
    features[feature++] = static_cast<std::int16_t>(ranked[rank].first);
  }
  for (const std::size_t depth : kDepths) {
    int gains = 0;
    int swings = 0;
    for (std::size_t rank = 0; rank < depth; ++rank) {
      const auto [swing, own_gain] = ranked[rank];
      gains += rank % 2 == 0 ? own_gain : own_gain - swing;
      swings += rank % 2 == 0 ? swing : -swing;
    }
    features[feature++] = static_cast<std::int16_t>(gains);
    features[feature++] = static_cast<std::int16_t>(swings);
  }
  return features;
}

// The layer's residual as docs/nets.md states it, from the stored parameters.
[[nodiscard]] std::int64_t specified_residual(const GainLayerParameters& layer, int ply,
                                              const GainSummaries& summaries,
                                              const RankingFeatures& ranking) {
  std::size_t upper = 1;
  while (ply > kKnots.at(upper)) {
    ++upper;
  }
  const int left = kKnots.at(upper - 1);
  const int right = kKnots.at(upper);
  const auto at_ply = [&](std::int64_t lower_value, std::int64_t upper_value) {
    return rounded((right - ply) * lower_value + (ply - left) * upper_value, right - left);
  };
  std::int64_t total = 0;
  for (std::size_t unit = 0; unit < kGainLayerUnitCount; ++unit) {
    const std::size_t lower_row = (upper - 1) * kGainLayerUnitCount + unit;
    const std::size_t upper_row = upper * kGainLayerUnitCount + unit;
    std::int64_t sum = at_ply(layer.bias.at(lower_row), layer.bias.at(upper_row));
    for (std::size_t input = 0; input < kGainLayerInputCount; ++input) {
      const std::int64_t value = input < kPatternGainFeatureCount
                                     ? summaries.at(input)
                                     : ranking.at(input - kPatternGainFeatureCount);
      sum += at_ply(layer.weights.at(lower_row * kGainLayerInputCount + input),
                    layer.weights.at(upper_row * kGainLayerInputCount + input)) *
             value;
    }
    total += std::max<std::int64_t>(sum, 0) * layer.output.at(unit);
  }
  return rounded(total, std::int64_t{1} << 17);
}

struct Gains {
  SquareGains own{};
  SquareGains opponent{};
};

[[nodiscard]] Gains random_gains(std::mt19937& generator, int legal_percent, int largest_gain) {
  std::uniform_int_distribution<int> percent{0, 99};
  std::uniform_int_distribution<int> gain{1, largest_gain};
  Gains gains;
  for (std::size_t square = 0; square < gains.own.size(); ++square) {
    if (percent(generator) < legal_percent) {
      gains.own.at(square) = static_cast<std::uint8_t>(gain(generator));
      gains.opponent.at(square) = static_cast<std::uint8_t>(gain(generator));
    }
  }
  return gains;
}

[[nodiscard]] GainSummaries random_summaries(std::mt19937& generator, bool at_bounds) {
  GainSummaries summaries{};
  for (std::size_t feature = 0; feature < summaries.size(); ++feature) {
    const int bound = kGainLayerInputBounds.at(feature);
    summaries.at(feature) =
        at_bounds ? bound : std::uniform_int_distribution<int>{0, bound}(generator);
  }
  return summaries;
}

[[nodiscard]] GainLayerParameters random_layer(std::mt19937& generator, int largest_bias,
                                               int largest_weight, int largest_output) {
  GainLayerParameters layer;
  std::ranges::generate(layer.bias, [&] {
    return std::uniform_int_distribution<std::int32_t>{-largest_bias, largest_bias}(generator);
  });
  std::ranges::generate(layer.weights, [&] {
    return static_cast<std::int16_t>(
        std::uniform_int_distribution<int>{-largest_weight, largest_weight}(generator));
  });
  std::ranges::generate(layer.output, [&] {
    return static_cast<std::int16_t>(
        std::uniform_int_distribution<int>{-largest_output, largest_output}(generator));
  });
  return layer;
}

[[nodiscard]] std::shared_ptr<const poe2::minimax::Net> net_with(const GainLayerParameters& layer) {
  const std::filesystem::path reference = std::filesystem::path{POE2_SOURCE_DIR} / "tests" /
                                          "fixtures" / "nets" / "pattern-gain-v1" /
                                          "reference.poe2net";
  poe2::minimax::PatternGainParameters parameters =
      poe2::minimax::load_net_file(reference)->parameters();
  parameters.layer = layer;
  return poe2::minimax::parse_net(poe2::minimax::serialize_net(
      poe2::minimax::kPatternGainLayerDesign, {{"name", "test/layer"}}, parameters));
}

}  // namespace

TEST_CASE("ranking features rank squares by swing, then by the mover's gain",
          "[minimax][gain-layer][ranking]") {
  SquareGains own;
  SquareGains opponent;
  own.fill(1);
  opponent.fill(1);
  const std::array<std::uint8_t, 8> own_gains{2, 6, 4, 1, 9, 7, 3, 10};
  const std::array<std::uint8_t, 8> opponent_gains{3, 1, 4, 9, 2, 7, 12, 5};
  std::ranges::copy(own_gains, own.begin() + 10);
  std::ranges::copy(opponent_gains, opponent.begin() + 10);
  own[30] = 0;
  opponent[30] = 0;

  // Ranked (swing, own): (15, 10) (15, 3) (14, 7) (11, 9) (10, 1) (8, 4) (7, 6) (5, 2). The
  // mover takes ranks 1, 3, 5, 7 and gains 10, 7, 1, 6; the opponent gains 12, 2, 4, 3.
  const RankingFeatures expected{15, 15, 14, 11, 10, 8, 3, 3, 0, 5, 3, 7};
  REQUIRE(poe2::minimax::ranking_features(own, opponent) == expected);
  REQUIRE(poe2::minimax::ranking_features_portable(own, opponent) == expected);
}

TEST_CASE("ranking features equal a sort of the squares for every kind of board",
          "[minimax][gain-layer][ranking]") {
  struct Kind {
    int legal_percent;
    int largest_gain;
  };
  // Many ties, an ordinary middle game, fewer squares than ranks, and swings beyond eight bits.
  const std::array<Kind, 5> kinds{{{90, 3}, {60, 40}, {8, 20}, {100, 255}, {30, 255}}};
  std::mt19937 generator{20261121};  // NOLINT(bugprone-random-generator-seed)
  for (const Kind kind : kinds) {
    for (int repeat = 0; repeat < 2000; ++repeat) {
      const Gains gains = random_gains(generator, kind.legal_percent, kind.largest_gain);
      const RankingFeatures expected = specified_ranking(gains.own, gains.opponent);
      CAPTURE(kind.legal_percent, kind.largest_gain, repeat);
      REQUIRE(poe2::minimax::ranking_features(gains.own, gains.opponent) == expected);
      REQUIRE(poe2::minimax::ranking_features_portable(gains.own, gains.opponent) == expected);
      for (std::size_t feature = 0; feature < expected.size(); ++feature) {
        REQUIRE(std::abs(expected.at(feature)) <=
                kGainLayerInputBounds.at(kPatternGainFeatureCount + feature));
      }
    }
  }
}

TEST_CASE("the layer's residual is the specified integer arithmetic at every ply",
          "[minimax][gain-layer][residual]") {
  struct Size {
    int largest_bias;
    int largest_weight;
    int largest_output;
    int largest_gain;
  };
  // An ordinary trained net, then the largest biases, weights, and inputs a net may hold.
  const std::array<Size, 2> sizes{{{200'000, 4'000, 9'000, 40}, {1 << 30, 32'767, 3'000, 255}}};
  std::mt19937 generator{7};  // NOLINT(bugprone-random-generator-seed)
  for (const Size size : sizes) {
    const GainLayerParameters parameters =
        random_layer(generator, size.largest_bias, size.largest_weight, size.largest_output);
    const std::shared_ptr<const poe2::minimax::Net> net = net_with(parameters);
    REQUIRE(net->pattern_gain().has_layer);
    const poe2::minimax::GainLayerTables& layer = net->pattern_gain().layer;
    bool positive = false;
    bool negative = false;
    for (int ply = 0; ply < 50; ++ply) {
      for (int repeat = 0; repeat < 40; ++repeat) {
        const Gains gains = random_gains(generator, 70, size.largest_gain);
        const GainSummaries summaries = random_summaries(generator, repeat == 0);
        const std::int64_t expected = specified_residual(
            parameters, ply, summaries, specified_ranking(gains.own, gains.opponent));
        CAPTURE(size.largest_weight, ply, repeat);
        REQUIRE(poe2::minimax::gain_layer_residual(layer, ply, gains.own, gains.opponent,
                                                   summaries) == expected);
        REQUIRE(poe2::minimax::gain_layer_residual_portable(layer, ply, gains.own, gains.opponent,
                                                            summaries) == expected);
        positive = positive || expected > 0;
        negative = negative || expected < 0;
      }
    }
    REQUIRE(positive);
    REQUIRE(negative);
  }
}
