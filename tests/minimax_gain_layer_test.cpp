#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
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
using poe2::minimax::LinePatternCodes;
using poe2::minimax::RankingFeatures;
using SegmentCounts = std::array<int, poe2::minimax::kSegmentFeatureCount>;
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
                                              const RankingFeatures& ranking,
                                              const SegmentCounts& segments = {}) {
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
    const std::size_t stride = layer.input_count();
    for (std::size_t input = 0; input < stride; ++input) {
      const std::int64_t value = input < kPatternGainFeatureCount ? summaries.at(input)
                                 : input < kGainLayerInputCount
                                     ? ranking.at(input - kPatternGainFeatureCount)
                                     : segments.at(input - kGainLayerInputCount);
      sum += at_ply(layer.weights.at(lower_row * stride + input),
                    layer.weights.at(upper_row * stride + input)) *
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
  return poe2::minimax::parse_net(
      poe2::minimax::serialize_net(parameters.design(), {{"name", "test/layer"}}, parameters));
}

// Every implementation of the ranking features this build has and its processor can run.
void require_ranking(const Gains& gains, const RankingFeatures& expected) {
  REQUIRE(poe2::minimax::ranking_features(gains.own, gains.opponent) == expected);
  REQUIRE(poe2::minimax::ranking_features_portable(gains.own, gains.opponent) == expected);
#if defined(POE2_GAIN_LAYER_128_BIT)
  if (poe2::minimax::can_run_128_bit_gain_layer()) {
    REQUIRE(poe2::minimax::ranking_features_128_bit(gains.own, gains.opponent) == expected);
  }
#endif
#if defined(POE2_GAIN_LAYER_512_BIT)
  REQUIRE(poe2::minimax::ranking_features_512_bit(gains.own, gains.opponent) == expected);
#endif
}

// Every implementation of the residual this build has and its processor can run.
void require_residual(const poe2::minimax::GainLayerTables& layer, int ply, const Gains& gains,
                      const GainSummaries& summaries, std::int64_t expected,
                      const LinePatternCodes& patterns = {}) {
  REQUIRE(poe2::minimax::gain_layer_residual(layer, ply, gains.own, gains.opponent, summaries,
                                             patterns) == expected);
  REQUIRE(poe2::minimax::gain_layer_residual_portable(layer, ply, gains.own, gains.opponent,
                                                      summaries, patterns) == expected);
#if defined(POE2_GAIN_LAYER_128_BIT)
  if (poe2::minimax::can_run_128_bit_gain_layer()) {
    REQUIRE(poe2::minimax::gain_layer_residual_128_bit(layer, ply, gains.own, gains.opponent,
                                                       summaries, patterns) == expected);
  }
#endif
}

}  // namespace

TEST_CASE("ranking features rank squares by swing, then by the mover's gain",
          "[minimax][gain-layer][ranking]") {
  Gains gains;
  gains.own.fill(1);
  gains.opponent.fill(1);
  const std::array<std::uint8_t, 8> own_gains{2, 6, 4, 1, 9, 7, 3, 10};
  const std::array<std::uint8_t, 8> opponent_gains{3, 1, 4, 9, 2, 7, 12, 5};
  std::ranges::copy(own_gains, gains.own.begin() + 10);
  std::ranges::copy(opponent_gains, gains.opponent.begin() + 10);
  gains.own[30] = 0;
  gains.opponent[30] = 0;

  // Ranked (swing, own): (15, 10) (15, 3) (14, 7) (11, 9) (10, 1) (8, 4) (7, 6) (5, 2). The
  // mover takes ranks 1, 3, 5, 7 and gains 10, 7, 1, 6; the opponent gains 12, 2, 4, 3.
  require_ranking(gains, {15, 15, 14, 11, 10, 8, 3, 3, 0, 5, 3, 7});
}

TEST_CASE("ranking features rank the last square like every other",
          "[minimax][gain-layer][ranking]") {
  // The 128-bit code sorts 48 squares and inserts the last one at its rank.
  for (const int rank : {0, 3, 7, 8}) {
    Gains gains;
    for (std::size_t square = 0; square < 9; ++square) {
      gains.own.at(square) = static_cast<std::uint8_t>(20 + 2 * square);
      gains.opponent.at(square) = 10;
    }
    gains.own.back() = static_cast<std::uint8_t>(37 - 2 * rank);
    gains.opponent.back() = 10;
    CAPTURE(rank);
    require_ranking(gains, specified_ranking(gains.own, gains.opponent));
  }
}

TEST_CASE("ranking features equal a sort of the squares for every kind of board",
          "[minimax][gain-layer][ranking]") {
  struct Kind {
    int legal_percent;
    int largest_gain;
  };
  // Many ties, only ties, an ordinary middle game, fewer squares than ranks, swings up to 254,
  // swings up to 256, and swings far beyond eight bits.
  const std::array<Kind, 8> kinds{
      {{90, 3}, {100, 1}, {60, 40}, {8, 20}, {100, 127}, {15, 128}, {100, 255}, {30, 255}}};
  std::mt19937 generator{20261121};  // NOLINT(bugprone-random-generator-seed)
  for (const Kind kind : kinds) {
    for (int repeat = 0; repeat < 2000; ++repeat) {
      const Gains gains = random_gains(generator, kind.legal_percent, kind.largest_gain);
      const RankingFeatures expected = specified_ranking(gains.own, gains.opponent);
      CAPTURE(kind.legal_percent, kind.largest_gain, repeat);
      require_ranking(gains, expected);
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
        require_residual(layer, ply, gains, summaries, expected);
        positive = positive || expected > 0;
        negative = negative || expected < 0;
      }
    }
    REQUIRE(positive);
    REQUIRE(negative);
  }
}

TEST_CASE("every implementation agrees at the largest inputs", "[minimax][gain-layer]") {
  // A swing of 255 is the largest the vector code ranks itself; it passes boards with a larger
  // swing to the portable code.
  const std::array<std::array<std::uint8_t, 2>, 6> extremes{
      {{255, 0}, {0, 255}, {128, 127}, {127, 128}, {0, 0}, {128, 128}}};
  std::mt19937 generator{20261205};  // NOLINT(bugprone-random-generator-seed)
  const GainLayerParameters parameters = random_layer(generator, 1 << 30, 32'767, 3'000);
  const std::shared_ptr<const poe2::minimax::Net> net = net_with(parameters);
  const poe2::minimax::GainLayerTables& layer = net->pattern_gain().layer;
  for (int repeat = 0; repeat < 600; ++repeat) {
    // Without the last extreme in two of three boards.
    const std::size_t kinds = repeat % 3 == 0 ? extremes.size() : extremes.size() - 1;
    std::uniform_int_distribution<std::size_t> pick{0, kinds - 1};
    Gains gains;
    for (std::size_t square = 0; square < gains.own.size(); ++square) {
      const auto [own, opponent] = extremes.at(pick(generator));
      gains.own.at(square) = own;
      gains.opponent.at(square) = opponent;
    }
    const RankingFeatures ranking = specified_ranking(gains.own, gains.opponent);
    const int ply = repeat % 50;
    const GainSummaries summaries = random_summaries(generator, true);
    CAPTURE(repeat);
    require_ranking(gains, ranking);
    require_residual(layer, ply, gains, summaries,
                     specified_residual(parameters, ply, summaries, ranking));
  }
}

// An independent reading of a ternary pattern, counting the spans between blockers.
static void count_segments(int raw, SegmentCounts& counts) {
  int length = 2;
  int codes = 9;
  while (raw >= codes) {
    raw -= codes;
    ++length;
    codes *= 3;
  }
  std::string line;
  for (int i = 0; i < length; ++i) {
    line.push_back(static_cast<char>('0' + raw % 3));
    raw /= 3;
  }
  for (const char own : {'1', '2'}) {
    const char other = own == '1' ? '2' : '1';
    std::size_t start = 0;
    while (start < line.size()) {
      const auto end = line.find(other, start);
      const auto span = line.substr(start, end - start);
      const auto stones = std::ranges::count(span, own);
      if (span.size() >= 2 && stones > 0) {
        std::size_t bin = own == '1' ? 0 : 27;
        for (std::size_t n = 2; n < span.size(); ++n) {
          bin += n;
        }
        ++counts.at(bin + stones - 1);
      }
      start += span.size() + 1;
    }
  }
}

TEST_CASE("projected segments match direct counts at every ply", "[minimax][gain-layer]") {
  std::mt19937 generator{20261220};  // NOLINT(bugprone-random-generator-seed)
  auto parameters = random_layer(generator, 200'000, 4'000, 9'000);
  parameters.weights.resize(GainLayerParameters::kRows * poe2::minimax::kSegmentLayerInputCount);
  std::ranges::generate(parameters.weights, [&] {
    return static_cast<std::int16_t>(std::uniform_int_distribution<int>{-4000, 4000}(generator));
  });
  const auto net = net_with(parameters);
  const auto& layer = net->pattern_gain().layer;
  REQUIRE(layer.segments != nullptr);
  REQUIRE(layer.segments->rows.front().size() == 411);
  LinePatternCodes patterns{};
  for (int ply = 0; ply < 50; ++ply) {
    for (std::size_t first = 0; first < poe2::minimax::kPatternGainRawPatternCount;
         first += patterns.size()) {
      SegmentCounts counts{};
      for (std::size_t i = 0; i < patterns.size(); ++i) {
        patterns[i] = static_cast<std::uint16_t>(first + i);
        count_segments(patterns[i], counts);
      }
      const auto gains = random_gains(generator, 70, first == 0 ? 255 : 40);
      const auto summaries = random_summaries(generator, false);
      const auto expected = specified_residual(
          parameters, ply, summaries, specified_ranking(gains.own, gains.opponent), counts);
      CAPTURE(ply, first);
      require_residual(layer, ply, gains, summaries, expected, patterns);
    }
  }
}

TEST_CASE("both rankings match the portable layer at every ply", "[minimax][gain-layer]") {
  std::mt19937 generator{12049};  // NOLINT(bugprone-random-generator-seed)
  auto parameters = random_layer(generator, 200'000, 4'000, 9'000);
  parameters.weights.resize(GainLayerParameters::kRows * poe2::minimax::kPotentialLayerInputCount);
  std::ranges::generate(parameters.weights, [&] {
    return static_cast<std::int16_t>(std::uniform_int_distribution<int>{-4000, 4000}(generator));
  });
  const auto net = net_with(parameters);
  const auto& layer = net->pattern_gain().layer;
  REQUIRE(layer.segments != nullptr);
  REQUIRE(layer.potentials != nullptr);
  for (int ply = 0; ply < 50; ++ply) {
    for (const int limit : {1, 40, 128, 255}) {
      for (int repeat = 0; repeat < 16; ++repeat) {
        LinePatternCodes patterns{};
        std::ranges::generate(patterns, [&] {
          return static_cast<std::uint16_t>(generator() %
                                            poe2::minimax::kPatternGainRawPatternCount);
        });
        auto gains = random_gains(generator, 70, limit);
        if (repeat == 0) {
          // Equal peaks in the same lane of the two halves. Include the last square.
          gains = {};
          gains.own[16] = gains.own[48] = static_cast<std::uint8_t>(limit);
          gains.opponent[16] = gains.opponent[48] = static_cast<std::uint8_t>(limit);
          patterns.fill(8);
        }
        const auto summaries = random_summaries(generator, false);
        const auto expected = poe2::minimax::gain_layer_residual_portable(
            layer, ply, gains.own, gains.opponent, summaries, patterns);
        CAPTURE(ply, limit, repeat);
        require_residual(layer, ply, gains, summaries, expected, patterns);
      }
    }
  }
}
