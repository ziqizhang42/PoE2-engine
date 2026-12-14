#include <bit>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "poe2/board.hpp"
#include "poe2/mcts/net.hpp"
#include "poe2/mcts/selfplay.hpp"
#include "poe2/move.hpp"

namespace {

constexpr std::string_view kUsage =
    "usage: poe2_mcts_infer --net <file> [--iterations <passes>]\n"
    "Reads hexadecimal player-one/player-two bitboards from stdin, one position a line, each with\n"
    "a move to make, and optionally the handicap in half-points (11 when absent). Prints each\n"
    "position's value logit, then the policy logit of each legal move in square order, in units\n"
    "of 2^-10.\n";

// A position and the handicap its margin is read against.
struct Input {
  poe2::Position position;
  int handicap_half_points = poe2::mcts::selfplay::kSelfPlayHandicapHalfPoints;
};

struct Options {
  std::shared_ptr<const poe2::mcts::MctsNet> net;
  std::uint64_t iterations = 0;
};

[[nodiscard]] std::uint64_t parse_u64(std::string_view text, int base, std::string_view field) {
  std::uint64_t value = 0;
  const char* const begin = text.data();
  const char* const end = begin + text.size();
  const auto result = std::from_chars(begin, end, value, base);
  if (text.empty() || result.ec != std::errc{} || result.ptr != end) {
    throw std::invalid_argument{std::string{"malformed "} + std::string{field} + ": " +
                                std::string{text}};
  }
  return value;
}

[[nodiscard]] Options parse_options(int argc, char* argv[]) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument{argv[index]};
    if (argument == "--help") {
      std::cout << kUsage;
      std::exit(0);
    }
    if (index + 1 >= argc) {
      throw std::invalid_argument{"missing value for " + std::string{argument}};
    }
    const std::string_view value{argv[++index]};
    if (argument == "--net") {
      poe2::mcts::LoadedNet loaded = poe2::mcts::load_any_net_file(value);
      if (loaded.mcts == nullptr) {
        throw std::invalid_argument{"--net must be a net of an MCTS design: " + std::string{value}};
      }
      options.net = std::move(loaded.mcts);
    } else if (argument == "--iterations") {
      options.iterations = parse_u64(value, 10, "--iterations");
      if (options.iterations == 0) {
        throw std::invalid_argument{"--iterations must be positive"};
      }
    } else {
      throw std::invalid_argument{"unknown argument: " + std::string{argument}};
    }
  }
  if (options.net == nullptr) {
    throw std::invalid_argument{"--net is required"};
  }
  return options;
}

[[nodiscard]] poe2::Position reconstruct_position(poe2::Bitboard player_one,
                                                  poe2::Bitboard player_two) {
  if (((player_one | player_two) & ~poe2::kBoardMask) != 0 || (player_one & player_two) != 0) {
    throw std::invalid_argument{"position contains invalid or overlapping bitboards"};
  }
  const int ply = std::popcount(player_one | player_two);
  if (std::popcount(player_one) != (ply + 1) / 2 || std::popcount(player_two) != ply / 2) {
    throw std::invalid_argument{"position bitboards have inconsistent alternating counts"};
  }
  if (ply == poe2::kCellCount) {
    throw std::invalid_argument{"position has no move to make"};
  }

  poe2::Position position;
  poe2::Bitboard remaining_one = player_one;
  poe2::Bitboard remaining_two = player_two;
  for (int move_number = 0; move_number < ply; ++move_number) {
    poe2::Bitboard& remaining = move_number % 2 == 0 ? remaining_one : remaining_two;
    const int move_index = std::countr_zero(remaining);
    remaining &= remaining - poe2::Bitboard{1};
    if (!position.play(poe2::square_from_index(move_index))) {
      throw std::logic_error{"validated position contains an illegal move"};
    }
  }
  return position;
}

[[nodiscard]] std::vector<Input> read_positions(std::istream& input) {
  std::vector<Input> positions;
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    if (line.empty()) {
      continue;
    }
    std::istringstream fields{line};
    std::string player_one_text;
    std::string player_two_text;
    std::string handicap_text;
    std::string trailing;
    if (!(fields >> player_one_text >> player_two_text) ||
        ((fields >> handicap_text) && (fields >> trailing))) {
      throw std::invalid_argument{"input line " + std::to_string(line_number) +
                                  " must contain two hexadecimal bitboards and at most a handicap"};
    }
    Input position{.position =
                       reconstruct_position(parse_u64(player_one_text, 16, "player-one bitboard"),
                                            parse_u64(player_two_text, 16, "player-two bitboard"))};
    if (!handicap_text.empty()) {
      const std::uint64_t handicap = parse_u64(handicap_text, 10, "handicap");
      if (handicap > poe2::mcts::selfplay::kLargestSelfPlayHandicapHalfPoints) {
        throw std::invalid_argument{"input line " + std::to_string(line_number) +
                                    " has a handicap over 100 half-points"};
      }
      position.handicap_half_points = static_cast<int>(handicap);
    }
    positions.push_back(position);
  }
  if (positions.empty()) {
    throw std::invalid_argument{"stdin contained no positions"};
  }
  return positions;
}

// Evaluates each position alone, against its own handicap.
void evaluate(const Options& options, std::span<const Input> inputs,
              std::span<poe2::mcts::NetOutput> outputs) {
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    options.net->evaluate(std::span{&inputs[index].position, 1}, outputs.subspan(index, 1),
                          inputs[index].handicap_half_points);
  }
}

void print_outputs(std::span<const Input> inputs, std::span<const poe2::mcts::NetOutput> outputs) {
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    std::cout << outputs[index].value_logit;
    for (poe2::Bitboard squares = inputs[index].position.legal_moves(); squares != 0;
         squares &= squares - 1) {
      std::cout
          << ' '
          << outputs[index].policy_logits[static_cast<std::size_t>(std::countr_zero(squares))];
    }
    std::cout << '\n';
  }
}

void run_benchmark(std::span<const Input> positions, const Options& options) {
  std::vector<poe2::mcts::NetOutput> outputs(positions.size());
  std::int64_t checksum = 0;
  const auto begin = std::chrono::steady_clock::now();
  for (std::uint64_t iteration = 0; iteration < options.iterations; ++iteration) {
    evaluate(options, positions, outputs);
    for (const poe2::mcts::NetOutput& output : outputs) {
      checksum += output.value_logit;
    }
  }
  const auto end = std::chrono::steady_clock::now();
  const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  if (positions.size() > std::numeric_limits<std::uint64_t>::max() / options.iterations) {
    throw std::overflow_error{"benchmark evaluation count overflow"};
  }
  const std::uint64_t evaluations =
      static_cast<std::uint64_t>(positions.size()) * options.iterations;
  std::cout << "benchmark design=" << options.net->design() << " positions=" << positions.size()
            << " iterations=" << options.iterations << " evaluations=" << evaluations
            << " elapsed_ns=" << elapsed << " ns_per_evaluation=" << std::fixed
            << std::setprecision(3)
            << static_cast<double>(elapsed) / static_cast<double>(evaluations)
            << " checksum=" << checksum << '\n';
}

int run(int argc, char* argv[]) {
  const Options options = parse_options(argc, argv);
  const std::vector<Input> positions = read_positions(std::cin);
  if (options.iterations > 0) {
    run_benchmark(positions, options);
    return 0;
  }
  std::vector<poe2::mcts::NetOutput> outputs(positions.size());
  evaluate(options, positions, outputs);
  print_outputs(positions, outputs);
  return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "error " << error.what() << '\n';
  } catch (...) {
    std::cerr << "error unknown\n";
  }
  return 1;
}
