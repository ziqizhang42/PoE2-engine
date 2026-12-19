#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/mcts/options.hpp"
#include "poe2/mcts/selfplay.hpp"

namespace {

namespace fs = std::filesystem;
namespace selfplay = poe2::mcts::selfplay;

enum class Command : std::uint8_t {
  kSelfplayChunk,
  kSelfplayAssemble,
  kFeatures,
};

struct CommandOptions {
  selfplay::SelfplayOptions selfplay;
  std::optional<std::uint64_t> game_begin;
  std::optional<std::uint64_t> game_end;
  std::uint64_t progress_interval = 100;
  fs::path chunks;
  fs::path corpus;
  fs::path output_directory;
};

void print_usage(std::ostream& output) {
  output
      << "usage:\n"
      << "  poe2_mcts_data selfplay-chunk <self-play options> --game-begin <n> --game-end <n>\n"
      << "                                --output-dir <chunk-directory> [--workers <n>]\n"
      << "                                [--progress-every <n>] [-- <engine options>]\n"
      << "  poe2_mcts_data selfplay-assemble <self-play options> --chunks <directory>\n"
      << "                                   --output-dir <directory> [-- <engine options>]\n"
      << "  poe2_mcts_data features --corpus <directory> --output-dir <directory>\n"
      << "self-play options: --corpus-id <id> --seed <n> --games <n> --simulations <n>\n"
      << "                   --temperature-plies <n> [--start-plies <n>]\n"
      << "                   [--handicap-min-half-points <n> --handicap-max-half-points <n>]\n"
      << "                   [--handicap-core-min-half-points <n>\n"
      << "                    --handicap-core-max-half-points <n> --handicap-core-percent <n>]\n"
      << "                   [--start-mix position-sources|engines\n"
      << "                    [--start-source-weights "
         "<fast,minimax,pattern-gain,playouts,random>]\n"
      << "                    [--start-search-simulations <n>] [--start-search-temperature <x>]\n"
      << "                    [--start-search-noise-weight <x>]\n"
      << "                    [--start-search-first-play-reduction <x>]]\n"
      << "                   [--fast-simulations <n> [--full-search-percent-close <n>]\n"
      << "                    [--full-search-percent-decided <n>] [--decided-root-value <x>]\n"
      << "                    [--fast-temperature <x>]]\n"
      << "                   [--root-noise-weight <x> [--root-noise-alpha <x>]]\n"
      << "                   [--forced-playouts <x>] [--root-first-play-reduction <x>]\n"
      << "                   [--move-visits target|raw]\n"
      << "                   [--late-temperature <x> [--late-temperature-halflife <x>]\n"
      << "                    [--late-temperature-positions all|close]]\n"
      << "engine options: as poe2_mcts takes them (--selection, --net, --value, ...)\n";
}

[[nodiscard]] std::uint64_t parse_u64(std::string_view name, std::string_view text) {
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    throw std::invalid_argument{"invalid value for " + std::string{name} + ": " +
                                std::string{text}};
  }
  return value;
}

[[nodiscard]] double parse_double(std::string_view name, std::string_view text) {
  double value = 0.0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    throw std::invalid_argument{"invalid value for " + std::string{name} + ": " +
                                std::string{text}};
  }
  return value;
}

// Five weights; larger ones become one that validation refuses.
[[nodiscard]] std::array<std::uint32_t, 5> start_source_weights(std::string_view name,
                                                                std::string_view text) {
  std::array<std::uint32_t, 5> weights{};
  std::size_t index = 0;
  for (const auto part : std::views::split(text, ',')) {
    if (index == weights.size()) {
      throw std::invalid_argument{"expected five weights for " + std::string{name}};
    }
    weights[index++] = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        parse_u64(name, std::string_view{part}), selfplay::kLargestStartSourceWeightSum + 1));
  }
  if (index != weights.size()) {
    throw std::invalid_argument{"expected five weights for " + std::string{name}};
  }
  return weights;
}

// Larger values become one that validation refuses.
[[nodiscard]] std::uint32_t percent(std::string_view name, std::string_view text) {
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(parse_u64(name, text), 101));
}

// Larger values become one that validation refuses.
[[nodiscard]] int handicap(std::string_view name, std::string_view text) {
  return static_cast<int>(std::min<std::uint64_t>(
      parse_u64(name, text), selfplay::kLargestSelfPlayHandicapHalfPoints + std::uint64_t{1}));
}

[[nodiscard]] Command parse_command(std::string_view command) {
  if (command == "selfplay-chunk") {
    return Command::kSelfplayChunk;
  }
  if (command == "selfplay-assemble") {
    return Command::kSelfplayAssemble;
  }
  if (command == "features") {
    return Command::kFeatures;
  }
  throw std::invalid_argument{"expected selfplay-chunk, selfplay-assemble, or features"};
}

[[nodiscard]] CommandOptions parse_options(Command command, int argc, char* argv[]) {
  CommandOptions options;
  std::vector<std::string_view> engine_arguments;
  bool has_temperature = false;
  for (int index = 2; index < argc; ++index) {
    const std::string_view argument{argv[index]};
    if (argument == "--") {
      engine_arguments.assign(argv + index + 1, argv + argc);
      break;
    }
    if (index + 1 >= argc) {
      throw std::invalid_argument{"missing value for " + std::string{argument}};
    }
    const std::string_view value{argv[++index]};
    if (argument == "--corpus-id") {
      options.selfplay.corpus_id = value;
    } else if (argument == "--seed") {
      options.selfplay.seed = parse_u64(argument, value);
    } else if (argument == "--games") {
      options.selfplay.games = parse_u64(argument, value);
    } else if (argument == "--simulations") {
      options.selfplay.simulations = parse_u64(argument, value);
    } else if (argument == "--temperature-plies") {
      options.selfplay.temperature_plies = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(parse_u64(argument, value), UINT32_MAX));
      has_temperature = true;
    } else if (argument == "--start-plies") {
      options.selfplay.start_plies = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(parse_u64(argument, value), UINT32_MAX));
    } else if (argument == "--handicap-min-half-points") {
      options.selfplay.handicap_min_half_points = handicap(argument, value);
    } else if (argument == "--handicap-max-half-points") {
      options.selfplay.handicap_max_half_points = handicap(argument, value);
    } else if (argument == "--handicap-core-min-half-points") {
      options.selfplay.handicap_core_min_half_points = handicap(argument, value);
    } else if (argument == "--handicap-core-max-half-points") {
      options.selfplay.handicap_core_max_half_points = handicap(argument, value);
    } else if (argument == "--handicap-core-percent") {
      options.selfplay.handicap_core_percent = percent(argument, value);
    } else if (argument == "--start-mix") {
      if (value == "engines") {
        options.selfplay.start_mix = selfplay::StartMix::kEngines;
      } else if (value == "position-sources") {
        options.selfplay.start_mix = selfplay::StartMix::kPositionSources;
      } else {
        throw std::invalid_argument{"--start-mix is position-sources or engines"};
      }
    } else if (argument == "--start-source-weights") {
      options.selfplay.start_source_weights = start_source_weights(argument, value);
    } else if (argument == "--start-search-simulations") {
      options.selfplay.start_search_simulations = parse_u64(argument, value);
    } else if (argument == "--start-search-temperature") {
      options.selfplay.start_search_temperature = parse_double(argument, value);
    } else if (argument == "--start-search-noise-weight") {
      options.selfplay.start_search_noise_weight = parse_double(argument, value);
    } else if (argument == "--start-search-first-play-reduction") {
      options.selfplay.start_search_first_play_reduction = parse_double(argument, value);
    } else if (argument == "--late-temperature-halflife") {
      options.selfplay.late_temperature_halflife = parse_double(argument, value);
    } else if (argument == "--late-temperature-positions") {
      if (value == "all") {
        options.selfplay.late_temperature_positions = selfplay::LateTemperaturePositions::kAll;
      } else if (value == "close") {
        options.selfplay.late_temperature_positions = selfplay::LateTemperaturePositions::kClose;
      } else {
        throw std::invalid_argument{"--late-temperature-positions is all or close"};
      }
    } else if (argument == "--move-visits") {
      if (value == "raw") {
        options.selfplay.move_visits = selfplay::MoveVisits::kRaw;
      } else if (value == "target") {
        options.selfplay.move_visits = selfplay::MoveVisits::kTarget;
      } else {
        throw std::invalid_argument{"--move-visits is target or raw"};
      }
    } else if (argument == "--late-temperature") {
      options.selfplay.late_temperature = parse_double(argument, value);
    } else if (argument == "--fast-simulations") {
      options.selfplay.fast_simulations = parse_u64(argument, value);
    } else if (argument == "--full-search-percent-close") {
      options.selfplay.full_search_percent_close = percent(argument, value);
    } else if (argument == "--full-search-percent-decided") {
      options.selfplay.full_search_percent_decided = percent(argument, value);
    } else if (argument == "--decided-root-value") {
      options.selfplay.decided_root_value = parse_double(argument, value);
    } else if (argument == "--fast-temperature") {
      options.selfplay.fast_temperature = parse_double(argument, value);
    } else if (argument == "--root-noise-weight") {
      options.selfplay.root_noise_weight = parse_double(argument, value);
    } else if (argument == "--root-noise-alpha") {
      options.selfplay.root_noise_alpha = parse_double(argument, value);
    } else if (argument == "--forced-playouts") {
      options.selfplay.forced_playouts = parse_double(argument, value);
    } else if (argument == "--root-first-play-reduction") {
      options.selfplay.root_first_play_reduction = parse_double(argument, value);
    } else if (argument == "--workers") {
      options.selfplay.workers = parse_u64(argument, value);
    } else if (argument == "--game-begin") {
      options.game_begin = parse_u64(argument, value);
    } else if (argument == "--game-end") {
      options.game_end = parse_u64(argument, value);
    } else if (argument == "--progress-every") {
      options.progress_interval = std::max<std::uint64_t>(1, parse_u64(argument, value));
    } else if (argument == "--chunks") {
      options.chunks = value;
    } else if (argument == "--corpus") {
      options.corpus = value;
    } else if (argument == "--output-dir") {
      options.output_directory = value;
    } else {
      throw std::invalid_argument{"unknown argument: " + std::string{argument}};
    }
  }
  if (options.output_directory.empty()) {
    throw std::invalid_argument{"missing --output-dir"};
  }
  if (command == Command::kFeatures) {
    if (options.corpus.empty()) {
      throw std::invalid_argument{"features requires --corpus"};
    }
    return options;
  }
  if (!has_temperature) {
    throw std::invalid_argument{"missing --temperature-plies"};
  }
  std::string error;
  const std::optional<poe2::mcts::SearchOptions> search = poe2::mcts::parse_search_options(
      engine_arguments, poe2::mcts::SearchDefaults::kSelfplay, error);
  if (!search.has_value()) {
    throw std::invalid_argument{"engine options: " + error};
  }
  options.selfplay.search = *search;
  selfplay::validate(options.selfplay);
  const bool chunk = command == Command::kSelfplayChunk;
  if (options.game_begin.has_value() != chunk || options.game_end.has_value() != chunk) {
    throw std::invalid_argument{chunk ? "selfplay-chunk requires --game-begin and --game-end"
                                      : "--game-begin and --game-end need selfplay-chunk"};
  }
  if (options.chunks.empty() == (command == Command::kSelfplayAssemble)) {
    throw std::invalid_argument{chunk ? "--chunks needs selfplay-assemble"
                                      : "selfplay-assemble requires --chunks"};
  }
  return options;
}

int run_chunk(const CommandOptions& options) {
  const std::uint64_t begin = options.game_begin.value_or(0);
  const std::uint64_t end = options.game_end.value_or(0);
  selfplay::reserve_chunk(options.output_directory);
  const std::uint64_t total = end - begin;
  const selfplay::Chunk chunk =
      selfplay::play_chunk(options.selfplay, begin, end, [&](std::uint64_t completed) {
        if (completed % options.progress_interval == 0 || completed == total) {
          std::cerr << "selfplay_progress completed_games=" << completed << " total_games=" << total
                    << '\n';
        }
      });
  selfplay::write_chunk(options.output_directory, options.selfplay, chunk);
  std::cout << "selfplay_chunk games=" << begin << '-' << end << " records=" << chunk.records.size()
            << " output_dir=" << options.output_directory.string() << '\n';
  return 0;
}

int run_assemble(const CommandOptions& options) {
  std::vector<selfplay::Chunk> chunks;
  for (const fs::directory_entry& entry : fs::directory_iterator(options.chunks)) {
    chunks.push_back(selfplay::read_chunk(entry.path(), options.selfplay));
  }
  const selfplay::Corpus corpus = selfplay::assemble(options.selfplay, chunks);
  selfplay::write_corpus(options.output_directory, options.selfplay, corpus);
  std::cout << "selfplay_corpus games=" << options.selfplay.games
            << " game_records=" << corpus.game_records << " positions=" << corpus.positions.size()
            << " chunks=" << chunks.size() << " output_dir=" << options.output_directory.string()
            << '\n';
  return 0;
}

int run_features(const CommandOptions& options) {
  const std::size_t records = selfplay::write_features(options.output_directory, options.corpus);
  std::cout << "mcts_features records=" << records
            << " output_dir=" << options.output_directory.string() << '\n';
  return 0;
}

int run(int argc, char* argv[]) {
  if (argc == 2 && std::string_view{argv[1]} == "--help") {
    print_usage(std::cout);
    return 0;
  }
  if (argc < 2) {
    throw std::invalid_argument{"missing subcommand"};
  }
  const Command command = parse_command(argv[1]);
  const CommandOptions options = parse_options(command, argc, argv);
  switch (command) {
    case Command::kSelfplayChunk:
      return run_chunk(options);
    case Command::kSelfplayAssemble:
      return run_assemble(options);
    case Command::kFeatures:
      return run_features(options);
  }
  return 1;
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "fatal " << error.what() << '\n';
  } catch (...) {
    std::cerr << "fatal unknown\n";
  }
  print_usage(std::cerr);
  return 1;
}
