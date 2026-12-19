#include <cstddef>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/engine_stdio.hpp"
#include "poe2/mcts/engine.hpp"
#include "poe2/mcts/options.hpp"

namespace {

int run(int argc, char* argv[]) {
  std::vector<std::string_view> arguments;
  arguments.reserve(static_cast<std::size_t>(argc > 1 ? argc - 1 : 0));
  bool print_version = false;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument{argv[index]};
    if (argument == "--version") {
      print_version = true;
    } else {
      arguments.push_back(argument);
    }
  }

  std::string error;
  const std::optional<poe2::mcts::SearchOptions> options =
      poe2::mcts::parse_search_options(arguments, poe2::mcts::SearchDefaults::kEngine, error);
  if (!options.has_value()) {
    std::cerr << "error " << error << '\n';
    return 2;
  }

  poe2::mcts::MctsEngine engine{*options};
  if (print_version) {
    for (const std::string& line : engine.identity()) {
      std::cout << line << '\n';
    }
    return 0;
  }

  return poe2::engine_stdio::run_engine_stdio("mcts", engine);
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

  return 1;
}
