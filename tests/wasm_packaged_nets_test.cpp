#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/wasm/adapter.hpp"

namespace fs = std::filesystem;

namespace {

struct PackagedNet {
  std::string name;
  std::string id;
  std::string design;
  std::string sha256;
  std::string gate_against;
  std::string gate_games;
  std::string gate_score_percent;
  std::string gate_book;
};

using Row = std::map<std::string, std::string>;

[[nodiscard]] std::vector<std::string> split(const std::string& line, char separator) {
  std::vector<std::string> fields;
  std::stringstream stream{line};
  for (std::string field; std::getline(stream, field, separator);) {
    fields.push_back(field);
  }
  return fields;
}

// The lines of a text file, without those that start with `#`.
[[nodiscard]] std::vector<std::string> data_lines(const fs::path& path) {
  std::ifstream input{path};
  REQUIRE(input.good());
  std::vector<std::string> lines;
  for (std::string line; std::getline(input, line);) {
    if (!line.empty() && !line.starts_with('#')) {
      lines.push_back(line);
    }
  }
  return lines;
}

// Each row of a CSV file without quoted fields, by its header's column names.
[[nodiscard]] std::vector<Row> csv_rows(const fs::path& path) {
  const std::vector<std::string> lines = data_lines(path);
  REQUIRE_FALSE(lines.empty());
  const std::vector<std::string> header = split(lines.front(), ',');
  std::vector<Row> rows;
  for (std::size_t index = 1; index < lines.size(); ++index) {
    const std::vector<std::string> fields = split(lines[index], ',');
    REQUIRE(fields.size() == header.size());
    Row row;
    for (std::size_t column = 0; column < header.size(); ++column) {
      row[header[column]] = fields[column];
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

// wasm/nets.csv, minimax's, or wasm/mcts-nets.csv.
[[nodiscard]] std::vector<PackagedNet> packaged_nets(std::string_view list = "nets.csv") {
  std::vector<PackagedNet> nets;
  for (Row& row : csv_rows(fs::path{POE2_SOURCE_DIR} / "wasm" / std::string{list})) {
    nets.push_back(PackagedNet{
        .name = row.at("name"),
        .id = row.at("id"),
        .design = row.at("design"),
        .sha256 = row.at("sha256"),
        .gate_against = row.at("gate_against"),
        .gate_games = row.at("gate_games"),
        .gate_score_percent = row.at("gate_score_percent"),
        .gate_book = row.at("gate_book"),
    });
  }
  return nets;
}

// models/ names a net by its identity hash, which the ID begins.
[[nodiscard]] fs::path archived_net(const PackagedNet& net) {
  std::vector<fs::path> matches;
  for (const fs::directory_entry& entry :
       fs::directory_iterator{fs::path{POE2_SOURCE_DIR} / "models"}) {
    const std::string file = entry.path().filename().string();
    if (file.starts_with("candidate-sha256-" + net.id) && file.ends_with(".poe2net")) {
      matches.push_back(entry.path());
    }
  }
  REQUIRE(matches.size() == 1);
  return matches.front();
}

}  // namespace

TEST_CASE("the browser package's nets match their records", "[wasm][nets]") {
  const std::vector<PackagedNet> nets = packaged_nets();
  REQUIRE_FALSE(nets.empty());
  const std::vector<Row> gates = csv_rows(fs::path{POE2_SOURCE_DIR} / "models" / "index.csv");
  // The engine builds of releases before nets, which a first generation was gated against.
  const std::map<std::string, std::string> releases_without_nets{{"000053-96a4b598a45e", "v0.1"}};

  for (std::size_t index = 0; index < nets.size(); ++index) {
    const PackagedNet& packaged = nets[index];
    CAPTURE(packaged.name);
    const std::shared_ptr<const poe2::minimax::Net> net =
        poe2::minimax::load_net_file(archived_net(packaged));
    REQUIRE(net->name() == packaged.name);
    REQUIRE(net->id() == packaged.id);
    REQUIRE(net->design() == packaged.design);
    REQUIRE(net->sha256() == packaged.sha256);

    const auto gate = std::ranges::find_if(
        gates, [&](const Row& row) { return row.at("net_sha256") == packaged.sha256; });
    REQUIRE(gate != gates.end());
    REQUIRE(gate->at("run") + "/" + gate->at("iteration") == packaged.name);
    REQUIRE(gate->at("decision") == "accept_alt");
    REQUIRE(gate->at("games") == packaged.gate_games);
    REQUIRE(gate->at("score_pct") == packaged.gate_score_percent);
    REQUIRE(gate->at("opening_book") == "eval/openings/" + packaged.gate_book + ".txt");
    const std::string& base = gate->at("base");
    REQUIRE((releases_without_nets.contains(base) ? releases_without_nets.at(base) : base) ==
            packaged.gate_against);

    // Strongest first: a net is listed right after the one that beat it in its gate.
    if (index + 1 < nets.size()) {
      REQUIRE(packaged.gate_against == nets[index + 1].name);
    }
  }

  const std::size_t built_in = std::ranges::count_if(nets, [](const PackagedNet& net) {
    return net.sha256 == poe2::minimax::default_net()->sha256();
  });
  REQUIRE(built_in == 1);
}

// smoke.mjs requires the same of the browser package, so that each net searches there exactly as
// with `--net` natively.
TEST_CASE("the browser package's nets search in it as natively", "[wasm][nets]") {
  const std::vector<std::string> lines =
      data_lines(fs::path{POE2_SOURCE_DIR} / "wasm" / "tests" / "net_searches.txt");
  REQUIRE_FALSE(lines.empty());
  const poe2::wasm::AnalysisRequest request{
      .moves = split(lines.front(), ' '),
      .search_time_ms = 60000,
      .max_depth = 4,
  };
  const std::vector<std::string> searches{std::next(lines.begin()), lines.end()};

  const std::vector<PackagedNet> nets = packaged_nets();
  for (const PackagedNet& packaged : nets) {
    CAPTURE(packaged.name);
    poe2::wasm::Analyzer analyzer{poe2::wasm::AnalyzerOptions{
        .net = poe2::minimax::load_net_file(archived_net(packaged)),
    }};
    const poe2::wasm::AnalysisResponse response = analyzer.analyze(request);
    const auto* success = std::get_if<poe2::wasm::AnalysisSuccess>(&response);
    REQUIRE(success != nullptr);
    REQUIRE(success->completed_depth == 4);
    std::string actual = packaged.name + " " + success->best_move + " " +
                         success->evaluation_half_points
                             .transform([](int evaluation) { return std::to_string(evaluation); })
                             .value_or("none") +
                         " " + std::to_string(success->nodes);
    for (const std::string& move : success->principal_variation) {
      actual += " " + move;
    }
    // A net without a line fails here and shows the line to add.
    CAPTURE(actual);
    const auto expected = std::ranges::find_if(
        searches, [&](const std::string& line) { return line.starts_with(packaged.name + " "); });
    REQUIRE(expected != searches.end());
    REQUIRE(*expected == actual);
  }
  REQUIRE(searches.size() == nets.size());
}

TEST_CASE("the browser package's mcts nets match their records", "[wasm][nets][mcts]") {
  const std::vector<PackagedNet> nets = packaged_nets("mcts-nets.csv");
  REQUIRE_FALSE(nets.empty());
  const std::vector<Row> gates = csv_rows(fs::path{POE2_SOURCE_DIR} / "models" / "mcts-index.csv");

  for (std::size_t index = 0; index < nets.size(); ++index) {
    const PackagedNet& packaged = nets[index];
    CAPTURE(packaged.name);
    const std::shared_ptr<const poe2::mcts::MctsNet> net =
        poe2::mcts::load_any_net_file(archived_net(packaged)).mcts;
    REQUIRE(net != nullptr);
    REQUIRE(net->name() == packaged.name);
    REQUIRE(net->id() == packaged.id);
    REQUIRE(net->design() == packaged.design);
    REQUIRE(net->sha256() == packaged.sha256);

    const auto gate = std::ranges::find_if(
        gates, [&](const Row& row) { return row.at("net_sha256") == packaged.sha256; });
    REQUIRE(gate != gates.end());
    REQUIRE(gate->at("run") + "/" + gate->at("generation") == packaged.name);
    REQUIRE(gate->at("sequential_decision") == "accept_alt");
    REQUIRE(gate->at("games") == packaged.gate_games);
    REQUIRE(gate->at("score_percent") == packaged.gate_score_percent);
    REQUIRE(gate->at("opening_book") == "eval/openings/" + packaged.gate_book + ".txt");
    // A run's index names its base by generation, by an archived net's name (which holds its
    // run), or `playouts`, MCTS without a net.
    const std::string& base = gate->at("base");
    const bool named_in_full = base == "playouts" || base.contains('/');
    REQUIRE((named_in_full ? base : gate->at("run") + "/" + base) == packaged.gate_against);

    if (index + 1 < nets.size()) {
      REQUIRE(packaged.gate_against == nets[index + 1].name);
    } else {
      REQUIRE(packaged.gate_against == "playouts");
    }
  }

  const std::size_t built_in = std::ranges::count_if(nets, [](const PackagedNet& net) {
    return net.sha256 == poe2::mcts::built_in_net()->sha256();
  });
  REQUIRE(built_in == 1);
}

// smoke.mjs requires the same of the browser package: each MCTS net searches there, on one thread
// to a number of visits, exactly as natively.
TEST_CASE("the browser package's mcts nets search in it as natively", "[wasm][nets][mcts]") {
  const std::vector<std::string> lines =
      data_lines(fs::path{POE2_SOURCE_DIR} / "wasm" / "tests" / "mcts_net_searches.txt");
  REQUIRE_FALSE(lines.empty());
  const poe2::wasm::AnalysisRequest request{
      .moves = split(lines.front(), ' '),
      .max_nodes = 20000,
  };
  const std::vector<std::string> searches{std::next(lines.begin()), lines.end()};

  const std::vector<PackagedNet> nets = packaged_nets("mcts-nets.csv");
  for (const PackagedNet& packaged : nets) {
    CAPTURE(packaged.name);
    poe2::wasm::Analyzer analyzer{poe2::wasm::AnalyzerOptions{
        .search = poe2::wasm::SearchKind::kMcts,
        .mcts_net = poe2::mcts::load_any_net_file(archived_net(packaged)).mcts,
    }};
    const poe2::wasm::AnalysisResponse response = analyzer.analyze(request);
    const auto* success = std::get_if<poe2::wasm::AnalysisSuccess>(&response);
    REQUIRE(success != nullptr);
    std::string actual =
        std::format("{} {} {} {:.4f}", packaged.name, success->best_move, success->nodes,
                    success->lines.front().win_rate.value_or(-1.0));
    for (const std::string& move : success->principal_variation) {
      actual += " " + move;
    }
    // A net without a line fails here and shows the line to add.
    CAPTURE(actual);
    const auto expected = std::ranges::find_if(
        searches, [&](const std::string& line) { return line.starts_with(packaged.name + " "); });
    REQUIRE(expected != searches.end());
    REQUIRE(*expected == actual);
  }
  REQUIRE(searches.size() == nets.size());
}
