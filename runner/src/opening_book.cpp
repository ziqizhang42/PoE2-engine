#include <array>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "poe2/board.hpp"
#include "poe2/match_runner.hpp"
#include "poe2/move.hpp"

namespace poe2::match_runner {

namespace {

// Header lines that opening_balance.cpp's format_balanced_book writes.
constexpr std::string_view kBalancedGeneratorLine = "# generator=search-balanced-corpus";
constexpr std::string_view kBookHandicapPrefix = "# handicap_half_points=";

[[nodiscard]] std::string trim_copy(std::string_view text) {
  const std::size_t first = text.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) {
    return {};
  }

  const std::size_t last = text.find_last_not_of(" \t\r\n");
  return std::string{text.substr(first, last - first + 1)};
}

[[nodiscard]] std::string line_location(std::string_view path, int line_number) {
  std::ostringstream output;
  if (!path.empty()) {
    output << path << ':';
  }
  output << line_number;
  return output.str();
}

[[nodiscard]] std::string strip_comment(std::string_view line) {
  const std::size_t comment = line.find('#');
  if (comment != std::string_view::npos) {
    line = line.substr(0, comment);
  }

  return trim_copy(line);
}

[[nodiscard]] std::optional<OpeningLine> parse_opening_line(std::string_view path, int line_number,
                                                            std::string_view line) {
  const std::string opening_text = strip_comment(line);
  if (opening_text.empty()) {
    return std::nullopt;
  }

  if (opening_text == "startpos") {
    return OpeningLine{
        .line_number = line_number,
        .text = "startpos",
    };
  }

  Position position;
  std::vector<std::string> moves;
  std::istringstream input{opening_text};
  std::string token;
  while (input >> token) {
    const std::optional<Move> parsed = parse_move(token);
    if (!parsed.has_value()) {
      throw std::invalid_argument{line_location(path, line_number) +
                                  " malformed opening move: " + token};
    }

    const std::string formatted = format_move(*parsed);
    const MoveResult result = apply_move(position, *parsed);
    if (!result.accepted) {
      const std::string_view error =
          result.error.has_value() ? move_error_name(*result.error) : "unknown";
      throw std::invalid_argument{line_location(path, line_number) + " illegal opening move " +
                                  formatted + ": " + std::string{error}};
    }
    if (result.game_result.has_value()) {
      throw std::invalid_argument{line_location(path, line_number) +
                                  " opening line reaches a terminal position"};
    }

    moves.push_back(formatted);
  }

  const std::string normalized_text = format_opening_moves(moves);
  return OpeningLine{
      .line_number = line_number,
      .moves = std::move(moves),
      .text = normalized_text,
  };
}

}  // namespace

std::string format_opening_moves(const std::vector<std::string>& moves) {
  std::string text;
  for (std::size_t index = 0; index < moves.size(); ++index) {
    if (index != 0) {
      text += ' ';
    }
    text += moves[index];
  }
  return text;
}

OpeningBook parse_opening_book_text(std::string_view path, std::string_view text) {
  OpeningBook book{
      .path = std::string{path},
  };

  std::istringstream input{std::string{text}};
  std::string line;
  int line_number = 0;
  bool balanced = false;
  int balanced_for_half_points = kReferenceHandicapHalfPoints;
  while (std::getline(input, line)) {
    ++line_number;
    if (book.lines.empty() && line == kBalancedGeneratorLine) {
      balanced = true;
    } else if (book.lines.empty() && line.starts_with(kBookHandicapPrefix)) {
      const std::string_view value = std::string_view{line}.substr(kBookHandicapPrefix.size());
      const auto [end, error] =
          std::from_chars(value.data(), value.data() + value.size(), balanced_for_half_points);
      if (error != std::errc{} || end != value.data() + value.size()) {
        throw std::invalid_argument{line_location(path, line_number) + " malformed handicap"};
      }
    }
    if (std::optional<OpeningLine> opening = parse_opening_line(path, line_number, line);
        opening.has_value()) {
      book.lines.push_back(std::move(*opening));
    }
  }
  if (balanced) {
    book.balanced_for_half_points = balanced_for_half_points;
  }

  if (book.lines.empty()) {
    throw std::invalid_argument{"opening book has no opening lines: " + std::string{path}};
  }

  return book;
}

void require_book_handicap(const OpeningBook& book, int handicap_half_points) {
  if (book.balanced_for_half_points.has_value() &&
      *book.balanced_for_half_points != handicap_half_points) {
    throw std::invalid_argument{"opening book " + book.path + " is balanced for a handicap of " +
                                std::to_string(*book.balanced_for_half_points) +
                                " half-points, not " + std::to_string(handicap_half_points) +
                                "; play it to that handicap or use a book balanced for this one"};
  }
}

OpeningBook load_opening_book(std::string_view path) {
  std::ifstream input{std::string{path}};
  if (!input) {
    throw std::invalid_argument{"failed to open opening book: " + std::string{path}};
  }

  std::ostringstream text;
  text << input.rdbuf();
  return parse_opening_book_text(path, text.str());
}

std::string file_digest(std::string_view path) {
  std::ifstream input{std::string{path}, std::ios::binary};
  if (!input) {
    throw std::runtime_error{"failed to read " + std::string{path}};
  }

  std::uint64_t hash = 14695981039346656037ULL;
  std::array<char, 4096> buffer{};
  while (input) {
    input.read(buffer.data(), buffer.size());
    const std::streamsize bytes = input.gcount();
    for (std::streamsize index = 0; index < bytes; ++index) {
      hash ^= static_cast<unsigned char>(buffer[static_cast<std::size_t>(index)]);
      hash *= 1099511628211ULL;
    }
  }

  std::ostringstream output;
  output << "fnv1a64:" << std::hex << std::setw(16) << std::setfill('0') << hash;
  return output.str();
}

}  // namespace poe2::match_runner
