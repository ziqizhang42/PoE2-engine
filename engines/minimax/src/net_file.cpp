#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "poe2/minimax/net.hpp"
#include "poe2/minimax/net_container.hpp"

namespace poe2::minimax {

std::shared_ptr<const Net> load_net_file(const std::filesystem::path& path) {
  const std::vector<std::uint8_t> bytes = net_container::read_file(path);
  std::expected<std::shared_ptr<const Net>, std::string> net = try_parse_net(bytes);
  if (!net.has_value()) {
    throw NetError{net_container::file_label(path) + ": " + net.error()};
  }
  return std::move(*net);
}

}  // namespace poe2::minimax
